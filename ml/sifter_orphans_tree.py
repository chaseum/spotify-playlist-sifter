"""Can a boosted tree tell a wrongly ticked orphan from a correctly ticked ordinary track?

Report-only, copy ticks only (no grouping change). Reuses ml.sifter_orphans_learned: the cached real
classify_playlist output, the rule re-application (cut_a = untick a copy tick at or above a model
probability), the logistic model, the nested protocol (fit seeds 11-18 on one half, report seeds 1-8 on
the other half, both directions, cut chosen on the fit seeds only). The only new things are five extra
sort-time features, a HistGradientBoostingClassifier fitted on ticked rows, and the counting of the untick
decision. The fixture has no audio features, so no audio distance is used.

    python -m ml.sifter_orphans_tree fixture.json chart.png
"""

import json
import sys
from concurrent.futures import ProcessPoolExecutor
from typing import Any

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import FunctionTransformer

from app.services import playlist_classifier as pc
from ml import sifter_orphans as so
from ml import sifter_orphans_learned as L
from ml.sifter_holdout import _artist_of

CUTS = (0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2, 0.1, 0.05)
BASE, ALL = list(range(9)), list(range(14))
NOART = [c for c in ALL if c not in (6, 7)]  # drop the two artist-in-library columns (they leak in the artists holdout)
NOART_BASE = L.NOART
MODELS = ("logistic", "logistic_noart", "tree", "tree_noart")
WEIGHTS = (1, 2)  # cost of a wrong copy (an assumption for 2: a wrong copy is harder to undo than a lost right tick)
METHODS = ("current", *(f"{m}_w{w}" for m in MODELS for w in WEIGHTS))
EXTRA = "entropy top1_share mix_class_score n_same_target artist_mean_top".split()


def weighted(t: dict[str, int], w: int) -> float:
    """Fixes with each wrong copy (orphan or ordinary) costing w instead of 1."""
    return t["fixes"] + (w - 1) * (t["wrong_copy"] + t["wrong_ticks"])


def add_extras(entry: dict[str, Any], rec: list[tuple[list[float], float]]) -> dict[str, Any]:
    """Append the five extra columns: entropy and top-1 share of the normalized score vector over candidate
    playlists, the mix-class score, ticks of other mix tracks into this track's top target, mean top fit of
    other mix tracks by the same artist."""
    base, X = entry["base"], entry["X"]
    ticks = {}
    for s in base:
        if s["action"] == "copy_to_playlist":
            ticks[s["targetPlaylistId"]] = ticks.get(s["targetPlaylistId"], 0) + 1
    artists = [_artist_of(t["tokens"]) for t in entry["tracks"]]
    n, tot = {}, {}
    for a, top in zip(artists, X[:, 0]):
        n[a], tot[a] = n.get(a, 0) + 1, tot.get(a, 0.0) + top
    rows = []
    for s, a, top, (fits, mix) in zip(base, artists, X[:, 0], rec):
        f = np.array(fits)
        p = f / f.sum() if f.sum() > 0 else f
        ent = -float((p[p > 0] * np.log(p[p > 0])).sum())
        tgt = s["alternatives"][0]["playlistId"] if s["alternatives"] else None
        same = ticks.get(tgt, 0) - (s["action"] == "copy_to_playlist")
        rows.append([ent, float(p.max()) if len(p) else 0.0, mix, same,
                     (tot[a] - top) / (n[a] - 1) if a and n[a] > 1 else 0.0])
    entry["X"] = np.hstack([X, np.array(rows, float)])
    return entry


def _patched(source, others, **kw):
    key = L.STATE["key"]
    if key not in L.CACHE:
        rec, real = [], pc._classify_track

        def spy(track, vector, current_fit, *args, **k):
            rec.append((list(k["other_fits"]), current_fit))
            return real(track, vector, current_fit, *args, **k)

        pc._classify_track = spy
        try:
            entry = L._capture(source, others, **kw)
        finally:
            pc._classify_track = real
        L.CACHE[key] = add_extras(entry, rec)
    return L.apply(L.CACHE[key], L.STATE["rule"])


def install() -> None:
    so.classify_playlist = _patched


def ticked(e: dict[str, Any]) -> np.ndarray:
    return np.array([s["action"] == "copy_to_playlist" for s in e["base"]])


def fit_tree(entries, cols):
    """Orphan or not, on copy-ticked rows only. Fixed settings, nothing tuned."""
    X = np.vstack([e["X"][ticked(e)] for e in entries])[:, cols]
    y = np.concatenate([e["orphan"][ticked(e)] for e in entries])
    tree = HistGradientBoostingClassifier(max_iter=100, max_depth=3, learning_rate=0.1, min_samples_leaf=40,
                                          early_stopping=False, random_state=0).fit(X, y)
    return FunctionTransformer().fit(X), tree, cols  # same shape as ml.sifter_orphans_learned models


def choose(playlists, keys, model, w) -> dict[str, Any]:
    """Cut (or none) with the fewest weighted fixes on the fit runs; ties go to no untick."""
    rules = [{}, *({"model": model, "cut_a": c} for c in CUTS)]
    vals = [weighted(L.pooled(playlists, keys, r), w) for r in rules]
    return rules[vals.index(min(vals))]


def auc(entries, model) -> float:
    rows = [(L.model_score(model, e["X"])[ticked(e)], e["orphan"][ticked(e)]) for e in entries]
    p, y = np.concatenate([r[0] for r in rows]), np.concatenate([r[1] for r in rows])
    return float(roc_auc_score(y, p))


def work(args) -> dict[str, Any]:
    playlists, name, by_artist, direction, pools = args
    install()
    L.STATE["pools"], L.STATE["kept"] = pools, {p["id"]: {t["uri"] for t in p["tracks"]} for p in playlists}
    L.STATE["removal"] = L.removal_for(playlists, direction)
    fit_pool, test_pool = f"half{direction}", f"half{1 - direction}"
    fit_keys = [(s, by_artist, k, fit_pool) for s in L.FIT_SEEDS for k in L.KS0]
    for key in fit_keys:
        L.simulate(playlists, key, None)
    entries = [L.CACHE[key] for key in fit_keys]
    models = {"logistic": L.fit_model(entries, BASE), "logistic_noart": L.fit_model(entries, NOART_BASE),
              "tree": fit_tree(entries, ALL), "tree_noart": fit_tree(entries, NOART)}
    rules = {"current": {}}
    for m in MODELS:
        for w in WEIGHTS:
            rules[f"{m}_w{w}"] = choose(playlists, fit_keys, models[m], w)
    counts = {(m, k, s): L.simulate(playlists, (s, by_artist, k, test_pool), rules[m])
              for m in METHODS for k in L.KS0 for s in L.SEEDS}
    test = [L.CACHE[(s, by_artist, k, test_pool)] for s in L.SEEDS for k in so.KS]
    return {"counts": counts, "cuts": {m: r.get("cut_a") for m, r in rules.items()},
            "auc": {m: auc(test, models[m]) for m in MODELS}}


def evaluate(playlists) -> dict[str, Any]:
    jobs = []
    for name, by_artist in so.MODES:
        pools = L.half_pools(playlists, by_artist)
        jobs += [(playlists, name, by_artist, d, pools) for d in (0, 1)]
    with ProcessPoolExecutor(len(jobs)) as ex:
        outs = list(ex.map(work, jobs))
    report: dict[str, Any] = {"cuts": {}, "auc": {}}
    for i, (name, _) in enumerate(so.MODES):
        a, b = outs[2 * i], outs[2 * i + 1]
        report["cuts"][name], report["auc"][name] = [a["cuts"], b["cuts"]], [a["auc"], b["auc"]]
        for m in METHODS:
            for k in L.KS0:
                report[(name, k, m)] = [{f: a["counts"][(m, k, s)][f] + b["counts"][(m, k, s)][f] for f in so.COUNTS}
                                        for s in L.SEEDS]
    return report


def untick_stats(now: dict[str, int], t: dict[str, int]) -> dict[str, float]:
    """The untick decision of rule totals `t` against the current app `now`, on the rows it ticked."""
    orphans = now["wrong_copy"] - t["wrong_copy"]
    right = t["untouched_right"] - now["untouched_right"]  # a right tick lost: now unticked with the right top-1
    wrong = now["wrong_ticks"] - t["wrong_ticks"]  # an ordinary wrong tick removed
    n = orphans + right + wrong
    return {"unticked": n, "precision": orphans / n if n else float("nan"),
            "recall": orphans / now["wrong_copy"] if now["wrong_copy"] else float("nan"),
            "wrong_share": (orphans + wrong) / n if n else float("nan"),
            "wrong_copy_share": t["wrong_copy"] / (t["orphans"] or 1), "right_lost": right}


def per_100(report, name, k, m, w) -> list[float]:
    return [100 * weighted(x, w) / x["mix"] for x in report[(name, k, m)]]


def paired(report, name, k, m, w) -> tuple[float, float, float, int]:
    d = np.array(per_100(report, name, k, m, w)) - np.array(per_100(report, name, k, "current", w))
    return float(d.mean()), float(d.min()), float(d.max()), int((d < 0).sum())


def chart(report, path: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.5))
    colors = {"current": "#d95f02", "logistic": "#1b6ca8", "tree": "#1b9e77"}
    # Headline: all features for the tracks holdout; leak-free (no artist-in-library) for the artists holdout.
    shown = (("tracks", "", "-o"), ("artists", "_noart", "--s"))
    for name, suffix, style in shown:
        for base, m in (("current", "current"), ("logistic", f"logistic{suffix}_w2"), ("tree", f"tree{suffix}_w2")):
            tot = [so.total(report[(name, k, m)]) for k in L.KS0]
            lab = f"{base}, {name} held out"
            axes[0].plot(L.KS0, [100 * weighted(t, 2) / t["mix"] for t in tot], style, color=colors[base], label=lab)
            axes[1].plot(so.KS, [t["wrong_copy"] / t["orphans"] for t in tot[1:]], style, color=colors[base], label=lab)
            axes[2].plot(L.KS0, [100 * weighted(t, 1) / t["mix"] for t in tot], style, color=colors[base], label=lab)
    for a, title, yl in ((axes[0], "Fixes, wrong copy costs 2 (assumption)", "per 100 mix tracks"),
                         (axes[1], "Wrong-copy share of orphans", "share of orphans"),
                         (axes[2], "Fixes, wrong copy costs 1 (EVAL_ORPHANS)", "per 100 mix tracks")):
        a.set_title(title, fontsize=10); a.set_ylabel(yl); a.set_xlabel("Playlists removed"); a.grid(alpha=0.3)
        a.set_xticks(L.KS0 if a is not axes[1] else so.KS)
    axes[0].legend(fontsize=7)
    fig.tight_layout(); fig.savefig(path, dpi=150)


if __name__ == "__main__":
    with open(sys.argv[1], encoding="utf-8") as handle:
        report = evaluate(json.load(handle))
    if len(sys.argv) > 2:
        chart(report, sys.argv[2])
    for name, _ in so.MODES:
        print(name, "cuts (direction 0, 1)")
        for m in METHODS[1:]:
            print("  ", m, [c[m] for c in report["cuts"][name]])
        print("  AUC on ticked rows, report seeds, k>=1", report["auc"][name])
        for k in L.KS0:
            now = so.total(report[(name, k, "current")])
            for m in METHODS:
                t = so.total(report[(name, k, m)])
                s = untick_stats(now, t)
                print(name, k, m, "fixes/100 w1 %.1f w2 %.1f" % tuple(100 * weighted(t, w) / t["mix"] for w in WEIGHTS),
                      {a: round(float(v), 3) for a, v in s.items()},
                      "paired w1/w2" if m != "current" else "", [round(x, 2) for x in paired(report, name, k, m, 1)] if m != "current" else "",
                      [round(x, 2) for x in paired(report, name, k, m, 2)] if m != "current" else "")

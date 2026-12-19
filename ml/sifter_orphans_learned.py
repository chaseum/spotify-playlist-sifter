"""Can a learned rule tell orphans from ordinary tracks, to untick wrong copies and widen new-playlist groups?

Report-only. Reuses ml.sifter_orphans.run (the mix, the real classify_playlist, the counting). The harness
wraps classify_playlist once per simulation, keeps its output and per-track features, and re-applies a rule
to that output: tick off a copy, and decide which tracks are eligible for the real grouping function
(_suggest_new_playlists), which is then called again on the new eligible set. The app is not changed.

Nested like ml.sifter_tick_recall: a logistic model (and its cuts) is fitted on seeds 11-18 with the
held-out draw from one half of the tracks/artists, then scored on seeds 1-8 with the other half, both
directions, counts summed. Features use nothing about the track's own label.

    python -m ml.sifter_orphans_learned fixture.json chart.png
"""

import json
import random
import sys
from concurrent.futures import ProcessPoolExecutor
from typing import Any

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from app.services import playlist_classifier as pc
from ml import sifter_orphans as so
from ml.sifter_holdout import _artist_of

SEEDS, FIT_SEEDS, KS0 = so.SEEDS, tuple(range(11, 19)), (0, *so.KS)
PURITY_MIN = 0.85  # orphan-group purity a rule must keep on the fit seeds
CUTS = (0.8, 0.6, 0.5, 0.4, 0.3, 0.2)  # model probability cuts tried
GATES = (0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.01)  # replacements for WEAK_OTHER_FIT
NEVER = 2.0
METHODS = ("current", "learned", "group_only", "learned_noart", "refit_gate")
NOART = [0, 1, 2, 3, 4, 5, 8]  # feature columns left after dropping the two artist-in-library ones

_real_classify = pc.classify_playlist
CACHE: dict[tuple, dict[str, Any]] = {}
STATE: dict[str, Any] = {}  # key, rule, kept (playlist id -> uris) for the simulation being run


def features(tracks, others, sug) -> np.ndarray:
    """Per mix track, from what the classifier has at sort time: top fit, gap, second and third fit, number of
    candidates (at most 3), log size of the top target, artist in that target, artist in any playlist,
    log count of mix tracks by the same artist."""
    artists = {o.playlist_id: {_artist_of(t["tokens"]) for t in o.tracks} - {""} for o in others}
    size = {o.playlist_id: len(o.tracks) for o in others}
    known = set().union(*artists.values())
    in_mix: dict[str, int] = {}
    for t in tracks:
        in_mix[_artist_of(t["tokens"])] = in_mix.get(_artist_of(t["tokens"]), 0) + 1
    rows = []
    for t, s in zip(tracks, sug):
        alts = s["alternatives"]
        fits = [a["fit"] for a in alts] + [0.0] * 3
        art = _artist_of(t["tokens"])
        top = alts[0]["playlistId"] if alts else None
        rows.append([fits[0], fits[0] - fits[1], fits[1], fits[2], len(alts), np.log1p(size.get(top, 0)),
                     art in artists.get(top, ()), art in known, np.log1p(in_mix[art]) if art else 0.0])
    return np.array(rows, float)


def _capture(source, others, **kw) -> dict[str, Any]:
    result = _real_classify(source, others, **kw)
    sug = result["suggestions"]
    by_uri = {t["profile"]["uri"]: t for t in source.tracks}
    kept = set().union(*(STATE["kept"][o.playlist_id] for o in others))
    base = [{"trackUri": s["trackUri"], "action": "no_strong_fit" if s["action"] == "create_new_playlist" else s["action"],
             "targetPlaylistId": s["targetPlaylistId"], "bestOtherFit": s["bestOtherFit"], "alternatives": s["alternatives"],
             "confidence": 0, "reasons": []} for s in sug]
    entry = {"base": base, "tracks": [by_uri[b["trackUri"]] for b in base],
             "X": features([by_uri[b["trackUri"]] for b in base], others, base), "orphan": np.array([b["trackUri"] not in kept for b in base]),
             "scores": {}}
    check = apply(entry, None)  # the rule "current" must reproduce the real grouping exactly
    assert [g["trackUris"] for g in check["newPlaylistSuggestions"]] == [g["trackUris"] for g in result["newPlaylistSuggestions"]]
    return entry


def apply(entry: dict[str, Any], rule: dict[str, Any] | None) -> dict[str, Any]:
    """Re-run the tick decision and the real grouping under `rule` (None = the app as it is)."""
    rule = rule or {}
    gate, model = rule.get("gate", pc.WEAK_OTHER_FIT), rule.get("model")
    cut_a, cut_b = rule.get("cut_a", NEVER), rule.get("cut_b", NEVER)
    if model is not None:
        if id(model) not in entry["scores"]:
            entry["scores"][id(model)] = model_score(model, entry["X"])
        score = entry["scores"][id(model)]
    else:
        score = np.zeros(len(entry["base"]))
    sug, unmatched = [], []
    for s, t, p in zip(entry["base"], entry["tracks"], score):
        s = {**s, "reasons": []}
        if s["action"] == "copy_to_playlist" and p >= cut_a:
            s["action"] = "no_strong_fit"
        if s["action"] == "no_strong_fit" and (s["bestOtherFit"] < gate or p >= cut_b):
            unmatched.append(({"profile": {"uri": s["trackUri"]}, "tokens": t["tokens"]}, {}))
        sug.append(s)
    groups = pc._suggest_new_playlists(unmatched, {s["trackUri"]: s for s in sug})
    return {"suggestions": sug, "newPlaylistSuggestions": groups}


def model_score(model, X) -> np.ndarray:
    scaler, lr, cols = model
    return lr.predict_proba(scaler.transform(X[:, cols]))[:, 1]


def _patched(source, others, **kw):
    key = STATE["key"]
    if key not in CACHE:
        CACHE[key] = _capture(source, others, **kw)
    return apply(CACHE[key], STATE["rule"])


def install() -> None:
    """Route ml.sifter_orphans.run through the cached, rule-applying wrapper (not done on import)."""
    so.classify_playlist = _patched


def simulate(playlists, key, rule) -> dict[str, int]:
    """key = (seed, by_artist, k, pool name); the pool itself is looked up in STATE."""
    seed, by_artist, k, pool_name = key
    STATE["key"], STATE["rule"] = key, rule
    removable, exclude = STATE.get("removal", {}).get(pool_name, (None, frozenset()))
    return so.run(playlists, seed, by_artist, k, STATE["pools"][pool_name], removable, exclude)


def pooled(playlists, keys, rule) -> dict[str, int]:
    return so.total([simulate(playlists, key, rule) for key in keys])


def fit_model(entries, cols=None) -> tuple[StandardScaler, LogisticRegression, list[int]]:
    """Orphan or not, on mix tracks that the .3 gate keeps out of a group (best fit >= WEAK_OTHER_FIT)."""
    X = np.vstack([e["X"][[s["bestOtherFit"] >= pc.WEAK_OTHER_FIT for s in e["base"]]] for e in entries])
    y = np.concatenate([e["orphan"][[s["bestOtherFit"] >= pc.WEAK_OTHER_FIT for s in e["base"]]] for e in entries])
    cols = cols or list(range(X.shape[1]))
    scaler = StandardScaler().fit(X[:, cols])
    return scaler, LogisticRegression(C=1.0).fit(scaler.transform(X[:, cols]), y), cols


def objective(playlists, keys, rule) -> tuple[float, float]:
    """(fixes per 100 over all fit runs, orphan-group purity over the runs with something removed)."""
    t = pooled(playlists, keys, rule)
    return 100 * t["fixes"] / t["mix"], t["og_pure"] / (t["og_members"] or 1)


def best(playlists, keys, rules) -> dict[str, Any]:
    """Fewest fixes among rules holding purity >= PURITY_MIN on the fit runs; the first rule (current) if none."""
    scored = [(objective(playlists, keys, r), i) for i, r in enumerate(rules)]
    ok = [(f, i) for (f, p), i in scored if p >= PURITY_MIN or i == 0]
    return rules[min(ok)[1]]


def learn(playlists, keys, model) -> tuple[dict[str, Any], dict[str, Any]]:
    """(group-only rule, group plus untick rule): cut_b first, then cut_a with cut_b fixed."""
    group_only = best(playlists, keys, [{}, *({"model": model, "cut_b": c} for c in CUTS)])
    return group_only, best(playlists, keys, [group_only, *({**group_only, "cut_a": c} for c in CUTS if "cut_b" in group_only)])


def choose_rules(playlists, keys, models) -> dict[str, dict[str, Any]]:
    group_only, learned = learn(playlists, keys, models[0])
    learned_noart = learn(playlists, keys, models[1])[1]
    refit = best(playlists, keys, [{}, *({"gate": g} for g in GATES)])
    return {"current": {}, "learned": learned, "group_only": group_only, "learned_noart": learned_noart, "refit_gate": refit}


def work(args) -> dict[str, Any]:
    """One (mode, direction): fit on seeds 11-18 in one half, score seeds 1-8 on the other half."""
    playlists, name, by_artist, direction, pools = args
    install()
    STATE["pools"], STATE["kept"] = pools, {p["id"]: {t["uri"] for t in p["tracks"]} for p in playlists}
    STATE["removal"] = removal_for(playlists, direction)
    fit_pool, test_pool = (f"half{direction}", f"half{1 - direction}")
    fit_keys = [(s, by_artist, k, fit_pool) for s in FIT_SEEDS for k in KS0]
    for key in fit_keys:
        simulate(playlists, key, None)
    entries = [CACHE[key] for key in fit_keys]
    model = fit_model(entries)
    rules = choose_rules(playlists, fit_keys, (model, fit_model(entries, NOART)))
    out: dict[str, Any] = {"rules": {m: {a: b for a, b in r.items() if a != "model"} for m, r in rules.items()},
                           "model_coef": [round(float(c), 2) for c in model[1].coef_[0]]}
    out["counts"] = {(m, k, s): simulate(playlists, (s, by_artist, k, test_pool), rules[m])
                     for m in METHODS for k in KS0 for s in SEEDS}
    return out


def removal_for(playlists, direction) -> dict[str, tuple[set[int], frozenset[str]]]:
    """Keyed by held-out pool name: (playlist indexes that may be removed, songs never counted as orphans).
    Fit and report draw removals from disjoint playlist halves, and report orphans skip any song that sits in
    a fit-half playlist, so no orphan song is on both sides."""
    idx = [i for i, p in enumerate(playlists) if p["name"].strip().casefold() not in so.NO_TOPIC_NAMES]
    random.Random(7).shuffle(idx)
    fit, test = set(idx[::2]), set(idx[1::2])
    fit_songs = frozenset(t["uri"] for i in fit for t in playlists[i]["tracks"])
    return {f"half{direction}": (fit, frozenset()), f"half{1 - direction}": (test, fit_songs)}


def half_pools(playlists, by_artist) -> dict[str, set[str]]:
    """The two halves of the tracks (or artists) the held-out draw is taken from."""
    tracks = {t["uri"]: t for p in playlists for t in p["tracks"]}
    key = (lambda u: _artist_of(tracks[u]["tokens"]) or u) if by_artist else (lambda u: u)
    groups = sorted({key(u) for u in tracks})
    random.Random(7).shuffle(groups)
    return {"half0": set(groups[::2]), "half1": set(groups[1::2])}


def evaluate(playlists) -> dict[str, Any]:
    jobs = []
    for name, by_artist in so.MODES:
        pools = half_pools(playlists, by_artist)
        jobs += [(playlists, name, by_artist, d, pools) for d in (0, 1)]
    with ProcessPoolExecutor(len(jobs)) as ex:
        outs = list(ex.map(work, jobs))
    report: dict[str, Any] = {"rules": {}, "coef": {}}
    for i, (name, _) in enumerate(so.MODES):
        a, b = outs[2 * i], outs[2 * i + 1]
        report["rules"][name], report["coef"][name] = [a["rules"], b["rules"]], [a["model_coef"], b["model_coef"]]
        for m in METHODS:
            for k in KS0:
                report[(name, k, m)] = [{f: a["counts"][(m, k, s)][f] + b["counts"][(m, k, s)][f] for f in so.COUNTS} for s in SEEDS]
    return report


def paired(report, name, k, m, base="current", field="fixes_per_100") -> tuple[float, float, float, int]:
    d = np.array([so.rates(x)[field] - so.rates(y)[field] for x, y in zip(report[(name, k, m)], report[(name, k, base)])])
    return float(d.mean()), float(d.min()), float(d.max()), int((d < 0).sum())  # "improved" = fewer fixes


def chart(report, path: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 5))
    colors = {"current": "#d95f02", "learned": "#1b6ca8", "group_only": "#7fb3d5", "learned_noart": "#7b3294", "refit_gate": "#1b9e77"}
    for name, style in (("tracks", "-o"), ("artists", "--s")):
        for m in ("current", "learned", "learned_noart", "refit_gate"):
            a.plot(KS0, [so.rates(so.total(report[(name, k, m)]))["fixes_per_100"] for k in KS0], style, color=colors[m],
                   label=f"{m.replace('_', ' ')}, {name} held out")
    a.set_xticks(KS0); a.set_xlabel("Playlists removed"); a.set_ylabel("Manual fixes per 100 friend-mix tracks")
    a.set_title("Manual fixes (nested, seeds 1-8)"); a.grid(alpha=0.3); a.legend(fontsize=7)
    for name, mark in (("tracks", "o"), ("artists", "s")):
        for m in ("current", "learned", "learned_noart", "refit_gate"):
            for k in so.KS:
                r = so.rates(so.total(report[(name, k, m)]))
                b.scatter(r["correct_group"], r["orphan_group_purity"], marker=mark, color=colors[m], s=25 + 15 * k, alpha=0.8)
    b.axhline(PURITY_MIN, ls=":", color="gray"); b.set_xlabel("Orphans in a group of their own playlist (share of orphans)")
    b.set_ylabel("Purity of orphan groups"); b.set_title("Group recall and purity (bigger marker = more removed)", fontsize=10)
    b.grid(alpha=0.3); b.set_ylim(0.5, 1.0)
    fig.tight_layout(); fig.savefig(path, dpi=150)


if __name__ == "__main__":
    with open(sys.argv[1], encoding="utf-8") as handle:
        report = evaluate(json.load(handle))
    if len(sys.argv) > 2:
        chart(report, sys.argv[2])
    print("rules chosen on the fit seeds (direction 0, 1)")
    for name in report["rules"]:
        for m in METHODS[1:]:
            print(" ", name, m, [r[m] for r in report["rules"][name]])
        print(" ", name, "model coef (fit, gap, p2, p3, n, logsize, art in target, art known, log mix count)", report["coef"][name])
    for name, _ in so.MODES:
        for k in KS0:
            for m in METHODS:
                t = so.total(report[(name, k, m)])
                r = so.rates(t)
                print(name, k, m, "mix", t["mix"], "orphans", t["orphans"], {a: round(float(v), 3) for a, v in r.items()},
                      "groups", t["groups"], t["og_groups"], "blank names/topicless offered", t["blank_names"], t["topicless_offered"])
                if m != "current":
                    print("   paired vs current fixes mean/min/max/seeds fewer", [round(x, 2) for x in paired(report, name, k, m)])

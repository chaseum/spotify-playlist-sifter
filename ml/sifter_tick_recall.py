"""Can a small learned accept/abstain rule tick more correct rows than the two fixed thresholds?

Report-only. Rows are the held-out tracks of ml.sifter_holdout that have a top-1 candidate;
"tick" means the row would start ticked. Nested: the rule is fitted on rows from one half of
the tracks/artists (seeds 11-18) and scored on the other half (seeds 1-8), both directions.
Aggregate numbers only.

    python -m ml.sifter_tick_recall fixture.json chart.png
"""

import json
import random
import sys

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from app.services.playlist_classifier import COPY_MIN_FIT, COPY_MIN_MARGIN
from ml.sifter_holdout import _artist_of, sort_held_out

SEEDS, FIT_SEEDS, TARGET = tuple(range(1, 9)), tuple(range(11, 19)), 0.85
MODES = (("tracks", False), ("artists", True))
# columns: fit, margin to current, copy rule fires, p1, p2, n candidates, log size, artist in target, artist known
FIT, MCUR, CUR = 0, 1, 2


def rows(playlists, seed, by_artist, pool):
    """(feature matrix, top-1 correct, held-out track count, top-1 wrong-or-right per row)."""
    sug, homes = sort_held_out(playlists, seed, by_artist, pool)
    held = set(homes)
    artists = {}  # playlist id -> artists of its remaining tracks
    everyone = set()
    for p in playlists:
        a = {_artist_of(t["tokens"]) for t in p["tracks"] if t["uri"] not in held} - {""}
        artists[p["id"]] = a
        everyone |= a
    size = {p["id"]: sum(t["uri"] not in held for t in p["tracks"]) for p in playlists}
    tokens = {t["uri"]: t["tokens"] for p in playlists for t in p["tracks"]}
    X, y = [], []
    for s in sug:
        alts = s["alternatives"]
        if not alts:
            continue
        top, art = alts[0], _artist_of(tokens[s["trackUri"]])
        p1, p2 = top["fit"], alts[1]["fit"] if len(alts) > 1 else 0.0
        X.append([p1, p1 - s["currentFit"], s["action"] == "copy_to_playlist", p1, p2, len(alts),
                  np.log1p(size[top["playlistId"]]), art in artists[top["playlistId"]], art in everyone])
        y.append(top["playlistId"] in homes[s["trackUri"]])
    return np.array(X, float), np.array(y, bool), len(homes)


def learned_features(X):
    return np.c_[X[:, 3], X[:, 3] - X[:, 4], X[:, 4], X[:, 5], X[:, 6], X[:, 7], X[:, 8]]


def pick(score, ok, target=TARGET):
    """Lowest score cut whose accepted rows (score >= cut) have precision >= target."""
    order = np.argsort(-score, kind="stable")
    prec = np.cumsum(ok[order]) / np.arange(1, len(ok) + 1)
    good = np.flatnonzero(prec >= target)
    return score[order][good[-1]] if len(good) else np.inf


def best_thresholds(X, ok, target=TARGET):
    """Best two fixed thresholds (fit, margin to current) on the fit rows at precision >= target."""
    best = (-1, 0.0, 0.0)
    for f in np.arange(0.2, 0.95, 0.025):
        for m in np.arange(0.0, 0.5, 0.025):
            t = (X[:, FIT] >= f) & (X[:, MCUR] >= m)
            if t.sum() and ok[t].mean() >= target and ok[t].sum() > best[0]:
                best = (ok[t].sum(), f, m)
    return best[1], best[2]


def counts(tick, ok, total):
    """correct ticks, ticks, held-out tracks, manual fixes (wrong ticks + untouched with a right top-1)."""
    return np.array([ok[tick].sum(), tick.sum(), total, (~ok[tick]).sum() + ok[~tick].sum()], float)


def summary(c):
    return {"precision": c[0] / max(c[1], 1), "recall": c[0] / c[2], "fixes_per_100": 100 * c[3] / c[2]}


def evaluate(playlists):
    tracks = {t["uri"]: t for p in playlists for t in p["tracks"]}
    out = {}
    for name, by_artist in MODES:
        key = (lambda u: _artist_of(tracks[u]["tokens"]) or u) if by_artist else (lambda u: u)
        groups = sorted({key(u) for u in tracks})
        random.Random(7).shuffle(groups)
        halves = (set(groups[::2]), set(groups[1::2]))
        # upper bound: vary only the two current thresholds, evaluated on all rows of full holdouts
        full = [rows(playlists, s, by_artist, None) for s in SEEDS]
        X = np.vstack([r[0] for r in full]); ok = np.concatenate([r[1] for r in full]); total = sum(r[2] for r in full)
        grid = []
        for f in np.arange(0.1, 0.95, 0.025):
            for m in np.arange(0.0, 0.5, 0.025):
                t = (X[:, FIT] >= f) & (X[:, MCUR] >= m)
                if t.sum():
                    grid.append((ok[t].sum() / total, ok[t].mean(), f, m))
        cur = counts(X[:, CUR] > 0, ok, total)
        per = {k: np.zeros((len(SEEDS), 4)) for k in ("current", "thresholds_refit", "learned")}
        scores, oks, tests, fit_prec = [], [], 0, []
        for fit_pool, eval_pool in (halves, halves[::-1]):
            fr = [rows(playlists, s, by_artist, fit_pool) for s in FIT_SEEDS]
            FX = np.vstack([r[0] for r in fr]); Fy = np.concatenate([r[1] for r in fr])
            sc = StandardScaler().fit(learned_features(FX))
            lr = LogisticRegression(C=1.0).fit(sc.transform(learned_features(FX)), Fy)
            cut = pick(lr.predict_proba(sc.transform(learned_features(FX)))[:, 1], Fy)
            f, m = best_thresholds(FX, Fy)
            for i, s in enumerate(SEEDS):
                TX, Ty, tot = rows(playlists, s, by_artist, eval_pool)
                p = lr.predict_proba(sc.transform(learned_features(TX)))[:, 1]
                per["current"][i] += counts(TX[:, CUR] > 0, Ty, tot)
                per["thresholds_refit"][i] += counts((TX[:, FIT] >= f) & (TX[:, MCUR] >= m), Ty, tot)
                per["learned"][i] += counts(p >= cut, Ty, tot)
                scores.append(p); oks.append(Ty)
            tests += 1
        sc_, ok_ = np.concatenate(scores), np.concatenate(oks)
        tot_all = per["current"][:, 2].sum()
        curve = [(ok_[sc_ >= c].sum() / tot_all, ok_[sc_ >= c].mean()) for c in np.quantile(sc_, np.linspace(0, 0.97, 60))]
        res = {k: [summary(c) for c in v] for k, v in per.items()}
        out[name] = {
            "grid": grid, "curve": curve, "current_full": summary(cur),
            "agg": {k: summary(v.sum(axis=0)) for k, v in per.items()},
            "per_seed": res,
        }
    return out


def paired(res, a, b, field):
    d = np.array([x[field] for x in res[a]]) - np.array([x[field] for x in res[b]])
    return d.mean(), d.min(), d.max(), int((d > 0).sum())


def envelope(grid):
    pts = sorted(grid, key=lambda g: -g[1])
    best, out = -1, []
    for r, p, *_ in pts:
        if r > best:
            best = r; out.append((r, p))
    return out


def chart(report, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(11, 5), sharey=True)
    for ax, (name, title) in zip(axes, (("tracks", "Random tracks held out"), ("artists", "Unseen artists held out"))):
        r = report[name]
        e = envelope(r["grid"])
        ax.plot([x[0] for x in e], [x[1] for x in e], color="#888", lw=2, label="two current thresholds, best curve")
        ax.plot([x[0] for x in r["curve"]], [x[1] for x in r["curve"]], color="#1b6ca8", lw=2, label="learned rule (nested)")
        c, l = r["agg"]["current"], r["agg"]["learned"]
        ax.scatter(c["recall"], c["precision"], s=90, color="#d95f02", zorder=5, label=f"current rule ({c['recall']:.3f}, {c['precision']:.3f})")
        ax.scatter(l["recall"], l["precision"], s=90, marker="s", color="#1b6ca8", zorder=5, label=f"learned at .85 ({l['recall']:.3f}, {l['precision']:.3f})")
        ax.axhline(TARGET, ls=":", color="gray")
        ax.set_title(title); ax.set_xlabel("Correct ticks per held-out track (recall)"); ax.grid(alpha=0.3)
        ax.set_xlim(0, 0.7); ax.set_ylim(0.6, 1.0); ax.legend(loc="lower left", fontsize=8)
    axes[0].set_ylabel("Share of ticked rows that are right (precision)")
    fig.suptitle("Tick precision vs recall, current thresholds vs learned accept rule")
    fig.tight_layout(); fig.savefig(path, dpi=150)


if __name__ == "__main__":
    with open(sys.argv[1], encoding="utf-8") as handle:
        report = evaluate(json.load(handle))
    if len(sys.argv) > 2:
        chart(report, sys.argv[2])
    print("current thresholds", COPY_MIN_FIT, COPY_MIN_MARGIN)
    for name, r in report.items():
        print(name, "current on full holdouts", {k: round(float(v), 3) for k, v in r["current_full"].items()})
        e = envelope(r["grid"])
        print(name, "threshold envelope recall at precision>=.85/.83:",
              round(max((x[0] for x in e if x[1] >= .85), default=0), 3), round(max((x[0] for x in e if x[1] >= .83), default=0), 3))
        for k, v in r["agg"].items():
            print(name, k, {a: round(float(b), 3) for a, b in v.items()})
        for a, b in (("learned", "current"), ("learned", "thresholds_refit")):
            for field in ("recall", "precision", "fixes_per_100"):
                print(name, f"paired {a}-{b} {field} mean/min/max/seeds>0", [round(float(x), 3) for x in paired(r["per_seed"], a, b, field)])

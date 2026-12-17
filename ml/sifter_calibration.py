"""Does a shown confidence of N% mean right about N% of the time? Report-only.

Scores every copy_to_playlist row (the rows that start ticked) from the holdout protocol in
ml.sifter_holdout: correct means the suggested target really holds the track. Then fits
Platt and isotonic maps nested: the map is fitted on held-out rows drawn from one half of
the artists/tracks and scored on rows drawn from the other half, in both directions, with
different seeds.

    python -m ml.sifter_calibration fixture.json [chart.png]   (prints aggregate numbers only)
"""

import json
import random
import sys
from typing import Any

import numpy as np
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression

from ml.sifter_holdout import _artist_of, sort_held_out

SEEDS = tuple(range(1, 9))
FIT_SEEDS = tuple(range(11, 19))
BINS = (0.5, 0.6, 0.7, 0.8, 0.9, 1.01)
MODES = (("tracks", False), ("artists", True))


def rows(playlists, seed, by_artist, pool=None):
    """(shown score 0-1, correct, held-out track count) for each copy row of one holdout."""
    suggestions, homes = sort_held_out(playlists, seed, by_artist, pool)
    out = [
        (s["confidence"] / 100, s["targetPlaylistId"] in homes[s["trackUri"]])
        for s in suggestions
        if s["action"] == "copy_to_playlist"
    ]
    return out, len(homes)


def stats(score, ok, total):
    score, ok = np.asarray(score, float), np.asarray(ok, float)
    ece = sum(
        (m := (score >= lo) & (score < hi)).mean() * abs(score[m].mean() - ok[m].mean())
        for lo, hi in zip(BINS, BINS[1:])
        if (score >= lo).any() and ((score >= lo) & (score < hi)).any()
    )
    top = score >= 0.8
    return {
        "n": len(score),
        "ece": ece,
        "brier": float(np.mean((score - ok) ** 2)),
        "p80": float(ok[top].mean()) if top.any() else 0.0,
        "share80": float(top.mean()),
        "recall80": float(ok[top].sum() / total),  # correct ticked-at-80 rows per held-out track
        "ticked_precision": float(ok.mean()),
        "ticked_recall": float(ok.sum() / total),
    }


def table(score, ok):
    score, ok = np.asarray(score, float), np.asarray(ok, float)
    return [
        (lo, int(m.sum()), score[m].mean(), ok[m].mean())
        for lo, hi in zip(BINS, BINS[1:])
        if (m := (score >= lo) & (score < hi)).any()
    ]


def fit_maps(score, ok):
    x = np.asarray(score, float)
    logit = lambda p: np.log(np.clip(p, 0.01, 0.99) / (1 - np.clip(p, 0.01, 0.99)))[:, None]
    platt = LogisticRegression(C=1e6).fit(logit(x), ok)
    iso = IsotonicRegression(y_min=0, y_max=1, out_of_bounds="clip").fit(x, ok)
    return {
        "platt": lambda s: platt.predict_proba(logit(np.asarray(s, float)))[:, 1],
        "isotonic": lambda s: iso.predict(np.asarray(s, float)),
    }


def evaluate(playlists):
    tracks = {t["uri"]: t for p in playlists for t in p["tracks"]}
    report = {}
    for name, by_artist in MODES:
        key = (lambda u: _artist_of(tracks[u]["tokens"]) or u) if by_artist else (lambda u: u)
        groups = sorted({key(u) for u in tracks})
        random.Random(7).shuffle(groups)
        halves = (set(groups[::2]), set(groups[1::2]))
        pooled = [rows(playlists, s, by_artist) for s in SEEDS]
        score = [r[0] for run in pooled for r in run[0]]
        ok = [r[1] for run in pooled for r in run[0]]
        total = sum(run[1] for run in pooled)
        per_seed = [stats(*zip(*run[0]), run[1]) for run in pooled]
        nested = {k: ([], [], 0) for k in ("current", "platt", "isotonic")}
        auc = {k: [] for k in nested}
        for fit_pool, eval_pool in (halves, halves[::-1]):
            fit = [r for s in FIT_SEEDS for r in rows(playlists, s, by_artist, fit_pool)[0]]
            maps = fit_maps(*map(list, zip(*fit)))
            held = [rows(playlists, s, by_artist, eval_pool) for s in SEEDS]
            s_ = [r[0] for run in held for r in run[0]]
            o_ = [r[1] for run in held for r in run[0]]
            for k in nested:
                mapped = s_ if k == "current" else list(maps[k](s_))
                nested[k] = (nested[k][0] + mapped, nested[k][1] + o_, nested[k][2] + sum(r[1] for r in held))
                auc[k].append(_auc(mapped, o_))
        report[name] = {
            "total": total,
            "table": table(score, ok),
            "stats": stats(score, ok, total),
            "seed_ece": (min(s["ece"] for s in per_seed), max(s["ece"] for s in per_seed)),
            "nested": {k: stats(*v) for k, v in nested.items()},
            "nested_auc": {k: float(np.mean(v)) for k, v in auc.items()},
        }
    return report


def _auc(score, ok):
    from sklearn.metrics import roc_auc_score

    return float(roc_auc_score(ok, score))


def chart(report, path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.8), sharey=True)
    for ax, (name, title) in zip(axes, (("tracks", "Random tracks held out"), ("artists", "Unseen artists held out"))):
        ax.plot([0.5, 1], [0.5, 1], "--", color="gray", label="perfectly calibrated")
        t = report[name]["table"]
        x, y = [r[2] for r in t], [r[3] for r in t]
        ax.plot(x, y, "o-", color="#1b6ca8", label="actual accuracy")
        for xi, yi, r in zip(x, y, t):
            ax.annotate(f"n={r[1]}", (xi, yi), textcoords="offset points", xytext=(4, -13), fontsize=8)
        ax.set_title(f"{title} (ECE {report[name]['stats']['ece']:.3f})")
        ax.set_xlabel("Shown confidence (mean per bin)")
        ax.set_xlim(0.5, 1)
        ax.set_ylim(0.5, 1)
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("Share of copy suggestions that were right")
    axes[0].legend(loc="upper left")
    fig.suptitle("Sifter confidence vs actual accuracy, 8 seeds pooled")
    fig.tight_layout()
    fig.savefig(path, dpi=150)


if __name__ == "__main__":
    with open(sys.argv[1], encoding="utf-8") as handle:
        result = evaluate(json.load(handle))
    if len(sys.argv) > 2:
        chart(result, sys.argv[2])
    print(json.dumps(result, indent=1, default=float))

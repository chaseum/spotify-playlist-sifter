"""Read-only playlist cleaning: flag tracks that fit another playlist better, or none.

Reuses the sift membership model (playlist_model: cross-validated, so a track is scored by
a model that never saw it; rows are folded by artist so its siblings are unseen too) and the
sift no-topic rule. Evaluated by planting misfits: move random tracks from playlist A to B,
then see how many the flags recover. Nothing is written anywhere.

    python -m ml.sifter_clean fixture.json [--seeds 1,2,3] [--recco-cache]

--recco-cache adds ReccoBeats audio from the local cache only (budget 0, no network).
"""

import json
import math
import random
import sys
import time
from collections import Counter
from typing import Any

import numpy as np

from app.services.playlist_classifier import (
    IDENTITY_PREFIXES,
    NO_TOPIC_MAX_COHERENCE,
    NO_TOPIC_MIN_TRACKS,
    NON_TASTE_PREFIXES,
)
from app.services.playlist_model import membership_probabilities, playlist_coherence

TUNE_SEEDS = tuple(range(1, 13))
FINAL_SEEDS = (404, 505, 606, 707, 808)  # 101/202/303 were used once and are retired
RATES = (0.01, 0.02, 0.03, 0.05, 0.1)
PLANTED = 100
NAMELESS = frozenset({"us!", "mixing and mashing"})  # no topic by decision, whatever the model says


def _artist(tokens: dict[str, float], uri: str) -> str:
    return next((t for t in tokens if t.startswith("artist:")), uri)


def _prepare(playlists: list[dict[str, Any]]):
    row_of: dict[str, int] = {}
    tracks: list[dict[str, Any]] = []
    homes: list[set[int]] = []
    for column, playlist in enumerate(playlists):
        for track in playlist["tracks"]:
            row = row_of.setdefault(track["uri"], len(tracks))
            if row == len(tracks):
                tracks.append(track)
                homes.append(set())
            homes[row].add(column)
    labels = np.zeros((len(tracks), len(playlists)), dtype=int)
    for row, columns in enumerate(homes):
        labels[row, list(columns)] = 1
    return tracks, homes, labels


def score_items(
    playlists: list[dict[str, Any]],
    excluded: frozenset[str] = frozenset(),
    group_by_artist: bool = True,
    kind: str = "outside",
) -> list[dict[str, Any]]:
    """One item per (playlist, track) in a topical playlist; higher score = more of a misfit.

    `nowhere`: 1 - fit here. `diff`: best fit elsewhere minus fit here. `outside`: share of
    the fit mass (here + playlists not holding the track) that lies outside the track's homes. Playlists with no topic, named in NAMELESS or `excluded` are never
    flagged and never a destination (they still teach the model).
    """
    tracks, homes, labels = _prepare(playlists)
    token_maps = [
        {t: w for t, w in tr["tokens"].items() if t.partition(":")[0] not in NON_TASTE_PREFIXES}
        if any(t.partition(":")[0] in IDENTITY_PREFIXES for t in tr["tokens"])
        else {}
        for tr in tracks
    ]
    groups = [_artist(tr["tokens"], tr["uri"]) for tr in tracks] if group_by_artist else None
    probs = membership_probabilities(token_maps, [tr.get("audio") or {} for tr in tracks], labels, groups)
    coherence = playlist_coherence(probs, labels, NO_TOPIC_MIN_TRACKS)
    closed = ((coherence < NO_TOPIC_MAX_COHERENCE) & (labels.sum(axis=0) >= NO_TOPIC_MIN_TRACKS)) | np.array(
        [p["id"] in excluded or p["name"] in NAMELESS for p in playlists]
    )
    probs[:, closed] = 0.0
    totals = probs.sum(axis=1, keepdims=True)
    probs = probs / np.where(totals > 0, totals, 1.0)

    items = []
    row_of = {t["uri"]: i for i, t in enumerate(tracks)}
    for column, playlist in enumerate(playlists):
        if closed[column]:
            continue
        for track in playlist["tracks"]:
            row = row_of[track["uri"]]
            if not token_maps[row]:
                continue
            own = probs[row, column]
            elsewhere = [probs[row, c] for c in range(len(playlists)) if c not in homes[row]]
            best = max(elsewhere, default=0.0)
            outside = sum(elsewhere)
            score = {
                "nowhere": 1.0 - own,
                "diff": best - own,
                # own fit against only the playlists that do not hold the track, so a
                # track in several playlists is not diluted by its other homes
                "outside": outside / (outside + own) if outside + own > 0 else 0.0,
            }[kind]
            items.append(
                {
                    "playlist": playlist["id"],
                    "uri": track["uri"],
                    "score": score,
                    "homes": len(homes[row]),
                    "ranked": [playlists[c]["id"] for c in np.argsort(-probs[row]) if probs[row, c] > 0],
                }
            )
    return items


def baseline_items(
    playlists: list[dict[str, Any]], excluded: frozenset[str] = frozenset(), kind: str = "diff", idf: bool = False
) -> list[dict[str, Any]]:
    """Artist/genre overlap: weighted share of a playlist's other tracks sharing the track's tokens.

    kind `diff`: best fit outside the track's homes minus own; `nowhere`: 1 - own.
    idf: tokens count by log(tracks / tracks holding the token) instead of 1.
    """
    keep = [p for p in playlists if p["id"] not in excluded and p["name"] not in NAMELESS]
    kinds = ("artist", "genre")
    counts = [Counter(t for tr in p["tracks"] for t in set(tr["tokens"]) if t.split(":")[0] in kinds) for p in keep]
    uris = [{t["uri"] for t in p["tracks"]} for p in keep]
    overall = Counter()
    for c in counts:
        overall.update(c)
    total = sum(len(p["tracks"]) for p in keep)
    weight = (lambda t: math.log(total / overall[t])) if idf else (lambda t: 1.0)
    items = []
    for column, playlist in enumerate(keep):
        for track in playlist["tracks"]:
            toks = [t for t in track["tokens"] if t.split(":")[0] in kinds]
            norm = sum(weight(t) for t in toks)
            if not toks or norm <= 0:
                continue
            held = [c for c in range(len(keep)) if track["uri"] in uris[c]]

            def fit(c: int) -> float:
                own = track["uri"] in uris[c]
                n = len(keep[c]["tracks"]) - own
                return sum(weight(t) * (counts[c][t] - own) for t in toks) / (norm * n) if n > 0 else 0.0

            fits = [fit(c) for c in range(len(keep))]
            best = max((f for c, f in enumerate(fits) if c not in held), default=0.0)
            items.append(
                {
                    "playlist": playlist["id"],
                    "uri": track["uri"],
                    "score": best - fits[column] if kind == "diff" else 1.0 - fits[column],
                    "homes": len(held),
                    "ranked": [keep[c]["id"] for c in np.argsort(-np.array(fits)) if fits[c] > 0],
                }
            )
    return items


def plant(playlists: list[dict[str, Any]], seed: int, closed_ids: set[str], n: int = PLANTED):
    """Replace n random memberships (A, track) by (B, track), B a topical playlist not holding it.

    Tracks in several playlists can be picked: only the one membership moves. Returns
    (playlists, {(B, uri): A}).
    """
    rng = random.Random(seed)
    ids = [p["id"] for p in playlists if p["id"] not in closed_ids and len(p["tracks"]) >= NO_TOPIC_MIN_TRACKS]
    held: dict[str, set[str]] = {}
    for p in playlists:
        for t in p["tracks"]:
            held.setdefault(t["uri"], set()).add(p["id"])
    pool = [(p["id"], t["uri"]) for p in playlists if p["id"] in ids for t in p["tracks"]]
    moves: dict[str, tuple[str, str]] = {}
    for a, uri in rng.sample(pool, len(pool)):
        if len(moves) == n:
            break
        targets = [i for i in ids if i not in held[uri]]
        if uri not in moves and targets:
            moves[uri] = (a, rng.choice(targets))
    by_uri = {t["uri"]: t for p in playlists for t in p["tracks"]}
    out = []
    for p in playlists:
        tr = [t for t in p["tracks"] if moves.get(t["uri"], (None,))[0] != p["id"]]
        tr += [by_uri[u] for u, (_, b) in moves.items() if b == p["id"]]
        out.append({**p, "tracks": tr})
    return out, {(b, u): a for u, (a, b) in moves.items()}


def measure(items: list[dict[str, Any]], truth: dict[tuple[str, str], str]) -> dict[str, float]:
    ordered = sorted(items, key=lambda i: -i["score"])
    flagged_truth = [(i["playlist"], i["uri"]) in truth for i in ordered]
    out: dict[str, float] = {}
    for rate in RATES:
        k = round(rate * len(ordered))
        hits = sum(flagged_truth[:k])
        out[f"p@{rate:.0%}"] = hits / k
        out[f"r@{rate:.0%}"] = hits / len(truth)
    ranks = [
        i["ranked"].index(truth[(i["playlist"], i["uri"])]) + 1 if truth[(i["playlist"], i["uri"])] in i["ranked"] else 99
        for i in items
        if (i["playlist"], i["uri"]) in truth
    ]
    out["home_top1"] = float(np.mean([r == 1 for r in ranks]))
    out["home_top3"] = float(np.mean([r <= 3 for r in ranks]))
    out["home_median_rank"] = float(np.median(ranks))
    return out


def evaluate(playlists, seeds, baseline=None, **options) -> dict[str, Any]:
    """Per-seed metrics for the model (`options` go to score_items) and the baseline."""
    result: dict[str, list] = {"model": [], "baseline": [], "seconds": []}
    for seed in seeds:
        closed = {p["id"] for p in playlists if p["name"] in NAMELESS}
        planted, truth = plant(playlists, seed, closed)
        start = time.time()
        result["model"].append(measure(score_items(planted, **options), truth))
        result["seconds"].append(time.time() - start)
        result["baseline"].append(measure(baseline_items(planted, **(baseline or {})), truth))
    return result


def summarize(runs: list[dict[str, float]]) -> dict[str, str]:
    return {
        k: f"{np.median([r[k] for r in runs]):.3f} [{min(r[k] for r in runs):.3f}-{max(r[k] for r in runs):.3f}]"
        for k in runs[0]
    }


def load(path: str, recco_cache: bool = False) -> list[dict[str, Any]]:
    with open(path, encoding="utf-8") as handle:
        data = json.load(handle)
    if recco_cache:
        from app.services.audio_features import get_recco_features

        ids = list(dict.fromkeys(t["uri"].rsplit(":", 1)[-1] for p in data for t in p["tracks"]))
        features = get_recco_features(ids, budget=0)  # cache only: no network
        for p in data:
            for t in p["tracks"]:
                t["audio"] = features.get(t["uri"].rsplit(":", 1)[-1], {})
    return data


if __name__ == "__main__":
    args = sys.argv[1:]
    seeds = tuple(int(s) for s in args[args.index("--seeds") + 1].split(",")) if "--seeds" in args else FINAL_SEEDS
    runs = evaluate(load(args[0], "--recco-cache" in args), seeds, baseline={"kind": "nowhere"})
    print(json.dumps({k: (summarize(v) if k != "seconds" else v) for k, v in runs.items()}, indent=1))

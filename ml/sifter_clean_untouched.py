"""Cleaning eval, per-playlist planting: some playlists receive misplaced tracks, the rest stay untouched.

Each receiver gets `FRACTION` of its size moved in from other topical playlists (the track leaves
its source). Reports precision/recall on the planted entries, top-1/top-3 of the suggested home, and
the share of untouched-playlist entries flagged at the same flag rate. Aggregates only.

    python -m ml.sifter_clean_untouched fixture.json [--seeds 1,2,3] [--recco-cache]
"""

import json
import random
import sys
import time

import numpy as np

from ml.sifter_clean import NAMELESS, RATES, load, measure, score_items, summarize
from app.services.playlist_classifier import NO_TOPIC_MIN_TRACKS

FRACTION = 0.03
RECEIVER_SHARE = 2 / 3
FINAL_SEEDS = (11, 22, 33, 44, 55)


def plant_per_playlist(playlists, seed):
    rng = random.Random(seed)
    topical = [p["id"] for p in playlists if p["name"] not in NAMELESS and len(p["tracks"]) >= NO_TOPIC_MIN_TRACKS]
    receivers = set(rng.sample(topical, round(len(topical) * RECEIVER_SHARE)))
    held: dict[str, set[str]] = {}
    for p in playlists:
        for t in p["tracks"]:
            held.setdefault(t["uri"], set()).add(p["id"])
    by_id = {p["id"]: p for p in playlists}
    moved: dict[str, tuple[str, str]] = {}  # uri -> (source, receiver)
    for b in sorted(receivers):
        want = max(1, round(FRACTION * len(by_id[b]["tracks"])))
        pool = [(a, t["uri"]) for a in topical if a != b for t in by_id[a]["tracks"]]
        for a, uri in rng.sample(pool, len(pool)):
            if want == 0:
                break
            if uri not in moved and b not in held[uri]:
                moved[uri] = (a, b)
                want -= 1
    by_uri = {t["uri"]: t for p in playlists for t in p["tracks"]}
    out = []
    for p in playlists:
        tr = [t for t in p["tracks"] if moved.get(t["uri"], (None,))[0] != p["id"]]
        tr += [by_uri[u] for u, (_, b) in moved.items() if b == p["id"]]
        out.append({**p, "tracks": tr})
    return out, {(b, u): a for u, (a, b) in moved.items()}, receivers, set(topical)


def run(playlists, seeds):
    runs, seconds = [], []
    for seed in seeds:
        planted, truth, receivers, topical = plant_per_playlist(playlists, seed)
        start = time.time()
        items = score_items(planted)
        seconds.append(time.time() - start)
        row = measure(items, truth)
        row["planted"] = len(truth)
        ordered = sorted(items, key=lambda i: -i["score"])
        untouched = {i["playlist"] for i in items} - receivers
        for rate in RATES:
            flagged = ordered[: round(rate * len(ordered))]
            row[f"untouched_flag_share@{rate:.0%}"] = sum(i["playlist"] in untouched for i in flagged) / len(flagged)
            row[f"untouched_flag_rate@{rate:.0%}"] = (
                sum(i["playlist"] in untouched for i in flagged) / max(1, sum(i["playlist"] in untouched for i in items))
            )
        row["entries"] = len(items)
        nameless = {p["id"] for p in planted if p["name"] in NAMELESS}
        row["nameless_flagged_or_suggested"] = sum(i["playlist"] in nameless or bool(nameless & set(i["ranked"])) for i in items)
        runs.append(row)
    return runs, seconds


if __name__ == "__main__":
    args = sys.argv[1:]
    seeds = tuple(int(s) for s in args[args.index("--seeds") + 1].split(",")) if "--seeds" in args else FINAL_SEEDS
    runs, seconds = run(load(args[0], "--recco-cache" in args), seeds)
    print(json.dumps({"runs": summarize(runs), "seconds": [round(s, 1) for s in seconds]}, indent=1))

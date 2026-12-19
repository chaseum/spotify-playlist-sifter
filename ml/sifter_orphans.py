"""What happens to tracks whose whole playlist is missing from the library?

Report-only. Remove k random playlists (never the topic-less ones) from the library; their tracks
that live in no remaining playlist ("orphans") join the held-out tracks of ml.sifter_holdout in one
friend mix, sorted by the real classify_playlist (sort_only). The real function also does the
new-playlist grouping (newPlaylistSuggestions), so nothing is reimplemented there.

    python -m ml.sifter_orphans fixture.json chart.png
"""

import json
import random
import sys
from typing import Any

import numpy as np

from app.services.playlist_classifier import (
    NO_TOPIC_NAMES,
    WEAK_OTHER_FIT,
    PlaylistTracks,
    classify_playlist,
)
from ml.sifter_holdout import HELD_OUT, _artist_of, _track

SEEDS, KS = tuple(range(1, 9)), (1, 2, 3)
MODES = (("tracks", False), ("artists", True))
COUNTS = (
    "mix orphans wrong_copy in_correct_group in_wrong_group group_members group_pure groups "
    "og_groups og_members og_pure plain wrong_ticks untouched_right fixes topicless_offered blank_names weak_no_group"
).split()


def run(
    playlists: list[dict[str, Any]], seed: int, by_artist: bool, k: int, pool: set[str] | None = None,
    removable: set[int] | None = None, exclude: frozenset[str] = frozenset(),
) -> dict[str, int]:
    """One simulation; counts only. k=0 removes nothing (the plain holdout). `pool` limits the held-out draw.
    `removable` limits which playlist indexes may be removed; `exclude` lists track uris never counted as orphans."""
    eligible = [i for i, p in enumerate(playlists) if p["name"].strip().casefold() not in NO_TOPIC_NAMES
                and (removable is None or i in removable)]
    gone = sorted(random.Random(seed).sample(eligible, k))
    kept = [p for i, p in enumerate(playlists) if i not in gone]
    kept_uris = {t["uri"] for p in kept for t in p["tracks"]}
    tracks = {t["uri"]: t for p in kept for t in p["tracks"]}
    # Same draw as ml.sifter_holdout.sort_held_out, from the remaining playlists only.
    key = (lambda u: _artist_of(tracks[u]["tokens"]) or u) if by_artist else (lambda u: u)
    groups = sorted({key(u) for u in tracks})
    candidates = [g for g in groups if pool is None or g in pool]
    chosen = set(random.Random(seed).sample(candidates, int(len(groups) * HELD_OUT)))
    held_order = [u for u in tracks if key(u) in chosen]  # a list: set order would vary per process
    held = set(held_order)
    # orphan uri -> indexes of the removed playlists holding it (tracks also kept elsewhere are not orphans)
    orphans: dict[str, set[int]] = {}
    for i in gone:
        for t in playlists[i]["tracks"]:
            if t["uri"] not in kept_uris and t["uri"] not in exclude:
                tracks[t["uri"]] = t
                orphans.setdefault(t["uri"], set()).add(i)
    homes: dict[str, set[str]] = {u: set() for u in held}
    for p in kept:
        for t in p["tracks"]:
            if t["uri"] in held:
                homes[t["uri"]].add(p["id"])
    library = [
        PlaylistTracks(p["id"], p["name"], [_track(t) for t in p["tracks"] if t["uri"] not in held])
        for p in kept
    ]
    mix = [tracks[u] for u in [*held_order, *orphans]]
    result = classify_playlist(PlaylistTracks("friend-mix", "friend mix", [_track(t) for t in mix]), library, sort_only=True)

    in_group: dict[str, int] = {}  # track -> index into newPlaylistSuggestions
    c = dict.fromkeys(COUNTS, 0)
    c["mix"], c["orphans"] = len(mix), len(orphans)
    for g, group in enumerate(result["newPlaylistSuggestions"]):
        in_group.update({u: g for u in group["trackUris"]})
        per_removed = [sum(i in orphans.get(u, ()) for u in group["trackUris"]) for i in gone]
        best = int(np.argmax(per_removed)) if gone else 0
        c["groups"] += 1
        c["group_members"] += len(group["trackUris"])
        c["group_pure"] += per_removed[best] if gone else 0
        group["_removed"] = gone[best] if gone else None
        c["blank_names"] += not group["suggestedName"].strip()
        if gone and per_removed[best] * 2 >= len(group["trackUris"]):  # mostly one removed playlist's orphans
            c["og_groups"] += 1
            c["og_members"] += len(group["trackUris"])
            c["og_pure"] += per_removed[best]
    closed = {p["id"] for p in kept if p["name"].strip().casefold() in NO_TOPIC_NAMES}
    for s in result["suggestions"]:
        c["topicless_offered"] += bool(closed & {s["targetPlaylistId"], *(a["playlistId"] for a in s["alternatives"])})
        uri, ticked = s["trackUri"], s["action"] == "copy_to_playlist"
        top1 = s["alternatives"][0]["playlistId"] if s["alternatives"] else None
        if uri in orphans:
            if ticked:
                c["wrong_copy"] += 1
            elif uri in in_group:
                good = result["newPlaylistSuggestions"][in_group[uri]]["_removed"] in orphans[uri]
                c["in_correct_group" if good else "in_wrong_group"] += 1
            else:  # WEAK_OTHER_FIT (.3) is the classifier's bar for being grouped at all
                c["weak_no_group"] += s["bestOtherFit"] >= WEAK_OTHER_FIT
        else:
            c["plain"] += 1
            c["wrong_ticks"] += ticked and s["targetPlaylistId"] not in homes[uri]
            c["untouched_right"] += (not ticked) and top1 in homes[uri]
    # Fixes: plain tracks as in ml.sifter_tick_recall; an orphan costs 1 unless offered in a correct group.
    c["fixes"] = c["wrong_ticks"] + c["untouched_right"] + c["orphans"] - c["in_correct_group"]
    return c


def evaluate(playlists: list[dict[str, Any]]) -> dict[str, Any]:
    out = {}
    for name, by_artist in MODES:
        for k in (0, *KS):
            runs = [run(playlists, s, by_artist, k) for s in SEEDS]
            out[(name, k)] = runs
    return out


def total(runs: list[dict[str, int]]) -> dict[str, int]:
    return {f: sum(r[f] for r in runs) for f in COUNTS}


def rates(t: dict[str, int]) -> dict[str, float]:
    o = t["orphans"] or 1
    return {
        "wrong_copy": t["wrong_copy"] / o,
        "correct_group": t["in_correct_group"] / o,
        "wrong_group": t["in_wrong_group"] / o,
        "no_group": (t["orphans"] - t["wrong_copy"] - t["in_correct_group"] - t["in_wrong_group"]) / o,
        "purity": t["group_pure"] / (t["group_members"] or 1),
        "orphan_group_purity": t["og_pure"] / (t["og_members"] or 1),
        "fixes_per_100": 100 * t["fixes"] / t["mix"],
        "fixes_per_100_no_groups": 100 * (t["fixes"] + t["in_correct_group"]) / t["mix"],
    }


def chart(report: dict[str, Any], path: str) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 5))
    labels, parts = [], {"wrong_copy": [], "no_group": [], "wrong_group": [], "correct_group": []}
    for name, _ in MODES:
        for k in KS:
            r = rates(total(report[(name, k)]))
            labels.append(f"{k} removed\n{name}")
            for p in parts:
                parts[p].append(r[p])
    bottom = np.zeros(len(labels))
    colors = {"wrong_copy": "#d95f02", "no_group": "#999", "wrong_group": "#e6ab02", "correct_group": "#1b9e77"}
    names = {"wrong_copy": "ticked into a wrong playlist", "no_group": "left unticked, no group",
             "wrong_group": "in another group", "correct_group": "in a group of its own playlist"}
    for p, vals in parts.items():
        a.bar(labels, vals, bottom=bottom, color=colors[p], label=names[p])
        bottom += vals
    a.set_ylabel("Share of orphan tracks"); a.set_xlabel("Playlists removed, held-out kind")
    a.set_title("Where orphans end up"); a.set_ylim(0, 1.35); a.legend(fontsize=8, loc="upper center", ncol=2); a.tick_params(axis="x", labelsize=7)
    for name, style, color in (("tracks", "-o", "#1b6ca8"), ("artists", "--s", "#7b3294")):
        b.plot((0, *KS), [rates(total(report[(name, k)]))["fixes_per_100"] for k in (0, *KS)], style, color=color, label=f"{name} held out")
        b.plot(KS, [rates(total(report[(name, k)]))["fixes_per_100_no_groups"] for k in KS], style, color=color, alpha=0.35,
               label=f"{name}, if groups were not offered")
    b.set_xticks((0, *KS)); b.set_xlabel("Playlists removed"); b.set_ylabel("Manual fixes per 100 friend-mix tracks")
    b.set_title("Manual fixes"); b.grid(alpha=0.3); b.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(path, dpi=150)


if __name__ == "__main__":
    with open(sys.argv[1], encoding="utf-8") as handle:
        report = evaluate(json.load(handle))
    if len(sys.argv) > 2:
        chart(report, sys.argv[2])
    for (name, k), runs in report.items():
        t, r = total(runs), None
        r = rates(t)
        per = [rates(x)["fixes_per_100"] for x in runs]
        print(name, k, {f: t[f] for f in ("mix", "orphans", "plain", "groups")},
              {a: round(float(b), 3) for a, b in r.items()}, "per-seed fixes min/max", round(min(per), 1), round(max(per), 1))
        if k:
            print("   orphans unticked, ungrouped, best fit >= .3:", t["weak_no_group"], "of", t["orphans"] - t["wrong_copy"] - t["in_correct_group"] - t["in_wrong_group"])
            print("   groups all/orphan", t["groups"], t["og_groups"], "topicless offered", t["topicless_offered"], "blank names", t["blank_names"])
            for f in ("wrong_copy", "purity", "orphan_group_purity", "correct_group"):
                v = [rates(x)[f] for x in runs]
                print("   per-seed", f, round(min(v), 3), round(max(v), 3))

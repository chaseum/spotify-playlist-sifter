"""Overfitting check: sort held-out tracks, mixed together like a friend's playlist.

Held-out tracks are removed from every playlist, put in one new source playlist and run
through the real classify_playlist. Report-only: do not tune on these seeds.

  tracks:  random tracks held out (their artists may still be in the library)
  artists: every track of random artists held out (a friend with unfamiliar taste)

    python -m ml.sifter_holdout fixture.json [--recco]

--recco adds ReccoBeats audio features (cached; sends Spotify track ids only).
"""

import json
import random
import sys
from typing import Any

import numpy as np

from app.services.audio_features import get_recco_features
from app.services.playlist_classifier import PlaylistTracks, classify_playlist

SEEDS = (101, 202, 303)
HELD_OUT = 0.15


def _track(raw: dict[str, Any]) -> dict[str, Any]:
    return {
        "profile": {
            "uri": raw["uri"],
            "name": raw.get("name", ""),
            "artist_names": raw.get("artists", []),
            "audio": raw.get("audio") or {},
        },
        "tokens": raw["tokens"],
    }


def _artist_of(tokens: dict[str, float]) -> str:
    return next((t for t in tokens if t.startswith("artist:")), "")


def simulate(playlists: list[dict[str, Any]], seed: int, by_artist: bool) -> dict[str, float]:
    tracks = {t["uri"]: t for p in playlists for t in p["tracks"]}
    key = (lambda u: _artist_of(tracks[u]["tokens"]) or u) if by_artist else (lambda u: u)
    groups = sorted({key(uri) for uri in tracks})
    chosen = set(random.Random(seed).sample(groups, int(len(groups) * HELD_OUT)))
    held = [uri for uri in tracks if key(uri) in chosen]
    held_set = set(held)
    homes: dict[str, set[str]] = {uri: set() for uri in held}
    library = []
    for p in playlists:
        for t in p["tracks"]:
            if t["uri"] in held_set:
                homes[t["uri"]].add(p["id"])
        library.append(
            PlaylistTracks(
                p["id"], p["name"], [_track(t) for t in p["tracks"] if t["uri"] not in held_set]
            )
        )
    source = PlaylistTracks("friend-mix", "friend mix", [_track(tracks[u]) for u in held])
    result = classify_playlist(source, library, sort_only=True)

    top1, top3, copied, correct = 0, 0, 0, 0
    suggestions = result["suggestions"]
    for s in suggestions:
        truth = homes[s["trackUri"]]
        ranked = [a["playlistId"] for a in s["alternatives"]]
        top1 += bool(ranked) and ranked[0] in truth
        top3 += bool(truth.intersection(ranked[:3]))
        if s["action"] == "copy_to_playlist":
            copied += 1
            correct += s["targetPlaylistId"] in truth
    total = len(held) or 1  # an omitted suggestion counts as a miss
    return {
        "top1": top1 / total,
        "top3": top3 / total,
        "copy_rate": copied / total,
        "copy_precision": correct / copied if copied else 0.0,
    }


def add_recco_audio(playlists: list[dict[str, Any]]) -> float:
    """Fill each track's audio from ReccoBeats in place; returns the share of tracks covered."""
    tracks = [t for p in playlists for t in p["tracks"]]
    ids = list(dict.fromkeys(t["uri"].rsplit(":", 1)[-1] for t in tracks))
    features = get_recco_features(ids, budget=len(ids))
    for t in tracks:
        t["audio"] = features.get(t["uri"].rsplit(":", 1)[-1], {})
    return sum(bool(t["audio"]) for t in tracks) / (len(tracks) or 1)


def evaluate(playlists: list[dict[str, Any]], seeds: tuple[int, ...] = SEEDS) -> dict[str, Any]:
    report = {}
    for name, by_artist in (("tracks", False), ("artists", True)):
        runs = [simulate(playlists, seed, by_artist) for seed in seeds]
        report[name] = {k: round(float(np.mean([r[k] for r in runs])), 3) for k in runs[0]}
    return report


if __name__ == "__main__":
    with open(sys.argv[1], encoding="utf-8") as handle:
        data = json.load(handle)
    if "--recco" in sys.argv[2:]:
        print(f"audio coverage {add_recco_audio(data):.0%}", file=sys.stderr)
    print(json.dumps(evaluate(data)))

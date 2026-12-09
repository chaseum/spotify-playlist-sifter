"""Cross-validated evaluation of the playlist membership model. No labels needed.

Fixture: JSON list of {"id", "name", "tracks": [{"uri", "tokens": {token: weight},
"audio": {...} (optional)}]}. Every track is scored by a model that never saw it (see
playlist_model) and counted correct when a playlist that really holds it ranks first.

    python -m ml.sifter_eval fixture.json
"""

import json
import sys
from typing import Any

import numpy as np

from app.services.playlist_classifier import (
    COPY_MIN_FIT,
    IDENTITY_PREFIXES,
    NO_TOPIC_MAX_COHERENCE,
    NO_TOPIC_MIN_TRACKS,
    NON_TASTE_PREFIXES,
)
from app.services.playlist_model import membership_probabilities, playlist_coherence


def evaluate(playlists: list[dict[str, Any]]) -> dict[str, Any]:
    row_of: dict[str, int] = {}
    token_maps: list[dict[str, float]] = []
    audio_maps: list[dict[str, Any]] = []
    homes: list[set[int]] = []
    for column, playlist in enumerate(playlists):
        for track in playlist["tracks"]:
            row = row_of.setdefault(track["uri"], len(row_of))
            if row == len(token_maps):
                tokens = track["tokens"]
                has_identity = any(t.partition(":")[0] in IDENTITY_PREFIXES for t in tokens)
                token_maps.append(
                    {t: w for t, w in tokens.items() if t.partition(":")[0] not in NON_TASTE_PREFIXES}
                    if has_identity
                    else {}
                )
                audio_maps.append(track.get("audio") or {})
                homes.append(set())
            homes[row].add(column)

    labels = np.zeros((len(homes), len(playlists)), dtype=int)
    for row, columns in enumerate(homes):
        labels[row, list(columns)] = 1
    probabilities = membership_probabilities(token_maps, audio_maps, labels)

    scored = [row for row, tokens in enumerate(token_maps) if tokens]
    ranked = np.argsort(-probabilities, axis=1)
    top1 = [ranked[r, 0] in homes[r] for r in scored]
    top3 = [any(c in homes[r] for c in ranked[r, :3]) for r in scored]
    confident = [r for r in scored if probabilities[r].max() >= COPY_MIN_FIT]

    sizes = labels.sum(axis=0)
    coherence = playlist_coherence(probabilities, labels, NO_TOPIC_MIN_TRACKS)
    total = len(scored)
    return {
        "tracks": len(homes),
        "top1": float(np.mean(top1)) if total else 0.0,
        "top3": float(np.mean(top3)) if total else 0.0,
        "copy_rate": len(confident) / total if total else 0.0,
        "copy_precision": float(np.mean([ranked[r, 0] in homes[r] for r in confident]))
        if confident
        else 0.0,
        "no_topic_playlists": [
            playlists[c]["name"]
            for c in range(len(playlists))
            if sizes[c] >= NO_TOPIC_MIN_TRACKS and coherence[c] < NO_TOPIC_MAX_COHERENCE
        ],
    }


if __name__ == "__main__":
    with open(sys.argv[1], encoding="utf-8") as handle:
        print(json.dumps(evaluate(json.load(handle)), indent=2))

"""Nearest-playlist-centroid classification over metadata token vectors.

Pure logic: no network or filesystem access. Tracks arrive as (profile, tokens)
pairs produced by playlist_analysis.
"""

import math
from dataclasses import dataclass, field
from typing import Any

COPY_MIN_FIT = 0.72
COPY_MIN_MARGIN = 0.15
OUTLIER_MAX_CURRENT_FIT = 0.45
OUTLIER_MIN_OTHER_FIT = 0.65
WEAK_OTHER_FIT = 0.5
NEW_PLAYLIST_MIN_TRACKS = 3
REASON_TOKEN_PREFIXES = {
    "artist": "Shares artists with target playlist",
    "genre": "Shares genres with target playlist",
    "tag": "Shares tags with target playlist",
    "album": "Shares albums with target playlist",
}
GROUPING_TOKEN_PREFIXES = ("artist", "genre", "tag")


@dataclass
class PlaylistTracks:
    playlist_id: str
    name: str
    tracks: list[dict[str, Any]] = field(default_factory=list)
    """Each track is {"profile": <profile dict>, "tokens": {token: weight}}."""


def build_idf(token_maps: list[dict[str, float]]) -> dict[str, float]:
    document_count = len(token_maps)
    if document_count == 0:
        return {}

    document_frequency: dict[str, int] = {}
    for tokens in token_maps:
        for token in tokens:
            document_frequency[token] = document_frequency.get(token, 0) + 1

    return {
        token: 1.0 + math.log(document_count / (1 + frequency))
        for token, frequency in document_frequency.items()
    }


def vectorize(tokens: dict[str, float], idf: dict[str, float]) -> dict[str, float]:
    weighted = {
        token: weight * idf.get(token, 1.0)
        for token, weight in tokens.items()
        if weight > 0
    }
    norm = math.sqrt(sum(value * value for value in weighted.values()))
    if norm == 0:
        return {}
    return {token: value / norm for token, value in weighted.items()}


def centroid(vectors: list[dict[str, float]]) -> dict[str, float]:
    if not vectors:
        return {}

    summed: dict[str, float] = {}
    for vector in vectors:
        for token, value in vector.items():
            summed[token] = summed.get(token, 0.0) + value

    norm = math.sqrt(sum(value * value for value in summed.values()))
    if norm == 0:
        return {}
    return {token: value / norm for token, value in summed.items()}


def cosine(vector_a: dict[str, float], vector_b: dict[str, float]) -> float:
    if not vector_a or not vector_b:
        return 0.0
    if len(vector_b) < len(vector_a):
        vector_a, vector_b = vector_b, vector_a
    return sum(value * vector_b.get(token, 0.0) for token, value in vector_a.items())


def _token_label(token: str) -> tuple[str, str]:
    prefix, _, label = token.partition(":")
    return prefix, label


def shared_token_reasons(
    track_vector: dict[str, float], target_vector: dict[str, float]
) -> list[str]:
    shared_by_prefix: dict[str, list[tuple[float, str]]] = {}
    for token, value in track_vector.items():
        target_value = target_vector.get(token, 0.0)
        if target_value <= 0:
            continue
        prefix, label = _token_label(token)
        if prefix not in REASON_TOKEN_PREFIXES:
            continue
        shared_by_prefix.setdefault(prefix, []).append((value * target_value, label))

    reasons: list[str] = []
    for prefix, description in REASON_TOKEN_PREFIXES.items():
        matches = shared_by_prefix.get(prefix)
        if not matches:
            continue
        labels = [label for _, label in sorted(matches, reverse=True)[:3]]
        reasons.append(f"{description}: {', '.join(labels)}.")
    return reasons


def _confidence(score: float) -> int:
    return max(0, min(100, round(score * 100)))


def _classify_track(
    track: dict[str, Any],
    vector: dict[str, float],
    current_fit: float,
    other_centroids: list[tuple[str, str, dict[str, float]]],
    include_outlier_detection: bool,
) -> dict[str, Any]:
    profile = track["profile"]
    best_other_fit = 0.0
    best_target: tuple[str, str, dict[str, float]] | None = None
    for playlist_id, name, playlist_centroid in other_centroids:
        fit = cosine(vector, playlist_centroid)
        if fit > best_other_fit:
            best_other_fit = fit
            best_target = (playlist_id, name, playlist_centroid)

    suggestion = {
        "trackUri": profile["uri"],
        "trackName": profile["name"],
        "artistNames": profile["artist_names"],
        "action": "no_strong_fit",
        "targetPlaylistId": None,
        "targetPlaylistName": None,
        "confidence": 0,
        "currentFit": round(current_fit, 3),
        "bestOtherFit": round(best_other_fit, 3),
        "reasons": [],
    }

    reasons: list[str] = []
    if profile.get("is_local"):
        reasons.append("Local or unavailable track, so metadata is limited.")

    if (
        best_target
        and best_other_fit >= COPY_MIN_FIT
        and best_other_fit - current_fit >= COPY_MIN_MARGIN
    ):
        suggestion["action"] = "copy_to_playlist"
        suggestion["targetPlaylistId"] = best_target[0]
        suggestion["targetPlaylistName"] = best_target[1]
        suggestion["confidence"] = _confidence(best_other_fit)
        reasons.append(
            f"Fit with {best_target[1]} is higher than fit with the current playlist."
        )
        reasons.extend(shared_token_reasons(vector, best_target[2]))
    elif (
        include_outlier_detection
        and best_target
        and current_fit < OUTLIER_MAX_CURRENT_FIT
        and best_other_fit >= OUTLIER_MIN_OTHER_FIT
    ):
        suggestion["action"] = "possible_outlier"
        suggestion["targetPlaylistId"] = best_target[0]
        suggestion["targetPlaylistName"] = best_target[1]
        suggestion["confidence"] = _confidence(best_other_fit)
        reasons.append(
            f"Current playlist fit is low, but {best_target[1]} fit is high."
        )
        reasons.extend(shared_token_reasons(vector, best_target[2]))
    elif current_fit >= best_other_fit or best_other_fit < WEAK_OTHER_FIT:
        suggestion["action"] = "keep"
        suggestion["confidence"] = _confidence(max(current_fit, 1.0 - best_other_fit))
        if not other_centroids:
            reasons.append("No comparison playlists were available.")
        elif current_fit >= best_other_fit:
            reasons.append("Current playlist is the best fit.")
        else:
            reasons.append("No other playlist fits this track strongly.")
    else:
        suggestion["confidence"] = _confidence(max(current_fit, best_other_fit))
        reasons.append("No existing playlist passed the confidence threshold.")

    suggestion["reasons"] = reasons
    return suggestion


def _suggest_new_playlists(
    unmatched: list[tuple[dict[str, Any], dict[str, float]]],
    suggestions_by_uri: dict[str, dict[str, Any]],
) -> list[dict[str, Any]]:
    """Group no_strong_fit tracks that share a strong artist/genre/tag token."""
    remaining = list(unmatched)
    new_playlists: list[dict[str, Any]] = []

    while len(remaining) >= NEW_PLAYLIST_MIN_TRACKS:
        tracks_by_token: dict[str, list[tuple[dict[str, Any], dict[str, float]]]] = {}
        for track, vector in remaining:
            for token in track["tokens"]:
                if _token_label(token)[0] in GROUPING_TOKEN_PREFIXES:
                    tracks_by_token.setdefault(token, []).append((track, vector))

        best_token = max(
            tracks_by_token, key=lambda token: len(tracks_by_token[token]), default=None
        )
        if (
            best_token is None
            or len(tracks_by_token[best_token]) < NEW_PLAYLIST_MIN_TRACKS
        ):
            break

        group = tracks_by_token[best_token]
        group_centroid = centroid([vector for _, vector in group])
        cohesion = sum(cosine(vector, group_centroid) for _, vector in group) / len(
            group
        )
        prefix, label = _token_label(best_token)
        suggested_name = label.title() if prefix == "artist" else label
        track_uris = [track["profile"]["uri"] for track, _ in group]

        new_playlists.append(
            {
                "suggestedName": suggested_name,
                "trackUris": track_uris,
                "reason": f"{len(group)} unmatched tracks share the {prefix} '{label}'.",
            }
        )
        for track, _ in group:
            suggestion = suggestions_by_uri[track["profile"]["uri"]]
            suggestion["action"] = "create_new_playlist"
            suggestion["targetPlaylistName"] = suggested_name
            suggestion["confidence"] = _confidence(cohesion)
            suggestion["reasons"].append(
                f"Groups with {len(group) - 1} other unmatched tracks sharing the {prefix} '{label}'."
            )

        grouped_uris = set(track_uris)
        remaining = [
            (track, vector)
            for track, vector in remaining
            if track["profile"]["uri"] not in grouped_uris
        ]

    return new_playlists


def classify_playlist(
    source: PlaylistTracks,
    others: list[PlaylistTracks],
    include_outlier_detection: bool = True,
) -> dict[str, Any]:
    all_token_maps = [
        track["tokens"] for playlist in [source, *others] for track in playlist.tracks
    ]
    idf = build_idf(all_token_maps)

    source_vectors = [vectorize(track["tokens"], idf) for track in source.tracks]
    source_centroid = centroid(source_vectors)

    other_centroids: list[tuple[str, str, dict[str, float]]] = []
    for playlist in others:
        playlist_centroid = centroid(
            [vectorize(track["tokens"], idf) for track in playlist.tracks]
        )
        if playlist_centroid:
            other_centroids.append(
                (playlist.playlist_id, playlist.name, playlist_centroid)
            )

    suggestions: list[dict[str, Any]] = []
    suggestions_by_uri: dict[str, dict[str, Any]] = {}
    unmatched: list[tuple[dict[str, Any], dict[str, float]]] = []
    for track, vector in zip(source.tracks, source_vectors):
        current_fit = cosine(vector, source_centroid)
        suggestion = _classify_track(
            track, vector, current_fit, other_centroids, include_outlier_detection
        )
        suggestions.append(suggestion)
        suggestions_by_uri[suggestion["trackUri"]] = suggestion
        if suggestion["action"] == "no_strong_fit":
            unmatched.append((track, vector))

    new_playlist_suggestions = _suggest_new_playlists(unmatched, suggestions_by_uri)

    return {
        "sourcePlaylistId": source.playlist_id,
        "sourcePlaylistName": source.name,
        "suggestions": suggestions,
        "newPlaylistSuggestions": new_playlist_suggestions,
    }

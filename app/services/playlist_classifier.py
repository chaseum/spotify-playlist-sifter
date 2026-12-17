"""Playlist classification: a learned membership model decides, token vectors explain.

Pure logic: no network or filesystem access. Tracks arrive as (profile, tokens)
pairs produced by playlist_analysis. Fits are cross-validated probabilities from
playlist_model, so thresholds below are probabilities, not cosine similarities.
"""

import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from app.services.playlist_model import membership_probabilities, playlist_coherence, with_related

# Cross-validated on a real 30-playlist library: a top probability >= 0.5 was right ~82% of
# the time (68% of tracks), >= 0.7 ~90% (40% of tracks).
COPY_MIN_FIT = 0.5
COPY_MIN_MARGIN = 0.15
# Planted-misfit eval (docs/EVAL_CLEANING.md): 0.1/0.5 flagged 7.8% of entries at .18 precision.
OUTLIER_MAX_CURRENT_FIT = 0.02
OUTLIER_MIN_OTHER_FIT = 0.54
WEAK_OTHER_FIT = 0.3
# A playlist whose own tracks the model scores barely above chance has no coherent topic
# (a DJ mix, a random bin): never a target, never flagged. On a real library the two such
# playlists scored ~0.0-0.01 and the least coherent topical playlist ~0.11.
NO_TOPIC_MAX_COHERENCE = 0.05
NO_TOPIC_MIN_TRACKS = 15  # smaller playlists are too short to judge either way
# Topic-less by the owner's decision, whatever the model says (also in ml/sifter_clean.py).
NO_TOPIC_NAMES = frozenset({"us!", "mixing and mashing"})
NEW_PLAYLIST_MIN_TRACKS = 3
# Tracks by one artist in a friend's mix usually belong together, so each one borrows this
# much of the group's average. Unseen-artist holdout: top3 .795 -> .827, copies fewer but
# more often right.
SAME_ARTIST_POOL = 0.5
REASON_TOKEN_PREFIXES = {
    "artist": "Shares artists with target playlist",
    "genre": "Shares genres with target playlist",
    "tag": "Shares tags with target playlist",
    "album": "Shares albums with target playlist",
}
GROUPING_TOKEN_PREFIXES = ("artist", "genre", "tag")
ALTERNATIVES_LIMIT = 3
# Tokens that say nothing about taste. "local:true" made every local file (with no real
# metadata) look like a perfect match for any playlist that also holds local files.
NON_TASTE_PREFIXES = ("local",)
# A track needs at least one of these to be compared at all; duration/popularity/decade
# buckets alone match any other metadata-poor track perfectly (e.g. two local files).
IDENTITY_PREFIXES = ("artist", "album", "genre", "tag")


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
        if weight > 0 and token.partition(":")[0] not in NON_TASTE_PREFIXES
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
    other_fits: list[float] | None = None,
    filed_in: tuple[str, str, float] | None = None,
    sort_only: bool = False,
) -> dict[str, Any]:
    """`other_fits` (aligned with other_centroids) overrides the plain centroid cosine.

    `filed_in` is the best (id, name, fit) among playlists that already hold the track.
    """
    profile = track["profile"]
    if other_fits is None:
        other_fits = [cosine(vector, c[2]) for c in other_centroids]
    best_other_fit = 0.0
    best_target: tuple[str, str, dict[str, float]] | None = None
    for candidate, fit in zip(other_centroids, other_fits):
        if fit > best_other_fit:
            best_other_fit = fit
            best_target = candidate
    ranked = sorted(zip(other_fits, other_centroids), key=lambda pair: -pair[0])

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
        "alternatives": [
            {"playlistId": c[0], "playlistName": c[1], "fit": round(fit, 3)}
            for fit, c in ranked[:ALTERNATIVES_LIMIT]
            if fit > 0
        ],
        "reasons": [],
    }

    reasons: list[str] = []
    if profile.get("is_local"):
        reasons.append("Local or unavailable track, so metadata is limited.")

    if (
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
    elif (
        best_target
        and best_other_fit >= COPY_MIN_FIT
        and best_other_fit - current_fit >= COPY_MIN_MARGIN
    ):
        suggestion["action"] = "copy_to_playlist"
        suggestion["targetPlaylistId"] = best_target[0]
        suggestion["targetPlaylistName"] = best_target[1]
        suggestion["confidence"] = _confidence(best_other_fit)
        reasons.append(
            f"Best match is {best_target[1]}."
            if sort_only
            else f"Fit with {best_target[1]} is higher than fit with the current playlist."
        )
        reasons.extend(shared_token_reasons(vector, best_target[2]))
    elif filed_in and filed_in[2] >= WEAK_OTHER_FIT:
        # Already sitting in a playlist that suits it: not "unmatched", so it must not
        # feed the new-playlist suggestions.
        suggestion["action"] = "keep"
        suggestion["confidence"] = _confidence(filed_in[2])
        reasons.append(f"Already in {filed_in[1]}, which fits it.")
    elif not sort_only and (current_fit >= best_other_fit or best_other_fit < WEAK_OTHER_FIT):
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

        # Biggest shared theme first (an artist wins a tie as the more specific token),
        # so a genre most of the leftovers share becomes one playlist, not many artist ones.
        def largest(prefixes: tuple[str, ...]) -> str | None:
            qualifying = [
                token
                for token, members in tracks_by_token.items()
                if _token_label(token)[0] in prefixes
                and len(members) >= NEW_PLAYLIST_MIN_TRACKS
            ]
            return max(
                qualifying,
                key=lambda t: (len(tracks_by_token[t]), _token_label(t)[0] == "artist"),
                default=None,
            )

        best_token = largest(GROUPING_TOKEN_PREFIXES)
        if best_token is None:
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


def _has_identity(tokens: dict[str, float]) -> bool:
    return any(token.partition(":")[0] in IDENTITY_PREFIXES for token in tokens)


def _pool_same_artist(probabilities: np.ndarray, tracks: list[dict[str, Any]], rows: list[int]) -> None:
    """Blend, in place, the unsorted `rows` that share a primary artist."""
    by_artist: dict[str, list[int]] = {}
    for row in rows:
        artist = next((t for t in tracks[row]["tokens"] if t.startswith("artist:")), None)
        if artist and probabilities[row].any():
            by_artist.setdefault(artist, []).append(row)
    for group in by_artist.values():
        mean = probabilities[group].mean(axis=0)
        probabilities[group] = (1 - SAME_ARTIST_POOL) * probabilities[group] + SAME_ARTIST_POOL * mean


def classify_playlist(
    source: PlaylistTracks,
    others: list[PlaylistTracks],
    include_outlier_detection: bool = True,
    excluded_playlist_ids: frozenset[str] = frozenset(),
    sort_only: bool = False,
    related: dict[str, list[str]] | None = None,
) -> dict[str, Any]:
    """`sort_only`: the source is a mixed bag (a friend's playlist), not a themed home.

    It then teaches the model nothing, and every track either goes somewhere or is unmatched.
    `related`: casefolded artist -> related artists; extra model evidence, none if empty.
    """
    playlists = [source, *others]
    row_of: dict[str, int] = {}
    unique: list[dict[str, Any]] = []
    homes: list[list[int]] = []
    for column, playlist in enumerate(playlists):
        for track in playlist.tracks:
            uri = track["profile"]["uri"]
            if uri not in row_of:
                row_of[uri] = len(unique)
                unique.append(track)
                homes.append([])
            homes[row_of[uri]].append(column)
    labels = np.zeros((len(unique), len(playlists)), dtype=int)
    for row, columns in enumerate(homes):
        labels[row, columns] = 1
    if sort_only:
        labels[:, 0] = 0

    # Document frequency is per unique track, not per playlist occurrence.
    idf = build_idf([track["tokens"] for track in unique])
    token_maps = [
        {
            token: weight
            for token, weight in track["tokens"].items()
            if token.partition(":")[0] not in NON_TASTE_PREFIXES
        }
        if _has_identity(track["tokens"])
        else {}
        for track in unique
    ]
    audio_maps = [track["profile"].get("audio") or {} for track in unique]
    probabilities = membership_probabilities(
        with_related(token_maps, related) if related else token_maps, audio_maps, labels
    )
    if sort_only:  # only tracks with no home yet; filed tracks keep their own evidence
        _pool_same_artist(probabilities, unique, np.flatnonzero(~labels.any(axis=1)).tolist())
    no_topic = (
        playlist_coherence(probabilities, labels, NO_TOPIC_MIN_TRACKS) < NO_TOPIC_MAX_COHERENCE
    ) & (labels.sum(axis=0) >= NO_TOPIC_MIN_TRACKS)
    no_topic |= np.array([p.name.strip().casefold() in NO_TOPIC_NAMES for p in playlists])
    probabilities[:, no_topic] = 0.0
    totals = probabilities.sum(axis=1, keepdims=True)
    probabilities = probabilities / np.where(totals > 0, totals, 1.0)
    # Excluded playlists still teach the model, but are never suggested as a target. Zeroed
    # after the rows are normalized, so their share is not handed to the other playlists.
    excluded = np.array([playlist.playlist_id in excluded_playlist_ids for playlist in playlists])
    excluded[0] = False
    excluded_fits = np.where(excluded, probabilities, 0.0)
    probabilities[:, excluded] = 0.0
    closed = no_topic | excluded

    # Centroids only explain a suggestion (shared artists/genres); the model scores it.
    centroids = [
        centroid([vectorize(track["tokens"], idf) for track in playlist.tracks])
        for playlist in others
    ]

    suggestions: list[dict[str, Any]] = []
    suggestions_by_uri: dict[str, dict[str, Any]] = {}
    unmatched: list[tuple[dict[str, Any], dict[str, float]]] = []
    # One row per track: with a repeat, unticking one row would still copy the other.
    for track in {t["profile"]["uri"]: t for t in source.tracks}.values():
        row = row_of[track["profile"]["uri"]]
        vector = vectorize(track["tokens"], idf)
        has_identity = bool(token_maps[row])
        current_fit = float(probabilities[row, 0]) if has_identity else 0.0
        candidates: list[tuple[str, str, dict[str, float]]] = []
        fits: list[float] = []
        filed_in: tuple[str, str, float] | None = None
        for column, playlist in enumerate(others, start=1):
            if closed[column] or not centroids[column - 1]:
                continue
            fit = float(probabilities[row, column])
            if column in homes[row]:
                # Already there: never suggest copying it, but remember how well it fits.
                if filed_in is None or fit > filed_in[2]:
                    filed_in = (playlist.playlist_id, playlist.name, fit)
                continue
            candidates.append((playlist.playlist_id, playlist.name, centroids[column - 1]))
            fits.append(fit)
        if not has_identity:
            fits, filed_in = [0.0] * len(candidates), None
        suggestion = _classify_track(
            track,
            vector,
            current_fit,
            candidates,
            include_outlier_detection and not sort_only and not no_topic[0],
            other_fits=fits,
            filed_in=filed_in,
            sort_only=sort_only,
        )
        if not has_identity:
            suggestion["action"] = "no_strong_fit"
            suggestion["confidence"] = 0
            suggestion["reasons"] = [
                *[r for r in suggestion["reasons"] if r.startswith("Local")],
                "Not enough metadata (no artist, album, genre or tag) to compare.",
            ]
        suggestions.append(suggestion)
        suggestions_by_uri[suggestion["trackUri"]] = suggestion
        # A track with a plausible existing playlist stays up for review; only the ones
        # nothing fits are grouped into new playlists.
        if suggestion["action"] == "no_strong_fit" and suggestion["bestOtherFit"] < WEAK_OTHER_FIT:
            home = int(excluded_fits[row].argmax())
            if has_identity and excluded_fits[row, home] >= WEAK_OTHER_FIT:
                # It belongs in a playlist the user excluded: not a reason for a new one.
                suggestion["reasons"].append(f"Fits {playlists[home].name}, which you excluded.")
            else:
                unmatched.append((track, vector))

    return {
        "sourcePlaylistId": source.playlist_id,
        "sourcePlaylistName": source.name,
        "suggestions": suggestions,
        "newPlaylistSuggestions": _suggest_new_playlists(unmatched, suggestions_by_uri),
        "ignoredPlaylistNames": [
            playlist.name
            for column, playlist in enumerate(playlists)
            if no_topic[column] and column > 0
        ],
        "sourceHasTopic": not bool(no_topic[0]),
    }

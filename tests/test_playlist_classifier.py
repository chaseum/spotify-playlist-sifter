import math

from app.services.playlist_classifier import (
    PlaylistTracks,
    _classify_track,
    _suggest_new_playlists,
    build_idf,
    centroid,
    classify_playlist,
    cosine,
    vectorize,
)


def _track(uri: str, tokens: dict[str, float], name: str = "Track") -> dict:
    return {
        "profile": {
            "uri": uri,
            "name": name,
            "artist_names": ["Artist"],
            "is_local": False,
        },
        "tokens": tokens,
    }


ROCK_TOKENS = {"artist:rock band": 3.0, "genre:rock": 2.0, "decade:1990s": 1.0}
JAZZ_TOKENS = {"artist:miles": 3.0, "genre:jazz": 2.0, "decade:1950s": 1.0}


def test_vectorize_is_l2_normalized() -> None:
    vector = vectorize({"a": 3.0, "b": 4.0}, idf={})

    norm = math.sqrt(sum(value * value for value in vector.values()))
    assert math.isclose(norm, 1.0)


def test_vectorize_empty_tokens_gives_empty_vector() -> None:
    assert vectorize({}, idf={}) == {}


def test_cosine_of_identical_vectors_is_one() -> None:
    vector = vectorize({"a": 1.0, "b": 2.0}, idf={})

    assert math.isclose(cosine(vector, vector), 1.0)


def test_cosine_of_disjoint_vectors_is_zero() -> None:
    assert cosine({"a": 1.0}, {"b": 1.0}) == 0.0


def test_build_idf_downweights_common_tokens() -> None:
    idf = build_idf([{"common": 1.0, "rare": 1.0}, {"common": 1.0}, {"common": 1.0}])

    assert idf["rare"] > idf["common"]


def test_centroid_of_identical_vectors_matches_vector() -> None:
    vector = vectorize({"a": 1.0, "b": 1.0}, idf={})

    result = centroid([vector, vector])

    assert math.isclose(cosine(result, vector), 1.0)


def test_classify_playlist_suggests_copy_and_keep() -> None:
    source = PlaylistTracks(
        playlist_id="src",
        name="Mix",
        tracks=[
            *[
                _track(f"spotify:track:rock{index}", dict(ROCK_TOKENS))
                for index in range(4)
            ],
            _track("spotify:track:jazzy", dict(JAZZ_TOKENS), name="Jazzy"),
        ],
    )
    jazz = PlaylistTracks(
        playlist_id="jazz",
        name="Jazz Classics",
        tracks=[
            _track(f"spotify:track:jazz{index}", dict(JAZZ_TOKENS))
            for index in range(4)
        ],
    )

    result = classify_playlist(source, [jazz])

    by_uri = {
        suggestion["trackUri"]: suggestion for suggestion in result["suggestions"]
    }
    jazzy = by_uri["spotify:track:jazzy"]
    assert jazzy["action"] == "copy_to_playlist"
    assert jazzy["targetPlaylistId"] == "jazz"
    assert jazzy["targetPlaylistName"] == "Jazz Classics"
    assert jazzy["bestOtherFit"] > jazzy["currentFit"]
    assert jazzy["confidence"] > 70
    assert any("Shares artists" in reason for reason in jazzy["reasons"])

    rock = by_uri["spotify:track:rock0"]
    assert rock["action"] == "keep"
    assert rock["reasons"] == ["Current playlist is the best fit."]


def test_classify_playlist_with_no_comparison_playlists() -> None:
    source = PlaylistTracks(
        playlist_id="src",
        name="Mix",
        tracks=[_track("spotify:track:a", dict(ROCK_TOKENS))],
    )

    result = classify_playlist(source, [])

    suggestion = result["suggestions"][0]
    assert suggestion["action"] == "keep"
    assert suggestion["reasons"] == ["No comparison playlists were available."]
    assert result["newPlaylistSuggestions"] == []


def test_classify_playlist_with_empty_source() -> None:
    result = classify_playlist(PlaylistTracks(playlist_id="src", name="Empty"), [])

    assert result["suggestions"] == []
    assert result["newPlaylistSuggestions"] == []


def test_classify_track_flags_possible_outlier() -> None:
    track = _track("spotify:track:x", {"a": 1.0})
    vector = {"a": 1.0}

    suggestion = _classify_track(
        track,
        vector,
        current_fit=0.2,
        other_centroids=[("p2", "Other", {"a": 0.68})],
        include_outlier_detection=True,
    )

    assert suggestion["action"] == "possible_outlier"
    assert suggestion["targetPlaylistId"] == "p2"
    assert any(
        "Current playlist fit is low" in reason for reason in suggestion["reasons"]
    )


def test_classify_track_outlier_detection_can_be_disabled() -> None:
    track = _track("spotify:track:x", {"a": 1.0})
    vector = {"a": 1.0}

    suggestion = _classify_track(
        track,
        vector,
        current_fit=0.2,
        other_centroids=[("p2", "Other", {"a": 0.68})],
        include_outlier_detection=False,
    )

    assert suggestion["action"] == "no_strong_fit"
    assert suggestion["reasons"] == [
        "No existing playlist passed the confidence threshold."
    ]


def test_classify_track_keeps_when_other_fit_is_weak() -> None:
    track = _track("spotify:track:x", {"a": 1.0})
    vector = {"a": 1.0}

    suggestion = _classify_track(
        track,
        vector,
        current_fit=0.3,
        other_centroids=[("p2", "Other", {"a": 0.4})],
        include_outlier_detection=True,
    )

    assert suggestion["action"] == "keep"
    assert suggestion["reasons"] == ["No other playlist fits this track strongly."]


def test_classify_track_notes_local_tracks() -> None:
    track = _track("spotify:local:x", {})
    track["profile"]["is_local"] = True

    suggestion = _classify_track(
        track,
        vector={},
        current_fit=0.0,
        other_centroids=[],
        include_outlier_detection=True,
    )

    assert (
        "Local or unavailable track, so metadata is limited." in suggestion["reasons"]
    )


def test_suggest_new_playlists_groups_shared_genre() -> None:
    unmatched = []
    suggestions_by_uri = {}
    for index in range(3):
        uri = f"spotify:track:ambient{index}"
        track = _track(uri, {"genre:ambient": 2.0, f"artist:solo {index}": 3.0})
        vector = vectorize(track["tokens"], idf={})
        unmatched.append((track, vector))
        suggestions_by_uri[uri] = {
            "trackUri": uri,
            "action": "no_strong_fit",
            "targetPlaylistId": None,
            "targetPlaylistName": None,
            "confidence": 0,
            "reasons": [],
        }

    new_playlists = _suggest_new_playlists(unmatched, suggestions_by_uri)

    assert len(new_playlists) == 1
    assert new_playlists[0]["suggestedName"] == "ambient"
    assert len(new_playlists[0]["trackUris"]) == 3
    for suggestion in suggestions_by_uri.values():
        assert suggestion["action"] == "create_new_playlist"
        assert suggestion["targetPlaylistName"] == "ambient"


def test_suggest_new_playlists_requires_three_tracks() -> None:
    unmatched = []
    suggestions_by_uri = {}
    for index in range(2):
        uri = f"spotify:track:ambient{index}"
        track = _track(uri, {"genre:ambient": 2.0})
        unmatched.append((track, vectorize(track["tokens"], idf={})))
        suggestions_by_uri[uri] = {
            "trackUri": uri,
            "action": "no_strong_fit",
            "reasons": [],
        }

    assert _suggest_new_playlists(unmatched, suggestions_by_uri) == []
    assert all(
        entry["action"] == "no_strong_fit" for entry in suggestions_by_uri.values()
    )

import math

import numpy as np

from app.services.playlist_classifier import (
    WEAK_OTHER_FIT,
    PlaylistTracks,
    _classify_track,
    _suggest_new_playlists,
    build_idf,
    centroid,
    _pool_same_artist,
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

    result = classify_playlist(source, [jazz], include_outlier_detection=False)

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
        current_fit=0.01,
        other_centroids=[("p2", "Other", {"a": 0.6})],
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
        current_fit=0.05,
        other_centroids=[("p2", "Other", {"a": 0.45})],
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
        current_fit=0.1,
        other_centroids=[("p2", "Other", {"a": 0.25})],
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


def test_never_suggests_copying_to_a_playlist_that_already_has_the_track() -> None:
    shared = _track("spotify:track:shared", dict(JAZZ_TOKENS))
    source = PlaylistTracks(
        playlist_id="src",
        name="Mix",
        tracks=[
            *[_track(f"spotify:track:rock{i}", dict(ROCK_TOKENS)) for i in range(4)],
            shared,
        ],
    )
    jazz = PlaylistTracks(
        playlist_id="jazz",
        name="Jazz",
        tracks=[
            shared,
            *[_track(f"spotify:track:jazz{i}", dict(JAZZ_TOKENS)) for i in range(3)],
        ],
    )

    suggestion = {
        s["trackUri"]: s for s in classify_playlist(source, [jazz])["suggestions"]
    }["spotify:track:shared"]

    assert suggestion["action"] != "copy_to_playlist"
    assert suggestion["targetPlaylistId"] != "jazz"
    assert suggestion["alternatives"] == []


def _library() -> tuple[list[PlaylistTracks], PlaylistTracks]:
    """Two coherent playlists plus a no-topic bin that mixes both styles."""
    rock = PlaylistTracks(
        "rock", "Rock", [_track(f"r{i}", {**ROCK_TOKENS, f"album:r{i}": 1.0}) for i in range(30)]
    )
    jazz = PlaylistTracks(
        "jazz", "Jazz", [_track(f"j{i}", {**JAZZ_TOKENS, f"album:j{i}": 1.0}) for i in range(30)]
    )
    # A DJ-style bin: tracks that look like the other playlists, but are filed only here.
    bin_ = PlaylistTracks(
        "bin", "Random bin",
        [
            _track(f"b{i}", {**(ROCK_TOKENS if i % 2 else JAZZ_TOKENS), f"album:b{i}": 1.0})
            for i in range(15)
        ],
    )
    return [rock, jazz], bin_


def test_playlist_with_no_coherent_topic_is_never_a_target() -> None:
    (rock, jazz), bin_ = _library()
    source = PlaylistTracks("src", "Mix", [_track("x", dict(ROCK_TOKENS))])

    result = classify_playlist(source, [rock, jazz, bin_])

    assert result["ignoredPlaylistNames"] == ["Random bin"]
    suggestion = result["suggestions"][0]
    assert "bin" not in [a["playlistId"] for a in suggestion["alternatives"]]


def test_source_without_a_topic_is_never_flagged_for_outliers() -> None:
    (rock, jazz), bin_ = _library()

    result = classify_playlist(bin_, [rock, jazz])

    assert result["sourceHasTopic"] is False
    assert all(s["action"] != "possible_outlier" for s in result["suggestions"])


def test_one_playlist_alone_has_nothing_to_compare() -> None:
    source = PlaylistTracks("src", "Mix", [_track("a", dict(ROCK_TOKENS)), _track("b", dict(JAZZ_TOKENS))])

    suggestions = classify_playlist(source, [])["suggestions"]

    assert all(s["currentFit"] == 0 for s in suggestions)


def test_alternatives_are_ranked_by_fit() -> None:
    source = PlaylistTracks(
        playlist_id="src",
        name="Mix",
        tracks=[_track("spotify:track:x", {**JAZZ_TOKENS, "genre:rock": 1.0})],
    )
    jazz = PlaylistTracks("jazz", "Jazz", [_track("j", dict(JAZZ_TOKENS))])
    rock = PlaylistTracks("rock", "Rock", [_track("r", dict(ROCK_TOKENS))])

    alternatives = classify_playlist(source, [rock, jazz])["suggestions"][0][
        "alternatives"
    ]

    assert [a["playlistId"] for a in alternatives] == ["jazz", "rock"]
    assert alternatives[0]["fit"] > alternatives[1]["fit"]


def test_track_already_in_a_fitting_playlist_is_kept_not_made_a_new_playlist() -> None:
    sza = {"artist:sza": 3.0, "genre:r&b": 2.0}
    shared = [_track(f"spotify:track:sza{i}", dict(sza)) for i in range(4)]
    source = PlaylistTracks("src", "Mix", [*shared, _track("spotify:track:x", {"genre:polka": 2.0})])
    sza_playlist = PlaylistTracks("szad", "sza discography", list(shared))

    result = classify_playlist(source, [sza_playlist])

    by_uri = {s["trackUri"]: s for s in result["suggestions"]}
    assert by_uri["spotify:track:sza0"]["action"] == "keep"
    assert "Already in sza discography" in " ".join(by_uri["spotify:track:sza0"]["reasons"])
    assert result["newPlaylistSuggestions"] == []


def test_local_files_do_not_match_playlists_on_the_local_flag_alone() -> None:
    local = _track("spotify:local:a", {"local:true": 0.25})
    source = PlaylistTracks("src", "Mix", [local])
    lana = PlaylistTracks(
        "lana", "LANA", [_track("spotify:local:b", {"local:true": 0.25})]
    )

    suggestion = classify_playlist(source, [lana])["suggestions"][0]

    assert suggestion["action"] != "copy_to_playlist"
    assert suggestion["bestOtherFit"] == 0


def test_track_with_only_bucket_tokens_is_never_matched() -> None:
    bare = {"duration:medium": 0.5, "local:true": 0.25}
    source = PlaylistTracks("src", "Mix", [_track("spotify:local:a", dict(bare))])
    lana = PlaylistTracks("lana", "LANA", [_track("spotify:local:b", dict(bare))])

    suggestion = classify_playlist(source, [lana])["suggestions"][0]

    assert suggestion["action"] == "no_strong_fit"
    assert suggestion["targetPlaylistId"] is None


def test_new_playlist_forms_around_a_genre_shared_across_artists() -> None:
    unmatched, by_uri = [], {}
    for artist in ("travis", "kanye", "tyler"):
        for i in range(2):
            uri = f"spotify:track:{artist}{i}"
            track = _track(uri, {f"artist:{artist}": 3.0, "genre:rap": 2.0})
            unmatched.append((track, vectorize(track["tokens"], idf={})))
            by_uri[uri] = {"trackUri": uri, "action": "no_strong_fit", "reasons": []}

    playlists = _suggest_new_playlists(unmatched, by_uri)

    assert [(p["suggestedName"], len(p["trackUris"])) for p in playlists] == [("rap", 6)]


def test_excluded_playlist_is_never_a_target_but_others_still_are() -> None:
    (rock, jazz), _ = _library()
    source = PlaylistTracks("src", "Mix", [_track("x", dict(ROCK_TOKENS))])

    open_result = classify_playlist(source, [rock, jazz])["suggestions"][0]
    closed = classify_playlist(source, [rock, jazz], excluded_playlist_ids=frozenset({"rock"}))
    closed_suggestion = closed["suggestions"][0]

    assert open_result["targetPlaylistId"] == "rock"
    assert closed_suggestion["targetPlaylistId"] != "rock"
    assert "rock" not in [a["playlistId"] for a in closed_suggestion["alternatives"]]
    assert closed["ignoredPlaylistNames"] == []


def test_sort_only_source_is_not_trained_and_never_kept() -> None:
    source = PlaylistTracks(
        playlist_id="src",
        name="Friend mix",
        tracks=[
            *[_track(f"spotify:track:newjazz{i}", dict(JAZZ_TOKENS)) for i in range(3)],
            _track("spotify:track:odd", {"artist:nobody": 3.0, "genre:polka": 2.0}),
        ],
    )
    others = [
        PlaylistTracks(
            playlist_id=name,
            name=name,
            tracks=[_track(f"spotify:track:{name}{i}", dict(tokens)) for i in range(6)],
        )
        for name, tokens in (
            ("jazz", JAZZ_TOKENS),
            ("rock", ROCK_TOKENS),
            ("folk", {"artist:bard": 3.0, "genre:folk": 2.0}),
        )
    ]

    result = classify_playlist(source, others, sort_only=True)

    by_uri = {s["trackUri"]: s for s in result["suggestions"]}
    jazz = by_uri["spotify:track:newjazz0"]
    assert jazz["targetPlaylistId"] == "jazz"
    assert jazz["currentFit"] == 0.0
    assert by_uri["spotify:track:odd"]["action"] == "no_strong_fit"


def test_sort_only_pools_unsorted_tracks_by_artist():
    probabilities = np.array([[0.9, 0.1], [0.3, 0.7], [0.2, 0.8]])
    tracks = [{"tokens": {"artist:a": 1.0}}, {"tokens": {"artist:a": 1.0}}, {"tokens": {"artist:b": 1.0}}]

    _pool_same_artist(probabilities, tracks, [0, 1, 2])

    assert np.allclose(probabilities, [[0.75, 0.25], [0.45, 0.55], [0.2, 0.8]])


def test_repeated_source_track_gets_one_suggestion() -> None:
    track = {
        "profile": {"uri": "spotify:track:a", "name": "a", "artist_names": ["x"]},
        "tokens": {"artist:x": 1.0},
    }
    source = PlaylistTracks("mix", "mix", [track, track])
    result = classify_playlist(source, [PlaylistTracks("p", "p", [])], sort_only=True)
    assert len(result["suggestions"]) == 1


def test_rows_the_tighter_outlier_rule_drops_are_copies_not_new_playlist_material() -> None:
    # Old rule flagged own < 0.1 and other >= 0.5. Own 0.05 / other 1.0 no longer does.
    suggestion = _classify_track(
        _track("spotify:track:x", {"a": 1.0}),
        {"a": 1.0},
        current_fit=0.05,
        other_centroids=[("p2", "Other", {"a": 1.0})],
        include_outlier_detection=True,
    )

    assert suggestion["action"] == "copy_to_playlist"  # the UI leaves it unticked in this mode
    # _suggest_new_playlists only groups no_strong_fit rows with a weak best fit.
    assert not (suggestion["action"] == "no_strong_fit" and suggestion["bestOtherFit"] < WEAK_OTHER_FIT)


def test_sort_only_output_does_not_depend_on_the_outlier_constants(monkeypatch) -> None:
    import app.services.playlist_classifier as pc

    (rock, jazz), _ = _library()
    source = PlaylistTracks(
        "src", "Mix", [_track("spotify:track:r", dict(ROCK_TOKENS)), _track("spotify:track:j", dict(JAZZ_TOKENS))]
    )
    new = classify_playlist(source, [rock, jazz], sort_only=True)
    monkeypatch.setattr(pc, "OUTLIER_MAX_CURRENT_FIT", 0.1)
    monkeypatch.setattr(pc, "OUTLIER_MIN_OTHER_FIT", 0.5)
    assert classify_playlist(source, [rock, jazz], sort_only=True) == new


def test_excluding_the_best_playlist_does_not_push_the_track_into_a_poor_match() -> None:
    others = [
        PlaylistTracks(name, name, [_track(f"spotify:track:{name}{i}", dict(tokens)) for i in range(8)])
        for name, tokens in (
            ("rock", ROCK_TOKENS),
            ("jazz", JAZZ_TOKENS),
            ("folk", {"artist:bard": 3.0, "genre:folk": 2.0}),
        )
    ]
    source = PlaylistTracks("src", "Mix", [_track(f"spotify:track:x{i}", dict(ROCK_TOKENS)) for i in range(3)])

    result = classify_playlist(source, others, excluded_playlist_ids=frozenset({"rock"}), sort_only=True)

    assert all(s["action"] != "copy_to_playlist" for s in result["suggestions"])


def test_songs_that_fit_an_excluded_playlist_are_not_grouped_into_a_new_one() -> None:
    (rock, jazz), _ = _library()
    # More kept playlists, so a genre that fits none of them is not pulled toward one.
    kept = [jazz] + [
        PlaylistTracks(g, g, [_track(f"{g}{i}", {f"artist:{g}a": 3.0, f"genre:{g}": 2.0, f"album:{g}{i}": 1.0}) for i in range(30)])
        for g in ("folk", "blues", "metal", "techno", "gospel")
    ]
    rock_songs = [_track(f"x{i}", {f"artist:band{i}": 3.0, "genre:rock": 2.0}) for i in range(3)]
    polka_songs = [_track(f"p{i}", {f"artist:oompah{i}": 3.0, "genre:polka": 2.0}) for i in range(3)]
    source = PlaylistTracks("src", "Mix", [*rock_songs, *polka_songs])

    result = classify_playlist(
        source, [rock, *kept], excluded_playlist_ids=frozenset({"rock"}), sort_only=True
    )

    by_uri = {s["trackUri"]: s for s in result["suggestions"]}
    assert [(p["suggestedName"], len(p["trackUris"])) for p in result["newPlaylistSuggestions"]] == [("polka", 3)]
    for uri in ("x0", "x1", "x2"):
        assert by_uri[uri]["action"] == "no_strong_fit"
        assert "Fits Rock, which you excluded." in by_uri[uri]["reasons"]
    assert by_uri["p0"]["action"] == "create_new_playlist"
    assert not any("excluded" in r for r in by_uri["p0"]["reasons"])
    # Nothing excluded: unchanged, the rock songs are copied to Rock.
    assert classify_playlist(source, [rock, *kept], sort_only=True)["suggestions"][0]["targetPlaylistId"] == "rock"


def test_playlists_named_as_topicless_by_decision_are_never_targets_or_flagged() -> None:
    # The model finds these coherent (or too short to judge); the owner's decision still closes them.
    rock = PlaylistTracks("rock", "Rock", [_track(f"r{i}", {**ROCK_TOKENS, f"album:r{i}": 1.0}) for i in range(30)])
    us = PlaylistTracks("us", "us!", [_track(f"u{i}", {**JAZZ_TOKENS, f"album:u{i}": 1.0}) for i in range(30)])
    mix = PlaylistTracks("mix", "Mixing and Mashing", [_track(f"m{i}", {**JAZZ_TOKENS, f"album:m{i}": 1.0}) for i in range(5)])
    source = PlaylistTracks("src", "Mix", [_track("x", dict(JAZZ_TOKENS)), _track("y", dict(ROCK_TOKENS))])

    result = classify_playlist(source, [rock, us, mix], sort_only=True)

    for suggestion in result["suggestions"]:
        assert suggestion["targetPlaylistId"] not in ("us", "mix")
        assert not {"us", "mix"} & {a["playlistId"] for a in suggestion["alternatives"]}
    assert sorted(result["ignoredPlaylistNames"]) == ["Mixing and Mashing", "us!"]

    own = PlaylistTracks("own", "us!", [_track(f"o{i}", {**ROCK_TOKENS, f"album:o{i}": 1.0}) for i in range(20)] + [_track("odd", dict(JAZZ_TOKENS))])
    jazz = PlaylistTracks("jazz", "Jazz", [_track(f"j{i}", {**JAZZ_TOKENS, f"album:j{i}": 1.0}) for i in range(30)])
    flagged = classify_playlist(own, [rock, jazz])
    assert all(s["action"] != "possible_outlier" for s in flagged["suggestions"])

import json
import time

import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient

import app.api.routes.sifter as sifter_route
from app.main import app
from app.services.spotify_client import SpotifyClientError

client = TestClient(app)

SESSION_COOKIE = {sifter_route.SESSION_COOKIE_NAME: "session-123"}


def _fail_if_called(name):
    def _fail(*args, **kwargs):
        raise AssertionError(f"{name} must not be called by this endpoint")

    return _fail


@pytest.fixture(autouse=True)
def no_audio_network(monkeypatch):
    import app.services.playlist_analysis as playlist_analysis

    monkeypatch.setattr(playlist_analysis, "get_audio_features", lambda pairs: {})


@pytest.fixture(autouse=True)
def no_spotify_mutations(monkeypatch):
    """Analysis and preview tests must never mutate Spotify."""
    monkeypatch.setattr(
        sifter_route,
        "add_items_to_playlist_for_session",
        _fail_if_called("add_items_to_playlist_for_session"),
    )
    monkeypatch.setattr(
        sifter_route,
        "create_my_playlist_for_session",
        _fail_if_called("create_my_playlist_for_session"),
    )


def test_analysis_requires_session_cookie() -> None:
    response = client.get("/api/playlists/playlist-123/analysis")

    assert response.status_code == 401
    assert response.json() == {"detail": "Not authorized"}


def test_analysis_returns_expected_shape(monkeypatch) -> None:
    analysis_payload = {
        "playlistId": "playlist-123",
        "playlistName": "Road Trip",
        "trackCount": 1,
        "dominantArtists": [{"name": "Artist One", "count": 1}],
        "dominantAlbums": [],
        "dominantGenres": [],
        "dominantTags": [],
        "tracks": [{"uri": "spotify:track:abc", "name": "Song A"}],
        "enrichment": {
            "lastFmEnabled": False,
            "cacheHits": 0,
            "requestsMade": 0,
            "failures": 0,
        },
    }
    monkeypatch.setattr(
        sifter_route,
        "build_playlist_analysis",
        lambda session_id, playlist_id: analysis_payload,
    )

    response = client.get(
        "/api/playlists/playlist-123/analysis", cookies=SESSION_COOKIE
    )

    assert response.status_code == 200
    assert response.json() == analysis_payload


def test_analysis_maps_spotify_errors(monkeypatch) -> None:
    def raise_error(session_id, playlist_id):
        raise SpotifyClientError(status_code=404, message="Playlist not found")

    monkeypatch.setattr(sifter_route, "build_playlist_analysis", raise_error)

    response = client.get(
        "/api/playlists/playlist-123/analysis", cookies=SESSION_COOKIE
    )

    assert response.status_code == 404
    assert response.json() == {"detail": "Playlist not found"}


def _rock_item(index: int) -> dict:
    return {
        "track": {
            "uri": f"spotify:track:rock{index}",
            "name": f"Rock Song {index}",
            "type": "track",
            "artists": [{"id": "artist-rock", "name": "Rock Band"}],
            "album": {"name": "Rock Album", "release_date": "1994-01-01"},
        }
    }


def _jazz_item(index: int) -> dict:
    return {
        "track": {
            "uri": f"spotify:track:jazz{index}",
            "name": f"Jazz Song {index}",
            "type": "track",
            "artists": [{"id": "artist-jazz", "name": "Miles"}],
            "album": {"name": "Jazz Album", "release_date": "1959-01-01"},
        }
    }


def test_sift_preview_requires_session_cookie() -> None:
    response = client.post("/api/playlists/playlist-123/sift-preview", json={})

    assert response.status_code == 401


def test_sift_preview_returns_suggestions_without_mutation(monkeypatch) -> None:
    monkeypatch.delenv("LASTFM_API_KEY", raising=False)
    monkeypatch.setattr(
        sifter_route,
        "get_playlist_for_session",
        lambda session_id, playlist_id: {"id": playlist_id, "name": "Mix"},
    )
    monkeypatch.setattr(
        sifter_route,
        "fetch_my_playlists",
        lambda session_id, max_playlists: [
            {"id": "src", "name": "Mix"},
            {"id": "jazz", "name": "Jazz Classics"},
        ],
    )

    items_by_playlist = {
        "src": [*[_rock_item(index) for index in range(4)], _jazz_item(99)],
        "jazz": [_jazz_item(index) for index in range(4)],
    }
    monkeypatch.setattr(
        sifter_route,
        "fetch_all_playlist_items",
        lambda session_id, playlist_id, **kw: items_by_playlist[playlist_id],
    )
    monkeypatch.setattr(
        sifter_route, "fetch_genres_by_artist_id", lambda session_id, artist_ids: {}
    )

    response = client.post(
        "/api/playlists/src/sift-preview",
        cookies=SESSION_COOKIE,
        json={
            "includeLastFm": True,
            "includeOutlierDetection": True,
            "maxComparisonPlaylists": 25,
        },
    )

    assert response.status_code == 200
    payload = response.json()
    assert payload["sourcePlaylistId"] == "src"
    assert payload["sourcePlaylistName"] == "Mix"
    assert payload["enrichment"]["lastFmEnabled"] is False
    assert len(payload["suggestions"]) == 5

    by_uri = {
        suggestion["trackUri"]: suggestion for suggestion in payload["suggestions"]
    }
    jazzy = by_uri["spotify:track:jazz99"]
    # Own fit .08 is above the outlier cut (0.02): a copy, which the UI leaves unticked here.
    assert jazzy["action"] == "copy_to_playlist"  # fits Jazz Classics, not this rock mix
    assert jazzy["targetPlaylistId"] == "jazz"
    assert any(
        "Last.fm enrichment unavailable" in reason for reason in jazzy["reasons"]
    )
    assert by_uri["spotify:track:rock0"]["action"] == "keep"


def test_sift_preview_skips_unreadable_comparison_playlists(monkeypatch) -> None:
    monkeypatch.delenv("LASTFM_API_KEY", raising=False)
    monkeypatch.setattr(
        sifter_route,
        "get_playlist_for_session",
        lambda session_id, playlist_id: {"id": playlist_id, "name": "Mix"},
    )
    monkeypatch.setattr(
        sifter_route,
        "fetch_my_playlists",
        lambda session_id, max_playlists: [
            {"id": "src", "name": "Mix"},
            {"id": "forbidden", "name": "Someone else's"},
        ],
    )

    def fake_fetch_items(session_id, playlist_id, **kwargs):
        if playlist_id == "forbidden":
            raise SpotifyClientError(status_code=403, message="Forbidden")
        return [_rock_item(0)]

    monkeypatch.setattr(sifter_route, "fetch_all_playlist_items", fake_fetch_items)
    monkeypatch.setattr(
        sifter_route, "fetch_genres_by_artist_id", lambda session_id, artist_ids: {}
    )

    response = client.post(
        "/api/playlists/src/sift-preview", cookies=SESSION_COOKIE, json={}
    )

    assert response.status_code == 200
    payload = response.json()
    assert len(payload["suggestions"]) == 1
    assert payload["suggestions"][0]["action"] == "keep"


def test_sift_apply_requires_session_cookie() -> None:
    response = client.post("/api/sift/apply", json={"sourcePlaylistId": "src"})

    assert response.status_code == 401


def test_sift_apply_copies_in_chunks_of_100(monkeypatch) -> None:
    add_calls: list[dict] = []

    def fake_add_items(session_id, playlist_id, uris):
        add_calls.append({"playlist_id": playlist_id, "uris": uris})
        return {"snapshot_id": f"snap-{len(add_calls)}"}

    monkeypatch.setattr(
        sifter_route, "add_items_to_playlist_for_session", fake_add_items
    )

    copies = [
        {"trackUri": f"spotify:track:{index}", "targetPlaylistId": "target-1"}
        for index in range(150)
    ]
    response = client.post(
        "/api/sift/apply",
        cookies=SESSION_COOKIE,
        json={"sourcePlaylistId": "src", "copies": copies},
    )

    assert response.status_code == 200
    payload = response.json()
    assert payload["copied"] == [
        {
            "targetPlaylistId": "target-1",
            "addedTrackCount": 150,
            "snapshotIds": ["snap-1", "snap-2"],
        }
    ]
    assert payload["errors"] == []
    assert [len(call["uris"]) for call in add_calls] == [100, 50]
    assert all(call["playlist_id"] == "target-1" for call in add_calls)


def test_sift_apply_rejects_copies_to_source_playlist(monkeypatch) -> None:
    monkeypatch.setattr(
        sifter_route,
        "add_items_to_playlist_for_session",
        _fail_if_called("add_items_to_playlist_for_session"),
    )

    response = client.post(
        "/api/sift/apply",
        cookies=SESSION_COOKIE,
        json={
            "sourcePlaylistId": "src",
            "copies": [{"trackUri": "spotify:track:abc", "targetPlaylistId": "src"}],
        },
    )

    assert response.status_code == 200
    payload = response.json()
    assert payload["copied"] == []
    assert payload["errors"] == [
        {
            "targetPlaylistId": "src",
            "message": "Cannot copy a track to its source playlist",
        }
    ]


def test_sift_apply_creates_new_playlist_and_adds_tracks(monkeypatch) -> None:
    add_calls: list[dict] = []

    def fake_add_items(session_id, playlist_id, uris):
        add_calls.append({"playlist_id": playlist_id, "uris": uris})
        return {"snapshot_id": "snap-1"}

    def fake_create_playlist(session_id, name, description, public):
        assert name == "ambient"
        assert public is False
        return {"id": "new-playlist-1", "name": name}

    monkeypatch.setattr(
        sifter_route, "add_items_to_playlist_for_session", fake_add_items
    )
    monkeypatch.setattr(
        sifter_route, "create_my_playlist_for_session", fake_create_playlist
    )

    response = client.post(
        "/api/sift/apply",
        cookies=SESSION_COOKIE,
        json={
            "sourcePlaylistId": "src",
            "newPlaylists": [
                {"name": "ambient", "trackUris": ["spotify:track:a", "spotify:track:b"]}
            ],
        },
    )

    assert response.status_code == 200
    payload = response.json()
    assert payload["createdPlaylists"] == [
        {
            "playlistId": "new-playlist-1",
            "name": "ambient",
            "addedTrackCount": 2,
            "snapshotIds": ["snap-1"],
        }
    ]
    assert add_calls == [
        {
            "playlist_id": "new-playlist-1",
            "uris": ["spotify:track:a", "spotify:track:b"],
        }
    ]


def test_sift_apply_reports_per_target_errors(monkeypatch) -> None:
    def fake_add_items(session_id, playlist_id, uris):
        if playlist_id == "broken":
            raise SpotifyClientError(status_code=404, message="Playlist not found")
        return {"snapshot_id": "snap-1"}

    monkeypatch.setattr(
        sifter_route, "add_items_to_playlist_for_session", fake_add_items
    )

    response = client.post(
        "/api/sift/apply",
        cookies=SESSION_COOKIE,
        json={
            "sourcePlaylistId": "src",
            "copies": [
                {"trackUri": "spotify:track:a", "targetPlaylistId": "broken"},
                {"trackUri": "spotify:track:b", "targetPlaylistId": "healthy"},
            ],
        },
    )

    assert response.status_code == 200
    payload = response.json()
    assert payload["copied"] == [
        {"targetPlaylistId": "healthy", "addedTrackCount": 1, "snapshotIds": ["snap-1"]}
    ]
    assert payload["errors"] == [
        {
            "targetPlaylistId": "broken",
            "message": "Playlist not found. Copied 0 of 1 tracks.",
        }
    ]


def _stream_events(response) -> list[dict]:
    return [json.loads(line) for line in response.text.splitlines() if line]


def test_sift_preview_stream_emits_progress_then_result(monkeypatch) -> None:
    def fake_build(session_id, playlist_id, payload, report):
        report(10, "Reading")
        report(90, "Scoring")
        return {"suggestions": []}

    monkeypatch.setattr(sifter_route, "_build_sift_preview", fake_build)
    response = client.post(
        "/api/playlists/src/sift-preview/stream", json={}, cookies=SESSION_COOKIE
    )

    events = _stream_events(response)
    assert [e["type"] for e in events] == ["progress", "progress", "result"]
    assert [e["percent"] for e in events[:2]] == [10, 90]
    assert events[-1]["result"] == {"suggestions": []}


def test_sift_preview_stream_reports_errors_and_ends(monkeypatch) -> None:
    def fake_build(*args, **kwargs):
        raise HTTPException(status_code=401, detail="Not authorized")

    monkeypatch.setattr(sifter_route, "_build_sift_preview", fake_build)
    response = client.post(
        "/api/playlists/src/sift-preview/stream", json={}, cookies=SESSION_COOKIE
    )
    events = _stream_events(response)

    assert events == [{"type": "error", "status": 401, "detail": "Not authorized"}]


def test_sift_preview_stream_requires_session_cookie() -> None:
    response = client.post("/api/playlists/src/sift-preview/stream", json={})

    assert response.status_code == 401


def test_list_all_playlists_returns_trimmed_items(monkeypatch) -> None:
    monkeypatch.setattr(
        sifter_route,
        "fetch_my_playlists",
        lambda session_id, max_playlists: [
            {"id": "a", "name": "Heapsort", "images": ["big"], "owner": {"display_name": "me"}}
        ],
    )

    response = client.get("/api/playlists", cookies=SESSION_COOKIE)

    assert response.status_code == 200
    assert response.json() == {
        "items": [{"id": "a", "name": "Heapsort", "owner": {"display_name": "me"}}],
        "truncated": False,
    }


def test_list_all_playlists_requires_session_cookie() -> None:
    assert client.get("/api/playlists").status_code == 401


def test_sift_preview_only_targets_writable_playlists(monkeypatch) -> None:
    monkeypatch.delenv("LASTFM_API_KEY", raising=False)
    monkeypatch.setattr(
        sifter_route,
        "get_playlist_for_session",
        lambda session_id, playlist_id: {"id": playlist_id, "name": "Mix"},
    )
    monkeypatch.setattr(
        sifter_route, "get_current_user_for_session", lambda session_id: {"id": "me"}
    )
    monkeypatch.setattr(
        sifter_route,
        "fetch_my_playlists",
        lambda session_id, max_playlists: [
            {"id": "followed", "name": "Followed", "owner": {"id": "friend"}},
            {"id": "shared", "name": "Shared", "owner": {"id": "friend"}, "collaborative": True},
            {"id": "mine", "name": "Mine", "owner": {"id": "me"}},
        ],
    )
    read: list[str] = []

    def fake_fetch_items(session_id, playlist_id, **kwargs):
        read.append(playlist_id)
        return [{"item": _rock_item(0)["track"]}]

    monkeypatch.setattr(sifter_route, "fetch_all_playlist_items", fake_fetch_items)
    monkeypatch.setattr(
        sifter_route, "fetch_genres_by_artist_id", lambda session_id, artist_ids: {}
    )

    response = client.post(
        "/api/playlists/src/sift-preview", cookies=SESSION_COOKIE, json={}
    )

    assert response.status_code == 200
    assert len(response.json()["suggestions"]) == 1  # read from the "item" field
    assert sorted(read) == ["mine", "shared", "src"]


def test_sift_preview_explains_unreadable_source(monkeypatch) -> None:
    monkeypatch.setattr(
        sifter_route,
        "get_playlist_for_session",
        lambda session_id, playlist_id: {"id": playlist_id, "name": "Friend's"},
    )
    monkeypatch.setattr(sifter_route, "fetch_my_playlists", lambda session_id, max_playlists: [])

    def forbidden(session_id, playlist_id, **kwargs):
        raise SpotifyClientError(status_code=403, message="Forbidden")

    monkeypatch.setattr(sifter_route, "fetch_all_playlist_items", forbidden)

    response = client.post(
        "/api/playlists/theirs/sift-preview", cookies=SESSION_COOKIE, json={}
    )

    assert response.status_code == 403
    assert response.json() == {"detail": sifter_route.UNREADABLE_SOURCE_MESSAGE}


def test_sift_apply_counts_chunks_added_before_a_failure(monkeypatch) -> None:
    def fake_add_items(session_id, playlist_id, uris):
        if uris[0] != "spotify:track:0":
            raise SpotifyClientError(status_code=500, message="Spotify failed")
        return {"snapshot_id": "snap-1"}

    monkeypatch.setattr(
        sifter_route, "add_items_to_playlist_for_session", fake_add_items
    )
    monkeypatch.setattr(
        sifter_route,
        "create_my_playlist_for_session",
        lambda **kwargs: {"id": "new-1"},
    )
    uris = [f"spotify:track:{index}" for index in range(150)]

    response = client.post(
        "/api/sift/apply",
        cookies=SESSION_COOKIE,
        json={
            "sourcePlaylistId": "src",
            "copies": [{"trackUri": u, "targetPlaylistId": "t"} for u in uris],
            "newPlaylists": [{"name": "ambient", "trackUris": uris[1:3]}],
        },
    )

    payload = response.json()
    assert payload["copied"][0]["addedTrackCount"] == 100
    assert payload["createdPlaylists"][0]["playlistId"] == "new-1"
    assert payload["createdPlaylists"][0]["addedTrackCount"] == 0
    assert len(payload["errors"]) == 2


def test_sift_preview_progress_never_goes_backwards(monkeypatch) -> None:
    playlists = [{"id": f"p{i}", "name": f"P{i}"} for i in range(8)]
    monkeypatch.setattr(sifter_route, "get_playlist_for_session", lambda **kw: {"name": "S"})
    monkeypatch.setattr(sifter_route, "fetch_my_playlists", lambda sid, max_playlists: playlists)
    monkeypatch.setattr(sifter_route, "fetch_all_playlist_items", lambda sid, pid, **kw: [])
    monkeypatch.setattr(sifter_route, "fetch_genres_by_artist_id", lambda sid, ids: {})
    monkeypatch.setattr(sifter_route, "enrich_profiles", lambda **kw: None)
    percents: list[int] = []

    def report(percent: int, message: str) -> None:
        if "(1/" in message:
            time.sleep(0.2)  # a slow first report must not be overtaken
        percents.append(percent)

    sifter_route._build_sift_preview(
        "s", "source", sifter_route.SiftPreviewRequest(includeLastFm=False, includeAudio=False), report
    )
    assert percents == sorted(percents)


def _preview_with_many_playlists(monkeypatch, count: int, excluded: list[str], unreadable: str = "") -> tuple[dict, list[str]]:
    monkeypatch.delenv("LASTFM_API_KEY", raising=False)
    monkeypatch.setattr(
        sifter_route,
        "get_playlist_for_session",
        lambda session_id, playlist_id: {"id": playlist_id, "name": "Mix"},
    )
    listed = [{"id": "src", "name": "Mix"}] + [
        {"id": f"p{i}", "name": f"List {i}"} for i in range(count)
    ]
    monkeypatch.setattr(sifter_route, "fetch_my_playlists", lambda session_id, max_playlists: listed)
    loaded: list[str] = []

    def fake_fetch_items(session_id, playlist_id, **kwargs):
        loaded.append(playlist_id)
        if playlist_id == unreadable:
            raise SpotifyClientError(status_code=502, message="Spotify API unavailable")
        return [_rock_item(0)]

    monkeypatch.setattr(sifter_route, "fetch_all_playlist_items", fake_fetch_items)
    monkeypatch.setattr(sifter_route, "fetch_genres_by_artist_id", lambda session_id, artist_ids: {})
    response = client.post(
        "/api/playlists/src/sift-preview",
        cookies=SESSION_COOKIE,
        json={"excludedPlaylistIds": excluded},
    )
    assert response.status_code == 200
    return response.json(), loaded


def test_sift_preview_reports_playlists_left_out_by_the_cap(monkeypatch) -> None:
    payload, loaded = _preview_with_many_playlists(monkeypatch, 53, [])

    assert len(loaded) == 51  # source plus 50 comparisons
    assert payload["comparison"]["playlistsCompared"] == 50
    assert payload["comparison"]["playlistsSkipped"] == ["List 50", "List 51", "List 52"]


def test_excluded_playlists_do_not_use_cap_slots(monkeypatch) -> None:
    payload, loaded = _preview_with_many_playlists(monkeypatch, 53, ["p0", "p1", "p2"])

    assert payload["comparison"]["playlistsSkipped"] == []
    assert "p52" in loaded
    assert len(loaded) == 54  # source, 50 open, and the 3 excluded ones read beyond the cap


def test_a_few_excluded_playlists_are_read_beyond_the_cap(monkeypatch) -> None:
    excluded = [f"p{i}" for i in range(52, 65)]  # 13 excluded, after 52 open ones
    payload, loaded = _preview_with_many_playlists(monkeypatch, 65, excluded)

    extra = sifter_route.EXCLUDED_READS_BEYOND_CAP
    assert extra > 0
    assert len(loaded) == 51 + extra  # source, 50 open, a few excluded
    assert "p52" in loaded and "p64" not in loaded
    assert payload["comparison"]["playlistsCompared"] == 50
    assert payload["comparison"]["excludedNotRead"] == 13 - extra


def test_an_excluded_playlist_that_fails_to_load_counts_as_not_read(monkeypatch) -> None:
    payload, _ = _preview_with_many_playlists(monkeypatch, 5, ["p1", "p2"], unreadable="p2")

    assert payload["comparison"]["excludedNotRead"] == 1


def test_excluded_playlists_teach_the_model_when_slots_are_free(monkeypatch) -> None:
    payload, loaded = _preview_with_many_playlists(monkeypatch, 5, ["p0"])

    assert "p0" in loaded
    assert payload["comparison"]["playlistsCompared"] == 4


def test_sift_preview_names_playlists_it_could_not_read(monkeypatch) -> None:
    payload, _ = _preview_with_many_playlists(monkeypatch, 3, [], unreadable="p1")

    assert payload["comparison"]["playlistsUnread"] == ["List 1"]
    assert payload["comparison"]["playlistsCompared"] == 2


def test_all_playlists_lists_past_200_and_flags_a_cut_off_list(monkeypatch) -> None:
    pages = []

    def fake_page(session_id, limit, offset):
        pages.append(offset)
        return {"items": [{"id": f"p{i}", "name": f"L{i}"} for i in range(offset, min(offset + limit, 350))], "total": 350}

    monkeypatch.setattr("app.services.playlist_analysis.get_my_playlists_for_session", fake_page)

    response = client.get("/api/playlists", cookies=SESSION_COOKIE)

    assert len(response.json()["items"]) == 350
    assert response.json()["truncated"] is False
    monkeypatch.setattr(sifter_route, "ALL_PLAYLISTS_LIMIT", 100)
    assert client.get("/api/playlists", cookies=SESSION_COOKIE).json()["truncated"] is True


def test_sift_preview_reads_the_whole_source_but_caps_comparisons(monkeypatch) -> None:
    caps: dict[str, object] = {}
    monkeypatch.setattr(sifter_route, "get_playlist_for_session", lambda **kw: {"name": "S"})
    monkeypatch.setattr(
        sifter_route,
        "fetch_my_playlists",
        lambda sid, max_playlists: [{"id": "src", "name": "S"}, {"id": "o", "name": "O"}],
    )

    def fake_fetch_items(session_id, playlist_id, **kwargs):
        caps[playlist_id] = kwargs.get("max_items", "default")
        return [_rock_item(0)]

    monkeypatch.setattr(sifter_route, "fetch_all_playlist_items", fake_fetch_items)
    monkeypatch.setattr(sifter_route, "fetch_genres_by_artist_id", lambda sid, ids: {})

    response = client.post("/api/playlists/src/sift-preview", cookies=SESSION_COOKIE, json={})

    assert response.status_code == 200
    assert caps == {"src": None, "o": "default"}


def test_sift_apply_error_says_how_many_tracks_were_not_copied(monkeypatch) -> None:
    def fake_add_items(session_id, playlist_id, uris):
        if uris[0] != "spotify:track:0":
            raise SpotifyClientError(status_code=500, message="Spotify failed")
        return {"snapshot_id": "snap-1"}

    monkeypatch.setattr(sifter_route, "add_items_to_playlist_for_session", fake_add_items)
    uris = [f"spotify:track:{index}" for index in range(250)]

    response = client.post(
        "/api/sift/apply",
        cookies=SESSION_COOKIE,
        json={
            "sourcePlaylistId": "src",
            "copies": [{"trackUri": u, "targetPlaylistId": "t"} for u in uris],
        },
    )

    payload = response.json()
    assert payload["copied"][0]["addedTrackCount"] == 100
    assert payload["errors"][0]["message"] == (
        "Spotify failed. Copied 100 of 250 tracks. "
        "Some of the others may have been added too, so check the playlist before trying again."
    )


def test_sift_apply_leaves_local_files_out_and_says_so(monkeypatch) -> None:
    sent: list[list[str]] = []

    def fake_add_items(session_id, playlist_id, uris):
        sent.append(uris)
        return {"snapshot_id": "snap-1"}

    monkeypatch.setattr(sifter_route, "add_items_to_playlist_for_session", fake_add_items)

    response = client.post(
        "/api/sift/apply",
        cookies=SESSION_COOKIE,
        json={
            "sourcePlaylistId": "src",
            "copies": [
                {"trackUri": "spotify:track:a", "targetPlaylistId": "t"},
                {"trackUri": "spotify:local:Artist:Album:Song:200", "targetPlaylistId": "t"},
            ],
        },
    )

    payload = response.json()
    assert sent == [["spotify:track:a"]]
    assert payload["copied"][0]["addedTrackCount"] == 1
    assert payload["errors"] == []
    assert payload["notices"][0]["message"] == (
        "1 local file was not copied. Spotify cannot add local files."
    )


def _spy_spotify(monkeypatch):
    created: list[str] = []
    sent: list[list[str]] = []

    def fake_create(session_id, name, description, public):
        created.append(name)
        return {"id": "new-1"}

    def fake_add(session_id, playlist_id, uris):
        sent.append(uris)
        return {"snapshot_id": "snap"}

    monkeypatch.setattr(sifter_route, "create_my_playlist_for_session", fake_create)
    monkeypatch.setattr(sifter_route, "add_items_to_playlist_for_session", fake_add)
    return created, sent


def _apply_new(uris):
    return client.post(
        "/api/sift/apply",
        cookies=SESSION_COOKIE,
        json={"sourcePlaylistId": "src", "newPlaylists": [{"name": "mix", "trackUris": uris}]},
    ).json()


def test_sift_apply_all_local_new_playlist_creates_nothing(monkeypatch) -> None:
    created, sent = _spy_spotify(monkeypatch)

    payload = _apply_new(["spotify:local:A:B:C:1", "spotify:local:A:B:D:2"])

    assert created == [] and sent == []
    assert payload["createdPlaylists"] == []
    assert payload["errors"] == [
        {
            "name": "mix",
            "message": "No playlist was created. 2 local files were left out, and Spotify cannot add local files.",
        }
    ]


def test_sift_apply_mixed_local_new_playlist_still_created(monkeypatch) -> None:
    created, sent = _spy_spotify(monkeypatch)

    payload = _apply_new(["spotify:track:a", "spotify:local:A:B:C:1"])

    assert created == ["mix"] and sent == [["spotify:track:a"]]
    assert payload["createdPlaylists"][0]["addedTrackCount"] == 1
    assert payload["errors"] == []
    assert payload["notices"][0]["message"] == "1 local file was not copied. Spotify cannot add local files."


def test_sift_apply_refresh_outage_keeps_counts_of_copied_tracks(monkeypatch) -> None:
    def fake_add(session_id, playlist_id, uris):
        if uris[0] != "spotify:track:0":
            raise SpotifyClientError(status_code=502, message="Spotify is temporarily unavailable")
        return {"snapshot_id": "snap"}

    monkeypatch.setattr(sifter_route, "add_items_to_playlist_for_session", fake_add)
    uris = [f"spotify:track:{i}" for i in range(150)]

    response = client.post(
        "/api/sift/apply",
        cookies=SESSION_COOKIE,
        json={
            "sourcePlaylistId": "src",
            "copies": [{"trackUri": u, "targetPlaylistId": "t"} for u in uris],
        },
    )

    assert response.status_code == 200
    payload = response.json()
    assert payload["copied"][0]["addedTrackCount"] == 100
    assert "Copied 100 of 150 tracks." in payload["errors"][0]["message"]


def test_sift_apply_sign_out_midway_keeps_counts_and_stops_writing(monkeypatch) -> None:
    calls: list[tuple[str, str]] = []

    def fake_add_items(session_id, playlist_id, uris):
        calls.append((playlist_id, uris[0]))
        if playlist_id == "b" and uris[0] != "spotify:track:0":
            raise SpotifyClientError(status_code=401, message="Not authorized", auth_error=True)
        return {"snapshot_id": "snap"}

    monkeypatch.setattr(sifter_route, "add_items_to_playlist_for_session", fake_add_items)
    uris = [f"spotify:track:{index}" for index in range(150)]

    response = client.post(
        "/api/sift/apply",
        cookies=SESSION_COOKIE,
        json={
            "sourcePlaylistId": "src",
            "copies": [{"trackUri": "spotify:track:x", "targetPlaylistId": "a"}]
            + [{"trackUri": u, "targetPlaylistId": "b"} for u in uris]
            + [{"trackUri": "spotify:track:y", "targetPlaylistId": "c"}],
            "newPlaylists": [{"name": "new", "trackUris": ["spotify:track:z"]}],
        },
    )

    payload = response.json()
    assert response.status_code == 200
    assert payload["signedOut"] is True
    assert [(c["targetPlaylistId"], c["addedTrackCount"]) for c in payload["copied"]] == [("a", 1), ("b", 100)]
    assert payload["createdPlaylists"] == []
    assert payload["errors"][0]["message"] == "Not authorized. Copied 100 of 150 tracks."
    assert [c[0] for c in calls] == ["a", "b", "b"]  # nothing retried, c and the new playlist untouched


def test_sift_apply_sign_out_when_creating_a_playlist_reports_earlier_copies(monkeypatch) -> None:
    monkeypatch.setattr(
        sifter_route, "add_items_to_playlist_for_session", lambda **kw: {"snapshot_id": "s"}
    )

    def refused(**kw):
        raise SpotifyClientError(status_code=401, message="Not authorized", auth_error=True)

    monkeypatch.setattr(sifter_route, "create_my_playlist_for_session", refused)
    response = client.post(
        "/api/sift/apply",
        cookies=SESSION_COOKIE,
        json={
            "sourcePlaylistId": "src",
            "copies": [{"trackUri": "spotify:track:x", "targetPlaylistId": "a"}],
            "newPlaylists": [{"name": "new", "trackUris": ["spotify:track:z"]}],
        },
    )
    payload = response.json()
    assert response.status_code == 200 and payload["signedOut"] is True
    assert payload["copied"][0]["addedTrackCount"] == 1


def test_sift_apply_skips_excluded_destinations(monkeypatch) -> None:
    _, sent = _spy_spotify(monkeypatch)
    body = client.post(
        "/api/sift/apply",
        cookies=SESSION_COOKIE,
        json={
            "sourcePlaylistId": "src-excl",
            "excludedPlaylistIds": ["blocked"],
            "copies": [
                {"trackUri": "spotify:track:1", "targetPlaylistId": "blocked"},
                {"trackUri": "spotify:track:2", "targetPlaylistId": "ok"},
            ],
        },
    ).json()
    assert sent == [["spotify:track:2"]]
    assert [c["targetPlaylistId"] for c in body["copied"]] == ["ok"]
    assert "excluded" in body["errors"][0]["message"]


def test_sift_apply_same_request_twice_copies_once(monkeypatch) -> None:
    _, sent = _spy_spotify(monkeypatch)
    request = {
        "sourcePlaylistId": "src-twice",
        "copies": [{"trackUri": "spotify:track:9", "targetPlaylistId": "t-twice"}],
    }
    first = client.post("/api/sift/apply", cookies=SESSION_COOKIE, json=request).json()
    second = client.post("/api/sift/apply", cookies=SESSION_COOKIE, json=request).json()
    assert sent == [["spotify:track:9"]]
    assert second == first


def test_sift_apply_refuses_while_the_same_request_is_running(monkeypatch) -> None:
    request = {
        "sourcePlaylistId": "src-race",
        "copies": [{"trackUri": "spotify:track:8", "targetPlaylistId": "t-race"}],
    }
    sent: list[list[str]] = []

    def fake_add(session_id, playlist_id, uris):
        sent.append(uris)
        if len(sent) == 1:  # the same request arrives while this one is still writing
            racing = client.post("/api/sift/apply", cookies=SESSION_COOKIE, json=request)
            assert racing.status_code == 409
        return {"snapshot_id": "s"}

    monkeypatch.setattr(sifter_route, "add_items_to_playlist_for_session", fake_add)
    assert client.post("/api/sift/apply", cookies=SESSION_COOKIE, json=request).status_code == 200
    assert len(sent) == 1


def test_sift_apply_retry_fills_the_playlist_the_failed_try_made(monkeypatch) -> None:
    created, sent = _spy_spotify(monkeypatch)
    response = client.post(
        "/api/sift/apply",
        cookies=SESSION_COOKIE,
        json={
            "sourcePlaylistId": "src-retry",
            "newPlaylists": [
                {"name": "mix", "trackUris": ["spotify:track:5"], "existingPlaylistId": "left-behind"}
            ],
        },
    ).json()
    assert created == []
    assert sent == [["spotify:track:5"]]
    assert response["createdPlaylists"][0]["playlistId"] == "left-behind"


def test_sift_apply_double_submit_with_excluded_target_copies_once(monkeypatch) -> None:
    add_calls: list[str] = []
    monkeypatch.setattr(
        sifter_route,
        "add_items_to_playlist_for_session",
        lambda session_id, playlist_id, uris: add_calls.append(playlist_id) or {"snapshot_id": "s"},
    )
    body = {
        "sourcePlaylistId": "src-edge1",
        "copies": [
            {"trackUri": "spotify:track:a", "targetPlaylistId": "blocked"},
            {"trackUri": "spotify:track:b", "targetPlaylistId": "allowed"},
        ],
        "excludedPlaylistIds": ["blocked"],
    }
    first = client.post("/api/sift/apply", cookies=SESSION_COOKIE, json=body)
    second = client.post("/api/sift/apply", cookies=SESSION_COOKIE, json=body)

    assert first.json() == second.json()
    assert add_calls == ["allowed"]


def test_sift_apply_refuses_excluded_existing_playlist_id(monkeypatch) -> None:
    monkeypatch.setattr(
        sifter_route,
        "add_items_to_playlist_for_session",
        _fail_if_called("add_items_to_playlist_for_session"),
    )
    response = client.post(
        "/api/sift/apply",
        cookies=SESSION_COOKIE,
        json={
            "sourcePlaylistId": "src-edge2",
            "newPlaylists": [
                {"name": "n", "trackUris": ["spotify:track:a"], "existingPlaylistId": "blocked"}
            ],
            "excludedPlaylistIds": ["blocked"],
        },
    )

    body = response.json()
    assert body["createdPlaylists"] == []
    assert body["errors"][0]["message"] == sifter_route.EXCLUDED_MESSAGE


def _flaky_add(monkeypatch, failing: set[str]):
    calls: list[str] = []

    def fake_add(session_id, playlist_id, uris):
        calls.append(playlist_id)
        if playlist_id in failing:
            raise SpotifyClientError(status_code=429, message="Spotify is busy")
        return {"snapshot_id": "s"}

    monkeypatch.setattr(sifter_route, "add_items_to_playlist_for_session", fake_add)
    return calls


def test_sift_apply_retry_skips_targets_that_already_succeeded(monkeypatch) -> None:
    failing = {"B"}
    calls = _flaky_add(monkeypatch, failing)
    body = {
        "sourcePlaylistId": "src-partial",
        "copies": [
            {"trackUri": "spotify:track:1", "targetPlaylistId": "A"},
            {"trackUri": "spotify:track:2", "targetPlaylistId": "B"},
        ],
    }
    first = client.post("/api/sift/apply", cookies=SESSION_COOKIE, json=body).json()
    assert calls == ["A", "B"] and len(first["errors"]) == 1
    failing.clear()
    second = client.post("/api/sift/apply", cookies=SESSION_COOKIE, json=body).json()
    assert calls == ["A", "B", "B"]
    assert second["errors"] == []
    assert sorted(c["targetPlaylistId"] for c in second["copied"]) == ["A", "B"]
    assert sum(c["addedTrackCount"] for c in second["copied"]) == 2


def test_sift_apply_retry_with_excluded_skip_and_failure_does_not_recopy(monkeypatch) -> None:
    failing = {"B"}
    calls = _flaky_add(monkeypatch, failing)
    body = {
        "sourcePlaylistId": "src-partial2",
        "excludedPlaylistIds": ["X"],
        "copies": [
            {"trackUri": "spotify:track:1", "targetPlaylistId": "X"},
            {"trackUri": "spotify:track:2", "targetPlaylistId": "A"},
            {"trackUri": "spotify:track:3", "targetPlaylistId": "B"},
        ],
    }
    client.post("/api/sift/apply", cookies=SESSION_COOKIE, json=body)
    failing.clear()
    second = client.post("/api/sift/apply", cookies=SESSION_COOKIE, json=body).json()
    assert calls == ["A", "B", "B"]
    assert [e["message"] for e in second["errors"]] == [sifter_route.EXCLUDED_MESSAGE]
    assert sorted(c["targetPlaylistId"] for c in second["copied"]) == ["A", "B"]


def test_sift_apply_different_request_is_not_affected_by_earlier_partial(monkeypatch) -> None:
    failing = {"B"}
    calls = _flaky_add(monkeypatch, failing)
    one = {"sourcePlaylistId": "src-partial3", "copies": [
        {"trackUri": "spotify:track:1", "targetPlaylistId": "A"},
        {"trackUri": "spotify:track:2", "targetPlaylistId": "B"},
    ]}
    other = {"sourcePlaylistId": "src-partial3", "copies": [
        {"trackUri": "spotify:track:9", "targetPlaylistId": "A"},
        {"trackUri": "spotify:track:2", "targetPlaylistId": "B"},
    ]}
    client.post("/api/sift/apply", cookies=SESSION_COOKIE, json=one)
    failing.clear()
    client.post("/api/sift/apply", cookies=SESSION_COOKIE, json=other)
    assert calls == ["A", "B", "A", "B"]


@pytest.fixture
def clean_apply_memory():
    for memory in (sifter_route._apply_done, sifter_route._apply_partial, sifter_route._apply_in_flight):
        memory.clear()


def _post_apply(body):
    return client.post("/api/sift/apply", cookies=SESSION_COOKIE, json=body)


def test_sift_apply_retry_after_partial_chunk_failure_adds_only_the_rest(monkeypatch, clean_apply_memory) -> None:
    calls: list[list[str]] = []
    failing = [True]

    def fake_add(session_id, playlist_id, uris):
        calls.append(list(uris))
        if failing and len(calls) == 2:
            raise SpotifyClientError(502, "bad gateway")
        return {"snapshot_id": "s"}

    monkeypatch.setattr(sifter_route, "add_items_to_playlist_for_session", fake_add)
    uris = [f"spotify:track:{i}" for i in range(150)]
    body = {
        "sourcePlaylistId": "src-chunk-retry",
        "copies": [{"trackUri": u, "targetPlaylistId": "T"} for u in uris],
    }
    assert _post_apply(body).json()["copied"][0]["addedTrackCount"] == 100
    failing.clear()
    second = _post_apply(body).json()

    assert calls[2] == uris[100:]
    assert second["copied"][0]["addedTrackCount"] == 150
    assert second["errors"] == []


def test_sift_apply_retry_does_not_refill_new_playlist_after_partial_chunk_failure(monkeypatch, clean_apply_memory) -> None:
    calls: list[tuple[str, list[str]]] = []
    failing = [True]

    def fake_add(session_id, playlist_id, uris):
        calls.append((playlist_id, list(uris)))
        if failing and len(calls) == 2:
            raise SpotifyClientError(502, "bad gateway")
        return {"snapshot_id": "s"}

    monkeypatch.setattr(sifter_route, "add_items_to_playlist_for_session", fake_add)
    monkeypatch.setattr(sifter_route, "create_my_playlist_for_session", lambda **kwargs: {"id": "P1"})
    uris = [f"spotify:track:{i}" for i in range(150)]
    first = _post_apply({"sourcePlaylistId": "src-new-retry", "newPlaylists": [{"name": "n", "trackUris": uris}]}).json()
    assert first["createdPlaylists"][0]["addedTrackCount"] == 100
    failing.clear()
    second = _post_apply(
        {"sourcePlaylistId": "src-new-retry", "newPlaylists": [{"name": "n", "trackUris": uris, "existingPlaylistId": "P1"}]}
    ).json()

    assert calls[2] == ("P1", uris[100:])
    assert second["createdPlaylists"][0]["addedTrackCount"] == 150


def test_sift_apply_retry_skips_target_whose_only_message_was_the_local_file_notice(monkeypatch, clean_apply_memory) -> None:
    calls: list[str] = []

    def fake_add(session_id, playlist_id, uris):
        calls.append(playlist_id)
        if playlist_id == "B" and calls.count("B") == 1:
            raise SpotifyClientError(500, "boom")
        return {"snapshot_id": "s"}

    monkeypatch.setattr(sifter_route, "add_items_to_playlist_for_session", fake_add)
    body = {
        "sourcePlaylistId": "src-local-retry",
        "copies": [
            {"trackUri": "spotify:track:a", "targetPlaylistId": "A"},
            {"trackUri": "spotify:local:x:y:z:1", "targetPlaylistId": "A"},
            {"trackUri": "spotify:track:b", "targetPlaylistId": "B"},
        ],
    }
    _post_apply(body)
    _post_apply(body)
    assert calls.count("A") == 1


def test_sift_apply_new_playlist_with_only_a_local_file_notice_is_not_an_error(monkeypatch, clean_apply_memory) -> None:
    created, sent = _spy_spotify(monkeypatch)
    payload = _apply_new(["spotify:track:a", "spotify:local:A:B:C:1"])
    assert payload["errors"] == []
    assert payload["notices"][0]["name"] == "mix"
    # a retry that still carries the id must not fill it again
    again = _post_apply(
        {
            "sourcePlaylistId": "src",
            "newPlaylists": [
                {"name": "mix", "trackUris": ["spotify:track:a", "spotify:local:A:B:C:1"], "existingPlaylistId": "new-1"}
            ],
        }
    )
    assert again.status_code == 200
    assert sent == [["spotify:track:a"]]


def test_sift_apply_refuses_request_differing_only_in_existing_playlist_id_while_running(monkeypatch, clean_apply_memory) -> None:
    plain = {
        "sourcePlaylistId": "src-race2",
        "copies": [{"trackUri": "spotify:track:a", "targetPlaylistId": "T"}],
        "newPlaylists": [{"name": "n", "trackUris": ["spotify:track:q"]}],
    }
    with_id = {**plain, "newPlaylists": [{**plain["newPlaylists"][0], "existingPlaylistId": "X"}]}
    writes: list[str] = []
    statuses: list[int] = []

    def fake_add(session_id, playlist_id, uris):
        writes.append(playlist_id)
        if len(writes) == 1:
            statuses.append(_post_apply(with_id).status_code)
        return {"snapshot_id": "s"}

    monkeypatch.setattr(sifter_route, "add_items_to_playlist_for_session", fake_add)
    monkeypatch.setattr(sifter_route, "create_my_playlist_for_session", lambda **kwargs: {"id": "N"})
    assert _post_apply(plain).status_code == 200
    assert statuses == [409]
    assert writes.count("T") == 1


def test_sift_apply_retry_after_the_replay_window_still_skips_finished_targets(monkeypatch, clean_apply_memory) -> None:
    calls: list[str] = []

    def fake_add(session_id, playlist_id, uris):
        calls.append(playlist_id)
        if playlist_id == "B" and calls.count("B") == 1:
            raise SpotifyClientError(500, "boom")
        return {"snapshot_id": "s"}

    monkeypatch.setattr(sifter_route, "add_items_to_playlist_for_session", fake_add)
    body = {
        "sourcePlaylistId": "src-window",
        "copies": [
            {"trackUri": "spotify:track:a", "targetPlaylistId": "A"},
            {"trackUri": "spotify:track:b", "targetPlaylistId": "B"},
        ],
    }
    _post_apply(body)
    now = time.monotonic()
    monkeypatch.setattr(sifter_route.time, "monotonic", lambda: now + sifter_route.APPLY_REPLAY_SECONDS + 1)
    _post_apply(body)
    assert calls.count("A") == 1


def test_sift_apply_same_choices_after_a_clean_success_apply_again(monkeypatch, clean_apply_memory) -> None:
    calls = _flaky_add(monkeypatch, set())
    body = {"sourcePlaylistId": "src-again", "copies": [{"trackUri": "spotify:track:1", "targetPlaylistId": "A"}]}
    _post_apply(body)
    now = time.monotonic()
    monkeypatch.setattr(sifter_route.time, "monotonic", lambda: now + sifter_route.APPLY_REPLAY_SECONDS + 1)
    _post_apply(body)
    assert calls == ["A", "A"]


def test_sift_apply_retry_memory_is_not_renewed_by_each_retry(monkeypatch, clean_apply_memory) -> None:
    failing = {"B"}
    calls = _flaky_add(monkeypatch, failing)
    body = {"sourcePlaylistId": "src-renew", "copies": [
        {"trackUri": "spotify:track:1", "targetPlaylistId": "A"},
        {"trackUri": "spotify:track:2", "targetPlaylistId": "B"},
    ]}
    start = time.monotonic()
    clock = [start]
    monkeypatch.setattr(sifter_route.time, "monotonic", lambda: clock[0])
    _post_apply(body)
    clock[0] = start + sifter_route.APPLY_PARTIAL_SECONDS - 60
    _post_apply(body)  # still failing; must not extend the first try's lifetime
    clock[0] = start + sifter_route.APPLY_PARTIAL_SECONDS + 60
    failing.clear()
    _post_apply(body)
    assert calls == ["A", "B", "B", "A", "B"]


def _stub_writes(monkeypatch, fail_on=()):
    log = {"adds": [], "creates": 0}

    def add(session_id, playlist_id, uris):
        n = len(log["adds"])
        log["adds"].append((playlist_id, list(uris)))
        if n in fail_on:
            raise SpotifyClientError(429, "boom")
        return {"snapshot_id": f"s{n}"}

    def create(**kwargs):
        log["creates"] += 1
        return {"id": f"new{log['creates']}"}

    monkeypatch.setattr(sifter_route, "add_items_to_playlist_for_session", add)
    monkeypatch.setattr(sifter_route, "create_my_playlist_for_session", create)
    return log


def _track_uris(n, prefix="t"):
    return [f"spotify:track:{prefix}{i}" for i in range(n)]


def test_sift_apply_retry_without_existing_id_reuses_the_new_playlist(monkeypatch, clean_apply_memory) -> None:
    log = _stub_writes(monkeypatch, fail_on={1})
    body = {"sourcePlaylistId": "src", "newPlaylists": [{"name": "N", "trackUris": _track_uris(150)}]}
    assert _post_apply(body).json()["createdPlaylists"][0]["addedTrackCount"] == 100
    r = _post_apply(body).json()  # e.g. after a page reload: no existingPlaylistId
    assert log["creates"] == 1
    assert r["createdPlaylists"][0]["addedTrackCount"] == 150 and not r["errors"]


def test_sift_apply_remembers_a_new_playlist_whose_first_add_failed(monkeypatch, clean_apply_memory) -> None:
    log = _stub_writes(monkeypatch, fail_on={0})
    body = {"sourcePlaylistId": "src", "newPlaylists": [{"name": "N", "trackUris": _track_uris(5)}]}
    _post_apply(body)
    r = _post_apply(body).json()
    assert log["creates"] == 1 and r["createdPlaylists"][0]["addedTrackCount"] == 5


def test_sift_apply_retry_progress_renews_the_retry_memory(monkeypatch, clean_apply_memory) -> None:
    log = _stub_writes(monkeypatch, fail_on={1, 2, 4})
    clock = [1000.0]
    monkeypatch.setattr(sifter_route.time, "monotonic", lambda: clock[0])
    body = {"sourcePlaylistId": "src", "copies": [
        {"trackUri": u, "targetPlaylistId": "T"} for u in _track_uris(250)]}
    _post_apply(body)  # 100 added, then the second chunk fails
    clock[0] += 29 * 60
    _post_apply(body)  # fails again at once: adds nothing, must not renew
    clock[0] += 60
    _post_apply(body)  # adds the second chunk (progress), fails on the third
    clock[0] += 29 * 60  # 59 min after the first try, 29 after the last progress
    before = len(log["adds"])
    r = _post_apply(body).json()
    assert r["copied"][0]["addedTrackCount"] == 250
    assert [len(u) for _, u in log["adds"][before:]] == [50]  # only the missing tracks, not a restart


def test_sift_apply_two_new_playlists_sharing_an_existing_id_is_rejected(monkeypatch, clean_apply_memory) -> None:
    log = _stub_writes(monkeypatch)
    body = {"sourcePlaylistId": "src", "newPlaylists": [
        {"name": "A", "trackUris": _track_uris(5), "existingPlaylistId": "p1"},
        {"name": "A", "trackUris": _track_uris(5, "z"), "existingPlaylistId": " p1"}]}
    assert _post_apply(body).status_code == 400
    assert log["adds"] == []


def test_sift_apply_strips_excluded_playlist_ids(monkeypatch, clean_apply_memory) -> None:
    log = _stub_writes(monkeypatch)
    body = {"sourcePlaylistId": "src", "excludedPlaylistIds": [" T", " P "],
            "copies": [{"trackUri": "spotify:track:a", "targetPlaylistId": "T"}],
            "newPlaylists": [{"name": "N", "trackUris": _track_uris(2), "existingPlaylistId": "P"}]}
    r = _post_apply(body).json()
    assert log["adds"] == [] and log["creates"] == 0
    assert len(r["errors"]) == 2 and not r["copied"] and not r["createdPlaylists"]


def test_sift_apply_remembered_ids_win_over_a_shared_client_id(monkeypatch):
    # Two same-name new playlists both failed; the page keeps one id by name and sends it on index 0 only.
    log = _stub_writes(monkeypatch, fail_on={0, 1})
    nps = [{"name": "N", "trackUris": _track_uris(3)}, {"name": "N", "trackUris": _track_uris(3)}]
    _post_apply({"sourcePlaylistId": "src", "newPlaylists": nps})
    _post_apply({"sourcePlaylistId": "src", "newPlaylists": [dict(nps[0], existingPlaylistId="new2"), nps[1]]})
    assert sorted(p for p, _ in log["adds"][2:]) == ["new1", "new2"]


def test_sift_apply_retry_with_a_different_payload_reuses_the_failed_new_playlist(monkeypatch, clean_apply_memory) -> None:
    # First apply: copies land, the new playlist is created, its second chunk fails. After a reload the copies show as Keep.
    log = _stub_writes(monkeypatch, fail_on={2})
    first = {"sourcePlaylistId": "src", "copies": [{"trackUri": u, "targetPlaylistId": "T"} for u in _track_uris(18, "c")],
             "newPlaylists": [{"name": "k-pop", "trackUris": _track_uris(150)}]}
    _post_apply(first)
    retry = {"sourcePlaylistId": "src", "newPlaylists": [{"name": " k-pop ", "trackUris": _track_uris(150)}]}
    r = _post_apply(retry).json()
    assert log["creates"] == 1
    assert [(p, len(u)) for p, u in log["adds"][3:]] == [("new1", 50)]  # only what had not landed
    assert r["createdPlaylists"][0]["playlistId"] == "new1" and not r["errors"]
    # It is full now: a later same-name create makes a new playlist again.
    _post_apply({"sourcePlaylistId": "src", "newPlaylists": [{"name": "k-pop", "trackUris": _track_uris(3, "q")}]})
    assert log["creates"] == 2


def test_sift_apply_reclaimed_playlist_skips_landed_tracks_not_a_count(monkeypatch, clean_apply_memory) -> None:
    # A re-sift can reorder the list: the retry must add exactly the tracks that did not land.
    log = _stub_writes(monkeypatch, fail_on={1})
    uris = _track_uris(150)
    _post_apply({"sourcePlaylistId": "src", "newPlaylists": [{"name": "k-pop", "trackUris": uris}]})
    _post_apply({"sourcePlaylistId": "src", "copies": [], "newPlaylists": [{"name": "k-pop", "trackUris": uris[::-1] + _track_uris(2, "x")}]})
    assert log["creates"] == 1
    added = [u for p, chunk in log["adds"][2:] for u in chunk]
    assert sorted(added) == sorted(uris[100:] + _track_uris(2, "x"))


def test_sift_apply_landed_tracks_are_never_resent_after_a_second_failure(monkeypatch, clean_apply_memory) -> None:
    log = _stub_writes(monkeypatch, fail_on={1, 2})
    uris = _track_uris(150)
    _post_apply({"sourcePlaylistId": "src", "newPlaylists": [{"name": "k-pop", "trackUris": uris}]})  # 100 land, then fails
    changed = {"sourcePlaylistId": "src", "newPlaylists": [{"name": "k-pop", "trackUris": uris[::-1] + _track_uris(2, "x")}]}
    _post_apply(changed)  # reclaims by name, fails at once
    _post_apply(changed)  # the same request again
    sent = [u for n, (_, chunk) in enumerate(log["adds"]) if n not in {1, 2} for u in chunk]  # calls that succeeded
    assert len(sent) == len(set(sent))


def test_sift_apply_landed_tracks_are_not_resent_after_two_changed_lists(monkeypatch, clean_apply_memory) -> None:
    # Found by PC Claude: 100 land, a changed list fails at once, a second changed list resent the 100.
    log = _stub_writes(monkeypatch, fail_on={1, 2})
    uris = _track_uris(150)
    _post_apply({"sourcePlaylistId": "src", "newPlaylists": [{"name": "k-pop", "trackUris": uris}]})
    _post_apply({"sourcePlaylistId": "src", "newPlaylists": [{"name": "k-pop", "trackUris": uris[::-1] + _track_uris(2, "x")}]})
    _post_apply({"sourcePlaylistId": "src", "newPlaylists": [{"name": "k-pop", "trackUris": uris[::-1] + _track_uris(3, "x")}]})
    assert log["creates"] == 1
    sent = [u for n, (_, chunk) in enumerate(log["adds"]) if n not in {1, 2} for u in chunk]
    assert sorted(sent) == sorted(uris + _track_uris(3, "x"))


def test_sift_apply_landed_tracks_are_kept_per_new_playlist(monkeypatch, clean_apply_memory) -> None:
    # A track that landed in one reclaimed playlist must still go to another that also lists it.
    log = _stub_writes(monkeypatch, fail_on={1, 2})
    uris = _track_uris(150)
    nps = [{"name": "A", "trackUris": uris}, {"name": "B", "trackUris": [uris[0], *_track_uris(1, "v")]}]
    _post_apply({"sourcePlaylistId": "src", "newPlaylists": nps})
    _post_apply({"sourcePlaylistId": "src", "newPlaylists": [dict(nps[0], trackUris=uris + _track_uris(1, "x")), nps[1]]})
    to_b = [u for p, chunk in log["adds"][3:] if p == "new2" for u in chunk]
    assert sorted(to_b) == sorted([uris[0], *_track_uris(1, "v")])


def test_sift_apply_clean_apply_is_not_reused_by_a_later_same_name_create(monkeypatch, clean_apply_memory) -> None:
    log = _stub_writes(monkeypatch)
    _post_apply({"sourcePlaylistId": "src", "newPlaylists": [{"name": "N", "trackUris": _track_uris(5)}]})
    _post_apply({"sourcePlaylistId": "src", "newPlaylists": [{"name": "N", "trackUris": _track_uris(5, "z")}]})
    assert log["creates"] == 2


def test_sift_apply_two_same_name_new_playlists_map_to_two_remembered_ids(monkeypatch, clean_apply_memory) -> None:
    log = _stub_writes(monkeypatch, fail_on={0, 1})
    nps = [{"name": "N", "trackUris": _track_uris(3)}, {"name": "N", "trackUris": _track_uris(3, "z")}]
    _post_apply({"sourcePlaylistId": "src", "newPlaylists": nps})
    retry = [dict(nps[0], trackUris=_track_uris(4)), dict(nps[1], trackUris=_track_uris(4, "z"))]
    r = _post_apply({"sourcePlaylistId": "src", "newPlaylists": retry}).json()
    assert log["creates"] == 2
    assert sorted(p for p, _ in log["adds"][2:]) == ["new1", "new2"]
    assert sorted(c["playlistId"] for c in r["createdPlaylists"]) == ["new1", "new2"]


def test_sift_apply_never_fills_the_source_playlist_through_existing_playlist_id(monkeypatch) -> None:
    # A stale id kept by the page (a failed new playlist, later sifted as the source) must not
    # make Apply copy the source's own tracks into itself.
    monkeypatch.setattr(
        sifter_route,
        "add_items_to_playlist_for_session",
        _fail_if_called("add_items_to_playlist_for_session"),
    )
    body = client.post(
        "/api/sift/apply",
        cookies=SESSION_COOKIE,
        json={
            "sourcePlaylistId": "src-self",
            "newPlaylists": [
                {"name": "n", "trackUris": ["spotify:track:a"], "existingPlaylistId": "src-self"}
            ],
        },
    ).json()

    assert body["createdPlaylists"] == []
    assert body["errors"][0]["name"] == "n"


def test_sift_apply_changed_retry_with_the_pages_id_does_not_resend_landed_tracks(monkeypatch, clean_apply_memory) -> None:
    # No reload: the page still holds the playlist id, and the user unticks another row before trying again.
    log = _stub_writes(monkeypatch, fail_on={2})
    uris = _track_uris(150)
    _post_apply({"sourcePlaylistId": "src", "copies": [{"trackUri": "spotify:track:c", "targetPlaylistId": "T"}],
                 "newPlaylists": [{"name": "k-pop", "trackUris": uris}]})  # 100 land in new1, then it fails
    _post_apply({"sourcePlaylistId": "src", "newPlaylists": [{"name": "k-pop", "trackUris": uris, "existingPlaylistId": "new1"}]})
    assert log["creates"] == 1
    assert [(p, u) for p, u in log["adds"][3:]] == [("new1", uris[100:])]


def test_sift_apply_exclusion_does_not_forget_a_half_filled_playlist(monkeypatch, clean_apply_memory) -> None:
    log = _stub_writes(monkeypatch, fail_on={1})
    uris = _track_uris(150)
    new = [{"name": "k-pop", "trackUris": uris}]
    _post_apply({"sourcePlaylistId": "src", "newPlaylists": new})
    _post_apply({"sourcePlaylistId": "src", "newPlaylists": new, "excludedPlaylistIds": ["new1"]})  # skipped
    _post_apply({"sourcePlaylistId": "src", "newPlaylists": new, "excludedPlaylistIds": ["other"]})
    assert log["creates"] == 1
    assert [(p, u) for p, u in log["adds"][2:]] == [("new1", uris[100:])]


def test_sift_apply_does_not_reclaim_the_playlist_being_sifted(monkeypatch, clean_apply_memory) -> None:
    log = _stub_writes(monkeypatch, fail_on={0})
    _post_apply({"sourcePlaylistId": "src", "newPlaylists": [{"name": "k-pop", "trackUris": _track_uris(3)}]})
    r = _post_apply({"sourcePlaylistId": "new1", "newPlaylists": [{"name": "k-pop", "trackUris": _track_uris(3)}]}).json()
    assert [p for p, _ in log["adds"][1:]] == ["new2"] and not r["errors"]

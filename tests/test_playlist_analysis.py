import app.services.playlist_analysis as playlist_analysis
from app.services.playlist_analysis import (
    build_playlist_analysis,
    fetch_all_playlist_items,
    normalize_track,
    track_tokens,
)


def _track_item(**overrides) -> dict:
    track = {
        "uri": "spotify:track:abc",
        "name": "Song A",
        "type": "track",
        "artists": [{"id": "artist-1", "name": "Artist One"}],
        "album": {"id": "album-1", "name": "Album One", "release_date": "1994-06-01"},
        "popularity": 70,
        "duration_ms": 200_000,
        "explicit": True,
    }
    track.update(overrides)
    return {"track": track}


def test_normalize_track_full_profile() -> None:
    profile = normalize_track(_track_item())

    assert profile is not None
    assert profile["uri"] == "spotify:track:abc"
    assert profile["artist_names"] == ["Artist One"]
    assert profile["artist_ids"] == ["artist-1"]
    assert profile["album_name"] == "Album One"
    assert profile["release_year"] == 1994
    assert profile["decade"] == "1990s"
    assert profile["popularity_bucket"] == "high"
    assert profile["duration_bucket"] == "medium"
    assert profile["explicit"] is True
    assert profile["is_local"] is False


def test_normalize_track_handles_missing_fields() -> None:
    profile = normalize_track({"track": {"uri": "spotify:track:min"}})

    assert profile is not None
    assert profile["name"] == "Unknown track"
    assert profile["artist_names"] == []
    assert profile["album_name"] == ""
    assert profile["release_year"] is None
    assert profile["decade"] is None
    assert profile["popularity_bucket"] is None
    assert profile["duration_bucket"] is None
    assert profile["explicit"] is False


def test_normalize_track_rejects_unusable_items() -> None:
    assert normalize_track(None) is None
    assert normalize_track({}) is None
    assert normalize_track({"track": None}) is None
    assert normalize_track({"track": {"name": "No URI"}}) is None
    assert (
        normalize_track({"track": {"uri": "spotify:episode:x", "type": "episode"}})
        is None
    )


def test_normalize_track_marks_local_tracks() -> None:
    profile = normalize_track(
        {"is_local": True, "track": {"uri": "spotify:local:x", "name": "Local"}}
    )

    assert profile is not None
    assert profile["is_local"] is True


def test_track_tokens_include_expected_tokens_and_weights() -> None:
    profile = normalize_track(_track_item())
    profile["genres"] = ["indie rock"]
    profile["tags"] = ["dream pop"]

    tokens = track_tokens(profile)

    assert tokens["artist:artist one"] == 3.0
    assert tokens["album:album one"] == 1.0
    assert tokens["genre:indie rock"] == 2.0
    assert tokens["tag:dream pop"] == 2.0
    assert tokens["decade:1990s"] == 1.0
    assert tokens["popularity:high"] == 0.5
    assert tokens["duration:medium"] == 0.5
    assert tokens["explicit:true"] == 0.25


def test_track_tokens_for_sparse_profile() -> None:
    profile = normalize_track({"track": {"uri": "spotify:track:min"}})

    assert track_tokens(profile) == {}


def test_fetch_all_playlist_items_paginates(monkeypatch) -> None:
    pages = {
        0: {
            "items": [
                {"track": {"uri": f"spotify:track:{index}"}} for index in range(50)
            ],
            "total": 60,
        },
        50: {
            "items": [
                {"track": {"uri": f"spotify:track:{index}"}} for index in range(50, 60)
            ],
            "total": 60,
        },
    }

    def fake_get_playlist_items_for_session(session_id, playlist_id, limit, offset):
        assert limit == 50
        return pages[offset]

    monkeypatch.setattr(
        playlist_analysis,
        "get_playlist_items_for_session",
        fake_get_playlist_items_for_session,
    )

    items = fetch_all_playlist_items("session-123", "playlist-123")

    assert len(items) == 60


def test_build_playlist_analysis_shape_without_lastfm(monkeypatch, tmp_path) -> None:
    monkeypatch.setenv("SIFTER_CACHE_DB", str(tmp_path / "cache.db"))
    monkeypatch.delenv("LASTFM_API_KEY", raising=False)
    monkeypatch.setattr(
        playlist_analysis,
        "get_playlist_for_session",
        lambda session_id, playlist_id: {"id": playlist_id, "name": "Road Trip"},
    )
    monkeypatch.setattr(
        playlist_analysis,
        "get_playlist_items_for_session",
        lambda session_id, playlist_id, limit, offset: {
            "items": [
                _track_item(),
                _track_item(uri="spotify:track:def", name="Song B"),
            ],
            "total": 2,
        },
    )
    monkeypatch.setattr(
        playlist_analysis,
        "get_artists_for_session",
        lambda session_id, artist_ids: [{"id": "artist-1", "genres": ["Indie Rock"]}],
    )

    analysis = build_playlist_analysis("session-123", "playlist-123")

    assert analysis["playlistId"] == "playlist-123"
    assert analysis["playlistName"] == "Road Trip"
    assert analysis["trackCount"] == 2
    assert analysis["dominantArtists"] == [{"name": "Artist One", "count": 2}]
    assert analysis["dominantGenres"] == [{"name": "indie rock", "count": 2}]
    assert analysis["dominantTags"] == []
    assert len(analysis["tracks"]) == 2
    assert analysis["tracks"][0]["genres"] == ["indie rock"]
    assert analysis["enrichment"] == {
        "lastFmEnabled": False,
        "cacheHits": 0,
        "requestsMade": 0,
        "failures": 0,
    }


def test_fetch_all_playlist_items_reads_a_long_playlist_to_the_end(monkeypatch) -> None:
    import app.services.playlist_analysis as pa

    total = 1230
    calls: list[int] = []

    def fake_page(session_id, playlist_id, limit, offset):
        calls.append(offset)
        return {"items": [{"n": i} for i in range(offset, min(offset + limit, total))], "total": total}

    monkeypatch.setattr(pa, "get_playlist_items_for_session", fake_page)

    assert len(pa.fetch_all_playlist_items("s", "p", max_items=None)) == total
    assert len(calls) == 25
    # Comparison playlists stay capped to bound the cost of a sift.
    assert len(pa.fetch_all_playlist_items("s", "p")) == pa.MAX_ITEMS_PER_PLAYLIST

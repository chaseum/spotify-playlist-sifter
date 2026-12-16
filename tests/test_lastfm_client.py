from http.client import IncompleteRead

import pytest

import app.services.feature_store as feature_store
import app.services.lastfm_client as lastfm_client
import app.services.spotify_oauth as spotify_oauth
from app.services.lastfm_client import (
    LastFmError,
    LastFmStats,
    get_track_tags_cached,
    is_lastfm_enabled,
)


@pytest.fixture(autouse=True)
def isolated_cache(monkeypatch, tmp_path):
    monkeypatch.setenv("SIFTER_CACHE_DB", str(tmp_path / "cache.db"))


def test_is_lastfm_enabled_without_key(monkeypatch) -> None:
    monkeypatch.delenv("LASTFM_API_KEY", raising=False)

    assert is_lastfm_enabled() is False


def test_is_lastfm_enabled_with_key(monkeypatch) -> None:
    monkeypatch.setenv("LASTFM_API_KEY", "key-123")

    assert is_lastfm_enabled() is True


def test_disabled_stats_return_no_tags_and_make_no_requests(monkeypatch) -> None:
    def fail_fetch(*args, **kwargs):
        raise AssertionError("fetch_track_tags must not be called when disabled")

    monkeypatch.setattr(lastfm_client, "fetch_track_tags", fail_fetch)
    stats = LastFmStats(enabled=False)

    assert get_track_tags_cached("Artist", "Song", stats) == []
    assert stats.requests_made == 0


def test_successful_fetch_is_cached(monkeypatch) -> None:
    calls = {"count": 0}

    def fake_fetch(api_key, artist_name, track_name):
        calls["count"] += 1
        return ["indie", "dream pop"]

    monkeypatch.setattr(lastfm_client, "fetch_track_tags", fake_fetch)
    stats = LastFmStats(enabled=True)

    first = get_track_tags_cached("Artist", "Song", stats)
    second = get_track_tags_cached("Artist", "Song", stats)

    assert first == ["indie", "dream pop"]
    assert second == ["indie", "dream pop"]
    assert calls["count"] == 1
    assert stats.requests_made == 1
    assert stats.cache_hits == 1
    assert stats.failures == 0


def test_failed_fetch_returns_empty_and_counts_failure(monkeypatch) -> None:
    def fake_fetch(api_key, artist_name, track_name):
        raise LastFmError("Last.fm unavailable")

    monkeypatch.setattr(lastfm_client, "fetch_track_tags", fake_fetch)
    stats = LastFmStats(enabled=True)

    assert get_track_tags_cached("Artist", "Song", stats) == []
    assert stats.failures == 1
    assert stats.requests_made == 1


def test_request_budget_stops_network_calls(monkeypatch) -> None:
    def fail_fetch(*args, **kwargs):
        raise AssertionError("fetch_track_tags must not be called past the budget")

    monkeypatch.setattr(lastfm_client, "fetch_track_tags", fail_fetch)
    stats = LastFmStats(enabled=True)

    assert get_track_tags_cached("Artist", "Song", stats, request_budget=0) == []
    assert stats.requests_made == 0


def test_extract_tag_names_filters_low_counts() -> None:
    payload = {
        "toptags": {
            "tag": [
                {"name": "Shoegaze", "count": 100},
                {"name": "rare tag", "count": 2},
                {"name": "Dream Pop", "count": 55},
            ]
        }
    }

    assert lastfm_client._extract_tag_names(payload) == ["shoegaze", "dream pop"]


def test_extract_tag_names_handles_missing_payload() -> None:
    assert lastfm_client._extract_tag_names({}) == []
    assert lastfm_client._extract_tag_names({"toptags": {}}) == []


def test_batch_dedupes_fetches_once_and_aligns_results(monkeypatch) -> None:
    calls: list[str] = []

    def fake_fetch(api_key, artist_name, track_name):
        calls.append(track_name)
        if track_name == "Bad":
            raise LastFmError("down")
        return [track_name.lower()]

    monkeypatch.setattr(lastfm_client, "fetch_track_tags", fake_fetch)
    stats = LastFmStats(enabled=True)

    lookups = [("A", "Song"), ("A", "Bad"), ("a", "song"), ("B", "Other")]
    assert lastfm_client.get_tracks_tags_cached(lookups, stats) == [
        ["song"], [], ["song"], ["other"],
    ]
    assert sorted(calls) == ["Bad", "Other", "Song"]
    assert (stats.requests_made, stats.failures) == (3, 1)

    # Successes are cached; the failure is retried next run.
    calls.clear()
    lastfm_client.get_tracks_tags_cached(lookups, stats)
    assert calls == ["Bad"]


def test_batch_budget_limits_unique_misses(monkeypatch) -> None:
    monkeypatch.setattr(lastfm_client, "fetch_track_tags", lambda *a: ["x"])
    stats = LastFmStats(enabled=True)

    out = lastfm_client.get_tracks_tags_cached(
        [("A", "1"), ("A", "2"), ("A", "3")], stats, request_budget=2
    )

    assert out == [["x"], ["x"], []]
    assert stats.requests_made == 2


def test_untagged_track_falls_back_to_artist_tags_within_budget(monkeypatch):
    from app.services import lastfm_client, playlist_analysis

    calls = []

    def fake_fetch(_key, artist, track):
        calls.append((artist, track))
        return [] if track else ["shoegaze"]

    monkeypatch.setattr(lastfm_client, "fetch_track_tags", fake_fetch)
    monkeypatch.setattr(lastfm_client, "get_cached_many", lambda *_: {})
    monkeypatch.setattr(lastfm_client, "set_cached_many", lambda *_: None)

    def profiles():
        return [
            {"artist_ids": [], "artist_names": ["Band"], "name": n, "track_id": n}
            for n in ("one", "two")
        ]

    tracks = profiles()
    stats = lastfm_client.LastFmStats(enabled=True)
    playlist_analysis.enrich_profiles("s", tracks, stats, genres_by_artist_id={})
    assert [p["tags"] for p in tracks] == [["shoegaze"], ["shoegaze"]]
    assert calls.count(("Band", "")) == 1  # one artist lookup for both tracks

    # budget spent on track lookups: no artist fallback
    monkeypatch.setattr(playlist_analysis, "LASTFM_REQUEST_BUDGET", 2)
    calls.clear()
    tracks = profiles()
    playlist_analysis.enrich_profiles(
        "s", tracks, lastfm_client.LastFmStats(enabled=True), genres_by_artist_id={}
    )
    assert [p["tags"] for p in tracks] == [[], []]
    assert ("Band", "") not in calls


@pytest.mark.parametrize("error", [TimeoutError(), IncompleteRead(b"")])
@pytest.mark.parametrize(
    "call, expected",
    [
        (lambda: lastfm_client._lastfm_request_json({}), lastfm_client.LastFmError),
        (lambda: feature_store._musicbrainz_request_json("/x"), feature_store._MusicBrainzLookupError),
        (
            lambda: spotify_oauth.exchange_code_for_tokens(
                token_url="https://example.test", client_id="c", code="c", redirect_uri="r", code_verifier="v"
            ),
            ValueError,
        ),
    ],
)
def test_a_reply_cut_off_mid_read_is_reported_as_unavailable(monkeypatch, error, call, expected):
    class CutReply:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def read(self):
            raise error

    for module in (lastfm_client, feature_store, spotify_oauth):
        monkeypatch.setattr(module, "urlopen", lambda *args, **kwargs: CutReply())
    monkeypatch.setattr(feature_store, "_throttle_musicbrainz_requests", lambda: None)
    monkeypatch.setenv("MUSICBRAINZ_USER_AGENT", "test")
    with pytest.raises(expected, match="unavailable"):
        call()

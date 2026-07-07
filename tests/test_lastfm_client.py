import pytest

import app.services.lastfm_client as lastfm_client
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

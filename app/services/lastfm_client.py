import json
from dataclasses import dataclass
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

from app.core.config import _read_config_value
from app.services.metadata_cache import get_cached_json, set_cached_json

LASTFM_API_BASE_URL = "https://ws.audioscrobbler.com/2.0/"
TAGS_CACHE_NAMESPACE = "lastfm_track_tags"
TAGS_TTL_SECONDS = 30 * 24 * 60 * 60
MAX_TAGS_PER_TRACK = 5
MIN_TAG_COUNT = 10


@dataclass
class LastFmStats:
    enabled: bool
    cache_hits: int = 0
    requests_made: int = 0
    failures: int = 0

    def as_dict(self) -> dict:
        return {
            "lastFmEnabled": self.enabled,
            "cacheHits": self.cache_hits,
            "requestsMade": self.requests_made,
            "failures": self.failures,
        }


class LastFmError(Exception):
    pass


def lastfm_api_key() -> str:
    return _read_config_value("LASTFM_API_KEY")


def is_lastfm_enabled() -> bool:
    return bool(lastfm_api_key())


def _lastfm_request_json(params: dict[str, str]) -> dict:
    query = urlencode({**params, "format": "json"})
    request = Request(f"{LASTFM_API_BASE_URL}?{query}", method="GET")

    try:
        with urlopen(request, timeout=10) as response:
            body = response.read().decode("utf-8")
    except HTTPError as exc:
        raise LastFmError(f"Last.fm request failed with status {exc.code}") from exc
    except URLError as exc:
        raise LastFmError("Last.fm unavailable") from exc

    try:
        payload = json.loads(body)
    except json.JSONDecodeError as exc:
        raise LastFmError("Last.fm returned invalid JSON") from exc

    if not isinstance(payload, dict):
        raise LastFmError("Last.fm returned an invalid payload")
    if payload.get("error"):
        raise LastFmError(f"Last.fm error: {payload.get('message', 'unknown')}")

    return payload


def _extract_tag_names(payload: dict) -> list[str]:
    toptags = payload.get("toptags")
    if not isinstance(toptags, dict):
        return []

    raw_tags = toptags.get("tag")
    if isinstance(raw_tags, dict):
        raw_tags = [raw_tags]
    if not isinstance(raw_tags, list):
        return []

    tags: list[str] = []
    for item in raw_tags:
        if not isinstance(item, dict):
            continue
        name = item.get("name")
        if not isinstance(name, str) or not name.strip():
            continue
        try:
            count = int(item.get("count", 0))
        except (TypeError, ValueError):
            count = 0
        if count < MIN_TAG_COUNT:
            continue
        tags.append(name.strip().casefold())
        if len(tags) >= MAX_TAGS_PER_TRACK:
            break

    return tags


def fetch_track_tags(api_key: str, artist_name: str, track_name: str) -> list[str]:
    payload = _lastfm_request_json(
        {
            "method": "track.gettoptags",
            "api_key": api_key,
            "artist": artist_name,
            "track": track_name,
            "autocorrect": "1",
        }
    )
    return _extract_tag_names(payload)


def get_track_tags_cached(
    artist_name: str,
    track_name: str,
    stats: LastFmStats,
    request_budget: int | None = None,
) -> list[str]:
    """Return Last.fm tags for a track, using the local cache before the network.

    When the per-run request budget is exhausted, only cached results are used.
    """
    safe_artist = artist_name.strip()
    safe_track = track_name.strip()
    if not stats.enabled or not safe_artist or not safe_track:
        return []

    cache_key = f"{safe_artist.casefold()}|{safe_track.casefold()}"
    cached = get_cached_json(TAGS_CACHE_NAMESPACE, cache_key)
    if isinstance(cached, list):
        stats.cache_hits += 1
        return [tag for tag in cached if isinstance(tag, str)]

    if request_budget is not None and stats.requests_made >= request_budget:
        return []

    stats.requests_made += 1
    try:
        tags = fetch_track_tags(lastfm_api_key(), safe_artist, safe_track)
    except LastFmError:
        stats.failures += 1
        return []

    set_cached_json(TAGS_CACHE_NAMESPACE, cache_key, tags, TAGS_TTL_SECONDS)
    return tags

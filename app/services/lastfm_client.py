import json
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from http.client import HTTPException
from urllib.error import HTTPError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

from app.core.config import _read_config_value
from app.services.metadata_cache import get_cached_json, get_cached_many, set_cached_json, set_cached_many

LASTFM_API_BASE_URL = "https://ws.audioscrobbler.com/2.0/"
TAGS_CACHE_NAMESPACE = "lastfm_track_tags"
TAGS_TTL_SECONDS = 30 * 24 * 60 * 60
MAX_TAGS_PER_TRACK = 5
MIN_TAG_COUNT = 10
LASTFM_MAX_WORKERS = 3  # Last.fm asks for ~5 req/s; failures drop tags, so stay conservative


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
    except (OSError, HTTPException) as exc:  # URLError, plus a timeout or cut connection mid-reply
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
    """An empty track_name asks for the artist's tags instead."""
    params = {
        "method": "track.gettoptags" if track_name else "artist.gettoptags",
        "api_key": api_key,
        "artist": artist_name,
        "autocorrect": "1",
    }
    if track_name:
        params["track"] = track_name
    return _extract_tag_names(_lastfm_request_json(params))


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


def _tag_cache_key(artist_name: str, track_name: str) -> str:
    return f"{artist_name.strip().casefold()}|{track_name.strip().casefold()}"


def get_tracks_tags_cached(
    lookups: list[tuple[str, str]],
    stats: LastFmStats,
    request_budget: int | None = None,
) -> list[list[str]]:
    """Batch form of get_track_tags_cached: one cache read, concurrent misses, one write.

    Results align with `lookups`. Duplicate tracks are fetched once; the budget
    applies to unique misses in first-seen order, as in the sequential version.
    """
    results: list[list[str]] = [[] for _ in lookups]
    if not stats.enabled:
        return results

    keys = [_tag_cache_key(a, t) if a.strip() else None for a, t in lookups]
    cached = get_cached_many(TAGS_CACHE_NAMESPACE, [k for k in keys if k])
    tags_by_key = {
        k: [t for t in v if isinstance(t, str)] for k, v in cached.items() if isinstance(v, list)
    }

    misses: dict[str, tuple[str, str]] = {}
    for key, (artist, track) in zip(keys, lookups):
        if key and key not in tags_by_key:
            misses.setdefault(key, (artist.strip(), track.strip()))
    if request_budget is not None:
        room = max(0, request_budget - stats.requests_made)
        misses = dict(list(misses.items())[:room])

    def fetch(pair: tuple[str, str]) -> list[str] | None:
        try:
            return fetch_track_tags(lastfm_api_key(), *pair)
        except LastFmError:
            return None

    if misses:
        with ThreadPoolExecutor(max_workers=LASTFM_MAX_WORKERS) as pool:
            fetched = list(pool.map(fetch, misses.values()))
        stats.requests_made += len(misses)
        stats.failures += fetched.count(None)
        new_tags = {k: v for k, v in zip(misses, fetched) if v is not None}
        set_cached_many(TAGS_CACHE_NAMESPACE, new_tags, TAGS_TTL_SECONDS)
        tags_by_key.update(new_tags)

    for i, key in enumerate(keys):
        if key in tags_by_key:
            results[i] = tags_by_key[key]
    stats.cache_hits += sum(1 for k in keys if k in cached)
    return results

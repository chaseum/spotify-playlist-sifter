from collections import Counter
from typing import Any

from app.services.audio_features import get_audio_features
from app.services.lastfm_client import (
    LastFmStats,
    get_tracks_tags_cached,
    is_lastfm_enabled,
)
from app.services.metadata_cache import get_cached_many, set_cached_many
from app.services.spotify_client import (
    SpotifyClientError,
    get_artists_for_session,
    get_my_playlists_for_session,
    get_playlist_for_session,
    get_playlist_items_for_session,
)

PLAYLIST_ITEMS_PAGE_LIMIT = 50
PLAYLISTS_PAGE_LIMIT = 10
MAX_ITEMS_PER_PLAYLIST = 500
MAX_PLAYLIST_PAGES = 100  # x PLAYLISTS_PAGE_LIMIT; must cover sifter.ALL_PLAYLISTS_LIMIT
ARTIST_GENRES_CACHE_NAMESPACE = "spotify_artist_genres"
ARTIST_GENRES_TTL_SECONDS = 7 * 24 * 60 * 60
LASTFM_REQUEST_BUDGET = 250
DOMINANT_LIMIT = 5

TOKEN_WEIGHT_ARTIST = 3.0
TOKEN_WEIGHT_GENRE = 2.0
TOKEN_WEIGHT_TAG = 2.0
TOKEN_WEIGHT_ALBUM = 1.0
TOKEN_WEIGHT_DECADE = 1.0
TOKEN_WEIGHT_BUCKET = 0.5
TOKEN_WEIGHT_FLAG = 0.25


def _clean_text(value: Any) -> str:
    if not isinstance(value, str):
        return ""
    return value.strip()


def _release_year(album: dict[str, Any]) -> int | None:
    release_date = _clean_text(album.get("release_date"))
    if len(release_date) < 4 or not release_date[:4].isdigit():
        return None
    year = int(release_date[:4])
    if year < 1000:
        return None
    return year


def _decade_label(year: int | None) -> str | None:
    if year is None:
        return None
    return f"{(year // 10) * 10}s"


def _popularity_bucket(popularity: Any) -> str | None:
    if not isinstance(popularity, int):
        return None
    if popularity < 34:
        return "low"
    if popularity < 67:
        return "medium"
    return "high"


def _duration_bucket(duration_ms: Any) -> str | None:
    if not isinstance(duration_ms, int) or duration_ms <= 0:
        return None
    if duration_ms < 180_000:
        return "short"
    if duration_ms < 300_000:
        return "medium"
    return "long"


def _spotify_track_id(uri: str) -> str:
    parts = uri.split(":")
    return parts[2] if len(parts) == 3 and parts[1] == "track" else ""


def normalize_track(playlist_item: dict[str, Any]) -> dict[str, Any] | None:
    """Turn a Spotify playlist item into a flat metadata profile, or None if unusable."""
    if not isinstance(playlist_item, dict):
        return None

    # Feb 2026: the field is "item"; "track" is the deprecated spelling.
    track = playlist_item.get("item")
    if not isinstance(track, dict):
        track = playlist_item.get("track")
    if not isinstance(track, dict):
        return None
    if _clean_text(track.get("type")) not in ("", "track"):
        return None

    uri = _clean_text(track.get("uri"))
    if not uri:
        return None

    artists = track.get("artists") if isinstance(track.get("artists"), list) else []
    artist_names: list[str] = []
    artist_ids: list[str] = []
    for artist in artists:
        if not isinstance(artist, dict):
            continue
        name = _clean_text(artist.get("name"))
        if name:
            artist_names.append(name)
        artist_id = _clean_text(artist.get("id"))
        if artist_id:
            artist_ids.append(artist_id)

    album = track.get("album") if isinstance(track.get("album"), dict) else {}
    release_year = _release_year(album)
    is_local = bool(playlist_item.get("is_local")) or bool(track.get("is_local"))

    return {
        "uri": uri,
        "name": _clean_text(track.get("name")) or "Unknown track",
        "artist_names": artist_names,
        "artist_ids": artist_ids,
        "album_name": _clean_text(album.get("name")),
        "release_year": release_year,
        "decade": _decade_label(release_year),
        "popularity_bucket": _popularity_bucket(track.get("popularity")),
        "duration_bucket": _duration_bucket(track.get("duration_ms")),
        "explicit": bool(track.get("explicit")),
        "is_local": is_local,
        "track_id": "" if is_local else _spotify_track_id(uri),
        "isrc": _clean_text((track.get("external_ids") or {}).get("isrc"))
        if isinstance(track.get("external_ids"), dict)
        else "",
        "genres": [],
        "tags": [],
        "audio": {},
    }


def track_tokens(profile: dict[str, Any]) -> dict[str, float]:
    """Convert a track profile (with genres/tags filled in) into weighted tokens."""
    tokens: dict[str, float] = {}

    for artist_name in profile.get("artist_names", []):
        tokens[f"artist:{artist_name.casefold()}"] = TOKEN_WEIGHT_ARTIST

    album_name = profile.get("album_name") or ""
    if album_name:
        tokens[f"album:{album_name.casefold()}"] = TOKEN_WEIGHT_ALBUM

    for genre in profile.get("genres", []):
        tokens[f"genre:{genre.casefold()}"] = TOKEN_WEIGHT_GENRE

    for tag in profile.get("tags", []):
        tokens[f"tag:{tag.casefold()}"] = TOKEN_WEIGHT_TAG

    if profile.get("decade"):
        tokens[f"decade:{profile['decade']}"] = TOKEN_WEIGHT_DECADE
    if profile.get("popularity_bucket"):
        tokens[f"popularity:{profile['popularity_bucket']}"] = TOKEN_WEIGHT_BUCKET
    if profile.get("duration_bucket"):
        tokens[f"duration:{profile['duration_bucket']}"] = TOKEN_WEIGHT_BUCKET
    if profile.get("explicit"):
        tokens["explicit:true"] = TOKEN_WEIGHT_FLAG
    if profile.get("is_local"):
        tokens["local:true"] = TOKEN_WEIGHT_FLAG

    return tokens


def fetch_all_playlist_items(
    session_id: str, playlist_id: str, max_items: int | None = MAX_ITEMS_PER_PLAYLIST
) -> list[dict[str, Any]]:
    """max_items=None reads to the end (the sift source); the default bounds comparison cost."""
    items: list[dict[str, Any]] = []
    offset = 0
    while max_items is None or len(items) < max_items:
        payload = get_playlist_items_for_session(
            session_id=session_id,
            playlist_id=playlist_id,
            limit=PLAYLIST_ITEMS_PAGE_LIMIT,
            offset=offset,
        )
        page_items = payload.get("items")
        if not isinstance(page_items, list) or not page_items:
            break
        items.extend(item for item in page_items if isinstance(item, dict))
        offset += len(page_items)
        total = payload.get("total")
        if isinstance(total, int) and offset >= total:
            break
    return items


def fetch_my_playlists(session_id: str, max_playlists: int) -> list[dict[str, Any]]:
    playlists: list[dict[str, Any]] = []
    offset = 0
    for _ in range(MAX_PLAYLIST_PAGES):
        if len(playlists) >= max_playlists:
            break
        payload = get_my_playlists_for_session(
            session_id=session_id,
            limit=PLAYLISTS_PAGE_LIMIT,
            offset=offset,
        )
        page_items = payload.get("items")
        if not isinstance(page_items, list) or not page_items:
            break
        playlists.extend(item for item in page_items if isinstance(item, dict))
        offset += len(page_items)
        total = payload.get("total")
        if isinstance(total, int) and offset >= total:
            break
    return playlists[:max_playlists]


def fetch_genres_by_artist_id(
    session_id: str, artist_ids: list[str]
) -> dict[str, list[str]]:
    """Resolve Spotify artist genres, serving from the local cache when possible."""
    unique_ids = list(dict.fromkeys(artist_ids))
    cached = get_cached_many(ARTIST_GENRES_CACHE_NAMESPACE, unique_ids)
    genres_by_id: dict[str, list[str]] = {
        artist_id: [genre for genre in value if isinstance(genre, str)]
        for artist_id, value in cached.items()
        if isinstance(value, list)
    }
    missing_ids = [i for i in unique_ids if i not in genres_by_id]

    if not missing_ids:
        return genres_by_id

    try:
        artists = get_artists_for_session(session_id=session_id, artist_ids=missing_ids)
    except SpotifyClientError as exc:
        if exc.auth_error:
            raise
        artists = []

    fetched: dict[str, list[str]] = {}
    for artist in artists:
        artist_id = _clean_text(artist.get("id"))
        if not artist_id:
            continue
        raw_genres = artist.get("genres")
        fetched[artist_id] = [
            genre.strip().casefold()
            for genre in (raw_genres if isinstance(raw_genres, list) else [])
            if isinstance(genre, str) and genre.strip()
        ]
    set_cached_many(ARTIST_GENRES_CACHE_NAMESPACE, fetched, ARTIST_GENRES_TTL_SECONDS)
    genres_by_id.update(fetched)

    return genres_by_id


def enrich_profiles(
    session_id: str,
    profiles: list[dict[str, Any]],
    stats: LastFmStats,
    include_lastfm: bool = True,
    genres_by_artist_id: dict[str, list[str]] | None = None,
    include_audio: bool = False,
) -> None:
    """Fill in genres (Spotify), tags (Last.fm) and audio features on each profile in place.

    Audio is budgeted in list order, so callers put the track they care about first."""
    if genres_by_artist_id is None:
        all_artist_ids = [
            artist_id for profile in profiles for artist_id in profile["artist_ids"]
        ]
        genres_by_artist_id = fetch_genres_by_artist_id(session_id, all_artist_ids)

    if include_audio:
        audio_by_id = get_audio_features(
            [(profile["track_id"], profile["isrc"]) for profile in profiles if profile["track_id"]]
        )
        for profile in profiles:
            profile["audio"] = audio_by_id.get(profile["track_id"], {})

    tag_lookups = [
        (profile["artist_names"][0], profile["name"])
        if include_lastfm and stats.enabled and profile["artist_names"]
        else None
        for profile in profiles
    ]
    tags_by_lookup = get_tracks_tags_cached(
        [lookup for lookup in tag_lookups if lookup], stats, LASTFM_REQUEST_BUDGET
    )

    # Obscure tracks often have no tags of their own; the artist's tags still place them.
    # Runs after the track lookups, so it only spends what is left of the budget.
    wanted = [lookup for lookup in tag_lookups if lookup]
    untagged = [i for i, tags in enumerate(tags_by_lookup) if not tags]
    artist_tags = get_tracks_tags_cached(
        [(wanted[i][0], "") for i in untagged], stats, LASTFM_REQUEST_BUDGET
    )
    for i, tags in zip(untagged, artist_tags):
        tags_by_lookup[i] = tags

    tags_iter = iter(tags_by_lookup)
    for profile, lookup in zip(profiles, tag_lookups):
        genres: list[str] = []
        for artist_id in profile["artist_ids"]:
            for genre in genres_by_artist_id.get(artist_id, []):
                if genre not in genres:
                    genres.append(genre)
        profile["genres"] = genres
        if lookup:
            profile["tags"] = next(tags_iter)


def _dominant(counter: Counter) -> list[dict[str, Any]]:
    return [
        {"name": name, "count": count}
        for name, count in counter.most_common(DOMINANT_LIMIT)
    ]


def build_playlist_analysis(
    session_id: str, playlist_id: str, include_lastfm: bool = True
) -> dict[str, Any]:
    playlist = get_playlist_for_session(session_id=session_id, playlist_id=playlist_id)
    items = fetch_all_playlist_items(session_id, playlist_id)
    profiles = [
        profile for profile in (normalize_track(item) for item in items) if profile
    ]

    stats = LastFmStats(enabled=include_lastfm and is_lastfm_enabled())
    enrich_profiles(session_id, profiles, stats, include_lastfm=include_lastfm)

    artist_counts: Counter = Counter()
    album_counts: Counter = Counter()
    genre_counts: Counter = Counter()
    tag_counts: Counter = Counter()
    for profile in profiles:
        artist_counts.update(profile["artist_names"])
        if profile["album_name"]:
            album_counts.update([profile["album_name"]])
        genre_counts.update(profile["genres"])
        tag_counts.update(profile["tags"])

    return {
        "playlistId": playlist_id,
        "playlistName": _clean_text(playlist.get("name")) or "Untitled playlist",
        "trackCount": len(profiles),
        "dominantArtists": _dominant(artist_counts),
        "dominantAlbums": _dominant(album_counts),
        "dominantGenres": _dominant(genre_counts),
        "dominantTags": _dominant(tag_counts),
        "tracks": [
            {
                "uri": profile["uri"],
                "name": profile["name"],
                "artistNames": profile["artist_names"],
                "albumName": profile["album_name"],
                "releaseYear": profile["release_year"],
                "explicit": profile["explicit"],
                "isLocal": profile["is_local"],
                "genres": profile["genres"],
                "tags": profile["tags"],
            }
            for profile in profiles
        ],
        "enrichment": stats.as_dict(),
    }

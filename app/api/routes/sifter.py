import json
import queue
import threading
import time
from collections.abc import Callable
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from app.services.audio_features import start_related_artists
from app.services.lastfm_client import LastFmStats, is_lastfm_enabled
from app.services.playlist_analysis import (
    build_playlist_analysis,
    enrich_profiles,
    fetch_all_playlist_items,
    fetch_genres_by_artist_id,
    MAX_ITEMS_PER_PLAYLIST,
    fetch_my_playlists,
    normalize_track,
    track_tokens,
)
from app.services.playlist_items_cache import clears, get_items, put_items
from app.services.playlist_classifier import PlaylistTracks, classify_playlist
from app.services.spotify_client import (
    SpotifyClientError,
    add_items_to_playlist_for_session,
    create_my_playlist_for_session,
    get_current_user_for_session,
    get_playlist_for_session,
)

SESSION_COOKIE_NAME = "spotify_session_id"
ADD_ITEMS_CHUNK_SIZE = 100
FETCH_WORKERS = 4
# Excluded playlists only teach the model, but they let a song say "fits a playlist you excluded"
# instead of being offered as a new playlist. Read this many past the cap; the rest stay unread.
EXCLUDED_READS_BEYOND_CAP = 10
UNREADABLE_SOURCE_MESSAGE = (
    "Spotify only lets apps read playlists you own or collaborate on. "
    "In Spotify, add these tracks to a new playlist of your own, then sift that one."
)

router = APIRouter(tags=["sifter"])


class SiftPreviewRequest(BaseModel):
    includeLastFm: bool = True
    includeAudio: bool = True
    includeOutlierDetection: bool = True
    sortOnly: bool = False
    maxComparisonPlaylists: int = Field(default=50, ge=1, le=50)
    excludedPlaylistIds: list[str] = Field(default_factory=list)


class SiftCopyItem(BaseModel):
    trackUri: str
    targetPlaylistId: str


class SiftNewPlaylist(BaseModel):
    name: str
    trackUris: list[str]
    public: bool = False
    existingPlaylistId: str | None = None  # made by a failed first try: fill it, do not create another


class SiftApplyRequest(BaseModel):
    sourcePlaylistId: str
    copies: list[SiftCopyItem] = Field(default_factory=list)
    newPlaylists: list[SiftNewPlaylist] = Field(default_factory=list)
    excludedPlaylistIds: list[str] = Field(default_factory=list)


# ponytail: per-process memory, so it covers one worker only; use a shared store if the app scales out.
APPLY_REPLAY_SECONDS = 60
# A failed try is retried by hand, which can take much longer than a double submit.
APPLY_PARTIAL_SECONDS = 30 * 60
_apply_lock = threading.Lock()
_apply_in_flight: set[str] = set()
_apply_done: dict[str, tuple[float, dict]] = {}
# Per request, what a failed try already finished (targets, new playlists, tracks added per playlist), so a retry only does the rest.
_apply_partial: dict[str, tuple[float, dict]] = {}
EXCLUDED_MESSAGE = "This playlist is excluded, so nothing was copied to it"


def _strip(value: str | None) -> str:
    return (value or "").strip()


def _require_session_id(request: Request) -> str:
    session_id = request.cookies.get(SESSION_COOKIE_NAME)
    if not session_id:
        raise HTTPException(status_code=401, detail="Not authorized")
    return session_id


def _http_error(exc: SpotifyClientError) -> HTTPException:
    status_code = 401 if exc.auth_error else exc.status_code
    return HTTPException(status_code=status_code, detail=exc.message)


@router.get("/api/playlists/{playlist_id}/analysis")
def get_playlist_analysis(playlist_id: str, request: Request) -> dict:
    session_id = _require_session_id(request)
    try:
        return build_playlist_analysis(session_id=session_id, playlist_id=playlist_id)
    except SpotifyClientError as exc:
        raise _http_error(exc) from exc


def _load_playlist_tracks(
    session_id: str,
    playlist_id: str,
    playlist_name: str,
    stats: LastFmStats,
    include_lastfm: bool,
    genres_by_artist_id: dict[str, list[str]],
) -> PlaylistTracks:
    items = fetch_all_playlist_items(session_id, playlist_id)
    profiles = [
        profile for profile in (normalize_track(item) for item in items) if profile
    ]
    enrich_profiles(
        session_id=session_id,
        profiles=profiles,
        stats=stats,
        include_lastfm=include_lastfm,
        genres_by_artist_id=genres_by_artist_id,
    )
    return PlaylistTracks(
        playlist_id=playlist_id,
        name=playlist_name,
        tracks=[
            {"profile": profile, "tokens": track_tokens(profile)}
            for profile in profiles
        ],
    )


# Spotify pages playlists 10 at a time, so listing is one request per 10. Sifting is the costly
# part (each compared playlist is up to 10 item requests), so it keeps MAX_COMPARISON_PLAYLISTS.
ALL_PLAYLISTS_LIMIT = 1000
EVAL_FIXTURE_PATH = Path("data/eval_fixture.json")  # gitignored: personal listening data


@router.get("/api/playlists")
def list_all_playlists(request: Request) -> dict:
    """All of the user's playlists (not one page), so the UI can search them by name."""
    session_id = _require_session_id(request)
    try:
        playlists = fetch_my_playlists(session_id, max_playlists=ALL_PLAYLISTS_LIMIT)
    except SpotifyClientError as exc:
        raise _http_error(exc) from exc
    keep = ("id", "name", "owner", "items", "tracks")
    return {
        "items": [{k: p[k] for k in keep if k in p} for p in playlists],
        "truncated": len(playlists) >= ALL_PLAYLISTS_LIMIT,
    }


@router.post("/api/sift/export-eval-fixture")
def export_eval_fixture(request: Request) -> dict:
    """Write every playlist's tracks and tokens to a local file for ml/sifter_eval.py."""
    session_id = _require_session_id(request)
    try:
        playlists = fetch_my_playlists(session_id, max_playlists=ALL_PLAYLISTS_LIMIT)
        playlists = [p for p in playlists if isinstance(p.get("id"), str) and p["id"]]

        def load(playlist: dict) -> list[dict] | None:
            try:
                items = fetch_all_playlist_items(session_id, playlist["id"])
            except SpotifyClientError as exc:
                if exc.auth_error:
                    raise
                return None
            return [p for p in (normalize_track(item) for item in items) if p]

        with ThreadPoolExecutor(max_workers=FETCH_WORKERS) as pool:
            loaded = list(pool.map(load, playlists))
        readable = [(p, profiles) for p, profiles in zip(playlists, loaded) if profiles is not None]
        all_profiles = [profile for _, profiles in readable for profile in profiles]
        genres = fetch_genres_by_artist_id(
            session_id, [a for profile in all_profiles for a in profile["artist_ids"]]
        )
        enrich_profiles(
            session_id, all_profiles, LastFmStats(enabled=False), genres_by_artist_id=genres
        )
    except SpotifyClientError as exc:
        raise _http_error(exc) from exc

    fixture = [
        {
            "id": playlist["id"],
            "name": str(playlist.get("name") or "Untitled playlist"),
            "tracks": [
                {
                    "uri": profile["uri"],
                    "name": profile["name"],
                    "artists": profile["artist_names"],
                    "isrc": profile.get("isrc"),
                    "tokens": track_tokens(profile),
                }
                for profile in profiles
            ],
        }
        for playlist, profiles in readable
    ]
    EVAL_FIXTURE_PATH.parent.mkdir(parents=True, exist_ok=True)
    EVAL_FIXTURE_PATH.write_text(json.dumps(fixture), encoding="utf-8")
    return {
        "path": str(EVAL_FIXTURE_PATH),
        "playlists": len(fixture),
        "tracks": sum(len(p["tracks"]) for p in fixture),
    }


def _writable_playlists(session_id: str, playlists: list[dict]) -> list[dict]:
    """Drop followed playlists: their tracks cannot be read and nothing can be added."""
    if not any((p.get("owner") or {}).get("id") for p in playlists):
        return playlists
    me = get_current_user_for_session(session_id=session_id).get("id")
    return [
        p
        for p in playlists
        if (p.get("owner") or {}).get("id") in (None, me) or p.get("collaborative")
    ]


def _listed_total(playlist: dict) -> int | None:
    for key in ("items", "tracks"):  # Feb 2026 renamed tracks to items
        listed = playlist.get(key)
        if isinstance(listed, dict) and isinstance(listed.get("total"), int):
            return listed["total"]
    return None


def _comparison_items(session_id: str, playlist: dict) -> list[dict]:
    """Raw items of a comparison playlist; reused while its snapshot_id is unchanged."""
    playlist_id, snapshot_id = playlist["id"], playlist.get("snapshot_id")
    cached = get_items(session_id, playlist_id, snapshot_id)
    if cached is not None:
        return cached
    clears_at_start = clears()
    items = fetch_all_playlist_items(session_id, playlist_id)
    # Cache only a read that is provably whole: as many items as the list said (up to the cap).
    total = _listed_total(playlist)
    if total is not None and len(items) == min(total, MAX_ITEMS_PER_PLAYLIST):
        put_items(session_id, playlist_id, snapshot_id, items, clears_at_start)
    return items


def _build_sift_preview(
    session_id: str,
    playlist_id: str,
    payload: SiftPreviewRequest,
    report: Callable[[int, str], None] = lambda percent, message: None,
) -> dict:
    stats = LastFmStats(enabled=payload.includeLastFm and is_lastfm_enabled())

    try:
        source_playlist = get_playlist_for_session(
            session_id=session_id, playlist_id=playlist_id
        )
        report(3, "Listing your playlists")
        listed = fetch_my_playlists(session_id, max_playlists=ALL_PLAYLISTS_LIMIT)
        playlists = _writable_playlists(session_id, listed)

        candidates = [
            playlist
            for playlist in playlists
            if isinstance(playlist.get("id"), str)
            and playlist["id"]
            and playlist["id"] != playlist_id
        ]
        # Playlists that can be suggested take the slots first; excluded ones fill what is left,
        # and a few are always read so songs that fit them are not offered as a new playlist.
        excluded_ids = set(payload.excludedPlaylistIds)
        open_playlists = [p for p in candidates if p["id"] not in excluded_ids]
        skipped = open_playlists[payload.maxComparisonPlaylists :]
        excluded = [p for p in candidates if p["id"] in excluded_ids]
        open_read = open_playlists[: payload.maxComparisonPlaylists]
        excluded_reads = max(
            payload.maxComparisonPlaylists - len(open_read), EXCLUDED_READS_BEYOND_CAP
        )
        comparison_playlists = open_read + excluded[:excluded_reads]

        report(8, "Reading the selected playlist")
        try:
            source_items = fetch_all_playlist_items(
                session_id, playlist_id, max_items=None
            )
        except SpotifyClientError as exc:
            if exc.status_code == 403 and not exc.auth_error:
                raise HTTPException(status_code=403, detail=UNREADABLE_SOURCE_MESSAGE) from exc
            raise
        source_profiles = [
            profile
            for profile in (normalize_track(item) for item in source_items)
            if profile
        ]

        loaded_count = 0
        count_lock = threading.Lock()

        def load_profiles(playlist: dict) -> list[dict] | None:
            nonlocal loaded_count
            try:
                items = _comparison_items(session_id, playlist)
            except SpotifyClientError as exc:
                if exc.auth_error:
                    raise
                return None
            finally:
                with count_lock:  # held while reporting so progress never goes backwards
                    loaded_count += 1
                    report(
                        12 + 58 * loaded_count // len(comparison_playlists),
                        f"Reading comparison playlists ({loaded_count}/{len(comparison_playlists)})",
                    )
            return [p for p in (normalize_track(item) for item in items) if p]

        with ThreadPoolExecutor(max_workers=FETCH_WORKERS) as pool:
            loaded = list(pool.map(load_profiles, comparison_playlists))
        comparison_profiles: dict[str, list[dict]] = {
            playlist["id"]: profiles
            for playlist, profiles in zip(comparison_playlists, loaded)
            if profiles is not None
        }

        all_profiles = source_profiles + [
            profile for profiles in comparison_profiles.values() for profile in profiles
        ]
        related_artists = start_related_artists(all_profiles)  # runs alongside the steps below
        all_artist_ids = [
            artist_id for profile in all_profiles for artist_id in profile["artist_ids"]
        ]
        report(72, "Looking up artist genres")
        genres_by_artist_id = fetch_genres_by_artist_id(session_id, all_artist_ids)

        if payload.includeAudio:
            report(78, "Analyzing audio (Deezer previews + ReccoBeats)")
        if payload.includeLastFm and stats.enabled:
            report(88, "Fetching Last.fm tags")
        enrich_profiles(
            session_id=session_id,
            profiles=all_profiles,
            stats=stats,
            include_lastfm=payload.includeLastFm,
            genres_by_artist_id=genres_by_artist_id,
            include_audio=payload.includeAudio,
        )
    except SpotifyClientError as exc:
        raise _http_error(exc) from exc

    source = PlaylistTracks(
        playlist_id=playlist_id,
        name=str(source_playlist.get("name") or "Untitled playlist"),
        tracks=[
            {"profile": profile, "tokens": track_tokens(profile)}
            for profile in source_profiles
        ],
    )
    others = [
        PlaylistTracks(
            playlist_id=playlist["id"],
            name=str(playlist.get("name") or "Untitled playlist"),
            tracks=[
                {"profile": profile, "tokens": track_tokens(profile)}
                for profile in comparison_profiles[playlist["id"]]
            ],
        )
        for playlist in comparison_playlists
        if playlist["id"] in comparison_profiles
    ]

    report(95, "Scoring tracks")
    result = classify_playlist(
        source=source,
        others=others,
        include_outlier_detection=payload.includeOutlierDetection,
        excluded_playlist_ids=frozenset(payload.excludedPlaylistIds),
        sort_only=payload.sortOnly,
        related=related_artists(),
    )
    result["enrichment"] = stats.as_dict()
    result["comparison"] = {
        "playlistsCompared": sum(
            p["id"] in comparison_profiles and p["id"] not in excluded_ids
            for p in comparison_playlists
        ),
        "playlistsSkipped": [str(p.get("name") or "Untitled playlist") for p in skipped],
        "playlistsUnread": [
            str(p.get("name") or "Untitled playlist")
            for p in comparison_playlists
            if p["id"] not in comparison_profiles and p["id"] not in excluded_ids
        ],
        "excludedNotRead": sum(p["id"] not in comparison_profiles for p in excluded),
        "listTruncated": len(listed) >= ALL_PLAYLISTS_LIMIT,
    }
    if payload.includeLastFm and not stats.enabled:
        for suggestion in result["suggestions"]:
            suggestion["reasons"].append(
                "Last.fm enrichment unavailable, so this used Spotify metadata only."
            )
    return result


@router.post("/api/playlists/{playlist_id}/sift-preview")
def sift_preview(
    playlist_id: str, request: Request, payload: SiftPreviewRequest
) -> dict:
    session_id = _require_session_id(request)
    return _build_sift_preview(session_id, playlist_id, payload)


@router.post("/api/playlists/{playlist_id}/sift-preview/stream")
def sift_preview_stream(
    playlist_id: str, request: Request, payload: SiftPreviewRequest
) -> StreamingResponse:
    """Same work as sift-preview, as newline-delimited JSON progress events."""
    session_id = _require_session_id(request)
    events: queue.Queue[dict] = queue.Queue()

    def report(percent: int, message: str) -> None:
        events.put({"type": "progress", "percent": percent, "message": message})

    def work() -> None:
        try:
            result = _build_sift_preview(session_id, playlist_id, payload, report)
            events.put({"type": "result", "result": result})
        except HTTPException as exc:
            events.put({"type": "error", "status": exc.status_code, "detail": exc.detail})
        except Exception:  # noqa: BLE001 - the stream must always terminate
            events.put({"type": "error", "status": 500, "detail": "Sift preview failed"})

    threading.Thread(target=work, daemon=True).start()

    def stream():
        while True:
            event = events.get()
            yield json.dumps(event) + "\n"
            if event["type"] != "progress":
                return

    return StreamingResponse(stream(), media_type="application/x-ndjson")


def _chunked(values: list[str], chunk_size: int) -> list[list[str]]:
    return [
        values[start : start + chunk_size]
        for start in range(0, len(values), chunk_size)
    ]


def _clean_uris(uris: list[str]) -> list[str]:
    cleaned = [uri.strip() for uri in uris if isinstance(uri, str) and uri.strip()]
    return list(dict.fromkeys(cleaned))


def _add_in_chunks(
    session_id: str, playlist_id: str, uris: list[str], progress: dict[str, int]
) -> tuple[list[str], int, str | None, str | None, bool]:
    """Return (snapshot IDs, tracks added, error, local-file notice, signed out).

    progress[playlist_id] counts tracks an earlier try already added (chunks go in order), so they are not added again.
    """
    snapshot_ids: list[str] = []
    added = progress.get(playlist_id, 0)
    # Spotify cannot add local files, and one bad URI fails the whole batch of 100.
    local = [uri for uri in uris if uri.startswith("spotify:local:")]
    uris = [uri for uri in uris if not uri.startswith("spotify:local:")]
    skipped = (
        f"{len(local)} local file{'s were' if len(local) > 1 else ' was'} not copied. "
        "Spotify cannot add local files."
        if local
        else None
    )
    for chunk in _chunked(uris[added:], ADD_ITEMS_CHUNK_SIZE):
        try:
            response = add_items_to_playlist_for_session(
                session_id=session_id,
                playlist_id=playlist_id,
                uris=chunk,
            )
        except SpotifyClientError as exc:
            # A refused write (401) was not applied, so the failed chunk is not counted.
            message = f"{exc.message.rstrip('.')}. Copied {added} of {len(uris)} tracks."
            if exc.status_code >= 500:  # the add may have gone through before the reply was lost
                message += " Some of the others may have been added too, so check the playlist before trying again."
            return snapshot_ids, added, f"{message} {skipped}" if skipped else message, None, exc.auth_error
        added += len(chunk)
        progress[playlist_id] = added
        snapshot_id = response.get("snapshot_id")
        if isinstance(snapshot_id, str) and snapshot_id:
            snapshot_ids.append(snapshot_id)
    return snapshot_ids, added, None, skipped, False


@router.post("/api/sift/apply")
def sift_apply(request: Request, payload: SiftApplyRequest) -> dict:
    """Apply reviewed suggestions. Copies tracks only; never removes from the source."""
    session_id = _require_session_id(request)
    reused = [i for i in (_strip(p.existingPlaylistId) for p in payload.newPlaylists) if i]
    if len(reused) != len(set(reused)):
        raise HTTPException(status_code=400, detail="Two new playlists cannot share one existingPlaylistId")
    # The same request twice (two tabs, double submit) must not copy twice.
    key = f"{session_id}:{payload.model_dump_json()}"
    with _apply_lock:
        now = time.monotonic()
        for memory, ttl in ((_apply_done, APPLY_REPLAY_SECONDS), (_apply_partial, APPLY_PARTIAL_SECONDS)):
            for old in [k for k, (at, _) in memory.items() if now - at > ttl]:
                del memory[old]
        if key in _apply_done:
            return _apply_done[key][1]
        # A retry carries existingPlaylistId from the failed try, so leave it out of the key.
        bare = payload.model_copy(
            update={"newPlaylists": [p.model_copy(update={"existingPlaylistId": None}) for p in payload.newPlaylists]}
        )
        partial_key = f"{session_id}:{bare.model_dump_json()}"
        if key in _apply_in_flight or partial_key in _apply_in_flight:
            raise HTTPException(status_code=409, detail="This apply is already running. Wait for it to finish.")
        _apply_in_flight.update((key, partial_key))
        started, done = _apply_partial.get(partial_key, (0, {"copied": {}, "created": {}, "added": {}, "ids": {}, "names": {}, "uris": {}, "landed": {}}))
        size = _progress_size(done)
    try:
        result = _sift_apply(session_id, payload, done)
    finally:
        with _apply_lock:
            _apply_in_flight.difference_update((key, partial_key))
            if any(done.values()):
                # Only a run that made progress renews the time, so a retry that adds nothing does not extend it forever.
                grew = _progress_size(done) > size
                _apply_partial[partial_key] = (time.monotonic() if grew or not started else started, done)
    # A failed run may be retried; skipping an excluded target is final, so it is remembered too.
    if all(e["message"] == EXCLUDED_MESSAGE for e in result["errors"]):
        with _apply_lock:
            _apply_done[key] = (time.monotonic(), result)
            # Finished: keep the retry memory only for the replay window (a retry that still carries a
            # new playlist's id), or the same Apply later would copy nothing.
            if partial_key in _apply_partial:
                _apply_partial[partial_key] = (
                    time.monotonic() - (APPLY_PARTIAL_SECONDS - APPLY_REPLAY_SECONDS),
                    _apply_partial[partial_key][1],
                )
    return result


def _progress_size(done: dict) -> int:
    return sum(len(v) for v in done.values()) + sum(done["added"].values())


def _reclaim(session_id: str, name: str, done: dict, wanted_id: str, source_id: str) -> tuple[str, set[str]]:
    """Move a not-yet-filled playlist of this session's other retry memory into done.

    It is matched by wanted_id (the page still knows the playlist) or else by name, and is never the playlist being sifted.

    Returns its id and the tracks that landed in it: a re-sift can reorder the list, so they are skipped by URI, not by count.
    That includes tracks the other try had itself reclaimed, so a third changed try does not resend them.
    """
    with _apply_lock:
        for key, (_, other) in _apply_partial.items():
            if other is done or not key.startswith(f"{session_id}:") or key in _apply_in_flight:
                continue
            for i, playlist_id in other["ids"].items():
                if i in other["created"] or playlist_id == source_id:
                    continue
                if playlist_id == wanted_id if wanted_id else other["names"].get(i) == name:
                    del other["ids"][i]
                    landed = other["uris"].get(i, [])[: other["added"].pop(playlist_id, 0)]
                    return playlist_id, set(landed) | other["landed"].pop(playlist_id, set())
    return "", set()


def _sift_apply(session_id: str, payload: SiftApplyRequest, done: dict) -> dict:
    source_playlist_id = payload.sourcePlaylistId.strip()
    if not source_playlist_id:
        raise HTTPException(status_code=422, detail="sourcePlaylistId is required")

    # done holds targets/new playlists (by position) that an earlier try finished; they are not redone.
    copied: list[dict] = list(done["copied"].values())
    created_playlists: list[dict] = list(done["created"].values())
    errors: list[dict] = []
    notices: list[dict] = []  # not failures: the work was applied, with something left out
    signed_out = False  # sign-in ended partway: stop writing and report what was done

    excluded_ids = {i.strip() for i in payload.excludedPlaylistIds}
    uris_by_target: dict[str, list[str]] = {}
    for copy_item in payload.copies:
        target_id = copy_item.targetPlaylistId.strip()
        track_uri = copy_item.trackUri.strip()
        if not target_id or not track_uri:
            continue
        if target_id == source_playlist_id:
            errors.append(
                {
                    "targetPlaylistId": target_id,
                    "message": "Cannot copy a track to its source playlist",
                }
            )
            continue
        if target_id in excluded_ids:
            if not any(e.get("targetPlaylistId") == target_id for e in errors):
                errors.append(
                    {
                        "targetPlaylistId": target_id,
                        "message": EXCLUDED_MESSAGE,
                    }
                )
            continue
        uris_by_target.setdefault(target_id, []).append(track_uri)

    for target_id, uris in uris_by_target.items():
        if target_id in done["copied"]:
            continue
        clean_uris = _clean_uris(uris)
        snapshot_ids, added, error, notice, signed_out = _add_in_chunks(session_id, target_id, clean_uris, done["added"])
        if error is not None:
            errors.append({"targetPlaylistId": target_id, "message": error})
        if notice:
            notices.append({"targetPlaylistId": target_id, "message": notice})
        if added:
            entry = {
                "targetPlaylistId": target_id,
                "addedTrackCount": added,
                "snapshotIds": snapshot_ids,
            }
            copied.append(entry)
            if error is None:
                done["copied"][target_id] = entry
        if signed_out:
            break

    for index, new_playlist in [] if signed_out else enumerate(payload.newPlaylists):
        if index in done["created"]:
            continue
        name = new_playlist.name.strip()
        clean_uris = _clean_uris(new_playlist.trackUris)
        local_count = sum(uri.startswith("spotify:local:") for uri in clean_uris)
        if name and local_count and local_count == len(clean_uris):
            errors.append(
                {
                    "name": name,
                    "message": f"No playlist was created. {local_count} local file{'s were' if local_count > 1 else ' was'} "
                    "left out, and Spotify cannot add local files.",
                }
            )
            continue
        if not name or not clean_uris:
            errors.append(
                {
                    "name": new_playlist.name,
                    "message": "New playlist needs a name and at least one track",
                }
            )
            continue
        # A playlist made by an earlier try is reused even if the retry lost its id (reload, second tab); the server's record wins over the page's.
        existing_id = done["ids"].get(index)
        if not existing_id:
            wanted_id = _strip(new_playlist.existingPlaylistId)
            existing_id, landed = _reclaim(session_id, name, done, wanted_id, source_playlist_id)
            if existing_id:
                done["landed"][existing_id] = landed
                done["ids"][index], done["names"][index] = existing_id, name  # kept even if it is skipped below
            else:
                existing_id = wanted_id
        # Per playlist: two new playlists may share a track, and landing in one says nothing about the other.
        landed = done["landed"].get(existing_id, set())
        clean_uris = [uri for uri in clean_uris if uri not in landed]
        if existing_id and existing_id in excluded_ids:
            errors.append({"name": name, "message": EXCLUDED_MESSAGE})
            continue
        if existing_id == source_playlist_id:
            errors.append({"name": name, "message": "Cannot copy a track to its source playlist"})
            continue
        try:
            created = (
                {"id": existing_id}
                if existing_id
                else create_my_playlist_for_session(
                    session_id=session_id,
                    name=name,
                    description="Created by playlist sifter",
                    public=new_playlist.public,
                )
            )
            created_id = created.get("id")
            if not isinstance(created_id, str) or not created_id:
                errors.append(
                    {"name": name, "message": "Spotify did not return a playlist ID"}
                )
                continue
            done["ids"][index] = created_id
            done["names"][index] = name
            done["uris"][index] = [uri for uri in clean_uris if not uri.startswith("spotify:local:")]
        except SpotifyClientError as exc:
            errors.append({"name": name, "message": exc.message})
            signed_out = exc.auth_error
            if signed_out:
                break
            continue
        # The playlist exists from here on, so report it even if adding fails.
        snapshot_ids, added, error, notice, signed_out = _add_in_chunks(session_id, created_id, clean_uris, done["added"])
        if error is not None:
            errors.append({"name": name, "message": error})
        if notice:
            notices.append({"name": name, "message": notice})
        entry = {
            "playlistId": created_id,
            "name": name,
            "addedTrackCount": added,
            "snapshotIds": snapshot_ids,
        }
        created_playlists.append(entry)
        if error is None:
            done["created"][index] = entry
        if signed_out:
            break

    return {
        "copied": copied,
        "createdPlaylists": created_playlists,
        "errors": errors,
        "notices": notices,
        "signedOut": signed_out,
    }

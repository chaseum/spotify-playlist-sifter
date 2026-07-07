from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel, Field

from app.services.lastfm_client import LastFmStats, is_lastfm_enabled
from app.services.playlist_analysis import (
    build_playlist_analysis,
    enrich_profiles,
    fetch_all_playlist_items,
    fetch_genres_by_artist_id,
    fetch_my_playlists,
    normalize_track,
    track_tokens,
)
from app.services.playlist_classifier import PlaylistTracks, classify_playlist
from app.services.spotify_client import (
    SpotifyClientError,
    add_items_to_playlist_for_session,
    create_my_playlist_for_session,
    get_playlist_for_session,
)

SESSION_COOKIE_NAME = "spotify_session_id"
ADD_ITEMS_CHUNK_SIZE = 100

router = APIRouter(tags=["sifter"])


class SiftPreviewRequest(BaseModel):
    includeLastFm: bool = True
    includeOutlierDetection: bool = True
    maxComparisonPlaylists: int = Field(default=25, ge=1, le=50)


class SiftCopyItem(BaseModel):
    trackUri: str
    targetPlaylistId: str


class SiftNewPlaylist(BaseModel):
    name: str
    trackUris: list[str]
    public: bool = False


class SiftApplyRequest(BaseModel):
    sourcePlaylistId: str
    copies: list[SiftCopyItem] = Field(default_factory=list)
    newPlaylists: list[SiftNewPlaylist] = Field(default_factory=list)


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


@router.post("/api/playlists/{playlist_id}/sift-preview")
def sift_preview(
    playlist_id: str, request: Request, payload: SiftPreviewRequest
) -> dict:
    session_id = _require_session_id(request)
    stats = LastFmStats(enabled=payload.includeLastFm and is_lastfm_enabled())

    try:
        source_playlist = get_playlist_for_session(
            session_id=session_id, playlist_id=playlist_id
        )
        playlists = fetch_my_playlists(
            session_id, max_playlists=payload.maxComparisonPlaylists + 1
        )

        comparison_playlists = [
            playlist
            for playlist in playlists
            if isinstance(playlist.get("id"), str)
            and playlist["id"]
            and playlist["id"] != playlist_id
        ][: payload.maxComparisonPlaylists]

        source_items = fetch_all_playlist_items(session_id, playlist_id)
        source_profiles = [
            profile
            for profile in (normalize_track(item) for item in source_items)
            if profile
        ]

        comparison_profiles: dict[str, list[dict]] = {}
        for playlist in comparison_playlists:
            try:
                items = fetch_all_playlist_items(session_id, playlist["id"])
            except SpotifyClientError as exc:
                if exc.auth_error:
                    raise
                continue
            comparison_profiles[playlist["id"]] = [
                profile
                for profile in (normalize_track(item) for item in items)
                if profile
            ]

        all_profiles = source_profiles + [
            profile for profiles in comparison_profiles.values() for profile in profiles
        ]
        all_artist_ids = [
            artist_id for profile in all_profiles for artist_id in profile["artist_ids"]
        ]
        genres_by_artist_id = fetch_genres_by_artist_id(session_id, all_artist_ids)

        enrich_profiles(
            session_id=session_id,
            profiles=all_profiles,
            stats=stats,
            include_lastfm=payload.includeLastFm,
            genres_by_artist_id=genres_by_artist_id,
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

    result = classify_playlist(
        source=source,
        others=others,
        include_outlier_detection=payload.includeOutlierDetection,
    )
    result["enrichment"] = stats.as_dict()
    if payload.includeLastFm and not stats.enabled:
        for suggestion in result["suggestions"]:
            suggestion["reasons"].append(
                "Last.fm enrichment unavailable, so this used Spotify metadata only."
            )
    return result


def _chunked(values: list[str], chunk_size: int) -> list[list[str]]:
    return [
        values[start : start + chunk_size]
        for start in range(0, len(values), chunk_size)
    ]


def _clean_uris(uris: list[str]) -> list[str]:
    cleaned = [uri.strip() for uri in uris if isinstance(uri, str) and uri.strip()]
    return list(dict.fromkeys(cleaned))


def _add_in_chunks(session_id: str, playlist_id: str, uris: list[str]) -> list[str]:
    snapshot_ids: list[str] = []
    for chunk in _chunked(uris, ADD_ITEMS_CHUNK_SIZE):
        response = add_items_to_playlist_for_session(
            session_id=session_id,
            playlist_id=playlist_id,
            uris=chunk,
        )
        snapshot_id = response.get("snapshot_id")
        if isinstance(snapshot_id, str) and snapshot_id:
            snapshot_ids.append(snapshot_id)
    return snapshot_ids


@router.post("/api/sift/apply")
def sift_apply(request: Request, payload: SiftApplyRequest) -> dict:
    """Apply reviewed suggestions. Copies tracks only; never removes from the source."""
    session_id = _require_session_id(request)
    source_playlist_id = payload.sourcePlaylistId.strip()
    if not source_playlist_id:
        raise HTTPException(status_code=422, detail="sourcePlaylistId is required")

    copied: list[dict] = []
    created_playlists: list[dict] = []
    errors: list[dict] = []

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
        uris_by_target.setdefault(target_id, []).append(track_uri)

    for target_id, uris in uris_by_target.items():
        clean_uris = _clean_uris(uris)
        try:
            snapshot_ids = _add_in_chunks(session_id, target_id, clean_uris)
        except SpotifyClientError as exc:
            if exc.auth_error:
                raise _http_error(exc) from exc
            errors.append({"targetPlaylistId": target_id, "message": exc.message})
            continue
        copied.append(
            {
                "targetPlaylistId": target_id,
                "addedTrackCount": len(clean_uris),
                "snapshotIds": snapshot_ids,
            }
        )

    for new_playlist in payload.newPlaylists:
        name = new_playlist.name.strip()
        clean_uris = _clean_uris(new_playlist.trackUris)
        if not name or not clean_uris:
            errors.append(
                {
                    "name": new_playlist.name,
                    "message": "New playlist needs a name and at least one track",
                }
            )
            continue
        try:
            created = create_my_playlist_for_session(
                session_id=session_id,
                name=name,
                description="Created by playlist sifter",
                public=new_playlist.public,
            )
            created_id = created.get("id")
            if not isinstance(created_id, str) or not created_id:
                errors.append(
                    {"name": name, "message": "Spotify did not return a playlist ID"}
                )
                continue
            snapshot_ids = _add_in_chunks(session_id, created_id, clean_uris)
        except SpotifyClientError as exc:
            if exc.auth_error:
                raise _http_error(exc) from exc
            errors.append({"name": name, "message": exc.message})
            continue
        created_playlists.append(
            {
                "playlistId": created_id,
                "name": name,
                "addedTrackCount": len(clean_uris),
                "snapshotIds": snapshot_ids,
            }
        )

    return {"copied": copied, "createdPlaylists": created_playlists, "errors": errors}

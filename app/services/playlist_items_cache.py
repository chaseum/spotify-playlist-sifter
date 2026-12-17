import json
import threading
from collections import OrderedDict
from typing import Any

# Raw items of comparison playlists, in memory only, one entry per (session, playlist).
# The entry is valid only while Spotify's snapshot_id for the playlist is unchanged.
# Items are kept as JSON text, so a caller always gets its own copy and cannot change the cache.
MAX_ENTRIES = 300  # about 5 users x 60 playlists; the oldest-used entry goes first
_LOCK = threading.Lock()
_ENTRIES: OrderedDict[tuple[str, str], tuple[str, str]] = OrderedDict()
_CLEARS = 0  # bumped by clear_session, so a read that began before a sign-out cannot store its result


def clears() -> int:
    return _CLEARS


def get_items(session_id: str, playlist_id: str, snapshot_id: str | None) -> list[dict[str, Any]] | None:
    if not snapshot_id:
        return None
    key = (session_id, playlist_id)
    with _LOCK:
        entry = _ENTRIES.get(key)
        if not entry or entry[0] != snapshot_id:
            return None
        _ENTRIES.move_to_end(key)
        blob = entry[1]
    return json.loads(blob)


def put_items(session_id: str, playlist_id: str, snapshot_id: str | None, items: list[dict[str, Any]], clears_at_start: int | None = None) -> None:
    if not snapshot_id:
        return
    blob = json.dumps(items, separators=(",", ":"))
    with _LOCK:
        if clears_at_start is not None and clears_at_start != _CLEARS:
            return
        _ENTRIES[(session_id, playlist_id)] = (snapshot_id, blob)
        _ENTRIES.move_to_end((session_id, playlist_id))
        while len(_ENTRIES) > MAX_ENTRIES:
            _ENTRIES.popitem(last=False)


def clear_session(session_id: str) -> None:
    global _CLEARS
    with _LOCK:
        _CLEARS += 1
        for key in [k for k in _ENTRIES if k[0] == session_id]:
            del _ENTRIES[key]

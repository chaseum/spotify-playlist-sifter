import pytest
from fastapi.testclient import TestClient

import app.api.routes.sifter as sifter_route
import app.services.playlist_analysis as playlist_analysis
import app.services.playlist_items_cache as cache
from app.main import app
from app.services.spotify_client import SpotifyClientError
from app.services.spotify_oauth import TOKENS_BY_SESSION

client = TestClient(app)
COOKIE = {sifter_route.SESSION_COOKIE_NAME: "s1"}


def _item(n: int) -> dict:
    return {"track": {"uri": f"spotify:track:t{n}", "name": f"T{n}", "type": "track",
                      "artists": [{"id": "a", "name": "A"}], "album": {"name": "Al", "release_date": "2000-01-01"}}}


class FakeSpotify:
    """Playlists with a snapshot_id that changes on every write; counts item requests."""

    def __init__(self, count: int = 3, tracks: int = 120) -> None:
        self.tracks = {f"p{i}": [_item(j) for j in range(tracks)] for i in range(count)}
        self.snap = {pid: "v1" for pid in self.tracks}
        self.requests: list[str] = []
        self.fail: set[str] = set()

    def listed(self) -> list[dict]:
        out = [{"id": "src", "name": "Mix", "snapshot_id": "x", "items": {"total": 1}}]
        return out + [{"id": p, "name": p, "snapshot_id": self.snap[p], "items": {"total": len(t)}}
                      for p, t in self.tracks.items()]

    def page(self, session_id, playlist_id, limit, offset):
        self.requests.append(playlist_id)
        if playlist_id in self.fail:
            raise SpotifyClientError(status_code=502, message="down")
        items = self.tracks.get(playlist_id, [_item(999)])
        return {"items": items[offset : offset + limit], "total": len(items)}

    def add(self, session_id, playlist_id, uris):
        self.tracks[playlist_id] += [_item(1000 + len(self.tracks[playlist_id]) + i) for i, _ in enumerate(uris)]
        self.snap[playlist_id] = "v2"
        return {"snapshot_id": "v2"}


@pytest.fixture
def fake(monkeypatch):
    cache._ENTRIES.clear()
    f = FakeSpotify()
    monkeypatch.delenv("LASTFM_API_KEY", raising=False)
    monkeypatch.setattr(playlist_analysis, "get_audio_features", lambda pairs: {})
    monkeypatch.setattr(playlist_analysis, "get_playlist_items_for_session", f.page)
    monkeypatch.setattr(sifter_route, "get_playlist_for_session", lambda **kw: {"id": "src", "name": "Mix"})
    monkeypatch.setattr(sifter_route, "fetch_my_playlists", lambda sid, max_playlists: f.listed())
    monkeypatch.setattr(sifter_route, "fetch_genres_by_artist_id", lambda sid, ids: {})
    monkeypatch.setattr(sifter_route, "enrich_profiles", lambda **kw: None)
    monkeypatch.setattr(sifter_route, "add_items_to_playlist_for_session", f.add)
    yield f
    cache._ENTRIES.clear()


def sift(session="s1"):
    r = client.post("/api/playlists/src/sift-preview", cookies={sifter_route.SESSION_COOKIE_NAME: session}, json={})
    assert r.status_code == 200
    return r.json()


def comparison_requests(f):
    return [p for p in f.requests if p != "src"]


def test_second_sift_reads_nothing_for_unchanged_playlists(fake):
    sift()
    first = len(comparison_requests(fake))
    assert first == 9  # 3 playlists x 3 pages of 50
    fake.requests.clear()
    sift()
    assert comparison_requests(fake) == []


def test_changed_snapshot_is_read_again(fake):
    sift()
    fake.requests.clear()
    fake.snap["p1"] = "v9"
    sift()
    assert set(comparison_requests(fake)) == {"p1"}


def test_other_session_does_not_share(fake):
    sift("s1")
    fake.requests.clear()
    sift("s2")
    assert len(comparison_requests(fake)) == 9


def test_sign_out_clears(fake):
    TOKENS_BY_SESSION["s1"] = {"token_data": {"access_token": "t"}}
    sift()
    assert client.get("/api/auth/logout", cookies=COOKIE).status_code == 204
    fake.requests.clear()
    sift()
    assert len(comparison_requests(fake)) == 9


def test_failed_read_is_retried_next_time(fake):
    fake.fail.add("p0")
    sift()
    fake.fail.clear()
    fake.requests.clear()
    sift()
    assert set(comparison_requests(fake)) == {"p0"}  # only the failed one; the others were cached


def test_short_read_is_not_cached(fake):
    fake.tracks["p0"] = fake.tracks["p0"][:50]
    listed = fake.listed()
    listed[1]["items"]["total"] = 120  # Spotify said 120, but the pages ended early
    cache._ENTRIES.clear()
    assert cache.get_items("s1", "p0", "v1") is None
    sifter_route._comparison_items("s1", listed[1])
    assert cache.get_items("s1", "p0", "v1") is None


def test_no_snapshot_id_means_no_cache(fake):
    listed = fake.listed()[1]
    del listed["snapshot_id"]
    sifter_route._comparison_items("s1", listed)
    assert cache._ENTRIES == {}


def test_cached_items_cannot_be_changed_by_callers(fake):
    playlist = fake.listed()[1]
    first = sifter_route._comparison_items("s1", playlist)
    second = sifter_route._comparison_items("s1", playlist)
    second[0]["track"]["name"] = "changed"
    second.clear()
    assert sifter_route._comparison_items("s1", playlist) == first


def test_cache_is_bounded(monkeypatch):
    cache._ENTRIES.clear()
    monkeypatch.setattr(cache, "MAX_ENTRIES", 3)
    for i in range(5):
        cache.put_items("s", f"p{i}", "v", [])
    assert list(cache._ENTRIES) == [("s", "p2"), ("s", "p3"), ("s", "p4")]
    cache._ENTRIES.clear()


def test_apply_then_next_sift_sees_the_new_tracks(fake):
    before = sift()
    fake.requests.clear()
    r = client.post("/api/sift/apply", cookies=COOKIE, json={
        "sourcePlaylistId": "src",
        "copies": [{"trackUri": "spotify:track:new", "targetPlaylistId": "p2"}],
    })
    assert r.status_code == 200
    sift()
    assert set(comparison_requests(fake)) == {"p2"}  # list shows v2, so only p2 is read again
    assert len(fake.tracks["p2"]) == 121
    assert cache.get_items("s1", "p2", "v2") is not None and len(cache.get_items("s1", "p2", "v2")) == 121
    assert before is not None



def test_sign_out_during_a_read_leaves_nothing_cached(fake, monkeypatch):
    real = sifter_route.fetch_all_playlist_items

    def slow(session_id, playlist_id):
        items = real(session_id, playlist_id)
        cache.clear_session(session_id)  # sign-out lands while the read is running
        return items

    monkeypatch.setattr(sifter_route, "fetch_all_playlist_items", slow)
    sifter_route._comparison_items("s1", fake.listed()[1])
    assert cache._ENTRIES == {}


def _themed(theme: str, n: int, start: int = 0) -> list[dict]:
    return [{"track": {"uri": f"spotify:track:{theme}{j}", "name": f"{theme}{j}", "type": "track",
                       "artists": [{"id": f"{theme}{j % 7}", "name": f"{theme} artist {j % 7}"}],
                       "album": {"name": f"{theme} album {j % 5}", "release_date": "2001-01-01"}}}
            for j in range(start, start + n)]


def test_concurrent_sifts_match_sequential_and_do_not_leak_between_sessions(fake, monkeypatch):
    import threading
    import time

    from fastapi.testclient import TestClient as Client

    # Each session has its own library: its source mixes the themes of its two playlists.
    themes = {"s1": ("rock", "jazz"), "s2": ("metal", "folk")}
    library = {sid: {"src": _themed(a, 30) + _themed(b, 30), "pa": _themed(a, 120, 100), "pb": _themed(b, 120, 100)}
               for sid, (a, b) in themes.items()}
    monkeypatch.setattr(playlist_analysis, "get_playlist_items_for_session",
                        lambda session_id, playlist_id, limit, offset: {"items": library[session_id][playlist_id][offset : offset + limit],
                                                         "total": len(library[session_id][playlist_id])})
    monkeypatch.setattr(sifter_route, "fetch_my_playlists", lambda sid, max_playlists: [
        {"id": p, "name": p, "snapshot_id": "v1", "items": {"total": len(t)}} for p, t in library[sid].items()])

    def sift_as(session):
        r = Client(app).post("/api/playlists/src/sift-preview", cookies={sifter_route.SESSION_COOKIE_NAME: session}, json={})
        assert r.status_code == 200
        return r.json()

    started = time.perf_counter()
    expected = {sid: sift_as(sid) for sid in themes}
    sequential = time.perf_counter() - started
    for sid, (a, b) in themes.items():  # the fixture is distinguishable, so a leak would show
        assert {s["trackUri"].split(":")[-1].rstrip("0123456789") for s in expected[sid]["suggestions"]} == {a, b}

    results, errors = [], []

    def run(sid):
        try:
            results.append((sid, sift_as(sid)))
        except BaseException as exc:  # noqa: BLE001 - any failure fails the test
            errors.append(exc)

    for cache_state in ("warm", "cold"):
        if cache_state == "cold":
            cache._ENTRIES.clear()
        results.clear()
        threads = [threading.Thread(target=run, args=(sid,)) for sid in ("s1", "s2", "s1", "s2")]
        started = time.perf_counter()
        [t.start() for t in threads]
        [t.join() for t in threads]
        print(f"sequential x2 {sequential:.2f}s, concurrent x4 ({cache_state}) {time.perf_counter() - started:.2f}s")
        assert not errors
        assert len(results) == 4
        for sid, result in results:
            assert result == expected[sid]
    assert {k[0] for k in cache._ENTRIES} == {"s1", "s2"}

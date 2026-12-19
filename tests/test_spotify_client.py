import pytest

from app.services import spotify_client


@pytest.mark.parametrize("method, expected", [("GET", "unavailable"), ("POST", "may still have been made")])
def test_reply_timeout_becomes_a_client_error(monkeypatch, method, expected):
    def timeout(*args, **kwargs):
        raise TimeoutError("timed out")

    monkeypatch.setattr(spotify_client, "urlopen", timeout)
    with pytest.raises(spotify_client.SpotifyClientError, match=expected) as caught:
        spotify_client._spotify_request_json_once("/v1/me", "token", method)
    assert caught.value.status_code == 502


def _fake_urlopen(monkeypatch, outcomes):
    import io
    import urllib.error

    calls = []

    class Reply(io.BytesIO):
        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

    def fake(request, timeout=None):
        calls.append(request.get_method())
        outcome = outcomes[len(calls) - 1]
        if isinstance(outcome, int) and outcome >= 400:
            raise urllib.error.HTTPError(request.full_url, outcome, "err", {}, io.BytesIO(b"{}"))
        if isinstance(outcome, Exception):
            raise outcome
        return Reply(b'{"ok": true}')

    monkeypatch.setattr(spotify_client, "urlopen", fake)
    monkeypatch.setattr(spotify_client.time, "sleep", lambda seconds: None)
    return calls


def test_get_retries_once_after_503(monkeypatch):
    calls = _fake_urlopen(monkeypatch, [503, 200])
    assert spotify_client._spotify_request_json("/v1/me", "t") == {"ok": True}
    assert calls == ["GET", "GET"]


def test_get_503_twice_still_raises(monkeypatch):
    calls = _fake_urlopen(monkeypatch, [503, 503, 200])
    with pytest.raises(spotify_client.SpotifyClientError) as caught:
        spotify_client._spotify_request_json("/v1/me", "t")
    assert caught.value.status_code == 503
    assert len(calls) == 2


def test_get_retries_once_after_timeout(monkeypatch):
    calls = _fake_urlopen(monkeypatch, [TimeoutError("timed out"), 200])
    assert spotify_client._spotify_request_json("/v1/me", "t") == {"ok": True}
    assert len(calls) == 2


def test_post_503_is_sent_once(monkeypatch):
    calls = _fake_urlopen(monkeypatch, [503, 200])
    with pytest.raises(spotify_client.SpotifyClientError):
        spotify_client._spotify_request_json("/v1/playlists/p/items", "t", "POST", {"uris": []})
    assert calls == ["POST"]


def test_post_timeout_is_sent_once(monkeypatch):
    calls = _fake_urlopen(monkeypatch, [TimeoutError("timed out"), 200])
    with pytest.raises(spotify_client.SpotifyClientError):
        spotify_client._spotify_request_json("/v1/playlists/p/items", "t", "POST", {"uris": []})
    assert len(calls) == 1


@pytest.mark.parametrize("status, signed_out", [(400, True), (401, True), (500, False), (503, False)])
def test_refresh_only_400_and_401_mean_signed_out(monkeypatch, status, signed_out):
    _fake_urlopen(monkeypatch, [status])
    with pytest.raises(spotify_client.SpotifyClientError) as caught:
        spotify_client._refresh_access_token("refresh")
    assert caught.value.auth_error is signed_out
    assert (caught.value.status_code == 401) is signed_out
    if not signed_out:
        assert "Not authorized" not in caught.value.message


def test_refresh_timeout_is_temporary_and_keeps_the_session(monkeypatch):
    _fake_urlopen(monkeypatch, [TimeoutError("timed out")])
    cleared = []
    monkeypatch.setattr(spotify_client, "clear_tokens", cleared.append)
    monkeypatch.setattr(spotify_client, "get_tokens", lambda sid: {"access_token": "a", "refresh_token": "r"})

    def expired(access_token):
        raise spotify_client.SpotifyClientError(status_code=401, message="expired", auth_error=True)

    with pytest.raises(spotify_client.SpotifyClientError) as caught:
        spotify_client._request_for_session("s", expired)
    assert caught.value.auth_error is False
    assert cleared == []


def test_429_asking_for_a_long_wait_is_not_retried_early(monkeypatch):
    import io
    import urllib.error

    calls = []

    def fake(request, timeout=None):
        calls.append(1)
        raise urllib.error.HTTPError(request.full_url, 429, "slow", {"Retry-After": "60"}, io.BytesIO(b"{}"))

    monkeypatch.setattr(spotify_client, "urlopen", fake)
    monkeypatch.setattr(spotify_client.time, "sleep", lambda seconds: None)
    with pytest.raises(spotify_client.SpotifyClientError) as caught:
        spotify_client._spotify_request_json("/v1/me", "t")
    assert caught.value.status_code == 429
    assert len(calls) == 1


def test_429_waits_the_full_time_spotify_asks_for(monkeypatch):
    waits = []

    def fake(path, token, method, payload):
        if not waits:
            raise spotify_client.SpotifyClientError(429, "slow", retry_after=20)
        return {"ok": True}

    monkeypatch.setattr(spotify_client, "_spotify_request_json_once", fake)
    monkeypatch.setattr(spotify_client.time, "sleep", waits.append)
    assert spotify_client._spotify_request_json("/v1/me", "t") == {"ok": True}
    assert waits == [20]

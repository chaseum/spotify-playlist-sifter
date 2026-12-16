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

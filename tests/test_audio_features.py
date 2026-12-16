import io
import threading

import numpy as np
import pytest
import soundfile as sf

import app.services.audio_features as af
from app.services.playlist_analysis import normalize_track, track_tokens


@pytest.fixture(autouse=True)
def isolated_cache(monkeypatch, tmp_path):
    monkeypatch.setenv("SIFTER_CACHE_DB", str(tmp_path / "cache.db"))
    monkeypatch.setattr(af, "DEEZER_MIN_INTERVAL_SECONDS", 0)


def _click_track(bpm: float, seconds: int = 20, rate: int = 22050) -> bytes:
    samples = np.zeros(rate * seconds, dtype="float32")
    rng = np.random.default_rng(0)
    for start in np.arange(0, seconds, 60 / bpm):
        i = int(start * rate)
        samples[i : i + 400] = rng.uniform(-0.8, 0.8, 400)
    buffer = io.BytesIO()
    sf.write(buffer, samples, rate, format="WAV")
    return buffer.getvalue()


def test_analyze_preview_returns_librosa_vector_with_tempo_and_onset_rate() -> None:
    vector = af.analyze_preview(_click_track(120))["librosa"]

    assert len(vector) == af.LIBROSA_DIMENSIONS
    assert abs(vector[-2] - 120) < 8  # tempo
    assert 1.5 < vector[-1] < 2.5  # onsets per second


def test_analyze_preview_rejects_garbage_and_short_audio() -> None:
    assert af.analyze_preview(b"not audio") == {}
    assert af.analyze_preview(_click_track(120, seconds=2)) == {}


def test_empty_audio_adds_no_tokens() -> None:
    profile = normalize_track({"track": {"uri": "spotify:track:min"}})

    assert track_tokens(profile) == {}


def test_normalize_track_reads_isrc_and_track_id() -> None:
    profile = normalize_track(
        {"track": {"uri": "spotify:track:abc", "external_ids": {"isrc": "USUM71703861"}}}
    )

    assert profile["track_id"] == "abc"
    assert profile["isrc"] == "USUM71703861"


def test_recco_is_cached_and_absent_tracks_become_negative(monkeypatch) -> None:
    calls = []

    def fake_json(url):
        calls.append(url)
        return {"content": [{"href": "https://open.spotify.com/track/a", "energy": 0.7, "tempo": 120}]}

    monkeypatch.setattr(af, "_get_json", fake_json)

    first = af.get_recco_features(["a", "b"])
    second = af.get_recco_features(["a", "b"])

    assert first["a"] == {"energy": 0.7, "tempo": 120.0}
    assert first["b"] == {}
    assert second == first
    assert len(calls) == 1  # second call served entirely from cache


def test_recco_failure_is_not_cached(monkeypatch) -> None:
    monkeypatch.setattr(af, "_get_json", lambda url: None)
    assert af.get_recco_features(["a"]) == {}

    monkeypatch.setattr(
        af, "_get_json", lambda url: {"content": [{"href": "x/a", "energy": 0.4}]}
    )
    assert af.get_recco_features(["a"]) == {"a": {"energy": 0.4}}


def test_deezer_uses_bpm_gain_and_preview_and_ignores_zero_bpm(monkeypatch) -> None:
    monkeypatch.setattr(
        af, "_get_json", lambda url: {"id": 1, "bpm": 0, "gain": -6.5, "preview": "https://p"}
    )
    monkeypatch.setattr(af, "_get_bytes", lambda url: _click_track(120))

    result = af.get_deezer_features([("a", "ISRC1")])["a"]

    assert "deezer_bpm" not in result
    assert result["deezer_gain"] == -6.5
    assert len(result["librosa"]) == af.LIBROSA_DIMENSIONS


def test_deezer_budget_and_cache(monkeypatch) -> None:
    calls = []

    def fake_json(url):
        calls.append(url)
        return {"id": 1, "bpm": 100, "preview": ""}

    monkeypatch.setattr(af, "_get_json", fake_json)
    pairs = [(f"t{i}", f"I{i}") for i in range(5)]

    af.get_deezer_features(pairs, budget=2)
    assert len(calls) == 2

    af.get_deezer_features(pairs, budget=2)  # the 2 cached are skipped, 2 new fetched
    assert len(calls) == 4


def test_one_stream_down_leaves_the_other_intact(monkeypatch) -> None:
    monkeypatch.setattr(af, "get_recco_features", lambda ids: {})
    monkeypatch.setattr(
        af, "get_deezer_features", lambda pairs, fetch=True: {"a": {"deezer_bpm": 100.0}}
    )

    assert af.get_audio_features([("a", "I1")]) == {"a": {"deezer_bpm": 100.0}}


def test_uncached_previews_never_block_and_are_fetched_in_the_background(monkeypatch) -> None:
    started = []
    monkeypatch.setattr(af, "get_recco_features", lambda ids: {})
    monkeypatch.setattr(af, "_get_json", lambda url: pytest.fail("a sift must not hit Deezer"))
    monkeypatch.setattr(af.threading, "Thread", lambda target, args, daemon: _Recorder(started, target, args))

    result = af.get_audio_features([("a", "ISRC1")])

    assert result == {"a": {}}  # nothing cached yet, returned immediately
    assert len(started) == 1
    af._prefetch_lock.release()  # the recorder never ran the job that would release it


class _Recorder:
    def __init__(self, started, target, args) -> None:
        self.started, self.target, self.args = started, target, args

    def start(self) -> None:
        self.started.append((self.target, self.args))


def _fake_deezer(url):
    if "isrc:" in url:
        return {"id": 1, "artist": {"id": 7}}
    assert "/artist/7/related" in url
    return {"data": [{"name": "Other Band"}]}


ARTIST = [{"artist_names": ["Some Band"], "isrc": "USUM71703861"}]


def test_related_artists_are_looked_up_then_cached(monkeypatch) -> None:
    monkeypatch.setattr(af, "_get_json", _fake_deezer)
    assert af.start_related_artists(ARTIST)() == {"some band": ["other band"]}

    monkeypatch.setattr(af, "_get_json", lambda url: pytest.fail("cached"))
    assert af.start_related_artists(ARTIST)() == {"some band": ["other band"]}


@pytest.mark.parametrize("answer", [None, {"error": {"code": 4}}, RuntimeError()])
def test_related_artists_failure_is_silent_and_not_cached(monkeypatch, answer) -> None:
    def broken(url):
        if isinstance(answer, Exception):
            raise answer
        return answer

    monkeypatch.setattr(af, "_get_json", broken)
    assert af.start_related_artists(ARTIST)() == {}

    monkeypatch.setattr(af, "_get_json", _fake_deezer)
    assert af.start_related_artists(ARTIST)() == {"some band": ["other band"]}


def test_slow_related_lookup_does_not_hold_up_the_sift(monkeypatch) -> None:
    release = threading.Event()
    monkeypatch.setattr(af, "RELATED_WAIT_SECONDS", 0.05)
    monkeypatch.setattr(af, "_get_json", lambda url: release.wait(5) and None)
    try:
        assert af.start_related_artists(ARTIST)() == {}
    finally:
        release.set()
        assert af._related_lock.acquire(timeout=5)
        af._related_lock.release()

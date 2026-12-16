"""Audio features to replace Spotify's retired /audio-features endpoint.

Two independent free streams, each cached per Spotify track id, both always used:
  * ReccoBeats: danceability, energy, valence, acousticness, tempo, ... (keyed by Spotify id).
  * Deezer (by ISRC): bpm + gain, plus a 30s preview that we decode and analyse locally
    with librosa (timbre, harmony, rhythm descriptors).
A stream with no data for a track just contributes nothing. Budgets bound the first-run
cost; results are cached, so each later sift fills in more of the library.
"""

import io
import json
import threading
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.parse import quote, urlencode
from urllib.request import Request, urlopen

import numpy as np
import soundfile as sf

from app.services.metadata_cache import get_cached_many, set_cached_json, set_cached_many

RECCO_NAMESPACE = "audio_recco"
DEEZER_NAMESPACE = "audio_deezer"
POSITIVE_TTL_SECONDS = 30 * 24 * 60 * 60
NEGATIVE_TTL_SECONDS = 24 * 60 * 60  # "no data" is retried tomorrow, not forever

RECCO_URL = "https://api.reccobeats.com/v1/audio-features"
RECCO_BATCH = 40
RECCO_TRACK_BUDGET = 600
RECCO_FIELDS = (
    "acousticness", "danceability", "energy", "instrumentalness",
    "liveness", "loudness", "speechiness", "tempo", "valence",
)

DEEZER_URL = "https://api.deezer.com/track/isrc:"
DEEZER_MIN_INTERVAL_SECONDS = 0.12  # Deezer allows ~50 requests / 5s; stay under it
DEEZER_TRACK_BUDGET = 300  # per background run; the rest fills in on later sifts
DEEZER_WORKERS = 4
DEEZER_TIME_BUDGET_SECONDS = 120
PREVIEW_SECONDS = 30
ANALYSIS_RATE = 22050
LIBROSA_DIMENSIONS = 71
HTTP_TIMEOUT_SECONDS = 10

RELATED_NAMESPACE = "deezer_related"
RELATED_ARTIST_URL = "https://api.deezer.com/artist/{}/related?limit=50"
RELATED_WAIT_SECONDS = 5  # longest a sift waits; the lookup carries on for the next one

_deezer_lock = threading.Lock()
_prefetch_lock = threading.Lock()
_related_lock = threading.Lock()
_deezer_last_request = 0.0


def _get_bytes(url: str) -> bytes | None:
    request = Request(url, headers={"User-Agent": "playlist-sifter"})
    try:
        with urlopen(request, timeout=HTTP_TIMEOUT_SECONDS) as response:
            return response.read()
    except (HTTPError, URLError, TimeoutError, OSError):
        return None


def _get_json(url: str) -> Any:
    body = _get_bytes(url)
    if body is None:
        return None
    try:
        return json.loads(body)
    except json.JSONDecodeError:
        return None


def _throttle_deezer() -> None:
    global _deezer_last_request
    with _deezer_lock:
        wait = _deezer_last_request + DEEZER_MIN_INTERVAL_SECONDS - time.monotonic()
        if wait > 0:
            time.sleep(wait)
        _deezer_last_request = time.monotonic()


def analyze_preview(audio: bytes) -> dict[str, list[float]]:
    """librosa descriptors of a 30s preview: timbre (MFCC), harmony (chroma), contrast, rhythm.

    Returns {"librosa": [71 floats]} or {} when the clip cannot be decoded.
    """
    import librosa  # heavy import (numba): only paid when there is audio to analyse

    if audio[:3] == b"ID3":  # libsndfile cannot sniff past an empty ID3 header
        size = (audio[6] << 21) | (audio[7] << 14) | (audio[8] << 7) | audio[9]
        audio = audio[10 + size :]
    try:
        samples, rate = sf.read(io.BytesIO(audio), dtype="float32", always_2d=True)
    except (sf.LibsndfileError, RuntimeError, ValueError):
        return {}

    y = librosa.resample(samples.mean(axis=1)[: rate * PREVIEW_SECONDS], orig_sr=rate, target_sr=ANALYSIS_RATE)
    if y.size < ANALYSIS_RATE * 5:
        return {}

    magnitudes = np.abs(librosa.stft(y, n_fft=2048, hop_length=512))
    mel_db = librosa.power_to_db(librosa.feature.melspectrogram(S=magnitudes**2, sr=ANALYSIS_RATE))
    mfcc = librosa.feature.mfcc(S=mel_db, n_mfcc=20)
    chroma = librosa.feature.chroma_stft(S=magnitudes**2, sr=ANALYSIS_RATE)
    contrast = librosa.feature.spectral_contrast(S=magnitudes, sr=ANALYSIS_RATE)
    envelope = librosa.onset.onset_strength(y=y, sr=ANALYSIS_RATE)
    seconds = y.size / ANALYSIS_RATE

    vector = [*mfcc.mean(axis=1), *mfcc.std(axis=1), *chroma.mean(axis=1), *contrast.mean(axis=1)]
    for curve in (
        librosa.feature.spectral_centroid(S=magnitudes, sr=ANALYSIS_RATE),
        librosa.feature.spectral_rolloff(S=magnitudes, sr=ANALYSIS_RATE),
        librosa.feature.spectral_bandwidth(S=magnitudes, sr=ANALYSIS_RATE),
        librosa.feature.zero_crossing_rate(y, hop_length=512),
        librosa.feature.rms(S=magnitudes),
    ):
        vector += [curve.mean(), curve.std()]
    vector.append(float(np.atleast_1d(librosa.feature.tempo(onset_envelope=envelope, sr=ANALYSIS_RATE))[0]))
    vector.append(len(librosa.onset.onset_detect(onset_envelope=envelope, sr=ANALYSIS_RATE)) / seconds)
    return {"librosa": [float(x) for x in vector]}


def _deezer_features(isrc: str, deadline: float) -> dict[str, Any] | None:
    """None means "not tried" (out of time), {} means "tried, nothing there"."""
    if time.monotonic() > deadline:
        return None
    _throttle_deezer()
    track = _get_json(f"{DEEZER_URL}{isrc}")
    if not isinstance(track, dict) or "id" not in track:
        return {}

    features: dict[str, Any] = {}
    if isinstance(track.get("bpm"), (int, float)) and track["bpm"] > 0:
        features["deezer_bpm"] = float(track["bpm"])  # 0 means unknown
    if isinstance(track.get("gain"), (int, float)):
        features["deezer_gain"] = float(track["gain"])
    preview_url = track.get("preview")
    if isinstance(preview_url, str) and preview_url:
        audio = _get_bytes(preview_url)  # signed, short-lived URL: use it now, never cache
        if audio:
            features.update(analyze_preview(audio))
    return features


def get_deezer_features(
    pairs: list[tuple[str, str]], budget: int = DEEZER_TRACK_BUDGET, fetch: bool = True
) -> dict[str, dict[str, Any]]:
    """pairs: (spotify_track_id, isrc). Returns features by Spotify track id.

    fetch=False returns only what is already cached.
    """
    isrc_by_id = {tid: isrc for tid, isrc in pairs if tid and isrc}
    cached = get_cached_many(DEEZER_NAMESPACE, list(isrc_by_id))
    results = {k: v for k, v in cached.items() if isinstance(v, dict)}

    misses = [tid for tid in isrc_by_id if tid not in results][:budget] if fetch else []
    if misses:
        deadline = time.monotonic() + DEEZER_TIME_BUDGET_SECONDS
        with ThreadPoolExecutor(max_workers=DEEZER_WORKERS) as pool:
            fetched = list(pool.map(lambda t: _deezer_features(isrc_by_id[t], deadline), misses))
        done = {t: f for t, f in zip(misses, fetched) if f is not None}
        set_cached_many(
            DEEZER_NAMESPACE, {t: f for t, f in done.items() if f}, POSITIVE_TTL_SECONDS
        )
        set_cached_many(
            DEEZER_NAMESPACE, {t: f for t, f in done.items() if not f}, NEGATIVE_TTL_SECONDS
        )
        results.update(done)
    return results


def get_recco_features(
    track_ids: list[str], budget: int = RECCO_TRACK_BUDGET
) -> dict[str, dict[str, Any]]:
    ids = list(dict.fromkeys(t for t in track_ids if t))
    cached = get_cached_many(RECCO_NAMESPACE, ids)
    results = {k: v for k, v in cached.items() if isinstance(v, dict)}

    misses = [t for t in ids if t not in results][:budget]
    batches = [misses[i : i + RECCO_BATCH] for i in range(0, len(misses), RECCO_BATCH)]

    def fetch(batch: list[str]) -> dict[str, dict[str, float]] | None:
        payload = _get_json(f"{RECCO_URL}?{urlencode({'ids': ','.join(batch)})}")
        if not isinstance(payload, dict) or not isinstance(payload.get("content"), list):
            return None  # request failed: leave uncached so the next sift retries
        found: dict[str, dict[str, float]] = {}
        for item in payload["content"]:
            href = item.get("href") if isinstance(item, dict) else None
            if not isinstance(href, str):
                continue
            found[href.rsplit("/", 1)[-1]] = {
                f: float(item[f]) for f in RECCO_FIELDS if isinstance(item.get(f), (int, float))
            }
        return {t: found.get(t, {}) for t in batch}  # asked but absent => no data

    if batches:
        with ThreadPoolExecutor(max_workers=4) as pool:
            fetched = [f for f in pool.map(fetch, batches) if f is not None]
        merged = {t: f for batch in fetched for t, f in batch.items()}
        set_cached_many(RECCO_NAMESPACE, {t: f for t, f in merged.items() if f}, POSITIVE_TTL_SECONDS)
        set_cached_many(RECCO_NAMESPACE, {t: f for t, f in merged.items() if not f}, NEGATIVE_TTL_SECONDS)
        results.update(merged)
    return results


def _prefetch_previews(pairs: list[tuple[str, str]]) -> None:
    try:
        get_deezer_features(pairs)
    finally:
        _prefetch_lock.release()


def get_audio_features(pairs: list[tuple[str, str]]) -> dict[str, dict[str, Any]]:
    """Merge every stream for (spotify_track_id, isrc) pairs; missing streams add nothing.

    Previews are slow (rate-limited downloads plus librosa), so they never block a sift:
    cached ones are used now, and one background run fetches the rest for the next sift.
    """
    ids = [tid for tid, _ in pairs if tid]
    recco = get_recco_features(ids)
    deezer = get_deezer_features(pairs, fetch=False)
    if len(deezer) < len({isrc for _, isrc in pairs if isrc}) and _prefetch_lock.acquire(blocking=False):
        threading.Thread(target=_prefetch_previews, args=(pairs,), daemon=True).start()
    return {tid: {**recco.get(tid, {}), **deezer.get(tid, {})} for tid in dict.fromkeys(ids)}


def _deezer_api(url: str) -> dict[str, Any] | None:
    """{} is a real "no such thing"; None is a failure (quota, outage) and is not cached."""
    _throttle_deezer()
    body = _get_json(url)
    if not isinstance(body, dict):
        return None
    if "error" in body:
        error = body["error"]
        return {} if isinstance(error, dict) and error.get("code") == 800 else None
    return body


def _related_names(isrc: str, deadline: float) -> list[str] | None:
    if time.monotonic() > deadline:
        return None
    track = _deezer_api(f"{DEEZER_URL}{quote(isrc, safe='')}")
    if track is None:
        return None
    artist_id = (track.get("artist") or {}).get("id")
    if not isinstance(artist_id, int):
        return []
    payload = _deezer_api(RELATED_ARTIST_URL.format(artist_id))
    if payload is None:
        return None
    return [a["name"].strip().casefold() for a in payload.get("data", []) if a.get("name")]


def _fetch_related(isrc_by_artist: dict[str, str]) -> None:
    try:
        cached = get_cached_many(RELATED_NAMESPACE, list(isrc_by_artist))
        misses = [name for name in isrc_by_artist if name not in cached]
        deadline = time.monotonic() + DEEZER_TIME_BUDGET_SECONDS
        with ThreadPoolExecutor(max_workers=DEEZER_WORKERS) as pool:
            fetched = pool.map(lambda n: _related_names(isrc_by_artist[n], deadline), misses)
            for name, names in zip(misses, fetched):
                if names is not None:  # saved as they arrive, so a waiting sift can use them
                    ttl = POSITIVE_TTL_SECONDS if names else NEGATIVE_TTL_SECONDS
                    set_cached_json(RELATED_NAMESPACE, name, names, ttl)
    except Exception:  # noqa: BLE001 - optional evidence must never break a sift
        pass
    finally:
        _related_lock.release()


def start_related_artists(
    profiles: list[dict[str, Any]],
) -> Callable[[], dict[str, list[str]]]:
    """Look up related artists in the background; call the result to collect what is known.

    Sends Deezer only ISRCs and Deezer artist ids. Any failure just means fewer entries.
    """
    isrc_by_artist: dict[str, str] = {}
    for profile in profiles:
        if profile["artist_names"] and profile["isrc"]:
            isrc_by_artist.setdefault(profile["artist_names"][0].casefold(), profile["isrc"])

    thread = None
    if isrc_by_artist and _related_lock.acquire(blocking=False):
        thread = threading.Thread(target=_fetch_related, args=(isrc_by_artist,), daemon=True)
        thread.start()

    def collect() -> dict[str, list[str]]:
        if thread:
            thread.join(RELATED_WAIT_SECONDS)
        try:
            cached = get_cached_many(RELATED_NAMESPACE, list(isrc_by_artist))
        except Exception:  # noqa: BLE001
            return {}
        return {name: names for name, names in cached.items() if isinstance(names, list) and names}

    return collect

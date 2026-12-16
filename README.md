# Spotify Playlist Sifter

A metadata-first playlist classification tool. Sign in with Spotify (PKCE OAuth), pick one of
your playlists, and the app analyzes its tracks, compares them against your other playlists,
and suggests where each song belongs. You review the suggestions and apply the ones you want.

Tracks are only ever **copied** — nothing is removed from the source playlist.

## How it works

- Each of your playlists is treated as a class.
- Every track is normalized into a metadata profile: artists, album, Spotify artist genres,
  optional Last.fm tags, release decade, popularity bucket, duration bucket, explicit flag,
  and local-track flag.
- Profiles become weighted token vectors (IDF-weighted, L2-normalized).
- Each playlist gets a centroid vector; tracks are scored against centroids with cosine
  similarity (nearest-centroid classification).
- Per-track suggested actions: `keep`, `copy_to_playlist`, `create_new_playlist`,
  `no_strong_fit`, or `possible_outlier` — each with a confidence score and readable reasons.
- Unmatched tracks that share a strong artist/genre/tag (3+ tracks) become a suggested new
  playlist.

Last.fm enrichment is optional: set `LASTFM_API_KEY` to add track tags. Responses are cached
locally in SQLite (`sifter_cache.db`), and the app works fine without the key.

## Setup

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\Activate.ps1
pip install -r requirements.txt
cp .env.example .env               # fill in SPOTIFY_CLIENT_ID etc.
```

Register a Spotify app and set the redirect URI to
`http://127.0.0.1:8000/auth/spotify/callback` (explicit `127.0.0.1`, not `localhost`).

## Run

```bash
uvicorn app.main:app --reload --port 8000
# or: make run
```

Open http://127.0.0.1:8000/ and:

1. Connect Spotify.
2. Select a playlist.
3. Click **Analyze playlist** for a metadata summary.
4. Click **Preview sift suggestions** to classify each track.
5. Check/uncheck suggestions, then **Apply selected suggestions**.

## API

- `GET /api/playlists/{playlist_id}/analysis` — read-only playlist metadata analysis.
- `POST /api/playlists/{playlist_id}/sift-preview` — read-only classification preview.
  Body: `{"includeLastFm": true, "includeOutlierDetection": true, "sortOnly": false, "maxComparisonPlaylists": 50, "excludedPlaylistIds": []}`.
  The response names playlists left out by the limit of 50 or that could not be read.
- `POST /api/sift/apply` — apply reviewed suggestions. Copies tracks only (batched in chunks
  of 100 URIs) and creates new playlists when requested.

Plus the existing auth/profile/playlist/search routes under `/api/*`.

## Tests

```bash
python -m pytest -q
```

The `tests/test_msd_*` and `tests/test_sifter_msd_*` modules cover the offline MSD/ML
experiments in `ml/` and need the heavier optional deps (`torch`, `h5py`, `faiss-cpu`,
`pyarrow`). The app and sifter tests run without them.

## Project layout

- `app/main.py` — FastAPI app and route registration.
- `app/api/routes/` — auth, profile/playlist proxy routes, and the sifter endpoints.
- `app/services/` — Spotify OAuth/client, playlist analysis, classifier, Last.fm client,
  and the local metadata cache.
- `app/web/` — thin HTML/JS testing shell (no build system).
- `ml/` — offline MSD/Last.fm experiments, separate from the app path.
  `python -m ml.sifter_clean fixture.json` is a read-only playlist-cleaning prototype (docs/EVAL_CLEANING.md).

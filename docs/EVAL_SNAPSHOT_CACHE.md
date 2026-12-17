# Reusing playlist tracks when the snapshot is unchanged (Dec 17 2026)

Spotify's playlist list already carries `snapshot_id` for each playlist, so the check costs no extra request. The list is not cached, so it is always fresh. A comparison playlist is read again only if its `snapshot_id` changed. Apply changes it, so the next Sift sees the added tracks (tested).

## How it works
- In memory only (`app/services/playlist_items_cache.py`), one entry per session and playlist, at most 300 entries, oldest used goes first, one lock for the 4 workers.
- Items are stored as JSON text, so scoring code gets its own copy and cannot change the cache.
- Not cached: no `snapshot_id`, a failed read, or a read with fewer items than the list's own total (up to the 500 cap).
- Cleared on sign-out, on any sign-in failure that clears tokens, and when a new sign-in completes (the same cookie could be a different account). The source playlist is never cached.

## Measurement
Fake client, 0.15 s per request, 50 playlists. Seconds are the whole preview, including scoring. The second Sift's one request is the source playlist.

| Tracks each | First Sift | Second Sift, cached | Second Sift, before |
|---|---|---|---|
| 120 | 151 req / 8.0 s | 1 req / 1.8 s | 151 req / 7.9 s |
| 300 | 301 req / 16.3 s | 1 req / 4.2 s | 301 req / 15.0 s |

The 1.8 s and 4.2 s left are scoring on one CPU, not Spotify. Memory for 60 playlists of 300 items: about 20 MB of JSON with these fake items. Real items may be 2 to 4 times larger. Reading the 60 entries back takes about 0.3 s.

## Not verified
Real Spotify: that the list always gives `snapshot_id` and an items total, and that a snapshot changes on every edit (such as a reorder or a removal) as documented. If either is missing, nothing is cached and behavior is as before.

## Scoring cost (profiled Dec 17 2026)
cProfile of the second Sift, 50 playlists, synthetic library with many artists, genres and tags. About 70% (120 tracks) to 80% (300 tracks) of the time is the 204 liblinear logistic fits in `membership_probabilities` (4 folds, 51 playlists). The rest is spread out: building the sparse matrix about 5%, `vectorize`, `track_tokens` and the token dict copies about 2% each. No other piece is worth a change. Median of 5 with no network delay: 1.62 s (120 tracks) and 4.5 s (300 tracks), the same for the first and second Sift.

## Fitting the playlists in parallel
Most of the remaining time is one small model per playlist and fold. They now run in threads. On an 8-core Mac with synthetic libraries of 50 playlists, this step went from 0.84 s to 0.39 s (120 tracks each) and from 1.99 s to 0.69 s (300 tracks each), median of 5 runs, with identical probabilities. A server with one core gains nothing.

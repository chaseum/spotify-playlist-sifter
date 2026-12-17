# Reading excluded playlists past the 50 cap (Dec 17 2026)

Question: Sift reads at most 50 playlists, open ones first. With more than 50 open playlists, excluded ones were never read, so a song that fits an excluded playlist could still be offered as a new playlist. What does it cost to read some of them?

## How it works
- `maxComparisonPlaylists` is 50. Open playlists take the slots first, excluded ones only fill what is left.
- Each playlist page is one Spotify request of 50 tracks, up to 10 requests per comparison playlist (500 tracks). The source is read in full.
- Playlist tracks are not cached, so every Sift reads them again. Only artist genres and Last.fm tags are cached.
- Playlists are read by 4 workers at once.

## Measurement
Fake client, 0.15 s per request, 230 playlists, all excluded ones placed after the first 50. Requests are counted, not estimated. Seconds are wall time of the whole preview with no scoring or enrichment.

| Excluded | 50 tracks each: requests / s | 120 tracks each | 300 tracks each |
|---|---|---|---|
| 0 | 51 / 2.2 | 153 / 6.6 | 306 / 13.3 |
| 1 | 52 / 2.2 | 156 / 6.6 | 312 / 13.3 |
| 5 | 56 / 2.4 | 168 / 7.1 | 336 / 14.4 |
| 10 | 61 / 2.6 | 183 / 7.6 | 366 / 15.4 |
| 20, read all | 71 / 3.0 | 213 / 9.0 | 426 / 18.3 |
| 20, read 10 | 61 / 2.5 | 183 / 7.6 | 366 / 15.4 |

Each excluded playlist costs about 1 request per 50 tracks, so about 1 extra second per 10 playlists of 120 tracks. Ten extra reads add about 20% to a Sift at 120 tracks each.

## Decision
Adopted: read up to 10 excluded playlists on top of the 50 (`EXCLUDED_READS_BEYOND_CAP`). They are taken in list order. With more than 10, the rest are not read, and the Sift status now says how many ("3 excluded playlists were not read, so songs that fit only those may still be offered as a new playlist"). The reply has `comparison.excludedNotRead` for this.

There is no cache of playlist tracks, so "cache first" does not apply. Not measured: real Spotify latency, rate limits, and whether the 10 read are the ones that matter. List order may pick unhelpful ones.

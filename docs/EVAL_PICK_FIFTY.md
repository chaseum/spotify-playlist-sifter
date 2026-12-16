# Which 50 playlists to compare

Question: with more than 50 open playlists, does the choice of 50 matter, and does a cheap
choice beat list order? Result after review: NOT ADOPTED. Biggest-first looked like a clear gain
under uniform track sampling, but that was sampling bias (see "Review checks"); the app is unchanged.

## Method
`ml/sifter_holdout.py` setup (15% held out as a "friend mix", classified with `sort_only`), but the
library is cut to k playlists first. Held-out tracks are removed from every playlist before any
overlap is computed (no leakage). The local fixture has only 30 playlists, so the cap is
simulated as k=10 and k=15 of 30. Mean over 5 seeds; top1/top3 count a missing suggestion as a miss;
"inside" = share of held-out tracks with at least one true home in the chosen set.

Dev seeds 1-5, k=10 (held-out tracks): list top1 .148 / top3 .173 / inside .19; random .265 / .311 / .33;
item count .485 / .604 / .67; all playlists .696 / .865 / 1.0.

Final fresh seeds 21-25 (held-out tracks / held-out artists):

| k | pick | top1 | top3 | copy rate | copy precision | inside |
|---|------|------|------|-----------|----------------|--------|
| 10 | list order | .153 / .116 | .178 / .161 | .70 / .69 | .20 / .15 | .19 / .18 |
| 10 | random | .213 / .184 | .248 / .234 | .54 / .44 | .35 / .32 | .26 / .27 |
| 10 | item count | .494 / .420 | .632 / .585 | .52 / .40 | .71 / .68 | .70 / .70 |
| 15 | list order | .216 / .157 | .245 / .212 | .63 / .53 | .32 / .24 | .26 / .25 |
| 15 | random | .349 / .334 | .401 / .422 | .62 / .46 | .50 / .54 | .44 / .49 |
| 15 | item count | .600 / .468 | .755 / .671 | .55 / .35 | .82 / .79 | .86 / .83 |
| all 30 | upper bound | .696 / .549 | .866 / .751 | .59 / .36 | .85 / .86 | 1.0 |

## Other cheap picks (dev seeds, k=10, held-out tracks)
- Playlist-name words vs source artist/genre words: top1 .213, no better than random. Names rarely say the genre.
- Artist overlap between source and each playlist: top1 .311, better than random but worse than item count,
  and it is not available at selection time: playlist tracks are fetched only after the 50 are picked
  (the only local caches hold artist genres and Last.fm tags, not playlist contents). It would cost the
  item requests the cap exists to avoid.

## Limits
- 30 playlists, one listener. The fixture's list order starts with small playlists (median 50 tracks vs 156),
  which makes list order look worse than a real Spotify order may be; random is the fairer baseline, and
  item count beats it by about +0.28 top1.
- Held-out tracks are sampled uniformly, so big playlists naturally hold more of them. A friend mix with
  niche taste may favour small playlists more than this measures.
- Playlists with no count in the listing sort last.

## Review checks (app change reverted)
1. Even sampling: 5 held-out tracks per playlist, so each playlist is equally likely the home.
Fresh seeds 31-35, top1 / top3 / precision / inside:

| k | list | random | random of playlists >=50 tracks | biggest first | all 30 |
|---|------|--------|------|------|------|
| 10 | .203 / .261 / .26 / .36 | .295 / .342 / .45 / .39 | .302 / .366 / .52 / .42 | .310 / .397 / .54 / .44 | .637 / .788 / .80 / 1.0 |
| 15 | .339 / .415 / .46 / .53 | .373 / .450 / .59 / .55 | .408 / .509 / .65 / .60 | .424 / .529 / .69 / .60 | same |

Biggest-first beats random by only +.015 top1 (k=10) and +.05 (k=15); the earlier +.28 came from
big playlists holding most uniformly sampled tracks. Not a clear gain, and it holds only on the
30-playlist fixture.
2. Cost: item pages are 50 per request and capped at 500 items per playlist (10 pages), so work is
bounded at 500 requests for 50 playlists either way. From fixture counts, k=10 list order reads 710 tracks in 20
requests, biggest-first 2779 tracks in 62 (3.1x); k=15: 1024 tracks / 29 requests vs 3503 / 79 (2.7x).
A roughly 3x slower sift for a marginal gain, so the change was reverted.

# Can a learned accept rule tick more correct rows? (Dec 16 2026)

No. A small logistic rule did not tick more correct rows than the two fixed thresholds at the same precision, in either holdout. No app change was made.

Harness: `python -m ml.sifter_tick_recall fixture.json docs/EVAL_TICK_RECALL.png`. Same holdout as `ml.sifter_holdout` (15% of tracks, or of artists, held out and sorted by the real `classify_playlist`) on the private 30-playlist fixture. `us!` and `mixing and mashing` were never suggested as a target (the classifier closes them as topic-less; checked on one seed). A row is a held-out track with a top-1 candidate playlist. It is right when that playlist really holds the track. Recall is correct ticks per held-out track.

![Precision and recall](EVAL_TICK_RECALL.png)

## Upper bound from the two current thresholds

Varying only `COPY_MIN_FIT` and `COPY_MIN_MARGIN` over a grid, on the full holdouts (seeds 1-8, rows pooled), the best curve is the grey line. The current point (.5, .15) is on it: precision .851 and recall .513 for tracks, .831 and .302 for artists. At precision .85 or better the grid reaches recall .513 (tracks), and .285 (artists, whose current precision is below .85). At precision .83 or better it reaches .535 and .302. The thresholds are already near the best they can do. Note the margin threshold compares with the friend-mix class, so in practice the fit threshold does the work.

## Learned rule, nested

Logistic regression (standardized, C=1) on top fit, gap to the second candidate, second fit, number of candidates (at most 3, as the classifier returns), log target playlist size, whether the track's artist is already in the target, and whether it is in any playlist. It is fitted on rows from one half of tracks/artists (seeds 11-18). Its cut is the loosest one with precision .85 on those fit rows. It is scored on the other half (seeds 1-8), both directions, counts summed. "Thresholds refit" is the same fit-then-score for the two fixed thresholds.

| Mean of 8 seeds | Rule | Precision | Recall | Manual fixes per 100 tracks |
|---|---|---|---|---|
| Random tracks | current | .844 | .506 | 27.2 |
| | thresholds refit at .85 | .866 | .460 | 29.5 |
| | learned at .85 | .855 | .482 | 28.4 |
| Unseen artists | current | .820 | .301 | 29.7 |
| | thresholds refit at .85 | .840 | .232 | 34.4 |
| | learned at .85 | .820 | .292 | 30.4 |

Fixes are wrong ticks plus untouched tracks whose top-1 was right. Pooled over all held-out rows (not the nested halves) the current rule costs 27.4 (tracks) and 26.5 (artists).

Paired per seed, learned minus current (mean, min, max, seeds where learned is higher):
- Recall, tracks: -.024, -.029, -.017, 0 of 8. Artists: -.009, -.029, +.009, 3 of 8.
- Precision, tracks: +.011, -.001, +.026, 7 of 8. Artists: -.002, -.032, +.032, 4 of 8.
- Fixes per 100, tracks: +1.2 (+0.3 to +2.1), higher in 8 of 8. Artists: +0.7 (-0.5 to +1.6), higher in 6 of 8.

Learned minus thresholds refit: recall is higher in 8 of 8 seeds (tracks +.022, artists +.056), at lower precision (-.011, -.022). So the learned rule is a gentler cut than refitting two numbers, but it is not better than the current thresholds as shipped. The two curves in the chart cross and overlap; the learned curve (nested) sits at or just under the grey one (not nested) nearly everywhere.

## Decision: no app change

The bar was more recall at matched or better precision in both holdouts in nearly every seed. Tracks lose recall in 8 of 8 seeds for +.011 precision, and artists are a coin flip. The rule would also have to be fitted on this one library, since a request-time fit has nothing to fit on without held-out rows. Not shipped, no test added.

## Limits

- One listener, 30 playlists. Both nested halves come from that library; this says nothing about transfer.
- The two seed sets differ, but the grey curve and the current point are scored on seeds 1-8 without being fitted; its thresholds were not tuned on them.
- Matched precision is approximate: the cut is chosen on fit rows, and realized test precision differs (.855 vs .844 tracks, .820 vs .820 artists). Artists never reach .85 on test.
- The classifier does not expose the number of candidate playlists, so the feature is capped at 3. Audio features are not in the fixture.
- Only top-1 is considered; a track that also fits another playlist counts as wrong if top-1 is not a home.

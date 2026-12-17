# Does a shown "80%" mean right 80% of the time? (Dec 16 2026)

No. The confidence is too low, not too high. Rows shown at 80% or more were right about 96-97% of the time. No app change was made.

Harness: `python -m ml.sifter_calibration fixture.json docs/EVAL_CALIBRATION.png`. It uses the same holdout protocol as `ml.sifter_holdout` (15% of tracks, or of artists, held out and sorted by the real `classify_playlist`), seeds 1-8, on the private 30-playlist fixture (4,171 tracks). It scores the `copy_to_playlist` rows, which are the rows that start ticked. A row is right when the suggested playlist really holds the track. The shown confidence is the rounded probability of the target. Rows are pooled over the 8 seeds, so the same track can appear in several seeds and the effective sample is smaller than the counts.

![Reliability chart](EVAL_CALIBRATION.png)

## Reliability by shown-confidence bin (mean shown / actual, count)

| Bin | Random tracks | Unseen artists |
|---|---|---|
| 50-59 | .546 / .716 (582) | .549 / .701 (525) |
| 60-69 | .645 / .787 (625) | .627 / .762 (269) |
| 70-79 | .745 / .856 (513) | .751 / .863 (139) |
| 80-89 | .852 / .956 (663) | .862 / .955 (560) |
| 90-100 | .910 / 1.000 (304) | .909 / 1.000 (75) |

| Summary | Random tracks | Unseen artists |
|---|---|---|
| Copy rows | 2,687 of 4,456 held out | 1,568 of 4,313 |
| ECE (10-point bins) | .127 (per seed .106-.144) | .122 (per seed .077-.208) |
| Brier | .133 | .142 |
| Shown >= 80: precision | .970 | .961 |
| Shown >= 80: share of copy rows | .360 | .405 |
| Rows that start ticked: precision | .851 | .831 |
| Rows that start ticked: recall (correct ticked / held-out tracks) | .513 | .302 |

Every bin is under-confident by 10-15 points, in both holdouts, and the two curves nearly match.

## Learned map

Platt (logistic on the logit of the shown score) and isotonic maps, fitted on held-out rows from one half of the tracks (or artists) with seeds 11-18, then scored on rows drawn from the other half with seeds 1-8, both directions. Mean of the two directions:

| | Random tracks: ECE / Brier / precision at >=80 / share at >=80 | Unseen artists |
|---|---|---|
| Current | .122 / .135 / .972 / .352 | .109 / .150 / .943 / .406 |
| Platt | .024 / .121 / .913 / .618 | .082 / .150 / .853 / .634 |
| Isotonic | .014 / .121 / .941 / .507 | .093 / .149 / .849 / .612 |

Ranking (AUC of right vs wrong) is unchanged by Platt (.736, .722) and slightly lower for isotonic (.733, .703; it makes ties). The map only changes the displayed number. What starts ticked is decided by the raw probability (`COPY_MIN_FIT`, `COPY_MIN_MARGIN`), so ticked precision and recall do not move.

## Decision: no app change

- On random tracks the map fixes the number (ECE .122 to .024). On unseen artists the gain is small (.109 to .082) and Brier does not move.
- The honest number would make "Select 80%+" tick many more rows (share .35 to .62 on tracks) at lower precision (.97 to .91, and .94 to .85 on unseen artists). That is a change to what the button ticks, not a pure label fix, and it was not shown to be better.
- Under-confidence is the safe direction. A user who trusts "80%" gets more than they were promised.
- A request-time fit would cost one extra `classify_playlist` run per internal holdout, about 0.5 s each on this library, so 8 runs add about 4 s. A fixed shipped map is free but was fitted on one library.

## Limits

- One person's library, 30 playlists. Both halves of the nested test come from that library, so it does not show that a map transfers to another listener.
- Halves are split by track or by artist, but a held-out track still trained the model when it was in the other half's library. The map sees only scores and outcomes.
- "Right" means the target holds the track. A suggestion for a playlist that would also suit the track counts as wrong.
- Only copy rows are measured. Confidence on `keep`, `possible_outlier` and other rows means something else.
- The 90-100 bin reads 1.000, which with repeated tracks is not a proof of certainty.

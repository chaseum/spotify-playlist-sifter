# Can a boosted tree tell a wrongly ticked orphan from a right tick? (Dec 19 2026)

Partly. A tree separates them clearly better than the logistic rule (AUC .86-.87 against .78 on the tracks holdout), and it cuts the wrong-copy share of orphans from .27-.33 to about .10 (tracks) and .05-.09 (artists, no artist features). But it does that by also unticking many right copies, so it only lowers manual fixes if a wrong copy costs more than one fix. Under the EVAL_ORPHANS definition (every fix costs 1) it raises fixes by 1.8-3.7 per 100. Not adopted. No app change was made.

Harness: `python -m ml.sifter_orphans_tree fixture.json docs/EVAL_ORPHANS_TREE.png`. It reuses `ml.sifter_orphans_learned` (cached real `classify_playlist` output, the rule re-application, the logistic model, the nested protocol) and `ml.sifter_orphans` (mix, counting, fix definition). Only copy ticks are touched: grouping is unchanged. Same private 30-playlist fixture; `us!` and `mixing and mashing` are never removed or targets.

![Fixes and wrong copies](EVAL_ORPHANS_TREE.png)

In the chart, rules are those chosen for cost 2, and the artists-holdout lines are without the two artist features.

## Method

- Model: `HistGradientBoostingClassifier` (depth 3, 100 iterations, learning rate .1, 40 rows per leaf, no early stopping, seed 0; nothing tuned), fitted on copy-ticked rows only, label = orphan. scikit-learn 1.9.0 was already in `.venv`.
- Features: the nine from EVAL_ORPHANS_LEARNED plus five more, all known at sort time without the track's own label: entropy and top-1 share of the normalized score vector over the candidate playlists, the friend-mix-class score (the model's score for the mix itself), how many other mix tracks are ticked into this track's top target, and the mean top fit of the other mix tracks by the same artist. The fixture has no audio features, so the audio distance to the target centroid was not tried.
- Logistic: the existing `fit_model` (nine features), same nested protocol.
- Nested like EVAL_ORPHANS_LEARNED: fit on seeds 11-18 (removal 0-3) with the held-out draw from one half of tracks or artists, report seeds 1-8 on the other half, both directions, counts summed. The cut (untick a copy at probability at or above it, tried .9 down to .05, or no untick) is chosen on the fit seeds only, separately for each cost below. Ties go to no untick.
- Leak: in the unseen-artist holdout the two artist-in-library features give the label away (see EVAL_ORPHANS_LEARNED), so that holdout is reported without them as the headline ("no artist" = both of those two features dropped, for logistic and tree). The with-them numbers are shown only to show the leak.
- Cost. Unweighted is the EVAL_ORPHANS definition: every fix costs 1, a wrong copy and an unticked right copy alike. An orphan costs 1 whether it is ticked or not, so unticking an orphan can never lower unweighted fixes; only unticking ordinary wrong ticks can. Weighted (an assumption, not measured): a wrong copy, orphan or ordinary, costs 2, because it is harder to undo. Weighted fixes = fixes + wrong copies.

## Results

Pooled over seeds 1-8 and both directions. Cost 1 = unweighted, cost 2 = wrong copy costs 2 (assumed). Rules are those chosen for cost 2. Headline rows: tracks holdout with all features; artists holdout without the two artist features. Wrong copy is the share of orphans that start ticked. Precision and recall are of the untick decision, positive = orphan, on rows the app ticks. Right lost is ordinary right ticks that got unticked (pooled count).

Fixes per 100 mix tracks, cost 1 / cost 2:

| Held out | Removed | Current | Logistic | Tree |
|---|---|---|---|---|
| Tracks | 0 | 27.2 / 36.5 | 28.5 / 37.4 | 29.3 / 37.1 |
| Tracks | 1 | 35.2 / 47.8 | 36.6 / 47.5 | 37.7 / 45.7 |
| Tracks | 2 | 40.6 / 55.5 | 41.8 / 54.9 | 44.6 / 52.5 |
| Tracks | 3 | 45.5 / 63.3 | 46.8 / 62.0 | 49.2 / 56.8 |
| Artists, no artist features | 0 | 29.9 / 36.5 | 31.2 / 36.8 | 32.5 / 37.1 |
| Artists, no artist features | 1 | 36.1 / 45.8 | 37.4 / 45.2 | 38.7 / 42.9 |
| Artists, no artist features | 2 | 42.8 / 55.1 | 44.0 / 53.1 | 45.3 / 50.6 |
| Artists, no artist features | 3 | 47.5 / 64.4 | 48.1 / 61.1 | 49.1 / 55.4 |

The same rules with the leaky artist features, artists holdout, cost 1 / cost 2 (not a result, see Leak): logistic 36.1 / 42.1, 42.8 / 48.6, 47.5 / 54.9; tree 36.6 / 42.2, 43.3 / 48.6, 47.9 / 54.5 for 1, 2, 3 removed.

Untick decision and wrong copies (removed 1, 2, 3; 0 removed has no orphans):

| Held out | Model | Wrong copy (current .30 .30 .33 tracks, .28 .27 .32 artists) | Precision | Recall | Right lost |
|---|---|---|---|---|---|
| Tracks | logistic | .218 .244 .271 | .36 .43 .50 | .28 .18 .19 | 185 185 216 |
| Tracks | tree | .095 .104 .097 | .36 .41 .53 | .69 .65 .71 | 400 666 708 |
| Artists, no artist | logistic | .216 .187 .238 | .22 .44 .54 | .21 .31 .26 | 224 235 195 |
| Artists, no artist | tree | .049 .079 .092 | .34 .48 .54 | .82 .71 .71 | 459 461 535 |
| Artists, with artist (leaky) | tree | .023 .035 .043 | .80 .86 .87 | .92 .87 .87 | 68 84 118 |

At 0 removed the tree rules still untick 72-572 ticks, all ordinary, of which 54-399 are right ticks, so with nothing missing it only costs.

Paired per seed, rule minus current, mean (min to max), seeds with fewer fixes of 8, tree (headline rows):

| Held out | Removed | Cost 1 | Cost 2 |
|---|---|---|---|
| Tracks | 1 | +2.2 (-0.2 to +5.5), 1 | -1.6 (-9.2 to +1.4), 4 |
| Tracks | 2 | +3.7 (+0.8 to +8.1), 0 | -2.4 (-9.7 to +1.7), 5 |
| Tracks | 3 | +3.4 (+1.3 to +6.6), 0 | -5.4 (-14.0 to +0.6), 7 |
| Artists, no artist | 1 | +2.6 (+0.5 to +4.2), 0 | -2.1 (-13.3 to +3.2), 5 |
| Artists, no artist | 2 | +2.7 (+0.6 to +6.0), 0 | -3.6 (-12.3 to +5.0), 5 |
| Artists, no artist | 3 | +1.8 (+0.5 to +2.9), 0 | -7.7 (-16.8 to -0.8), 8 |

Chosen cuts: for cost 1 every model chose no untick (the artists logistic with the leaky features aside), so under the EVAL_ORPHANS definition the best rule is the current one. For cost 2 the tree chose .1 or .2 (tracks .1 both directions). The tree's cut sits near the low end of the grid; .05 was tried and not chosen.

## Findings

- The tree does separate orphans better: AUC on ticked report rows .86-.87 (tracks) and .84-.85 (artists, no artist features), against .78-.79 and .71-.76 for logistic. The wrong-copy share falls from .30-.33 to about .10 (tracks; the logistic gets .22-.27) and from .27-.32 to .05-.09 (artists, no artist features).
- The separation is moderate, not sharp. At the chosen cut the precision is only .34-.54: about half of what it unticks is a right copy on an ordinary track. Right ticks lost: 400-708 pooled, tracks holdout. Fixes then depend only on how much a wrong copy costs.
- Break-even: with every fix costing 1 the tree loses (+1.8 to +3.7 per 100); at wrong copy = 2 it wins (-1.6 to -7.7 per 100, and in 7-8 of 8 seeds only at 3 removed). The weight 2 is an assumption; whether a wrong copy is really twice as costly was not measured.
- With nothing missing it can only lose (+0.2 to +0.8 at cost 2, +0.4 to +2.7 at cost 1), because there are no orphans to find. Whether a playlist is missing is not known at sort time, so the app cannot turn it on only when needed.
- No ablation was run, so it is not known whether the gain comes from the tree, from the five extra features, or both (the logistic has only the nine).

## What is and is not concluded

- Not concluded: a general gain. One listener, 30 playlists, 8 seeds, one fixture. Per-seed spread is wide (one removed playlist is 7 or 500 tracks), and 1 and 2 removed help in only 4-5 of 8 seeds at cost 2.
- Fit and report seeds drew removals from the same topical playlists, so a song could be an orphan on both sides. Fixed in the section below; the cost-2 gain stayed.
- Orphan labels come from the simulation (remove a playlist and see what happens). A real library has no such labels.
- No audio distance (fixture has no audio). No hyperparameter search. No tree ablation per feature.
- Weighted cost is an assumption. Unweighted, the EVAL_ORPHANS number, says do not.

## Recommendation: do not adopt

Under the definition this project uses to count fixes, unticking does not help, and the tree loses 1.8-3.7 fixes per 100 on removals. It would only pay if wrong copies cost clearly more than the right copies it unticks, and that was assumed, not measured. Wrong copies are hard to undo (EVAL_EXCLUSIONS), so the question is worth asking the user, but with precision near .5 it also removes right copies that listeners expect.

If a decision is made that a wrong copy is worth about two right ticks, the app change would be: fit the tree per library at sort time on simulated removals and holdouts (about 11,000 ticked rows from 32 simulated sorts; the fit itself took 0.1 s here and prediction about a millisecond per 500 tracks), add the five features to the classifier's output, and untick copies at probability .1-.2. The real cost is the 32 simulated sorts needed to make labels (each is a full `classify_playlist`, as slow as the sort itself, so tens of times the cost of a normal sort), and the extra code to build and cache the model per library. A cheaper start would be a fixed tree trained once offline, which this harness cannot validate on other libraries.

## Fit/report leak and the corrected split (Dec 19 2026)

Limit. In the numbers above, `ml.sifter_orphans.run` drew the removed playlists from all 28 topical playlists for every seed. Only the held-out tracks were split into fit and report halves. So a playlist removed in a fit seed could be removed again in a report seed, and the model was then scored on songs it was fitted on. That could flatter the tree.

Fix (harness only, no app code or constants). Per direction, the topical playlists are split into two disjoint halves. Fit seeds remove only from one half, report seeds only from the other. A report orphan is also skipped if the song is in any fit-half playlist, so no song is an orphan on both sides. The held-out split, features, model settings, cut grid and seeds are unchanged. The "current" rule moves too, because it now sees different removals (half as many playlists to pick from).

Same fixture, cost 1 / cost 2, removed 1, 2, 3. Old is the table above, new is the corrected split.

| Held out | Measure | Old | New |
|---|---|---|---|
| Tracks | Wrong-copy share, current | .30 .30 .33 | .30 .23 .26 |
| Tracks | Wrong-copy share, tree | .095 .104 .097 | .104 .090 .103 |
| Tracks | Untick precision | .36 .41 .53 | .63 .69 .67 |
| Tracks | Untick recall | .69 .65 .71 | .66 .61 .61 |
| Tracks | Fixes per 100, current | 35.2 / 47.8, 40.6 / 55.5, 45.5 / 63.3 | 34.8 / 48.2, 38.2 / 52.3, 45.5 / 62.5 |
| Tracks | Fixes per 100, tree | 37.7 / 45.7, 44.6 / 52.5, 49.2 / 56.8 | 35.9 / 45.2, 39.4 / 48.5, 47.0 / 56.1 |
| Tracks | Tree minus current, cost 1 | +2.2 +3.7 +3.4 | +0.9 +1.1 +1.4 |
| Tracks | Tree minus current, cost 2 | -1.6 -2.4 -5.4 | -2.4 -3.1 -5.6 |
| Artists, no artist features | Wrong-copy share, current | .28 .27 .32 | .27 .24 .24 |
| Artists, no artist features | Wrong-copy share, tree | .049 .079 .092 | .094 .091 .090 |
| Artists, no artist features | Untick precision | .34 .48 .54 | .26 .45 .53 |
| Artists, no artist features | Fixes per 100, current | 36.1 / 45.8, 42.8 / 55.1, 47.5 / 64.4 | 36.2 / 47.0, 39.3 / 51.3, 44.2 / 57.7 |
| Artists, no artist features | Fixes per 100, tree | 38.7 / 42.9, 45.3 / 50.6, 49.1 / 55.4 | 39.9 / 45.1, 41.8 / 47.2, 46.4 / 51.6 |
| Artists, no artist features | Tree minus current, cost 1 | +2.6 +2.7 +1.8 | +3.9 +2.6 +2.5 |
| Artists, no artist features | Tree minus current, cost 2 | -2.1 -3.6 -7.7 | -1.3 -3.5 -5.3 |

Reading it.

- The leak was real, but it did not create the cost-2 gain. For tracks the gain is the same or a little larger (-2.4 to -5.6 per 100, fewer fixes in 5, 6 and 8 of 8 seeds). For artists without the two artist features it is smaller at 1 and 3 removed (-1.3 and -5.3 against -2.1 and -7.7), fewer fixes in 3, 7 and 7 of 8 seeds.
- At cost 1 the tree still loses (+0.9 to +3.9 per 100). The recommendation is unchanged: do not adopt.
- The wrong-copy share of the tree is about .09-.10 in every row. It is now higher than before for artists at 1 removed (.094 against .049), which may be the leak.
- Untick precision for tracks rose (.63-.69). The tree cut moved from .1 to .2.
- With the wider cut the tree still unticks right copies: 166-347 pooled for tracks, 572 at most for artists.
- The chart and the older tables above were not redrawn; the new numbers are in this section. Still one listener, one fixture, 8 seeds, with the fit half now only 14 playlists.

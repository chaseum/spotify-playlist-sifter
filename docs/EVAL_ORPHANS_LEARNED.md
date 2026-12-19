# Can a learned rule fix the orphan problem? (Dec 19 2026)

Not as a learned rule. A small logistic model cannot tell an orphan from an ordinary track well enough to untick wrong copies, and what it does for grouping is done as well or better by simply lowering the grouping gate, at a cost in purity. No app change was made.

Harness: `python -m ml.sifter_orphans_learned fixture.json docs/EVAL_ORPHANS_LEARNED.png`. It reuses `ml.sifter_orphans.run` (mix, real `classify_playlist`, counting, fix definition from EVAL_ORPHANS). The classifier runs once per simulation; the harness keeps its output and re-applies a rule to it: which copy ticks stay, and which tracks are eligible for the real grouping function `_suggest_new_playlists`, which is called again on the new eligible set. With no rule it reproduces the real groups exactly (asserted on every run). Same private 30-playlist fixture; `us!` and `mixing and mashing` are never removed, targets or groups.

![Fixes, group recall and purity](EVAL_ORPHANS_LEARNED.png)

## Method

- Features per mix track, all known at sort time and none using the track's own label: top fit, gap to second, second fit, third fit, number of candidates (at most 3), log size of the top target, artist already in that target, artist in any playlist, log count of mix tracks by the same artist.
- One model: logistic regression (standardized, C=1), orphan or not, fitted on mix tracks the .3 gate keeps out of a group (best fit >= .3).
- Two cuts on its probability: untick a copy tick at `cut_a` or above; make a track eligible for grouping at `cut_b` or above even if its best fit is .3 or more. "Group only" uses `cut_b` alone.
- Nested like EVAL_TICK_RECALL: held-out draw from one half of tracks/artists, fit on seeds 11-18 (removal k = 0, 1, 2, 3 all included, so the model sees runs with nothing missing), scored on seeds 1-8 with the other half, both directions, counts summed. Cuts are chosen on the fit runs only: fewest fixes with orphan-group purity at least .85, tried on .2 to .8 (cut_b first, then cut_a).
- Refit gate: the same selection for the .3 gate over .4, .5, .6, .7, .8, .9, none (every unticked track eligible).
- "No artist features" repeats the learned rule without the two artist-in-library columns (see below).
- Nested "current" differs slightly from EVAL_ORPHANS because the held-out draw comes from half the tracks. The fit seeds remove different random playlists, but some playlists are removed in both fit and report seeds.

## Results

Counts summed over seeds 1-8 and both directions. Fixes are per 100 mix tracks. Wrong copy is the share of orphans that start ticked. Group recall is the share of orphans in a group of their own playlist, purity is that of orphan groups.

Fixes per 100 (current / learned / learned without artist features / refit gate):

| Removed | Tracks held out | Unseen artists held out |
|---|---|---|
| 0 | 27.2 / 27.2 / 27.5 / 27.2 | 29.9 / 29.9 / 30.0 / 29.9 |
| 1 | 35.2 / 31.7 / 31.5 / 30.2 | 36.1 / 27.9 / 32.7 / 30.8 |
| 2 | 40.6 / 35.3 / 35.1 / 32.5 | 42.8 / 31.4 / 37.7 / 34.9 |
| 3 | 45.5 / 38.9 / 38.6 / 35.7 | 47.5 / 33.3 / 41.3 / 38.0 |

Wrong copy, group recall, purity (tracks / artists), removed 1, 2, 3:

| Rule | Wrong copy | Group recall | Purity |
|---|---|---|---|
| current | .303 .299 .333 / .275 .271 .321 | .188 .214 .197 / .196 .240 .213 | .885 .910 .882 / .867 .891 .886 |
| learned | .292 .287 .324 / .027 .040 .049 | .431 .411 .387 / .743 .649 .621 | .796 .828 .824 / .918 .883 .850 |
| learned, no artist features | .260 .272 .309 / .273 .267 .316 | .462 .425 .398 / .427 .426 .393 | .803 .821 .821 / .805 .837 .838 |
| refit gate | .303 .299 .333 / .275 .271 .321 | .532 .512 .478 / .551 .523 .485 | .757 .791 .795 / .849 .855 .821 |

Paired per seed, fixes per 100, rule minus current: mean (min to max), seeds with fewer fixes of 8. Negative is better.

| Removed | Learned, tracks | Learned, artists | No artist features, tracks | No artist features, artists | Refit gate, tracks | Refit gate, artists |
|---|---|---|---|---|---|---|
| 0 | +0.02 (-0.09 to +0.18), 1 | +0.08 (-0.09 to +0.33), 1 | +0.37 (0 to +0.90), 0 | +0.17 (0 to +0.54), 0 | 0.00, 0 | 0.00, 0 |
| 1 | -2.8 (-11.4 to +0.2), 4 | -6.5 (-30.0 to +0.1), 4 | -2.9 (-13.6 to +0.6), 4 | -2.7 (-10.9 to +0.3), 4 | -4.0 (-16.4 to 0), 4 | -4.2 (-17.8 to 0), 4 |
| 2 | -4.6 (-12.4 to -0.4), 8 | -9.7 (-27.3 to 0), 7 | -4.7 (-13.9 to +0.1), 7 | -4.4 (-10.4 to +0.4), 7 | -7.0 (-19.0 to -0.3), 8 | -6.8 (-18.0 to -0.1), 8 |
| 3 | -5.8 (-14.6 to -1.8), 8 | -12.0 (-29.4 to -1.4), 8 | -5.9 (-15.9 to -1.6), 8 | -5.4 (-11.1 to -0.7), 8 | -8.6 (-20.1 to -1.9), 8 | -8.1 (-18.6 to -1.2), 8 |

With 1 removed, 4 of 8 seeds are unchanged: some seeds remove a small playlist whose orphans form no group under any rule.

Rules chosen on the fit seeds: `cut_b` was .2, the loosest value tried, in every fit; `cut_a` was .5 or .4 for tracks, .2 to .8 for artists (the two directions disagreed). The gate came out at .5 or .6. Because `cut_b` sits at the edge of the grid, a looser one might do more; it was not tried.

Groups offered with nothing removed (16 runs): tracks 46 current, 94 learned, 107 no artist features, 254 refit gate; artists 260, 293, 387, 403. These are extra new-playlist rows a listener sees when no playlist is missing. Fixes do not count them, because an ungrouped unticked track costs the same fix either way.

## Findings

- The model does not separate orphans from ordinary ticked tracks. Wrong copy falls only from .30-.33 to .26-.32 (tracks holdout) and does not move at all with the artist features dropped in the artists holdout. Its coefficients say what it finds: a high top fit and a high second fit mean "not an orphan" (an ordinary track), and (tracks holdout) a track whose artist has many tracks in the mix looks like an orphan (friend mixes cluster, and an orphan playlist is a cluster).
- The large artists-holdout result for the full learned rule (wrong copy .03-.05, recall .62-.74, fixes -6.5 to -12) is an artefact of the simulation. In the unseen-artist holdout every ordinary held-out track has an artist that is in no library playlist by construction, while orphans often have artists that are. "Artist in any playlist" therefore labels orphans almost perfectly, which a real friend's mix would not allow. Without those two features the artists result falls back to the tracks pattern (-2.7 to -5.4 fixes). Do not read the full artists column as a gain.
- For grouping, the learned rule and the refit gate are close in kind. Both let more orphans join groups (recall .19-.24 up to .39-.55), at the price of purity (.88-.91 down to .76-.83). The fit seeds met purity .85, but the report seeds did not; the drop does not transfer, in both methods. The learned rule keeps slightly more purity than the gate in tracks (.82 against .79) and loses fixes against it (35.3 against 32.5 at 2 removed). In the artists holdout the gate keeps more purity and wins fixes as well, once the artefact is removed.
- Fixes with nothing removed do not rise for the refit gate and rise by 0.0-0.4 for the learned rules (not in most seeds). The cost shows up as extra groups instead (46 to 94-254 for tracks).
- Unticking (cut_a) adds almost nothing on top of group only: tracks 27.2 vs 27.2 at 0, 31.7 vs 31.8, 35.3 vs 35.5, 38.9 vs 39.1.

## What is and is not concluded

- Not concluded: that grouping with a looser gate is good. It cuts fixes by 3-9 per 100 but lowers purity by .06-.12 and adds extra groups when nothing is missing. A group is unticked, so a wrong group costs a glance, not a bad copy; whether that trade is wanted is a product decision, not measured here.
- Not concluded: that orphans cannot be told apart by any model. Only nine tick-time features and one logistic model were tried. Trees were not tried (single model family, one library).
- Fit and report seeds draw different random removals, but the same 30 playlists, and some are removed in both. With so few playlists the model could learn a little about which ones are small. Eight seeds, one listener, one fixture; per-seed spread is wide (one removed playlist is 7 or 500 tracks).
- Limit found later: fit and report seeds could remove the same playlist, so the model was scored on some songs it was fitted on. Fixed in the harness (disjoint playlist halves, see EVAL_ORPHANS_TREE). Rerun: wrong copy for the logistic at 1, 2, 3 removed is .25 .18 .22 against current .30 .23 .26 (tracks), the fix gain over current stays (pooled, tracks: -4.7, -8.2, -10.8 per 100 for the full learned rule, against -3.5, -5.2, -6.6 before), and the verdict does not change. The tables above are the first run.
- Wrong copy, the costly kind (EVAL_EXCLUSIONS), is unchanged in every honest comparison. No rule here lowered it.

## Recommendation: do not adopt

The learned rule does not do what it was for: it cannot find the orphans that are ticked wrongly (.30-.33 become .26-.32), its grouping gain over refitting one constant is negative on fixes and not better on purity, and its big artists-holdout numbers come from a feature the simulation leaks. A learned rule would also have to be fitted on one library, as in EVAL_TICK_RECALL.

If a change is wanted at all, the app change would be only `WEAK_OTHER_FIT` for grouping (not the same constant as the ticking logic uses for `keep`): about .5-.6 in `classify_playlist`'s `no_strong_fit and bestOtherFit < WEAK_OTHER_FIT` test, roughly 3-9 fewer fixes per 100 with 1-3 playlists missing, orphan-group purity .76-.86 instead of .87-.91, more groups when nothing is missing (46 to 254 in 16 runs for tracks). That is a separate product decision and was not made here.

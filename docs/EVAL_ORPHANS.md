# What happens to tracks whose whole playlist is missing? (Dec 19 2026)

Measured, not changed. When a friend's mix holds tracks whose home playlist is not in the library, about a third of those tracks start ticked into a wrong playlist, about half are left alone with no new-playlist offer, and only 17-25% are offered in a new-playlist group of their own playlist. Manual fixes per 100 tracks rise from about 27 to 35-48.

Harness: `python -m ml.sifter_orphans fixture.json docs/EVAL_ORPHANS.png`. Private 30-playlist fixture, seeds 1-8, 1, 2 or 3 random playlists removed per seed (never `us!` or `mixing and mashing`; the draw is seeded, so the same playlists leave for both holdouts). The mix is the usual `ml.sifter_holdout` holdout (15% of the remaining playlists' tracks, or of their artists, taken out of the library) plus the orphans: tracks of the removed playlists that sit in no remaining playlist. Tracks of a removed playlist that a remaining playlist also holds are not orphans and are not added. The mix is sorted by the real `classify_playlist` (`sort_only`). The new-playlist groups are the real `newPlaylistSuggestions` it returns, so no grouping logic is reimplemented. The holdout draw is copied from `sort_held_out` (about ten lines) because that function cannot add orphans to the mix.

![Orphans and fixes](EVAL_ORPHANS.png)

## Results

Counts are pooled over seeds 1-8. Orphan shares are of all orphans. Purity is the share of a group's tracks that are orphans of one removed playlist (that playlist is the group's best match); a group counts as an orphan group when at least half its tracks are. Fixes are per 100 mix tracks (definition below); the range is the lowest and highest single seed.

| Held out | Removed | Mix | Orphans | Ticked wrong | In a group of its own playlist | Unticked, no group | Fixes per 100 | Seed range |
|---|---|---|---|---|---|---|---|---|
| Tracks | 0 | 4456 | 0 | | | | 27.4 | 24.4-30.2 |
| Tracks | 1 | 5090 | 746 | .314 | .178 | .508 | 34.8 | 26.3-49.9 |
| Tracks | 2 | 5782 | 1561 | .270 | .229 | .498 | 40.9 | 29.9-58.1 |
| Tracks | 3 | 6346 | 2224 | .336 | .173 | .482 | 45.8 | 30.6-63.2 |
| Artists | 0 | 4313 | 0 | | | | 26.5 | 21.9-30.0 |
| Artists | 1 | 4898 | 746 | .252 | .208 | .540 | 37.5 | 26.3-59.9 |
| Artists | 2 | 5549 | 1561 | .270 | .245 | .482 | 43.8 | 31.1-60.5 |
| Artists | 3 | 6217 | 2224 | .328 | .221 | .435 | 47.8 | 29.4-66.9 |

A further .000-.016 of orphans sit in a group of some other playlist. Per-seed spread is wide because one removed playlist can be 7 tracks or 500: wrong ticks range 0-.54 of orphans and own-playlist grouping 0-.69.

Groups, pooled (tracks / artists holdout):

| Removed | Groups | Orphan groups | Purity of all groups | Purity of orphan groups |
|---|---|---|---|---|
| 1 | 47 / 144 | 27 / 25 | .545 / .128 | .905 / .864 |
| 2 | 77 / 156 | 58 / 56 | .734 / .316 | .893 / .852 |
| 3 | 73 / 175 | 61 / 69 | .785 / .349 | .880 / .867 |

Seed ranges of orphan-group purity are 0-1.0 for 1 removed (some seeds make no orphan group) and .61-1.0 for 3 removed. Purity of all groups is low in the unseen-artist holdout because the unseen artists in the mix form groups too (133 groups with nothing removed, against 23 for random tracks): 3 or more held-out tracks that share an artist and fit nothing at .3. Those are right tracks in a group the listener does not need, and they stay unticked.

Recall of orphans in a group of their own playlist is the "in a group" column: .17-.25. Of the orphans left unticked and ungrouped, 73-78% have an existing playlist that fits them at .3 or more (for example 278 of 379, tracks, 1 removed). The classifier only groups a no_strong_fit track when its best fit is under `WEAK_OTHER_FIT` (.3), so these tracks are not eligible for a group, and below the copy threshold they stay as plain unticked rows with a weak top-1.

## Fix definition

Per mix track, divided by all mix tracks (held-out plus orphans), times 100:

- Held-out track with a home in the library (as in EVAL_TICK_RECALL): 1 if it starts ticked into a playlist that does not hold it, or if it is left unticked but its top-1 candidate was right. A track in a new-playlist group is unticked, so it costs 1 when its top-1 was right.
- Orphan: 1 if it starts ticked (every such tick is wrong, since no home exists). 1 if it is unticked and is not in a group whose best match is one of the removed playlists holding it. 0 if it is in such a group. The group is counted as one tick by the user, so its own box (unticked by default) costs nothing here.

The "if groups were not offered" lines in the chart add 1 back for each orphan in a correct group. With nothing removed the definition is EVAL_TICK_RECALL's (27.4 against 27.2 there for tracks).

## Checks

- `us!` and `mixing and mashing` were never a target or an alternative in any of the 48 removal runs (0 suggestions offered them), and were never removed.
- Every suggested group had a non-blank name and 3 or more tracks, so each can be created. Groups never share tracks.
- No clear bug found. The 73-78% above is a design gap rather than a bug: the .3 grouping gate is what keeps those orphans out of a group.

## What is and is not concluded

- With a missing playlist, the copy rule ticks 25-34% of orphans into the wrong place. A wrong copy is the costly kind (see EVAL_EXCLUSIONS), so this is the main cost of a gap in the library.
- The new-playlist groups that form around orphans are mostly right (purity about .85-.90) but cover under a quarter of them. Grouping lowers fixes by 2.6-7.9 per 100.
- Not concluded: any threshold change. Whether grouping tracks with a weak existing fit would stay as pure was not tested, nor whether an orphan with a copy tick could be told apart from an ordinary one.
- One listener, 30 playlists, random removals. Playlist size varies from 7 to 500 tracks, so 8 seeds is a thin sample per k. The three k values reuse the same seeds, so they are not independent.
- Orphan groups are matched to the removed playlist by majority, so a group of two merged removed playlists counts the larger share as pure.

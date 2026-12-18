# Playlist cleaning prototype (Dec 16 2026)

Read-only: `ml/sifter_clean.py` flags tracks in a playlist that the sift model fits better
elsewhere or nowhere. No UI, no writes, no Spotify calls. Reuses `playlist_model`
(cross-validated membership model), the sift no-topic rule and the excluded-playlist
convention. The older `possible_outlier` action in `playlist_classifier` needs an own fit
< 0.1 plus another fit >= 0.5 and is skipped on the sift path, so it is not reused as a ranking.

## Method

- Score = share of the track's fit mass that lies outside its own homes: with p the
  normalised fit, `outside / (outside + p_here)`, `outside` summing the playlists that do not
  hold the track. The track is scored by a model that never saw it, and all tracks of an
  artist sit in one fold, so siblings do not leak either (`groups` in `membership_probabilities`).
- Playlists with no topic (`us!`, `mixing and mashing`, and any the model finds incoherent)
  and user-excluded playlists are never flagged and never a destination; they still teach the model.
- Evaluation: replace 100 random memberships (A, track) by (B, track), B a topical playlist
  that does not hold the track (tracks in several playlists can be picked), rescore, and flag
  the top share of all (playlist, track) pairs. Fixture: 30 playlists, 3,585 scorable entries,
  ReccoBeats audio from the local cache for ~81% (no network). Chance precision = planted
  share = about 2.8%.
- Baseline: weighted share of a playlist's other tracks sharing the track's artist/genre
  tokens (leave-one-out). Forms tried on seeds 1-12: `1 - own`, `best other - own`, each
  with and without IDF weights. `1 - own` won (IDF made no difference); it is reported below.

## Multi-playlist bias (found and corrected)

Unplanted fixture, top 3% of entries flagged, by number of playlists holding the track
(share of entries 85% / 12% / 3%):

| score | 1 home | 2 homes | 3+ homes |
|---|---|---|---|
| `1 - own` (first version) | 2.3% | 5.4% | 11.6% |
| best other - own | 3.0% | 3.6% | 0.0% |
| outside share (used) | 2.8% | 3.4% | 7.1% |

`1 - own` penalises shared tracks because fits sum to 1 across playlists. The outside share
removes the other homes' mass; on seeds 1-12 (with multi-home planting) it also beat the other
two (p@3% .48 vs .46 and .23). A small residual remains for 3+ homes (about 0.2% of entries).

## Final results

Seeds 404/505/606/707/808, run once; median [min-max]. This supersedes the earlier table
(seeds 101/202/303): that one planted only single-home tracks, which hid the multi-home bias,
and compared against a baseline that was below chance at low flag rates.

| flag rate | model precision | model recall | baseline precision | baseline recall |
|---|---|---|---|---|
| 1% | .67 [.61-.75] | .24 [.22-.27] | .20 [.12-.22] | .08 [.05-.09] |
| 2% | .54 [.50-.57] | .38 [.36-.41] | .20 [.19-.22] | .16 [.15-.18] |
| 3% | .44 [.39-.46] | .47 [.42-.49] | .23 [.21-.27] | .28 [.26-.33] |
| 5% | .31 [.28-.32] | .56 [.50-.57] | .19 [.17-.23] | .38 [.35-.46] |
| 10% | .17 [.17-.19] | .62 [.60-.68] | .15 [.14-.16] | .62 [.58-.65] |

True home (playlist A) rank among destinations: model top-1 .54 [.43-.56], top-3 .70
[.59-.76], median rank 1 [1-2]; baseline top-1 .47, top-3 .73, median rank 2. Destination
suggestion is not clearly better than the baseline.

Precision is a lower bound: real playlists hold unplanted misfits, and a flag on one counts
as a miss. Without artist-grouped folds numbers are higher, because same-artist siblings
inflate a track's fit to its own playlist.

Runtime: about 6 s per scoring run on the full 4k-track library (single thread).

## Reading

The model beats the corrected baseline by about 2x precision at 1-3% (chance 2.8%). Good
enough to show as a ranked "review these" list of the top 2-3% of entries (roughly half are
planted misfits on this test, probably more on real data). Beyond 5% flags are mostly noise,
and the suggested destination is right at top-1 only about half the time.

## Existing `possible_outlier` rule vs the learned score (Dec 16 2026)

Question: should the app's `possible_outlier` (own fit < 0.1 and best other fit >= 0.5) use the
outside-share score? Measured through `classify_playlist` as the app runs it (one playlist as
source, the other 29 as comparison, `sort_only` False, outlier detection on, no-topic playlists
excluded), on every topical playlist in turn, with the planting of `plant()` (100 moved
memberships, 4,039 entries scored). The learned score used the same fit with folds grouped by
artist, and a flag threshold per playlist that is a fixed score (chosen on seeds 1-12), so
small playlists need no share. Scores from the per-playlist run match the library-wide run
(same rows, same classes). Entries of playlists the artist-grouped model finds topicless are
never flagged by the learned score and count as misses.

Final seeds 909/1010/1111, run once, median [min-max]:

| flag rule | flagged | precision | recall | wrong flags | planted ending as copy |
|---|---|---|---|---|---|
| current rule (0.1 / 0.5) | 7.8% [7.7-8.0] | .18 [.18-.19] | .59 [.58-.59] | 259 [251-268] | 0 [0-1] |
| learned, threshold for the rule's rate (seeds 1-12) | 7.0% [6.7-7.1] | .21 [.17-.23] | .57 [.49-.66] | 216 [215-238] | |
| learned, top 3% by rank | 3.0% | .38 [.35-.39] | .47 [.42-.47] | | |
| learned, threshold for 3% (seeds 1-12) | 2.6% [2.3-2.6] | .41 [.40-.42] | .42 [.39-.43] | 63 [55-63] | |
| current rule retuned to about 3% (fit < 0.02, other >= 0.54, seeds 1-12) | 2.9% [2.9-3.3] | .41 [.38-.47] | .56 [.44-.56] | 72 [63-79] | 0 [0-1] |

Seeds 1-12 for the current rule: 7.7% flagged, precision .19 [.17-.22], recall .59 [.51-.68].
Of the planted misfits the rule flags, the suggested target is the original playlist for about
half (50 of 100 moved, median).

Decision: no app change. At the rule's own flag rate the learned score is no better
(precision .18 vs .21 with ranges overlapping). Its advantage appears only at a lower flag
rate, and the existing rule reaches the same precision there by tightening its two constants
(.41 vs .41), without another model fit. The rule's real flaw is flagging 7.7% of a playlist
(mostly wrong). Not changed here; the constants were tuned by grid on seeds 1-12 and need
a decision before they move.

Runtime of the preview scoring step (`classify_playlist`, one source playlist, 29
others, single thread): 1.2-1.6 s, unchanged since the app is. The learned score would add a
second artist-grouped model fit of 1.1-1.5 s per preview (about double), unless the grouped
folds replaced the current ones, which would also change the `sort_only` path.

Before moving the constants: changing them alone is unsafe. Every row they stop flagging has
other fit >= 0.5 and own fit < 0.1, so it falls through to `copy_to_playlist`, whose rows start
ticked in the review table (outlier rows do not). The "planted ending as copy" column does not
show this, because the rows affected are mostly unplanted. The change needs those rows to stay
unticked and out of the new-playlist suggestions, with a test for both.

## Outlier rule tightened (Dec 16 2026)

Remeasured on this base (related artists on, but the fixture and cache hold none, so the
no-related fallback is what ran; same code path as before). Old rule on seeds 909/1010/1111:
7.8% flagged, precision .18, recall .58 (matches the table above). Constants chosen on seeds
1-12 (grid own 0.01-0.05 x other 0.5-0.8, nothing dominated): own < 0.02 and other >= 0.54 gives
3.0% flagged, precision .39, recall .50 there (old: 7.6%, .19, .59). Fresh seeds 1212/1313/1414,
run once, old -> new: flagged 7.7% -> 2.9%, precision .19 -> .41, recall .59 -> .49, wrong flags
249 -> 69. The rule now is `OUTLIER_MAX_CURRENT_FIT = 0.02`, `OUTLIER_MIN_OTHER_FIT = 0.54`.
Rows the old rule flagged and the new one does not (about 190 per seed, 8-14 of them planted)
fall through to `copy_to_playlist`. In this (not-mixed, "does not belong") mode a pre-ticked
copy would mean the app asserts the track also belongs elsewhere and adds it to another playlist
on Apply, which the check never claims; so nothing starts ticked here, copies included, and the
user ticks what they want. The mixed-playlist mode is unchanged (copies start ticked; its
classifier output is identical before and after on the same inputs). Dropped rows are never
`no_strong_fit`, so they stay out of new-playlist suggestions.

## Per-playlist planting, untouched playlists (Dec 17 2026)

`ml/sifter_clean_untouched.py`: about 2/3 of the topical playlists each receive 3% of their size
in tracks moved in from other playlists (the track leaves its source); the other third stay
untouched. Scored with `score_items` (the learned outside-share score, artist-grouped folds).
Fixture: 30 playlists, about 3,550 scorable entries, 78-99 planted per seed. Seeds 11/22/33/44/55,
run once, median [min-max]. No audio: the ReccoBeats cache is empty in this checkout, so this is
the token-only model (the Dec 16 tables above had audio for ~81% of tracks). `us!` and
`mixing and mashing` are never flagged and never suggested (checked: 0 entries).

| flag rate | precision | recall | untouched entries flagged | share of flags landing in untouched playlists |
|---|---|---|---|---|
| 1% | .44 [.36-.49] | .17 [.16-.20] | 1.2% | .42 [.27-.49] |
| 2% | .37 [.24-.42] | .30 [.22-.35] | 2.3% | .35 [.20-.49] |
| 3% | .28 [.22-.33] | .35 [.30-.43] | 3.1% | .36 [.22-.48] |
| 5% | .20 [.18-.23] | .40 [.38-.49] | 5.1% | .39 [.24-.43] |
| 10% | .13 [.12-.15] | .56 [.51-.60] | 11.5% | .43 [.24-.44] |

Suggested home (true source playlist): top-1 .44 [.43-.56], top-3 .66 [.62-.75], median rank 2.
Runtime: about 0.3 s per scoring run without audio (about 3 s for the whole 5-seed script).

Reading: untouched playlists are flagged at about the global flag rate, so the score does not
tell a clean playlist from a dirty one; the flags there are not all false (real playlists hold
their own odd tracks, which the eval cannot label), so "untouched flagged" is an upper bound on
false flags. This is lower than the Dec 16 table; possible causes are the spread of plants over
many small playlists and the missing audio, not separated here. The ranking is useful for a short review list
(top 1-2%), not for automatic removal.

What would improve it, in order of expected gain:
- Audio for the whole library (ReccoBeats/Deezer cache filled by earlier sifts): the model
  already uses it; the Dec 16 tables had it and show higher precision, but under a different
  planting protocol, so the gain is not isolated (rerun with the cache filled to measure it).
- Per-playlist calibration instead of one global rank: score each track against its own playlist's
  distribution of scores (a playlist with many odd tracks should not crowd out the list).
- A learned destination ranker trained on the library itself (the model's `ranked` list is right
  at top-1 only about half the time); related-artist/co-occurrence signals as extra tokens.
- Real labels: tracks the user removes or moves in the app are the ground truth that planting
  only approximates.

## Per-playlist calibration of the misfit score (Dec 17 2026) - negative result, no app change

Same protocol as the section above (`ml/sifter_clean_untouched.py` planting, seeds 11/22/33/44/55,
same flag rates, token-only model, same scores). The outside-share score of each entry was re-scored
against the other entries of its own playlist, leave-one-out (the entry itself is left out of the
playlist's statistics); playlists with fewer than 4 scored entries get score 0. Variants, all
run once (no tuning on these seeds except the 0.05 spread floor, fixed before the run):
- z: `(s - mean_others) / (std_others + 0.05)`
- mad: `(s - median_others) / (1.4826 * MAD_others + 0.05)`
- pct: share of the other entries of the playlist with a lower score (a per-playlist rank)

Precision / recall, median over 5 seeds (per-seed range in the text below):

| flag rate | current p / r | z p / r | mad p / r | pct p / r |
|---|---|---|---|---|
| 1% | .44 / .17 | .42 / .16 | .42 / .16 | .44 / .18 |
| 2% | .37 / .30 | .28 / .23 | .24 / .20 | .39 / .33 |
| 3% | .28 / .35 | .25 / .27 | .18 / .20 | .37 / .39 |
| 5% | .20 / .40 | .19 / .40 | .13 / .24 | .24 / .47 |
| 10% | .13 / .56 | .12 / .50 | .10 / .42 | .14 / .58 |

Untouched-playlist entries flagged (current / z / mad / pct): 2%: .35 / .14 / .10 / .35 (these
are shares of flags in untouched playlists; they drop for z and mad because those flags move to
playlists with plants, but precision falls too, so the extra flags there are not the planted ones).

Reading:
- z and mad are worse than the current score at every rate from 2% (precision .37 -> .28 / .24 at
  2%, recall lower in all but 5%/z). Standardising by a playlist's spread amplifies noise in small
  or tight playlists (a few points of score decide the z value) and demotes real plants in loose ones.
- pct beats the current score at 3% (.37 vs .28, higher in all 5 seeds) and 5% (.24 vs .20, all
  5 seeds), is mixed at 1-2% (2%: higher in 4 of 5 seeds, 1%: 2 of 5), with recall equal or higher.
  I do not count this as a clear win: a per-playlist rank is a per-playlist quota, and this
  protocol plants a fixed 3% of each receiver, so a proportional quota fits the test by
  construction. The "untouched flagged" share is unchanged (.35 at 2%), i.e. it still does not
  tell clean from dirty playlists, which was the aim. A real playlist's misfits are not
  proportional to its size, so the gain may not carry over; this needs real labels (tracks
  the user removes in the app) to decide.
- The app's cleaning check (`playlist_classifier` outlier rule) does not use `score_items`, so
  nothing could be wired in without also adopting the artist-grouped second fit noted above.

Decision: no app code change; the evaluation script and the score are unchanged. Open: per-playlist
rank deserves a retest when real removal labels exist, and with audio in the cache.

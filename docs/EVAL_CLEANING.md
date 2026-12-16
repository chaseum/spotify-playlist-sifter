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

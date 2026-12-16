# Playlist cleaning prototype (Dec 16 2026)

Read-only: `ml/sifter_clean.py` flags tracks in a playlist that the sift model fits better
elsewhere or nowhere. No UI, no writes, no Spotify calls. Reuses `playlist_model`
(cross-validated membership model), the sift no-topic rule and the excluded-playlist
convention; the older `possible_outlier` action in `playlist_classifier` is only used on the
sift-preview path and needs a very low own fit (< 0.1) plus another fit >= 0.5, so it is
not reused as a ranking.

## Method

- Score = `1 - P(track in its own playlist)`; higher means more of a misfit. The track is
  scored by a model that never saw it, and all tracks of the same artist sit in the same
  fold, so siblings do not leak either (`groups` in `membership_probabilities`).
- Playlists with no topic (`us!`, `mixing and mashing`, and any the model finds incoherent)
  and user-excluded playlists are never flagged and never a destination; they still teach the model.
- Evaluation: move 100 random single-home tracks from playlist A to a different topical
  playlist B, rescore, flag the top share of all (playlist, track) pairs. Fixture: 30
  playlists, 4,171 entries, ReccoBeats audio from the local cache for ~81% (no network).
- Tuned on seeds 1-12 (choices: artist-grouped folds for honesty, `1 - own` beats
  `best other - own`). Final numbers below were run once on seeds 101/202/303: median
  [min-max].
- Baseline: leave-one-out share of the playlist's other tracks sharing the track's
  artist/genre tokens, best other playlist minus own.

## Held-out results

| flag rate | model precision | model recall | baseline precision | baseline recall |
|---|---|---|---|---|
| 1% | .69 [.53-.72] | .25 [.19-.26] | .02 [.00-.10] | .01 [.00-.04] |
| 2% | .54 [.44-.54] | .39 [.32-.39] | .01 [.01-.05] | .01 [.01-.04] |
| 3% | .45 [.38-.45] | .48 [.41-.48] | .03 [.03-.04] | .04 [.03-.05] |
| 5% | .32 [.30-.33] | .59 [.54-.59] | .10 [.09-.11] | .20 [.18-.22] |
| 10% | .20 [.18-.20] | .71 [.63-.73] | .08 [.07-.09] | .34 [.27-.36] |

True home (playlist A) rank among the model's destinations: top-1 .47 [.45-.56], top-3 .78
[.70-.81], median rank 2 (baseline top-1 .49, top-3 .76, median 2). Planted tracks are
about 2.8% of entries.

Precision is a lower bound: real playlists hold unplanted misfits, and a flag on one counts
as a miss here. Without artist grouping (leaky, not used) numbers are higher (precision .57
and recall .69 at 3%), which shows how much same-artist siblings inflate a track's fit to
its own playlist.

Runtime: about 3.6 s per scoring run on the full 4k-track library (single thread).

## Reading

Good enough to show as a ranked "review these" list, not to act on blindly: top ~2-3% of
entries (about 1 in 2 flags is a real misfit on this planted test, probably more on real
data). Beyond 5% flags are mostly noise. Weak spot: suggesting the destination, where the
right home is top-1 only about half the time.

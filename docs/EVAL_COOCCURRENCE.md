# Co-occurrence models vs the baseline: not adopted (Dec 16 2026)

Tried on `ml.sifter_holdout` (real classify_playlist, seeds 1-8, 30 playlists, 3,716 tracks,
cached ReccoBeats audio for 81%, Deezer librosa for 48%):

- REACTA-style (arXiv 2507.17356): MLP from audio features to a 16-d playlist co-occurrence
  embedding (SVD), scored against playlist centroids.
- Fused vector (after Spotify's generalized user representations post): audio + metadata SVD +
  same-artist co-occurrence into a 64-unit head.
- Each alone, and stacked with the baseline by a logistic regression fit on out-of-fold scores.

Leakage: co-occurrence and every head, stacker included, use only filed training rows.
Held-out tracks are removed from all playlists (label rows all zero, asserted), and a track
never counts in its own artist co-occurrence. Unlabeled held-out features do enter the
scaling/TF-IDF fit, as in the baseline.

Mean over 8 seeds (top1 / top3 / copy precision / copy rate):

| model | random tracks | unseen artists |
|---|---|---|
| baseline | .731 / .910 / .878 / .661 | .585 / .810 / .832 / .447 |
| REACTA alone | .390 / .599 / .780 / .082 | .285 / .493 / .750 / .041 |
| REACTA + baseline | .728 / .912 / .872 / .677 | .588 / .814 / .815 / .476 |
| fused alone | .732 / .913 / .897 / .569 | .557 / .798 / .800 / .371 |
| fused + baseline | .745 / .922 / .872 / .698 | .600 / .831 / .801 / .494 |

Fused + baseline is the only candidate: top1 +.013 (better on 7/8 seeds) / +.015 (6/8),
top3 +.012 / +.021 (8/8 both). But precision drops .007 / .032 (worse on 7/8 unseen-artist
seeds), seed-to-seed std on unseen artists is about .07, and it adds five MLP fits per sift.
Not a clear enough win. Precision at matched copy rate was not measured; check that first if
revisiting. REACTA's co-occurrence comes from far more playlists than the 30 here.

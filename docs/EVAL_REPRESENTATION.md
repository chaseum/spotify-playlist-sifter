# Generalized-representation model vs the baseline: not adopted (Dec 16 2026)

Source: Spotify Research, "Generalized user representations for large-scale recommendations"
(Sept 2025). Separate audio and collaborative encoders make track embeddings. These are fused
with other signals. A denoising autoencoder compresses the fused vector and reconstructs it,
and light task heads read the frozen code.

Harness: `python -m ml.sifter_representation fixture.json cache.db [seeds] [related.json]`.
It runs the real classify_playlist through ml.sifter_holdout on seeds 1-8 (30 playlists,
3,716 tracks). `prec@rate` is the precision of the N most confident top picks, where N is the
baseline's copy count on that seed. This compares precision at a matched copy rate.

## Audit of the first attempt (`fused + base`, branch claude/dec16-cooccurrence)

- Not faithful to the post. It has no autoencoder, no denoising and no reconstruction.
  Audio is the raw standardized feature vector, not a learned encoder. The "collaborative"
  block is the mean playlist label of other tracks by the same artist, which is target
  encoding, not an embedding learned from co-occurrence. The "head" is a supervised MLP
  trained end to end, not a light head on a frozen representation.
- No leakage found. Held-out rows never train, artist co-occurrence is leave-one-out, and
  the stacker uses out-of-fold scores. The baseline is cross-validated too.
- Scaling: blocks were concatenated unstandardized. Audio was divided by sqrt(d), metadata
  was multiplied by 2, and co-occurrence includes log1p(count), which is unbounded.
- Unfair comparison: it copies more often (unseen .494 vs .447), so the raw precision drop is
  partly a rate effect. At matched rate: seen .885 vs .878 (+.007, 7/8 seeds), unseen .821 vs
  .832 (-.011, 4/8). The top1/top3 gains stand.

## Faithful small-scale version (`ml/sifter_representation.py`)

- Audio encoder: PCA (16, whitened) of the standardized audio. Zero when a track has no audio.
- Collaborative encoder: playlist factors from an SVD of training playlist-playlist
  co-occurrence. A track's playlist profile comes from the training tracks that share its
  tokens, leave-one-out, and is projected onto those factors.
- Other signals: a 32-d SVD of the TF-IDF tokens.
- Each block is standardized to unit total variance and then concatenated.
- Denoising autoencoder: one 32-unit hidden layer. The training input has whole modalities
  dropped (p=.3) plus Gaussian noise, and the target is the clean vector.
- Head: one-vs-rest logistic regression on the code. A logistic stacker fit on out-of-fold
  scores combines it with the baseline.

Mean over 8 seeds (top1 / top3 / copy precision / copy rate / prec@rate):

| model | random tracks | unseen artists |
|---|---|---|
| baseline | .731 / .910 / .878 / .661 / .878 | .585 / .810 / .832 / .447 / .832 |
| repr alone | .671 / .871 / .839 / .517 / .793 | .522 / .756 / .720 / .391 / .700 |
| repr + base | .728 / .912 / .863 / .692 / .874 | .584 / .815 / .799 / .473 / .820 |
| first attempt (fused + base) | .745 / .922 / .872 / .698 / .885 | .600 / .831 / .801 / .494 / .821 |

The faithful version is no better than the baseline. The 32-d bottleneck throws away the
sparse artist and album identity that the linear baseline relies on.

## What cannot be reproduced without Spotify's data

The post's encoders learn from listening and playlist co-occurrence across hundreds of
millions of users. Its time scales (6 months, 1 month, 1 week), onboarding, demographic and
context features, and audio embeddings learned from raw audio are not available here. In this
library, a held-out track sits in no playlist, so its collaborative signal has to come
through shared tokens. The post's gains come from that external scale, not from the
autoencoder.

## More listening data: Deezer related artists (public API, no account)

For 945 of the 1,005 artists, related artists were fetched from Deezer, which derives them
from listening. Only ISRCs and Deezer artist ids were sent, and the results are cached
outside git. Each track gets `rel:<own artist>` plus `rel:<related>` tokens. The weights
(0.5 with decay, top 20) were fixed in advance and not tuned.

| model | random tracks | unseen artists |
|---|---|---|
| base + related tokens | .745 / .918 / .878 / .692 / .890 | .617 / .828 / .835 / .508 / .868 |
| delta vs base (seeds better) | +.013 (7/8) / +.008 / .000 / +.030 / +.011 (8/8) | +.032 (8/8) / +.019 (8/8) / +.002 / +.061 / +.035 (8/8) |

Feeding the same tokens only to the representation's collaborative encoder (repr + base +
related) gives .737 / .917 / .859 / .698 / .876 on random tracks and .604 / .830 / .791 / .487 /
.823 on unseen artists. Top1 and top3 go up, but precision at matched rate does not (-.009, 4/8).
The plain baseline uses the extra evidence better.

This is the only clear win, and it comes from the extra data, not from the architecture. It is
wired into sift preview (`audio_features.start_related_artists`): 2 calls per new artist,
cached 30 days, sharing the Deezer rate limit. A sift waits at most 5 s for it; a cold cache
fills in the background and counts fully from a later sift.

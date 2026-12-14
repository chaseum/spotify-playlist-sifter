# Holdout with and without ReccoBeats audio (Dec 13 2026)

Real library fixture, `ml.sifter_holdout` report seeds, 3,698 tracks, audio for 81%.
Reproduce: `python -m ml.sifter_holdout data/eval_fixture.json --recco`

| holdout | audio | top1 | top3 | copy rate | copy precision |
|---|---|---|---|---|---|
| unseen artists | none | .505 | .745 | .398 | .761 |
| unseen artists | ReccoBeats | .554 | .795 | .512 | .747 |
| random tracks | none | .694 | .874 | .642 | .838 |
| random tracks | ReccoBeats | .702 | .892 | .721 | .819 |

Audio weight, tree blend, leaf size and token dimensions were swept on seeds 1-8: all
changes were within noise, so no constant changed.

Not measured: Deezer preview (librosa) features, and Last.fm tags (no API key in the local
.env, so the app currently gets no tags at all).

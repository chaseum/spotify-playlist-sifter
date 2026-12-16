import numpy as np

from ml import sifter_representation as sr


def _library(rows=60, playlists=3):
    rng = np.random.default_rng(0)
    labels = np.zeros((rows, playlists), int)
    labels[np.arange(rows), np.arange(rows) % playlists] = 1
    tokens = [{f"artist:a{r % 12}": 1.0, f"genre:g{r % playlists}": 1.0} for r in range(rows)]
    audio = [{"energy": float(rng.random()), "tempo": float(rng.random())} for _ in range(rows)]
    return tokens, audio, labels


def test_collaborative_vector_ignores_own_label():
    from sklearn.feature_extraction import DictVectorizer

    tokens, _, labels = _library()
    tokens[0] = {"artist:only-me": 1.0}  # shares nothing: only its own label could place it
    x = DictVectorizer().fit_transform(tokens).tocsr()
    vectors = sr.collab_code(x, labels, np.arange(len(labels)))
    assert np.allclose(vectors[0], 0.0)
    assert np.abs(vectors[1:]).sum(axis=1).min() > 0


def test_scores_unseen_rows_and_normalizes():
    tokens, audio, labels = _library()
    labels[:6] = 0  # unsorted tracks: scored, never trained on
    p = sr.membership_probabilities(tokens, audio, labels, related={"a0": ["a1"]})
    assert p.shape == labels.shape
    assert np.allclose(p.sum(axis=1), 1.0)
    assert (p[:6].argmax(axis=1) == np.arange(6) % 3).mean() >= 0.5

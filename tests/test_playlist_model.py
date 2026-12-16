import numpy as np

from app.services.playlist_model import membership_probabilities, playlist_coherence


def _labels(*sizes: int) -> np.ndarray:
    labels = np.zeros((sum(sizes), len(sizes)), dtype=int)
    start = 0
    for column, size in enumerate(sizes):
        labels[start : start + size, column] = 1
        start += size
    return labels


def test_separable_playlists_are_recovered_out_of_fold() -> None:
    tokens = [{"genre:rock": 2.0}] * 12 + [{"genre:jazz": 2.0}] * 12
    labels = _labels(12, 12)

    probabilities = membership_probabilities(tokens, [{}] * 24, labels)

    assert (probabilities.argmax(axis=1) == labels.argmax(axis=1)).all()
    assert np.allclose(probabilities.sum(axis=1), 1.0)


def test_track_with_no_tokens_gets_no_probability() -> None:
    tokens = [{"genre:rock": 2.0}] * 6 + [{}] + [{"genre:jazz": 2.0}] * 6
    labels = _labels(7, 6)

    probabilities = membership_probabilities(tokens, [{}] * 13, labels)

    assert probabilities[6].sum() == 0


def test_single_playlist_has_nothing_to_tell_apart() -> None:
    probabilities = membership_probabilities([{"a": 1.0}] * 4, [{}] * 4, _labels(4))

    assert probabilities.sum() == 0


def test_audio_alone_can_separate_playlists_with_identical_metadata() -> None:
    rng = np.random.default_rng(0)
    quiet = [{"librosa": list(rng.normal(-3, 0.3, 8)), "energy": 0.1} for _ in range(15)]
    loud = [{"librosa": list(rng.normal(3, 0.3, 8)), "energy": 0.9} for _ in range(15)]

    probabilities = membership_probabilities(
        [{"genre:pop": 2.0}] * 30, quiet + loud, _labels(15, 15)
    )

    assert (probabilities.argmax(axis=1) == _labels(15, 15).argmax(axis=1)).mean() > 0.9


def test_coherence_is_zero_at_chance_and_high_when_separable() -> None:
    labels = _labels(10, 10)
    chance = np.full((20, 2), 0.5)
    perfect = labels.astype(float)

    assert np.allclose(playlist_coherence(chance, labels), 0)
    assert np.allclose(playlist_coherence(perfect, labels), 1)


def test_audio_tree_blend_stays_a_distribution_and_sorts_by_sound() -> None:
    # 80 distinct artists (nothing to learn from tokens), two playlists split by energy.
    tokens = [{f"artist:{i}": 3.0, f"album:{i}": 1.0} for i in range(80)]
    audio = [{"energy": 0.9 if i % 2 else 0.1, "tempo": 100.0} for i in range(80)]
    labels = np.array([[1 - i % 2, i % 2] for i in range(80)])
    labels[:2] = 0  # unsorted tracks: scored, never trained on

    probabilities = membership_probabilities(tokens, audio, labels)

    assert np.allclose(probabilities.sum(axis=1), 1.0)
    assert probabilities[0, 0] > 0.7 and probabilities[1, 1] > 0.7


def test_with_related_links_artists_and_leaves_empty_rows_empty() -> None:
    from app.services.playlist_model import with_related

    a, b = with_related([{"artist:a": 3.0}, {}], {"a": ["b"]})

    assert a == {"artist:a": 3.0, "rel:a": 1.0, "rel:b": 0.5}
    assert b == {}

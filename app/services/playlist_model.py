"""Learned playlist-membership model: one-vs-rest logistic regression.

Pure logic (no network or filesystem). Every playlist is a class; a track can belong to
several. Probabilities are cross-validated: each track is scored by a model that never saw
it, so a playlist's own tracks are not flattered by memorising them.

Features: TF-IDF of metadata tokens (artist, album, genre, tags, ...) plus standardized
audio numbers (ReccoBeats features and librosa descriptors of the Deezer preview).
"""

import warnings
from typing import Any

import numpy as np
from scipy import sparse
from sklearn.feature_extraction import DictVectorizer
from sklearn.feature_extraction.text import TfidfTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import KFold
from sklearn.multiclass import OneVsRestClassifier
from sklearn.preprocessing import StandardScaler, normalize

FOLDS = 4
REGULARIZATION = 10.0
# Audio is a weak, dense signal next to sparse metadata, so it is scaled down. Weights
# chosen by cross-validation on a real 30-playlist / 3.7k-track library.
RECCO_WEIGHT = 0.3
LIBROSA_WEIGHT = 0.05
RECCO_FIELDS = (
    "acousticness", "danceability", "energy", "instrumentalness",
    "liveness", "loudness", "speechiness", "tempo", "valence",
)
RANDOM_SEED = 0


def _audio_block(audio_maps: list[dict[str, Any]]) -> sparse.csr_matrix | None:
    """Standardized, mean-imputed audio columns, or None when no track has any audio."""
    blocks = []
    recco = np.array(
        [[a.get(f, np.nan) for f in RECCO_FIELDS] for a in audio_maps], dtype=float
    )
    librosa_rows = [a.get("librosa") for a in audio_maps]
    width = max((len(v) for v in librosa_rows if v), default=0)
    librosa = np.full((len(audio_maps), width + 1 if width else 0), np.nan)
    for row, vector in enumerate(librosa_rows):
        if vector:
            librosa[row, :width] = vector
            librosa[row, width] = audio_maps[row].get("deezer_bpm", 0.0)

    for matrix, weight in ((recco, RECCO_WEIGHT), (librosa, LIBROSA_WEIGHT)):
        matrix = matrix[:, ~np.isnan(matrix).all(axis=0)] if matrix.size else matrix
        if not matrix.size:
            continue
        means = np.nanmean(matrix, axis=0)
        matrix = np.where(np.isnan(matrix), means, matrix)
        blocks.append(sparse.csr_matrix(StandardScaler().fit_transform(matrix) * weight))
    return sparse.hstack(blocks).tocsr() if blocks else None


def membership_probabilities(
    token_maps: list[dict[str, float]],
    audio_maps: list[dict[str, Any]],
    labels: np.ndarray,
) -> np.ndarray:
    """Cross-validated P(track belongs to playlist), rows normalized to sum to 1.

    token_maps / audio_maps are aligned with the rows of `labels` (tracks x playlists,
    1 where the playlist holds the track). A track with an empty token map has nothing to
    compare and gets all-zero probabilities.
    """
    rows, classes = labels.shape
    probabilities = np.zeros((rows, classes))
    usable = np.array([bool(tokens) for tokens in token_maps], dtype=bool)
    if rows < 2 or classes < 2 or usable.sum() < 2:
        return probabilities  # nothing to tell apart

    tokens = TfidfTransformer().fit_transform(DictVectorizer().fit_transform(token_maps))
    features = normalize(tokens)
    audio = _audio_block(audio_maps)
    if audio is not None:
        features = sparse.hstack([features, audio]).tocsr()

    folds = KFold(min(FOLDS, rows), shuffle=True, random_state=RANDOM_SEED)
    for train, test in folds.split(np.arange(rows)):
        train = train[usable[train]]
        if train.size == 0:
            continue
        model = OneVsRestClassifier(
            LogisticRegression(C=REGULARIZATION, solver="liblinear", random_state=RANDOM_SEED)
        )
        with warnings.catch_warnings():  # a playlist holding every training track is fine
            warnings.simplefilter("ignore", UserWarning)
            model.fit(features[train], labels[train])
        probabilities[test] = model.predict_proba(features[test])

    probabilities[~usable] = 0.0
    totals = probabilities.sum(axis=1, keepdims=True)
    return probabilities / np.where(totals > 0, totals, 1.0)


def playlist_coherence(
    probabilities: np.ndarray, labels: np.ndarray, min_tracks: int = 1
) -> np.ndarray:
    """How far above chance the model scores a playlist's own tracks (0 = no better than guessing).

    With K playlists a track the model cannot place gets ~1/K for each, so raw probability
    is not comparable across library sizes; this rescales chance to 0 and certainty to 1.
    Playlists under `min_tracks` are too small to be judged and do not count towards K.
    """
    counts = labels.sum(axis=0)
    active = int((counts >= min_tracks).sum())
    if active < 2:  # too little to judge anything: assume every playlist is coherent
        return np.ones(labels.shape[1])
    chance = 1.0 / active
    own = (probabilities * labels).sum(axis=0) / np.maximum(counts, 1)
    return np.where(counts > 0, (own - chance) / (1.0 - chance), 0.0)

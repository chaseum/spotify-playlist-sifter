"""Learned playlist-membership model: one-vs-rest logistic regression.

Pure logic (no network or filesystem). Every playlist is a class; a track can belong to
several. Probabilities are cross-validated: each track is scored by a model that never saw
it, so a playlist's own tracks are not flattered by memorising them.

Features: TF-IDF of metadata tokens (artist, album, genre, tags, ...) plus standardized
audio numbers (ReccoBeats features and librosa descriptors of the Deezer preview), plus,
when available, related artists from outside listening data (see with_related).
"""

import warnings
from typing import Any

import numpy as np
from joblib import parallel_config
from scipy import sparse
from sklearn.decomposition import TruncatedSVD
from sklearn.ensemble import RandomForestClassifier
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
# With audio for most tracks, tree ensembles pick up "sounds like" interactions a linear
# model cannot, and the two are averaged. Without audio they added next to nothing.
TREES_MIN_AUDIO_SHARE = 0.5
TREES = 100
TREES_MIN_LEAF = 2
TREES_TOKEN_DIMENSIONS = 60
TREES_BLEND = 0.5
RELATED_LIMIT = 20  # fixed before evaluation, not tuned (docs/EVAL_REPRESENTATION.md)
# Averaging flattens probabilities; this restores what the classifier thresholds expect.
BLEND_SHARPEN = 1.3
# How much each kind of metadata counts, on top of the weights the tokens arrive with.
# Cross-validated on the same library: artist names drown out everything that carries over
# to an artist the playlist has never seen. Unlisted prefixes count as 1.
PREFIX_WEIGHTS = {
    "artist": 0.47,
    "genre": 0.85,
    "tag": 0.85,
    "popularity": 0.6,
    "duration": 0.6,
    "explicit": 2.85,
}


def with_related(
    token_maps: list[dict[str, float]], related: dict[str, list[str]]
) -> list[dict[str, float]]:
    """Add rel:<artist> for each artist and its related artists (casefolded names)."""
    out = []
    for tokens in token_maps:
        extra: dict[str, float] = {}
        for t in tokens:
            if t.startswith("artist:"):
                name = t.partition(":")[2]
                extra[f"rel:{name}"] = 1.0
                for i, other in enumerate(related.get(name, [])[:RELATED_LIMIT]):
                    extra.setdefault(f"rel:{other}", 0.5 / (1 + i / 5))
        out.append({**tokens, **extra} if tokens else {})
    return out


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


def _tree_probabilities(
    features: np.ndarray, labels: np.ndarray, test: np.ndarray, train: np.ndarray
) -> np.ndarray:
    model = RandomForestClassifier(
        TREES, min_samples_leaf=TREES_MIN_LEAF, random_state=RANDOM_SEED, n_jobs=-1
    )
    model.fit(features[train], labels[train])
    # one array per playlist; a single column means the playlist was absent from training
    return np.column_stack(
        [p[:, 1] if p.shape[1] > 1 else np.zeros(len(p)) for p in model.predict_proba(features[test])]
    )


def _normalize_rows(matrix: np.ndarray) -> np.ndarray:
    totals = matrix.sum(axis=1, keepdims=True)
    return matrix / np.where(totals > 0, totals, 1.0)


def membership_probabilities(
    token_maps: list[dict[str, float]],
    audio_maps: list[dict[str, Any]],
    labels: np.ndarray,
    groups: list[str] | None = None,
) -> np.ndarray:
    """Cross-validated P(track belongs to playlist), rows normalized to sum to 1.

    token_maps / audio_maps are aligned with the rows of `labels` (tracks x playlists,
    1 where the playlist holds the track). A track with an empty token map has nothing to
    compare and gets all-zero probabilities. A row in no playlist is scored but never
    trained on: an unsorted track is not evidence against any playlist.
    `groups` (one key per row, e.g. the artist) keeps rows with the same key in one fold, so
    a track is never scored by a model that saw its siblings.
    """
    rows, classes = labels.shape
    probabilities = np.zeros((rows, classes))
    usable = np.array([bool(tokens) for tokens in token_maps], dtype=bool)
    if rows < 2 or classes < 2 or usable.sum() < 2:
        return probabilities  # nothing to tell apart

    weighted = [
        {t: w * PREFIX_WEIGHTS.get(t.partition(":")[0], 1.0) for t, w in tokens.items()}
        for tokens in token_maps
    ]
    counts = DictVectorizer().fit_transform(weighted)
    features = normalize(TfidfTransformer().fit_transform(counts))
    audio = _audio_block(audio_maps)
    dense = None  # input of the tree ensemble, only when audio covers enough tracks
    if audio is not None:
        features = sparse.hstack([features, audio]).tocsr()
        covered = np.array([bool(a) for a in audio_maps])[usable].mean()
        if covered >= TREES_MIN_AUDIO_SHARE and counts.shape[1] > TREES_TOKEN_DIMENSIONS:
            svd = TruncatedSVD(TREES_TOKEN_DIMENSIONS, random_state=RANDOM_SEED)
            dense = np.hstack([svd.fit_transform(counts), audio.toarray()])

    trees = np.zeros((rows, classes))
    trainable = usable & labels.any(axis=1)
    if groups is None:
        splits = KFold(min(FOLDS, rows), shuffle=True, random_state=RANDOM_SEED).split(np.arange(rows))
    else:
        keys = sorted(set(groups))
        np.random.RandomState(RANDOM_SEED).shuffle(keys)
        fold_of = {key: i % FOLDS for i, key in enumerate(keys)}
        fold = np.array([fold_of[g] for g in groups])
        splits = [(np.flatnonzero(fold != k), np.flatnonzero(fold == k)) for k in range(FOLDS)]
    for train, test in splits:
        train = train[trainable[train]]
        if train.size == 0:
            continue
        model = OneVsRestClassifier(
            LogisticRegression(C=REGULARIZATION, solver="liblinear", random_state=RANDOM_SEED),
            n_jobs=-1,
        )
        # liblinear releases the GIL, so threads speed this up without copying the data.
        # catch_warnings: a playlist holding every training track is fine.
        with parallel_config("threading"), warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            model.fit(features[train], labels[train])
        probabilities[test] = model.predict_proba(features[test])
        if dense is not None:
            trees[test] = _tree_probabilities(dense, labels, test, train)

    probabilities[~usable] = 0.0
    probabilities = _normalize_rows(probabilities)
    if dense is None:
        return probabilities
    trees[~usable] = 0.0
    blended = (1 - TREES_BLEND) * probabilities + TREES_BLEND * _normalize_rows(trees)
    return _normalize_rows(blended**BLEND_SHARPEN)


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

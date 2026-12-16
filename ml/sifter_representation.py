"""Small-scale take on Spotify's generalized user representations (Sept 2025 research post).

  research.atspotify.com/2025/9/generalized-user-representations-for-large-scale-recommendations

Post: separate audio and collaborative encoders give track embeddings, these are fused with
other signals, a denoising autoencoder compresses the fused vector and reconstructs it, and
light task heads read the frozen code. Here, per track of one library:

  audio encoder          PCA of the standardized audio numbers (zero when a track has none)
  collaborative encoder  playlist co-occurrence factors (SVD of playlist x playlist counts);
                         a track is placed by the playlists its tokens' other tracks sit in
  other signals          SVD of the TF-IDF metadata tokens
  autoencoder            one hidden layer, trained to rebuild the clean fused vector from
                         copies with whole modalities dropped and Gaussian noise added
  head                   one-vs-rest logistic regression on the code; a logistic stacker
                         (out-of-fold) combines it with the baseline

Every label-derived input uses training rows only; a training track never counts towards its
own collaborative vector. Report-only, like ml.sifter_holdout:

  python -m ml.sifter_representation fixture.json cache.db [seeds, default 1-8]
"""

import json
import sqlite3
import sys
from typing import Any

import numpy as np
from scipy import sparse
from sklearn.decomposition import PCA, TruncatedSVD
from sklearn.feature_extraction import DictVectorizer
from sklearn.feature_extraction.text import TfidfTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import KFold
from sklearn.multiclass import OneVsRestClassifier
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler, normalize

from app.services import playlist_model as pm

AUDIO_DIMS, COLLAB_DIMS, META_DIMS, CODE_DIMS = 16, 16, 32, 32
DROP_MODALITY, NOISE, COPIES = 0.3, 0.1, 3
RELATED_LIMIT = 20
SEED = 0


def _block(x: np.ndarray) -> np.ndarray:
    """Standardize, then give the block unit total variance so no modality dominates by width."""
    return StandardScaler().fit_transform(x) / np.sqrt(x.shape[1])


def audio_code(audio_maps: list[dict[str, Any]]) -> np.ndarray:
    has = np.array([bool(a) for a in audio_maps])
    out = np.zeros((len(audio_maps), AUDIO_DIMS))
    raw = pm._audio_block(audio_maps)
    if raw is None or has.sum() <= AUDIO_DIMS:
        return out
    x = StandardScaler().fit_transform(raw.toarray())
    dims = min(AUDIO_DIMS, x.shape[1])
    out[has, :dims] = PCA(dims, whiten=True, random_state=SEED).fit_transform(x[has])
    return out


def collab_code(tokens: sparse.csr_matrix, labels: np.ndarray, train: np.ndarray) -> np.ndarray:
    """Playlist-profile of each track via its tokens, leave-one-out for training rows, in SVD factors."""
    y = labels[train].astype(float)
    k = min(COLLAB_DIMS, labels.shape[1])
    factors = TruncatedSVD(k, random_state=SEED).fit(normalize(y.T @ y)).components_.T  # playlists x k
    present = (tokens > 0).astype(float).tocsr()
    totals = np.asarray(present[train].T @ y)  # token x playlist
    counts = np.asarray(present[train].sum(axis=0)).ravel()
    in_train = np.zeros(len(labels), bool)
    in_train[train] = True
    out = np.zeros((len(labels), labels.shape[1]))
    for r in range(len(labels)):
        cols = present.indices[present.indptr[r]:present.indptr[r + 1]]
        own = in_train[r]
        n = counts[cols] - own
        keep = n > 0
        if keep.any():
            cols, n = cols[keep], n[keep]
            w = tokens[r, cols].toarray().ravel()
            means = (totals[cols] - own * labels[r]) / n[:, None]
            out[r] = w @ means / w.sum()
    return out @ factors


def encoder(fused: np.ndarray, rng: np.random.Generator, widths: list[int]) -> MLPRegressor:
    """Denoising autoencoder: drop whole modalities, add noise, reconstruct the clean vector."""
    edges = np.cumsum([0, *widths])
    noisy = []
    for _ in range(COPIES):
        x = fused.copy()
        for a, b in zip(edges[:-1], edges[1:]):
            x[rng.random(len(x)) < DROP_MODALITY, a:b] = 0.0
        noisy.append(x + rng.normal(0, NOISE / np.sqrt(fused.shape[1]), x.shape))
    net = MLPRegressor(hidden_layer_sizes=(CODE_DIMS,), alpha=1e-3, max_iter=300, early_stopping=True, random_state=SEED)
    return net.fit(np.vstack(noisy), np.vstack([fused] * COPIES))


def code(net: MLPRegressor, x: np.ndarray) -> np.ndarray:
    return np.maximum(x @ net.coefs_[0] + net.intercepts_[0], 0.0)


def representation_scores(audio, meta, tokens, labels, train, usable) -> np.ndarray:
    """Fit encoders and head on `train` rows; score every row."""
    blocks = [audio, collab_code(tokens, labels, train), meta]
    fused = np.hstack([_block(b) for b in blocks])
    net = encoder(fused[usable], np.random.default_rng(SEED), [b.shape[1] for b in blocks])
    z = code(net, fused)
    cols = labels[train].sum(axis=0) > 0
    head = OneVsRestClassifier(LogisticRegression(C=1.0, max_iter=500))
    out = np.zeros(labels.shape)
    out[:, cols] = head.fit(z[train], labels[train][:, cols]).predict_proba(z)
    return out


def with_related(token_maps, related: dict[str, list[str]]):
    """Add rel:<artist> for each artist and its related artists (outside listening data)."""
    out = []
    for tokens in token_maps:
        extra = {}
        for t in tokens:
            if t.startswith("artist:"):
                name = t.partition(":")[2]
                extra[f"rel:{name}"] = 1.0
                for i, other in enumerate(related.get(name, [])[:RELATED_LIMIT]):
                    extra.setdefault(f"rel:{other}", 0.5 / (1 + i / 5))
        out.append({**tokens, **extra} if tokens else {})
    return out


def membership_probabilities(token_maps, audio_maps, labels, stack_with_base=True, related=None) -> np.ndarray:
    """Drop-in for playlist_model.membership_probabilities (same contract).

    `related` (casefolded artist -> related artists, e.g. from Deezer) feeds only the
    collaborative encoder: extra co-listening evidence the library alone lacks.
    """
    base = pm.membership_probabilities(token_maps, audio_maps, labels)
    usable = np.array([bool(t) for t in token_maps])
    trainable = usable & labels.any(axis=1)
    rows = np.flatnonzero(trainable)
    if len(rows) < 8 or labels.shape[1] < 3:
        return base
    tokens = normalize(TfidfTransformer().fit_transform(DictVectorizer().fit_transform(token_maps)))
    meta = TruncatedSVD(min(META_DIMS, tokens.shape[1] - 1), random_state=SEED).fit_transform(tokens)
    if related:
        tokens = normalize(TfidfTransformer().fit_transform(DictVectorizer().fit_transform(with_related(token_maps, related))))
    audio = audio_code(audio_maps)
    scores = np.zeros(labels.shape)
    for tr, te in KFold(pm.FOLDS, shuffle=True, random_state=SEED).split(rows):
        scores[rows[te]] = representation_scores(audio, meta, tokens, labels, rows[tr], usable)[rows[te]]
    full = representation_scores(audio, meta, tokens, labels, rows, usable)
    scores[~trainable] = full[~trainable]
    feats = [np.log(scores + 1e-6)] + ([np.log(base + 1e-6)] if stack_with_base else [])
    f = np.stack(feats, axis=2)
    cols = labels[rows].sum(axis=0) > 0
    stacker = LogisticRegression(C=10).fit(
        f[rows][:, cols].reshape(-1, f.shape[2]), labels[rows][:, cols].ravel()
    )
    p = np.zeros(labels.shape)
    p[:, cols] = stacker.predict_proba(f[:, cols].reshape(-1, f.shape[2]))[:, 1].reshape(len(p), -1)
    p[~usable] = 0.0
    return pm._normalize_rows(p)


def _load(fixture: str, cache_db: str) -> list[dict[str, Any]]:
    with open(fixture, encoding="utf-8") as handle:
        data = json.load(handle)
    db = sqlite3.connect(f"file:{cache_db}?mode=ro", uri=True)
    feats: dict[str, dict] = {}
    for ns in ("audio_recco", "audio_deezer"):
        for k, v in db.execute("select cache_key, value_json from metadata_cache where namespace=?", (ns,)):
            feats.setdefault(k, {}).update(json.loads(v) or {})
    for p in data:
        for t in p["tracks"]:
            t["audio"] = feats.get(t["uri"].rsplit(":", 1)[-1], {})
    return data


def _run(data, seed: int, by_artist: bool, fn) -> tuple[dict[str, float], list[tuple[float, bool]]]:
    """ml.sifter_holdout.simulate with `fn` as the model, plus (best fit, top1 right) per track."""
    from app.services import playlist_classifier as pc
    from ml import sifter_holdout as ho

    original, captured = pc.classify_playlist, {}

    def spy(source, library, **kw):
        captured["r"] = original(source, library, **kw)
        captured["homes"] = {t["profile"]["uri"] for t in source.tracks}
        return captured["r"]

    pc.membership_probabilities, ho.classify_playlist = fn, spy
    try:
        metrics = ho.simulate(data, seed, by_artist)
    finally:
        pc.membership_probabilities, ho.classify_playlist = pm.membership_probabilities, original
    truth = {}
    for p in data:
        for t in p["tracks"]:
            truth.setdefault(t["uri"], set()).add(p["id"])
    curve = [
        (s["bestOtherFit"], bool(s["alternatives"]) and s["alternatives"][0]["playlistId"] in truth[s["trackUri"]])
        for s in captured["r"]["suggestions"]
    ]
    return metrics, curve


def precision_at(curve: list[tuple[float, bool]], copies: int) -> float:
    ranked = sorted(curve, key=lambda c: -c[0])[:copies]
    return float(np.mean([c[1] for c in ranked])) if ranked else 0.0


if __name__ == "__main__":
    data = _load(sys.argv[1], sys.argv[2])
    seeds = [int(s) for s in (sys.argv[3] if len(sys.argv) > 3 else "1,2,3,4,5,6,7,8").split(",")]
    base_fn, memo = pm.membership_probabilities, {}

    def base(t, a, labels):  # same inputs within a seed, so fit the baseline once
        key = (labels.tobytes(), labels.shape)
        if key not in memo:
            memo.clear()
            memo[key] = base_fn(t, a, labels)
        return memo[key].copy()

    pm.membership_probabilities = base
    models = {
        "base": base,
        "repr": lambda *a: membership_probabilities(*a, stack_with_base=False),
        "repr+base": membership_probabilities,
    }
    if len(sys.argv) > 4:  # related artists, e.g. Deezer: {artist name: [[name, fans], ...]}
        with open(sys.argv[4], encoding="utf-8") as handle:
            rel = {k.casefold(): [n.casefold() for n, _ in v] for k, v in json.load(handle).items()}
        models["repr+base+related"] = lambda *a: membership_probabilities(*a, related=rel)
    for by_artist in (False, True):
        res = {m: [] for m in models}
        for seed in seeds:
            runs = {m: _run(data, seed, by_artist, fn) for m, fn in models.items()}
            n = round(runs["base"][0]["copy_rate"] * len(runs["base"][1]))
            for m, (r, curve) in runs.items():
                res[m].append([r["top1"], r["top3"], r["copy_precision"], r["copy_rate"], precision_at(curve, n)])
            print("seed", seed, by_artist, flush=True)
        for m, v in res.items():
            v, d = np.array(v), np.array(v) - np.array(res["base"])
            print("unseen" if by_artist else "seen", m, "top1 top3 prec rate prec@base-rate",
                  " ".join(f"{a:.3f}" for a in v.mean(0)),
                  "| d", " ".join(f"{a:+.3f}({(c > 0).sum()}/{len(c)})" for a, c in zip(d.mean(0), d.T)), flush=True)

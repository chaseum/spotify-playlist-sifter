import numpy as np

from ml import sifter_orphans as so
from ml import sifter_orphans_learned as L
from ml import sifter_orphans_tree as T
from tests.test_sifter_orphans import _playlist


def test_tree_rule_none_reproduces_run_and_untick_only_removes_copies(monkeypatch) -> None:
    library = [_playlist("us!", 7, "none"), *[_playlist(f"p{i}", 20 + i, f"g{i}") for i in range(4)]]
    real = so.run(library, 1, False, 2)
    monkeypatch.setattr(so, "classify_playlist", T._patched)
    monkeypatch.setattr(L, "CACHE", {})
    monkeypatch.setattr(L, "STATE", {"pools": {"all": None}, "kept": {p["id"]: {t["uri"] for t in p["tracks"]} for p in library}})
    key = (1, False, 2, "all")
    assert L.simulate(library, key, None) == real
    entry = L.CACHE[key]
    assert entry["X"].shape == (real["mix"], 14) and np.isfinite(entry["X"]).all()
    model = T.fit_tree([entry], T.ALL)
    p = L.model_score(model, entry["X"])
    assert p.shape == (real["mix"],) and ((p >= 0) & (p <= 1)).all()
    every = L.simulate(library, key, {"model": model, "cut_a": 0.0})  # untick every copy
    assert every["wrong_copy"] == 0 and every["orphans"] == real["orphans"] and every["mix"] == real["mix"]
    stats = T.untick_stats(real, every)
    assert stats["recall"] == 1.0 or real["wrong_copy"] == 0

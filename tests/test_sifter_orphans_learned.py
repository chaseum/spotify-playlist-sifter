import numpy as np

from ml import sifter_orphans as so
from ml import sifter_orphans_learned as L
from tests.test_sifter_orphans import _playlist


def test_rule_none_reproduces_the_real_run_and_a_wide_gate_groups_more(monkeypatch) -> None:
    library = [_playlist("us!", 7, "none"), *[_playlist(f"p{i}", 20 + i, f"g{i}") for i in range(4)]]
    real = so.run(library, 1, False, 2)
    monkeypatch.setattr(so, "classify_playlist", L._patched)
    monkeypatch.setattr(L, "CACHE", {})
    monkeypatch.setattr(L, "STATE", {"pools": {"all": None}, "kept": {p["id"]: {t["uri"] for t in p["tracks"]} for p in library}})
    key = (1, False, 2, "all")
    assert L.simulate(library, key, None) == real  # _capture also asserts the regrouped groups equal the real ones
    wide = L.simulate(library, key, {"gate": 1.01})
    assert wide["group_members"] >= real["group_members"] and wide["orphans"] == real["orphans"]
    entry = L.CACHE[key]
    assert entry["X"].shape == (real["mix"], 9) and entry["orphan"].sum() == real["orphans"]
    model = L.fit_model([entry])
    assert np.all((L.model_score(model, entry["X"]) >= 0) & (L.model_score(model, entry["X"]) <= 1))

from ml.sifter_eval import evaluate

ROCK = {"genre:rock": 2.0, "artist:a": 3.0}
JAZZ = {"genre:jazz": 2.0, "artist:b": 3.0}


def _playlist(pid: str, tokens: dict, n: int = 4) -> dict:
    return {
        "id": pid,
        "name": pid,
        "tracks": [{"uri": f"{pid}{i}", "tokens": dict(tokens)} for i in range(n)],
    }


def test_evaluate_scores_separable_playlists_perfectly() -> None:
    result = evaluate([_playlist("rock", ROCK), _playlist("jazz", JAZZ)])

    assert result["tracks"] == 8
    assert result["top1"] == 1.0
    assert result["top3"] == 1.0

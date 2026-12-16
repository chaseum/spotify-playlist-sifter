from ml.sifter_clean import measure, plant, score_items


def _library():
    def track(uri, artist, genre):
        return {"uri": uri, "tokens": {f"artist:{artist}": 1.0, f"genre:{genre}": 1.0, "album:x": 1.0}}

    rock = [track(f"r{i}", f"rock{i % 6}", "rock") for i in range(30)]
    jazz = [track(f"j{i}", f"jazz{i % 6}", "jazz") for i in range(30)]
    mix = [track(f"m{i}", f"mix{i}", "pop") for i in range(30)]
    return [
        {"id": "rock", "name": "rock", "tracks": rock[1:] + [jazz[0]]},
        {"id": "jazz", "name": "jazz", "tracks": jazz[1:] + [rock[0]]},
        {"id": "mixing and mashing", "name": "mixing and mashing", "tracks": mix},
    ]


def test_planted_misfits_rank_first_and_notopic_never_flagged():
    items = score_items(_library())
    top = {(i["playlist"], i["uri"]) for i in sorted(items, key=lambda i: -i["score"])[:2]}
    assert top == {("rock", "j0"), ("jazz", "r0")}
    assert all(i["playlist"] != "mixing and mashing" for i in items)
    assert all("mixing and mashing" not in i["ranked"] for i in items)


def test_plant_moves_tracks_and_measure_counts_them():
    lib = [p for p in _library() if p["id"] != "mixing and mashing"]
    planted, truth = plant(lib, 1, set(), n=4)
    assert len(truth) == 4 and sum(len(p["tracks"]) for p in planted) == 60
    assert measure(score_items(planted), truth)["home_top3"] == 1.0


def test_track_in_three_playlists_is_not_flagged_for_being_shared():
    def track(uri, genre):
        return {"uri": uri, "tokens": {f"artist:{uri}": 1.0, f"genre:{genre}": 1.0, "album:x": 1.0}}

    genres = ("rock", "jazz", "folk")
    shared = [track(f"s{i}", "rock") for i in range(4)]  # rock tracks that sit in all three
    lib = [
        {"id": g, "name": g, "tracks": [track(f"{g}{i}", g) for i in range(30)] + shared}
        for g in genres
    ]
    items = score_items(lib)
    flagged = {i["uri"] for i in sorted(items, key=lambda i: -i["score"])[: len(items) // 10]}
    assert not flagged & {t["uri"] for t in shared}

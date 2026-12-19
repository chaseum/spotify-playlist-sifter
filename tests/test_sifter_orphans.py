from ml.sifter_orphans import run


def _playlist(pid: str, n: int, genre: str) -> dict:
    tracks = [
        {"uri": f"{pid}{i}", "tokens": {f"artist:{pid}{i % 4}": 3.0, f"genre:{genre}": 2.0, "tag:x": 1.0}}
        for i in range(n)
    ]
    return {"id": pid, "name": pid, "tracks": tracks}


def test_run_counts_orphans_and_never_removes_topicless_playlists() -> None:
    library = [_playlist("us!", 7, "none"), *[_playlist(f"p{i}", 20 + i, f"g{i}") for i in range(4)]]
    for seed in range(1, 6):
        c = run(library, seed, by_artist=False, k=1)
        assert c["orphans"] in {20, 21, 22, 23}  # a topical playlist's tracks, never the 7 of `us!`
        assert c["mix"] == c["plain"] + c["orphans"]
        assert c["fixes"] <= c["mix"]
        assert c["group_pure"] <= c["group_members"]
        assert c["topicless_offered"] == 0
    assert run(library, 1, by_artist=True, k=0)["orphans"] == 0


def test_removal_halves_never_share_an_orphan_song() -> None:
    from ml.sifter_orphans_learned import removal_for

    library = [_playlist("us!", 7, "none"), *[_playlist(f"p{i}", 20 + i, f"g{i}") for i in range(8)]]
    library[2]["tracks"].append(library[1]["tracks"][0])  # one song in two playlists
    for d in (0, 1):
        fit, test = removal_for(library, d)[f"half{d}"], removal_for(library, d)[f"half{1 - d}"]
        assert not fit[0] & test[0] and 0 not in fit[0] | test[0]
        seen = set()
        for pool in (fit, test):
            orphans = {t["uri"] for i in pool[0] for t in library[i]["tracks"]} - pool[1]
            assert not orphans & seen
            seen |= orphans

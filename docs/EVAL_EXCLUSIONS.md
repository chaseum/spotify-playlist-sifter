# What happens to tracks whose home is excluded? (Dec 17 2026)

Excluded playlists used to be zeroed before each track's scores were normalized, so their share went to the remaining playlists and weak matches started ticked. They are now zeroed after normalizing.

Same holdout as `ml.sifter_holdout` on the private 30-playlist fixture, seeds 1-6 pooled, with random playlists excluded. Precision is the share of ticked rows that are right. Recall is right ticks per held-out track that still has a home.

| Excluded | Held out | Precision before | after | Recall before | after |
|---|---|---|---|---|---|
| 0 of 30 | tracks | .851 | .851 | .514 | .514 |
| 0 of 30 | artists | .811 | .811 | .270 | .270 |
| 3 of 30 | tracks | .834 | .846 | .520 | .506 |
| 3 of 30 | artists | .775 | .792 | .269 | .259 |
| 10 of 30 | tracks | .746 | .843 | .571 | .480 |
| 10 of 30 | artists | .681 | .787 | .321 | .251 |

Excluding playlists no longer lowers precision much, at the cost of fewer ticks. With 10 excluded, tracks lose 251 wrong ticks and 218 right ones. A wrong copy is harder to undo than a row left unticked, so this is kept. One library only, and the excluded playlists were random, not ones a user chose.

---
name: verify
description: Run the sifter and try to break your change. Use before calling any change to app/ done. Not for docs or tests alone.
---

Run from the repo root. In a worktree, use the main checkout's `.venv`.

1. Tests must pass: `OMP_NUM_THREADS=1 "$PY" -m pytest -q` (`scripts/check.sh` instead, if the branch has it).
2. Start the app on a spare port with a throwaway cache:
   `SIFTER_CACHE_DB="$(mktemp -d)/c.db" SPOTIFY_CLIENT_ID="${SPOTIFY_CLIENT_ID:-dummy}" "$PY" -m uvicorn app.main:app --port 8765`
3. Open `http://127.0.0.1:8765/` with `playwright-cli`. Read the page text and `playwright-cli console`.
4. Break what you changed: signed out (API calls must fail cleanly), empty and very long input,
   the same click twice, a reload halfway, a 375px wide window (`playwright-cli resize 375 812`).
5. Anything that needs Spotify: ask me to sign in (`--headed --persistent`, port 8000, which the
   redirect URI expects). Preview is read-only. Ask before pressing Apply: it writes to a real account.
6. Stop the server you started. Say what you ran and what it showed. Say what you could not reach.

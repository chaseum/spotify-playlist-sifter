# Security: what matters here

A personal app run on 127.0.0.1. The repo is public.

Protect:
- Spotify tokens: kept in server memory, never sent to the browser or logged.
- The browser never calls Spotify directly.
- `.env`, client ID and secret, API keys, local databases: never commit.
- The user's playlists: the sifter removes nothing and writes only after the user ticks and applies.
- OAuth: PKCE, state checked against the cookie, `127.0.0.1` redirect.

Not a concern today: multi-user abuse, rate limiting our own API, TLS on loopback.
Revisit all of this before hosting it anywhere (cookies are not `Secure`, tokens are in memory).

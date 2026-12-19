const test = require("node:test");
const assert = require("node:assert/strict");
const { readFileSync } = require("node:fs");
const vm = require("node:vm");
const app = readFileSync(require.resolve("../app/web/app.js"), "utf8");
const start = app.indexOf("async function applySifterSuggestions()");
const apply = app.slice(start, app.indexOf("\n}", start) + 2);

test("an exclusion made after preview blocks the entire stale batch before any write", async () => {
  let status;
  let requests = 0;
  const context = {
    sifterState: { excludedPlaylistIds: new Set(["blocked"]) },
    collectSifterApplyPayload: () => ({
      copies: [{ targetPlaylistId: "allowed" }, { targetPlaylistId: "blocked" }],
      newPlaylists: [{ name: "new" }],
    }),
    setSifterApplyStatus: message => { status = message; },
    setSifterBusy: () => {},
    apiSiftApply: () => { requests++; },
  };
  await vm.runInNewContext(apply + "\napplySifterSuggestions()", context);
  assert.equal(requests, 0);
  assert.match(status, /excluded/);
});

const selected = () => ({ copies: [{ targetPlaylistId: "a" }], newPlaylists: [] });
const run = async (overrides) => {
  const context = {
    sifterState: { excludedPlaylistIds: new Set() },
    collectSifterApplyPayload: selected,
    setSifterApplyStatus: () => {},
    setSifterBusy: () => {},
    hideElement: () => {},
    toInteger: Number,
    sifterApplyButton: {},
    playlistState: { loading: false },
    searchPlaylists: () => {},
    statusElement: {},
    showElement: () => {},
    disconnectedStepElement: {},
    ...overrides,
  };
  await vm.runInNewContext(apply + "\napplySifterSuggestions()", context);
  return context;
};

test("a lost response removes Apply so a retry cannot add tracks twice", async () => {
  let hidden = 0;
  let status;
  await run({
    apiSiftApply: async () => { throw new Error("Failed to fetch"); },
    hideElement: () => { hidden++; },
    setSifterApplyStatus: message => { status = message; },
  });
  assert.equal(hidden, 1);
  assert.match(status, /may already be copied/);
});

test("a playlist list still loading during a create is requested again", async () => {
  let searches = 0;
  await run({
    apiSiftApply: async () => ({ copied: [], createdPlaylists: [{}], errors: [] }),
    playlistState: { loading: true },
    searchPlaylists: () => { searches++; },
  });
  assert.equal(searches, 1);
});

test("a playlist list already on screen is requested again after a create", async () => {
  let searches = 0;
  await run({
    apiSiftApply: async () => ({ copied: [], createdPlaylists: [{}], errors: [] }),
    playlistState: { loading: false },
    searchPlaylists: () => { searches++; },
  });
  assert.equal(searches, 1);
});

test("a lost response after asking for a new playlist reloads the list", async () => {
  let searches = 0;
  const context = await run({
    collectSifterApplyPayload: () => ({ copies: [], newPlaylists: [{ name: "new" }] }),
    apiSiftApply: async () => { throw new Error("Failed to fetch"); },
    allPlaylistsCache: [{ id: "old" }],
    searchPlaylists: () => { searches++; },
  });
  assert.equal(context.allPlaylistsCache, null);
  assert.equal(searches, 1);
});

test("Select 80%+ says so when no row reaches 80%", () => {
  const box = (uri) => ({ checked: true, dataset: { trackUri: uri } });
  const boxes = [box("a"), box("b")];
  let status = "unset";
  const button = () => ({ addEventListener(_, fn) { this.click = fn; } });
  const made = [];
  const context = {
    sifterState: { suggestions: [{ action: "copy_to_playlist", trackUri: "a", confidence: 70 }, { action: "copy_to_playlist", trackUri: "b", confidence: 79 }] },
    sifterSuggestionsElement: { querySelectorAll: () => boxes },
    toInteger: Number,
    setSifterApplyStatus: (m) => { status = m; },
    SIFTER_ACTION_LABELS: {},
    document: { createElement: () => { const b = button(); made.push(b); b.appendChild = () => {}; return b; } },
  };
  const grab = (head) => { const i = app.indexOf(head); return app.slice(i, app.indexOf("\n}", i) + 2); };
  vm.runInNewContext(grab("function setSifterCheckboxes(") + "\n" + grab("function buildSifterToolbar(") + "\nbuildSifterToolbar([])", context);
  made[made.length - 1].click();
  assert.match(status, /No suggestions reach 80%/);
  assert.deepEqual(boxes.map(b => b.checked), [false, false]);
  context.sifterState.suggestions[0].confidence = 85;
  status = "Copied 3 tracks.";
  made[made.length - 1].click();
  assert.equal(status, "Copied 3 tracks.");
  assert.deepEqual(boxes.map(b => b.checked), [true, false]);
});

test("tracks put into a new playlist are counted, and one error is not plural", async () => {
  let status;
  await run({
    apiSiftApply: async () => ({
      copied: [{ addedTrackCount: 2 }],
      createdPlaylists: [{ addedTrackCount: 100 }],
      errors: [{ message: "Spotify is temporarily unavailable. Copied 100 of 250 tracks." }],
    }),
    toInteger: (value, fallback) => (Number.isFinite(value) ? value : fallback),
    setSifterApplyStatus: message => { status = message; },
  });
  assert.equal(
    status,
    "Copied 102 tracks. Created 1 new playlist. 1 error (first: Spotify is temporarily unavailable. Copied 100 of 250 tracks).",
  );
});

test("a sign-out partway says what was copied and where, and asks to sign in again", async () => {
  let status;
  let hidden = 0;
  let shown;
  await run({
    apiSiftApply: async () => ({
      copied: [{ targetPlaylistId: "a", addedTrackCount: 100 }],
      createdPlaylists: [{ name: "Fresh", addedTrackCount: 2 }],
      errors: [{ message: "Not authorized. Copied 100 of 150 tracks." }],
      signedOut: true,
    }),
    sifterState: { excludedPlaylistIds: new Set(), suggestions: [{ targetPlaylistId: "a", targetPlaylistName: "Rock" }] },
    toInteger: (value, fallback) => (Number.isFinite(value) ? value : fallback),
    setSifterApplyStatus: message => { status = message; },
    hideElement: () => { hidden++; },
    disconnectedStepElement: "connect section",
    showElement: element => { shown = element; },
  });
  assert.equal(
    status,
    "Your Spotify sign-in ended. Copied 102 tracks to Rock (100), Fresh (2). The rest were not copied. " +
      "Sign in again, then run Sift again. It skips tracks a playlist already has.",
  );
  assert.equal(hidden, 1);
  assert.equal(shown, "connect section");
});

test("a sign-out after another error does not claim the rest were not copied", async () => {
  let status;
  await run({
    apiSiftApply: async () => ({
      copied: [],
      createdPlaylists: [],
      errors: [{ message: "Spotify is temporarily unavailable." }, { message: "Not authorized." }],
      signedOut: true,
    }),
    sifterState: { excludedPlaylistIds: new Set(), suggestions: [] },
    toInteger: (value, fallback) => (Number.isFinite(value) ? value : fallback),
    setSifterApplyStatus: message => { status = message; },
    hideElement: () => {},
  });
  assert.match(status, /Copied 0 tracks\. Other errors came first, so some of the rest may have been added too\. Check your playlists\./);
  assert.doesNotMatch(status, /were not copied/);
});

test("a sign-out before any copy says nothing was copied", async () => {
  let status;
  await run({
    apiSiftApply: async () => ({ copied: [], createdPlaylists: [], errors: [{ message: "Not authorized." }], signedOut: true }),
    sifterState: { excludedPlaylistIds: new Set(), suggestions: [] },
    toInteger: (value, fallback) => (Number.isFinite(value) ? value : fallback),
    setSifterApplyStatus: message => { status = message; },
    hideElement: () => {},
  });
  assert.equal(
    status,
    "Your Spotify sign-in ended. Nothing was copied. Sign in again, then run Sift again. It skips tracks a playlist already has.",
  );
});

test("a retry passes back the playlist a failed try created, and the exclusions go along", async () => {
  const start = app.indexOf("function collectSifterApplyPayload()");
  const collect = app.slice(start, app.indexOf("\n}", start) + 2);
  let sent;
  const sifterState = { excludedPlaylistIds: new Set(["x"]), sourcePlaylistId: "s", suggestions: [], newPlaylistSuggestions: [{ suggestedName: "mix", trackUris: ["u"] }] };
  const row = { checked: true, dataset: { newPlaylistIndex: "0" } };
  await run({
    sifterState,
    collectSifterApplyPayload: () => ({ copies: [], newPlaylists: [{ name: "mix" }] }),
    apiSiftApply: async () => ({ copied: [], createdPlaylists: [{ name: "mix", playlistId: "p1" }], errors: [{ name: "mix", message: "boom" }] }),
  });
  assert.equal(sifterState.failedNewPlaylistIds.get("mix"), "p1");
  const context = {
    sifterState,
    sifterSuggestionsElement: { querySelectorAll: () => [] },
    sifterNewPlaylistsElement: { querySelectorAll: () => [row] },
    toInteger: Number,
  };
  sent = vm.runInNewContext(collect + "\ncollectSifterApplyPayload()", context);
  assert.equal(sent.newPlaylists[0].existingPlaylistId, "p1");
  assert.equal(JSON.stringify(sent.excludedPlaylistIds), "[\"x\"]");
  // Sifting that half-filled playlist itself must not offer it as its own destination.
  sifterState.sourcePlaylistId = "p1";
  sent = vm.runInNewContext(collect + "\ncollectSifterApplyPayload()", context);
  assert.equal(sent.newPlaylists[0].existingPlaylistId, undefined);
});

test("a local-file notice is shown but does not mark the new playlist as failed", async () => {
  let status;
  const sifterState = { excludedPlaylistIds: new Set(), failedNewPlaylistIds: new Map([["mix", "old"]]) };
  await run({
    sifterState,
    setSifterApplyStatus: message => { status = message; },
    apiSiftApply: async () => ({
      copied: [],
      createdPlaylists: [{ name: "mix", playlistId: "p1", addedTrackCount: 1 }],
      errors: [],
      notices: [{ name: "mix", message: "1 local file was not copied. Spotify cannot add local files." }],
    }),
  });
  assert.equal(sifterState.failedNewPlaylistIds.has("mix"), false);
  assert.match(status, /1 local file was not copied/);
  assert.doesNotMatch(status, /error/);
});

test("a request the server refused before writing does not say tracks may be copied", async () => {
  let status;
  await run({
    apiSiftApply: async () => { throw { status: 400, message: "Two new playlists cannot share one existingPlaylistId" }; },
    setSifterApplyStatus: message => { status = message; },
  });
  assert.match(status, /Nothing was copied/);
  assert.doesNotMatch(status, /may already be copied/);
});

test("a 409 (another run may be copying) does not say nothing was copied", async () => {
  let status;
  await run({
    apiSiftApply: async () => { throw { status: 409, message: "This apply is already running. Wait for it to finish." }; },
    setSifterApplyStatus: message => { status = message; },
  });
  assert.doesNotMatch(status, /Nothing was copied/);
  assert.match(status, /may already be copied/);
});

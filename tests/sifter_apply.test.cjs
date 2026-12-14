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

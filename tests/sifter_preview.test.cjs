const test = require("node:test");
const assert = require("node:assert/strict");
const { readFileSync } = require("node:fs");
const vm = require("node:vm");
const app = readFileSync(require.resolve("../app/web/app.js"), "utf8");
const grab = (head) => {
  const start = app.indexOf(head);
  return app.slice(start, app.indexOf("\n}", start) + 2);
};

async function preview(selectedAfter) {
  const context = {
    playlistItemsState: { selectedPlaylistId: "a" },
    sifterState: { excludedPlaylistIds: new Set(), sourcePlaylistId: "" },
    document: { getElementById: () => null },
    sifterProgressElement: null,
    sifterApplyButton: null,
    isPlaylistSelected: () => true,
    getSelectedPlaylistName: () => "A",
    setSifterBusy: () => {},
    setSifterStatus: () => {},
    setSifterApplyStatus: () => {},
    showElement: () => {},
    hideElement: () => {},
    renderSifterSuggestions: () => {},
    renderSifterNewPlaylists: () => {},
    isSelectableSuggestion: () => true,
    apiSiftPreviewStream: async () => {
      context.playlistItemsState.selectedPlaylistId = selectedAfter;
      return { suggestions: [{}] };
    },
  };
  await vm.runInNewContext(grab("async function previewSiftSuggestions()") + "\npreviewSiftSuggestions()", context);
  return context.sifterState.sourcePlaylistId;
}

test("a preview is dropped when another playlist was picked while it loaded", async () => {
  assert.equal(await preview("b"), "");
});

test("a preview keeps its own source when search or paging clears the selection", async () => {
  assert.equal(await preview(""), "a");
  assert.equal(await preview("a"), "a");
});

test("row Sift buttons are re-enabled when the sift ends", () => {
  const row = { disabled: true };
  vm.runInNewContext(grab("function setSifterBusy(") + "\nsetSifterBusy(false)", {
    sifterState: {},
    sifterAnalyzeButton: null,
    sifterPreviewButton: null,
    sifterApplyButton: null,
    playlistsListElement: { querySelectorAll: () => [row] },
  });
  assert.equal(row.disabled, false);
});

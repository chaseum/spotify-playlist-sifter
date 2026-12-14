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

test("a preview keeps its source when the selection is unchanged or empty", async () => {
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

test("filtering, paging and clearing search preserve a finished sift until the source changes", async () => {
  const context = {
    playlistItemsState: { selectedPlaylistId: "a" },
    playlistState: {}, playlistRequestSequence: 0, playlistItemsRequestSequence: 0,
    playlistsSearchInput: { value: "jazz" },
    PLAYLISTS_PAGE_LIMIT: 10, PLAYLIST_ITEMS_PAGE_LIMIT: 10,
    allPlaylistsCache: [{ id: "b", name: "Jazz" }], filteredPlaylists: null,
    clampPlaylistOffset: Number, clampPlaylistLimit: Number, toInteger: Number,
    getPlaylistName: p => p.name, getPlaylistId: p => p.id,
    renderPlaylists() {}, renderPlaylistItems() {}, renderSearchTracks() {},
    clearPlaylistHighlight() {}, apiGetMyPlaylists: async () => ({ items: [], total: 0, limit: 10 }),
    apiGetPlaylistItems: async () => ({ items: [], total: 0, limit: 10 }),
    finished: true,
  };
  const code = ["async function searchPlaylists(", "function showFilteredPlaylists(",
    "async function loadMyPlaylists(", "async function loadSelectedPlaylistItems(",
    "function resetPlaylistItemsState("].map(grab).join("\n");
  vm.runInNewContext(code + "\nfunction resetSifterState() { finished = false; }", context);
  await context.searchPlaylists();
  assert.equal(context.playlistState.items[0].id, "b");
  assert.equal(context.finished, true);
  context.showFilteredPlaylists(10);
  context.playlistsSearchInput.value = "";
  await context.searchPlaylists();
  assert.equal(context.playlistItemsState.selectedPlaylistId, "a");
  assert.equal(context.finished, true);
  await context.loadSelectedPlaylistItems({ id: "b", name: "Jazz" });
  assert.equal(context.finished, false);
});

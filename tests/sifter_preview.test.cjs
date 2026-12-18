const test = require("node:test");
const assert = require("node:assert/strict");
const { readFileSync } = require("node:fs");
const vm = require("node:vm");
const app = readFileSync(require.resolve("../app/web/app.js"), "utf8");
const grab = (head) => {
  const start = app.indexOf(head);
  return app.slice(start, app.indexOf("\n}", start) + 2);
};

async function preview(selectedAfter, reset = false) {
  const context = {
    playlistItemsState: { selectedPlaylistId: "a" },
    sifterState: { excludedPlaylistIds: new Set(), sourcePlaylistId: "" },
    document: { getElementById: () => null },
    sifterProgressElement: null,
    sifterAnalysisElement: null,
    sifterSuggestionsElement: null,
    sifterNewPlaylistsElement: null,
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
      if (reset) context.resetSifterState();
      context.playlistItemsState.selectedPlaylistId = selectedAfter;
      return { suggestions: [{}] };
    },
  };
  await vm.runInNewContext(grab("function resetSifterState(") + "\n" + grab("function siftCoverageNote(") + "\n" + grab("async function previewSiftSuggestions()") + "\npreviewSiftSuggestions()", context);
  return context.sifterState.sourcePlaylistId;
}

test("the Sift status names playlists left out by the limit", () => {
  const note = vm.runInNewContext(grab("function siftCoverageNote(") + "\nsiftCoverageNote(c)", {
    c: { playlistsCompared: 50, playlistsSkipped: ["A", "B", "C", "D", "E", "F", "G"], playlistsUnread: ["Z"], listTruncated: true },
  });
  assert.match(note, /Compared with 50 playlists/);
  assert.match(note, /A, B, C, D, E and 2 more/);
  assert.match(note, /not compared: Z\./);
  assert.match(note, /cut off/);
  assert.equal(vm.runInNewContext(grab("function siftCoverageNote(") + "\nsiftCoverageNote({ playlistsCompared: 3, playlistsSkipped: [] })", {}), "");
});

test("the Sift status says when excluded playlists were not read", () => {
  const note = (n) => vm.runInNewContext(grab("function siftCoverageNote(") + "\nsiftCoverageNote({ playlistsCompared: 3, playlistsSkipped: [], excludedNotRead: " + n + " })", {});
  assert.match(note(3), /3 excluded playlists were not read.*new playlist/);
  assert.match(note(1), /1 excluded playlist was not read/);
  assert.equal(note(0), "");
});

test("a preview is dropped when another playlist was picked while it loaded", async () => {
  assert.equal(await preview("b"), "");
});

test("a reset discards pending previews even when the same playlist is reselected", async () => {
  assert.equal(await preview("", true), "");
  assert.equal(await preview("a", true), "");
});

test("a preview keeps its source when the selection is unchanged", async () => {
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

for (const outcome of ["failure", "success"]) {
  test(`late search ${outcome} cannot replace newer results or cache`, async () => {
    let resolveOld, rejectOld;
    const older = new Promise((resolve, reject) => {
      resolveOld = resolve;
      rejectOld = reject;
    });
    const current = [{ name: "Jazz" }];
    const context = {
      playlistRequestSequence: 0, playlistState: {}, PLAYLISTS_PAGE_LIMIT: 10,
      allPlaylistsCache: null, filteredPlaylists: null,
      playlistsSearchInput: { value: "rock" }, renderPlaylists() {},
      getPlaylistName: p => p.name, clampPlaylistOffset: Number,
      apiFetch: () => older,
    };
    vm.runInNewContext(grab("async function searchPlaylists(") + "\n" +
      grab("function showFilteredPlaylists("), context);
    const pending = context.searchPlaylists();
    context.playlistsSearchInput.value = "jazz";
    context.apiFetch = async () => ({ items: current });
    await context.searchPlaylists();
    if (outcome === "failure") rejectOld(new Error("offline"));
    else resolveOld({ items: [{ name: "Rock" }] });
    await pending;
    assert.equal(context.playlistState.error, "");
    assert.equal(context.allPlaylistsCache, current);
    assert.equal(context.playlistState.items[0].name, "Jazz");
  });
}

test("creating a playlist clears the old filter and cache before reloading page one", async () => {
  const context = {
    playlistRequestSequence: 3, playlistState: {}, filteredPlaylists: [{}],
    allPlaylistsCache: [{}], playlistsSearchInput: { value: "old" },
    createPlaylistNameInput: { value: "New" }, createPlaylistDescriptionInput: null,
    createPlaylistPublicInput: null, createPlaylistFormElement: null,
    setCreatePlaylistSubmitting() {}, setCreatePlaylistStatus() {},
    apiCreateMyPlaylist: async () => ({ id: "new", name: "New" }),
    getPlaylistId: p => p.id, getPlaylistName: p => p.name,
    loadMyPlaylists: async offset => {
      context.reloaded = [offset, context.playlistsSearchInput.value,
        context.filteredPlaylists, context.allPlaylistsCache];
    },
  };
  await vm.runInNewContext(grab("function clearPlaylistFilter(") + "\n" +
    grab("async function createPlaylist(") + "\ncreatePlaylist({ preventDefault() {} })", context);
  assert.deepEqual(context.reloaded, [0, "", null, null]);
  assert.equal(context.playlistState.highlightedPlaylistId, "new");
});

test("blocked or malformed storage warns without disabling in-session exclusions", () => {
  const context = { exclusionWarning: { hidden: true } };
  vm.runInNewContext(grab("function loadExclusions(") + "\n" + grab("function saveExclusions("), context);
  for (const saved of ["{", '"abc"', '[null]', '{}']) {
    context.localStorage = { getItem: () => saved };
    assert.equal(context.loadExclusions().size, 0);
    assert.equal(context.exclusionWarning.hidden, false);
  }
  context.localStorage = {
    getItem() { throw new Error("blocked"); },
    setItem() { throw new Error("blocked"); },
  };
  const ids = context.loadExclusions();
  ids.add("jazz");
  context.saveExclusions(ids);
  assert.match(context.exclusionWarning.textContent, /this tab/);
  assert.ok(ids.has("jazz"));
  const storage = new Map();
  context.localStorage = { getItem: key => storage.get(key), setItem: (k,v) => storage.set(k,v) };
  context.saveExclusions(ids);
  assert.equal(context.exclusionWarning.hidden, true);
  assert.deepEqual([...context.loadExclusions()], ["jazz"]);
});

test("switching source mid-run frees the controls and drops the late analysis", async () => {
  let resolve, busy, rendered = 0;
  const context = {
    playlistItemsState: { selectedPlaylistId: "a" }, sifterState: {},
    sifterProgressElement: null, sifterAnalysisElement: null, sifterSuggestionsElement: null,
    sifterNewPlaylistsElement: null, sifterApplyButton: null,
    isPlaylistSelected: () => true, getSelectedPlaylistName: () => "A",
    setSifterBusy: (value) => { busy = value; },
    setSifterStatus() {}, setSifterApplyStatus() {}, hideElement() {},
    renderSifterAnalysis: () => { rendered += 1; },
    apiGetPlaylistAnalysis: () => new Promise((done) => { resolve = done; }),
  };
  vm.runInNewContext(grab("function resetSifterState(") + "\n" + grab("async function analyzeSelectedPlaylist()"), context);
  const pending = context.analyzeSelectedPlaylist();
  context.resetSifterState();
  assert.equal(busy, false);
  resolve({});
  await pending;
  assert.equal(rendered, 0);
});

test("a second Sift click while the items load does not start a second sift", async () => {
  let sifts = 0;
  const context = {
    sifterState: { busy: false },
    playlistItemsState: {},
    getPlaylistId: p => p.id,
    loadSelectedPlaylistItems: async p => { context.playlistItemsState.selectedPlaylistId = p.id; },
    previewSiftSuggestions: async () => { context.sifterState.busy = true; sifts++; },
  };
  vm.runInNewContext(grab("async function siftPlaylist("), context);
  await Promise.all([context.siftPlaylist({ id: "a" }), context.siftPlaylist({ id: "a" })]);
  assert.equal(sifts, 1);
});

test("a stream cut mid-sift reports a readable message", async () => {
  const context = {
    TextDecoder,
    fetch: async () => ({
      ok: true,
      body: { getReader: () => ({ read: () => Promise.reject(new TypeError("network error")) }) },
    }),
  };
  vm.runInNewContext(grab("async function apiSiftPreviewStream("), context);
  await assert.rejects(context.apiSiftPreviewStream("a", () => {}),
    { message: "Sift preview ended unexpectedly" });
});

test("the Reasons column keeps a minimum width so rows stay short", () => {
  const css = readFileSync(require.resolve("../app/web/styles.css"), "utf8");
  assert.match(css, /#sifter-suggestions td:last-child \{\s*min-width:/);
});

test("the Track column keeps a minimum width so names do not wrap one word per line", () => {
  const css = readFileSync(require.resolve("../app/web/styles.css"), "utf8");
  assert.match(css, /#sifter-suggestions td:nth-child\(2\) \{\s*min-width:/);
});

test("bulk selection ticks only suggested moves, never tracks to keep", () => {
  const actions = ["copy_to_playlist", "possible_outlier", "keep", "create_new_playlist"];
  const boxes = actions.map((action) => ({ dataset: { trackUri: action }, checked: false }));
  const context = {
    sifterSuggestionsElement: { querySelectorAll: () => boxes },
    sifterState: { suggestions: actions.map((action) => ({ trackUri: action, action, confidence: 98 })) },
    toInteger: Number,
  };
  vm.runInNewContext(grab("function setSifterCheckboxes(") + "\nsetSifterCheckboxes((c) => c >= 80)", context);
  assert.deepEqual(boxes.map((box) => box.checked), [true, true, false, false]);
});

function renderedBoxes(sortOnly) {
  const el = () => ({ children: [], dataset: {}, setAttribute() {}, addEventListener() {}, appendChild(c) { this.children.push(c); } });
  const root = { ...el(), textContent: "" };
  const suggestions = ["copy_to_playlist", "possible_outlier", "keep"].map((action) => ({
    trackUri: action, action, trackName: action, confidence: 90, alternatives: [{ playlistId: "p", playlistName: "P", fit: 0.9 }],
  }));
  const context = {
    sifterSuggestionsElement: root,
    sifterState: { sortOnly, suggestions },
    document: { createElement: el },
    SIFTER_ACTION_LABELS: {},
    buildSifterToolbar: () => el(),
    isSelectableSuggestion: (s) => s.alternatives.length > 0,
  };
  vm.runInNewContext(grab("function renderSifterSuggestions(") + "\nrenderSifterSuggestions()", context);
  const boxes = [];
  const walk = (n) => { if (n.type === "checkbox") boxes.push(n); n.children?.forEach(walk); };
  walk(root);
  return Object.fromEntries(boxes.map((b) => [b.dataset.trackUri, b.checked]));
}

test("a mixed playlist starts copies ticked", () => {
  assert.deepEqual(renderedBoxes(true), { copy_to_playlist: true, possible_outlier: false, keep: false });
});

test("the does-not-belong review starts nothing ticked, copies included", () => {
  assert.deepEqual(renderedBoxes(false), { copy_to_playlist: false, possible_outlier: false, keep: false });
});

test("a new-playlist row copies nowhere until another destination is picked", () => {
  const made = [];
  const el = () => {
    const node = { children: [], dataset: {}, on: {}, setAttribute() {}, addEventListener(k, f) { this.on[k] = f; }, appendChild(c) { this.children.push(c); } };
    made.push(node);
    return node;
  };
  const context = {
    sifterSuggestionsElement: el(),
    sifterState: { sortOnly: true, suggestions: [{
      trackUri: "t", action: "create_new_playlist", trackName: "T", targetPlaylistName: "Jazz", confidence: 96,
      targetPlaylistId: null, alternatives: [{ playlistId: "p", playlistName: "P", fit: 0.2 }],
    }] },
    document: { createElement: el },
    SIFTER_ACTION_LABELS: {},
    buildSifterToolbar: el,
    isSelectableSuggestion: () => true,
  };
  vm.runInNewContext(grab("function renderSifterSuggestions(") + "\nrenderSifterSuggestions()", context);
  const box = made.find((n) => n.type === "checkbox");
  const select = made.find((n) => n.dataset.role === "sifter-target");
  assert.deepEqual(select.children.map((o) => [o.value, o.selected]), [["", true], ["p", false]]);
  assert.deepEqual([box.disabled, box.checked], [true, false]);
  select.value = "p";
  select.on.change();
  assert.deepEqual([box.disabled, box.checked], [false, true]);
  select.value = "";
  select.on.change();
  assert.deepEqual([box.disabled, box.checked], [true, false]);
});

test("a track sent to an existing playlist leaves its suggested new playlist", () => {
  const context = {
    toInteger: Number,
    sifterState: {
      sourcePlaylistId: "src", excludedPlaylistIds: new Set(),
      suggestions: [{ trackUri: "a" }, { trackUri: "b" }],
      newPlaylistSuggestions: [{ suggestedName: "Jazz", trackUris: ["a", "b"] }],
    },
    sifterSuggestionsElement: { querySelectorAll: (q) => q.startsWith("input")
      ? [{ dataset: { trackUri: "a" } }] : [{ dataset: { trackUri: "a" }, value: "p" }] },
    sifterNewPlaylistsElement: { querySelectorAll: () => [{ dataset: { newPlaylistIndex: "0" } }] },
  };
  const payload = vm.runInNewContext(grab("function collectSifterApplyPayload(") + "\ncollectSifterApplyPayload()", context);
  assert.deepEqual(JSON.parse(JSON.stringify([payload.copies, payload.newPlaylists[0].trackUris])),
    [[{ trackUri: "a", targetPlaylistId: "p" }], ["b"]]);
});

test("a preview remembers whether it was a mixed-playlist run", async () => {
  const context = {
    playlistItemsState: { selectedPlaylistId: "a" },
    sifterState: { excludedPlaylistIds: new Set(), sourcePlaylistId: "" },
    document: { getElementById: () => ({ checked: false }) },
    sifterProgressElement: null, sifterApplyButton: null,
    isPlaylistSelected: () => true, getSelectedPlaylistName: () => "A",
    setSifterBusy() {}, setSifterStatus() {}, setSifterApplyStatus() {}, showElement() {}, hideElement() {},
    renderSifterSuggestions() {}, renderSifterNewPlaylists() {}, isSelectableSuggestion: () => true,
    apiSiftPreviewStream: async (_id, _cb, options) => { context.sent = options.sortOnly; return { suggestions: [{}] }; },
  };
  await vm.runInNewContext(grab("function resetSifterState(") + "\n" + grab("function siftCoverageNote(") + "\n" + grab("async function previewSiftSuggestions()") + "\npreviewSiftSuggestions()", context);
  assert.equal(context.sent, false);
  assert.equal(context.sifterState.sortOnly, false);
});

test("changing the mixed-playlist mode clears old results and hides Apply", () => {
  const apply = { hidden: false };
  const applyStatus = { textContent: "Some tracks may already be copied." };
  const sifterState = { sourcePlaylistId: "a", suggestions: [{}], newPlaylistSuggestions: [{}], excludedPlaylistIds: new Set() };
  let status = "";
  let onChange;
  const context = {
    sifterState,
    document: { getElementById: () => ({ addEventListener: (_, fn) => { onChange = fn; } }) },
    sifterApplyButton: apply,
    sifterProgressElement: null, sifterAnalysisElement: null, sifterSuggestionsElement: null, sifterNewPlaylistsElement: null,
    setSifterBusy: () => {},
    setSifterStatus: (m) => { status = m; },
    sifterApplyStatusElement: applyStatus,
    setSifterApplyStatus: (m) => { applyStatus.textContent = m; },
    hideElement: (el) => { if (el === apply) apply.hidden = true; },
  };
  const start = app.indexOf('document.getElementById("sifter-sort-only")?.addEventListener');
  vm.runInNewContext(grab("function resetSifterState(") + "\n" + app.slice(start, app.indexOf("\n});", start) + 4), context);
  assert.equal(typeof onChange, "function");
  onChange();
  assert.equal(sifterState.suggestions.length, 0);
  assert.equal(sifterState.sourcePlaylistId, "");
  assert.equal(apply.hidden, true);
  assert.match(status, /Run Sift again/);
  assert.match(applyStatus.textContent, /already be copied/);
  status = "";
  onChange(); // nothing on screen now, so nothing to say
  assert.equal(status, "");
});

test("unticking a new-playlist row, singly or in bulk, clears the destination it had picked", () => {
  const made = [];
  const el = () => {
    const node = { children: [], dataset: {}, on: {}, setAttribute() {}, addEventListener(k, f) { this.on[k] = f; }, appendChild(c) { this.children.push(c); } };
    made.push(node);
    return node;
  };
  const context = vm.createContext({
    sifterSuggestionsElement: { ...el(), querySelectorAll: () => made.filter((n) => n.type === "checkbox") },
    sifterState: { sortOnly: true, suggestions: [{
      trackUri: "t", action: "create_new_playlist", trackName: "T", targetPlaylistName: "Jazz", confidence: 96,
      targetPlaylistId: null, alternatives: [{ playlistId: "p", playlistName: "P", fit: 0.2 }],
    }] },
    document: { createElement: el },
    SIFTER_ACTION_LABELS: {},
    buildSifterToolbar: el,
    isSelectableSuggestion: () => true,
    toInteger: Number,
  });
  vm.runInContext(grab("function renderSifterSuggestions(") + "\n" + grab("function setSifterCheckboxes(") + "\nrenderSifterSuggestions()", context);
  const box = made.find((n) => n.type === "checkbox");
  const select = made.find((n) => n.dataset.role === "sifter-target");
  const pick = () => { select.value = "p"; select.on.change(); };
  pick();
  vm.runInContext("setSifterCheckboxes(() => false)", context);
  assert.deepEqual([select.value, box.checked, box.disabled], ["", false, true]);
  pick();
  box.checked = false;
  box.on.change();
  assert.deepEqual([select.value, box.checked, box.disabled], ["", false, true]);
});

async function scrolledAfterPreview({ selectedAfter, reduceMotion = false }) {
  const calls = [];
  const noop = () => {};
  const context = {
    playlistItemsState: { selectedPlaylistId: "a" },
    sifterState: { excludedPlaylistIds: new Set(), sourcePlaylistId: "" },
    document: { getElementById: () => null },
    matchMedia: () => ({ matches: reduceMotion }),
    sifterStatusElement: { scrollIntoView: (o) => calls.push(o) },
    sifterProgressElement: null, sifterApplyButton: null,
    isPlaylistSelected: () => true, getSelectedPlaylistName: () => "A",
    setSifterBusy: noop, setSifterStatus: noop, setSifterApplyStatus: noop, showElement: noop, hideElement: noop,
    renderSifterSuggestions: noop, renderSifterNewPlaylists: noop, isSelectableSuggestion: () => true,
    apiSiftPreviewStream: async () => {
      context.playlistItemsState.selectedPlaylistId = selectedAfter;
      return { suggestions: [{}] };
    },
  };
  await vm.runInNewContext(grab("function resetSifterState(") + "\n" + grab("function siftCoverageNote(") + "\n" + grab("async function previewSiftSuggestions()") + "\npreviewSiftSuggestions()", context);
  return JSON.parse(JSON.stringify(calls));
}

test("a finished sift scrolls its results into view, without animation if the user prefers", async () => {
  assert.deepEqual(await scrolledAfterPreview({ selectedAfter: "a" }), [{ behavior: "smooth", block: "start" }]);
  assert.deepEqual(await scrolledAfterPreview({ selectedAfter: "a", reduceMotion: true }), [{ behavior: "auto", block: "start" }]);
});

test("a stale sift does not scroll", async () => {
  assert.deepEqual(await scrolledAfterPreview({ selectedAfter: "b" }), []);
});

test("local-file tracks are not selectable, so they are never ticked or copied", () => {
  const selectable = (s) => vm.runInNewContext(grab("function isSelectableSuggestion(") + "\nisSelectableSuggestion(s)", { s });
  const alternatives = [{ playlistId: "p" }];
  assert.equal(selectable({ trackUri: "spotify:track:1", alternatives }), true);
  assert.equal(selectable({ trackUri: "spotify:local:A:B:C:1", alternatives }), false);
});

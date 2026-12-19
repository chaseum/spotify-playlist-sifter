const statusElement = document.getElementById("connection-status");
const connectButton = document.getElementById("connect-spotify-button");
const disconnectButton =
  document.getElementById("disconnect-button") ?? document.getElementById("logout-button");
const disconnectedStepElement = document.getElementById("disconnected-step");
const connectedStepElement = document.getElementById("connected-step");
const connectedDisplayNameElement = document.getElementById("connected-display-name");
const playlistsStatusElement = document.getElementById("playlists-status");
const playlistsListElement = document.getElementById("playlists-list");
const playlistsSearchInput = document.getElementById("playlists-search");
const playlistsPrevButton = document.getElementById("playlists-prev-button");
const playlistsNextButton = document.getElementById("playlists-next-button");
const playlistsPageSummaryElement = document.getElementById("playlists-page-summary");
const playlistItemsStatusElement = document.getElementById("playlist-items-status");
const playlistItemsListElement = document.getElementById("playlist-items-list");
const createPlaylistFormElement = document.getElementById("create-playlist-form");
const createPlaylistNameInput = document.getElementById("create-playlist-name");
const createPlaylistDescriptionInput = document.getElementById("create-playlist-description");
const createPlaylistPublicInput = document.getElementById("create-playlist-public");
const createPlaylistSubmitButton = document.getElementById("create-playlist-submit");
const createPlaylistStatusElement = document.getElementById("create-playlist-status");
const searchTracksFormElement = document.getElementById("search-tracks-form");
const searchTracksQueryInput = document.getElementById("search-tracks-query");
const searchTracksSubmitButton = document.getElementById("search-tracks-submit");
const searchTracksStatusElement = document.getElementById("search-tracks-status");
const searchTracksResultsElement = document.getElementById("search-tracks-results");
const searchTracksPrevButton = document.getElementById("search-tracks-prev-button");
const searchTracksNextButton = document.getElementById("search-tracks-next-button");
const searchTracksPageSummaryElement = document.getElementById("search-tracks-page-summary");

const STEP_DISCONNECTED = "disconnected";
const STEP_CONNECTED = "connected";
const PLAYLISTS_PAGE_LIMIT = 10;
const PLAYLIST_ITEMS_PAGE_LIMIT = 25;
const SEARCH_TRACKS_PAGE_LIMIT = 10;
const PLAYLIST_ITEMS_NOT_AVAILABLE_MESSAGE =
  "Items not available unless you own or collaborate on this playlist.";
const SEARCH_TRACKS_DEFAULT_MESSAGE = "Search for a track to add.";
const SESSION_STORAGE_PREFIX = "spotify_shell:";
const SESSION_STORAGE_KEYS = {
  displayName: `${SESSION_STORAGE_PREFIX}display_name`,
};
const hasStepContainers =
  Boolean(disconnectedStepElement) &&
  Boolean(connectedStepElement) &&
  disconnectedStepElement !== connectedStepElement;
const playlistState = {
  limit: PLAYLISTS_PAGE_LIMIT,
  offset: 0,
  total: 0,
  items: [],
  loading: false,
  error: "",
  highlightedPlaylistId: "",
};
let playlistRequestSequence = 0;
const playlistItemsState = {
  selectedPlaylistId: "",
  selectedPlaylistName: "",
  items: [],
  loading: false,
  error: "",
  notAvailable: false,
  offset: 0,
  limit: PLAYLIST_ITEMS_PAGE_LIMIT,
  total: 0,
};
let playlistItemsRequestSequence = 0;
const searchState = {
  query: "",
  limit: SEARCH_TRACKS_PAGE_LIMIT,
  offset: 0,
  total: 0,
  items: [],
  loading: false,
  error: "",
  feedback: "",
  addingTrackUri: "",
  savingTrackUri: "",
};
let searchRequestSequence = 0;

function toInteger(value, fallback) {
  const parsed = Number.parseInt(String(value), 10);
  return Number.isNaN(parsed) ? fallback : parsed;
}

function clampPlaylistLimit(limit) {
  return Math.min(PLAYLISTS_PAGE_LIMIT, Math.max(1, toInteger(limit, PLAYLISTS_PAGE_LIMIT)));
}

function clampPlaylistOffset(offset) {
  return Math.max(0, toInteger(offset, 0));
}

function clampSearchLimit(limit) {
  return Math.min(SEARCH_TRACKS_PAGE_LIMIT, Math.max(1, toInteger(limit, SEARCH_TRACKS_PAGE_LIMIT)));
}

function clampSearchOffset(offset) {
  return Math.max(0, toInteger(offset, 0));
}

function showElement(element) {
  if (!element) {
    return;
  }

  element.classList.remove("hidden");
  element.hidden = false;
}

function hideElement(element) {
  if (!element) {
    return;
  }

  element.classList.add("hidden");
  element.hidden = true;
}

function getPlaylistName(playlist) {
  if (playlist && typeof playlist.name === "string" && playlist.name.trim()) {
    return playlist.name;
  }

  return "Untitled playlist";
}

function getPlaylistOwnerDisplayName(playlist) {
  if (
    playlist &&
    playlist.owner &&
    typeof playlist.owner.display_name === "string" &&
    playlist.owner.display_name.trim()
  ) {
    return playlist.owner.display_name;
  }

  return "Unknown owner";
}

function getPlaylistId(playlist) {
  if (playlist && typeof playlist.id === "string" && playlist.id.trim()) {
    return playlist.id;
  }

  return "";
}

function getPlaylistItemsTotal(playlist) {
  const total = toInteger(playlist?.items?.total, -1);
  return total >= 0 ? total : null;
}

function getTrackArtistsLabel(track) {
  const artists = Array.isArray(track?.artists) ? track.artists : [];
  const names = artists
    .map((artist) => (typeof artist?.name === "string" ? artist.name.trim() : ""))
    .filter((name) => Boolean(name));
  return names.join(", ");
}

function getPlaylistItemLabel(playlistItem) {
  const media = playlistItem?.item ?? playlistItem?.track;
  const mediaType = typeof media?.type === "string" ? media.type : "";
  const name = typeof media?.name === "string" ? media.name.trim() : "";
  const artistLabel = getTrackArtistsLabel(media);
  const showName = typeof media?.show?.name === "string" ? media.show.name.trim() : "";

  if (mediaType === "track") {
    if (name && artistLabel) {
      return `${name} - ${artistLabel}`;
    }
    if (name) {
      return name;
    }
    if (artistLabel) {
      return artistLabel;
    }
  }

  if (mediaType === "episode") {
    if (name && showName) {
      return `${name} - ${showName}`;
    }
    if (name) {
      return name;
    }
    if (showName) {
      return showName;
    }
  }

  if (name && artistLabel) {
    return `${name} - ${artistLabel}`;
  }
  if (name && showName) {
    return `${name} - ${showName}`;
  }
  if (name) {
    return name;
  }

  return "Unavailable item metadata";
}

function getTrackName(track) {
  if (track && typeof track.name === "string" && track.name.trim()) {
    return track.name.trim();
  }

  return "";
}

function getTrackAlbumName(track) {
  if (
    track &&
    track.album &&
    typeof track.album.name === "string" &&
    track.album.name.trim()
  ) {
    return track.album.name.trim();
  }

  return "";
}

function getTrackUri(track) {
  if (track && typeof track.uri === "string" && track.uri.trim()) {
    return track.uri.trim();
  }

  return "";
}

function getSearchTrackLabel(track) {
  const name = getTrackName(track);
  const artists = getTrackArtistsLabel(track);
  const albumName = getTrackAlbumName(track);
  const segments = [name, artists, albumName].filter((segment) => Boolean(segment));
  if (segments.length > 0) {
    return segments.join(" - ");
  }

  return "Unavailable track metadata";
}

function getSelectedPlaylistName() {
  if (
    typeof playlistItemsState.selectedPlaylistName === "string" &&
    playlistItemsState.selectedPlaylistName.trim()
  ) {
    return playlistItemsState.selectedPlaylistName.trim();
  }

  return "selected playlist";
}

function isPlaylistSelected() {
  return Boolean(playlistItemsState.selectedPlaylistId);
}

function setCreatePlaylistStatus(message) {
  if (!createPlaylistStatusElement) {
    return;
  }

  createPlaylistStatusElement.textContent = message;
}

function setCreatePlaylistSubmitting(isSubmitting) {
  if (createPlaylistSubmitButton) {
    createPlaylistSubmitButton.disabled = isSubmitting;
  }
  if (createPlaylistNameInput) {
    createPlaylistNameInput.disabled = isSubmitting;
  }
  if (createPlaylistDescriptionInput) {
    createPlaylistDescriptionInput.disabled = isSubmitting;
  }
  if (createPlaylistPublicInput) {
    createPlaylistPublicInput.disabled = isSubmitting;
  }
}

function clearPlaylistHighlight() {
  playlistState.highlightedPlaylistId = "";
}

function renderPlaylistItems() {
  const selectedItems = Array.isArray(playlistItemsState.items) ? playlistItemsState.items : [];

  if (playlistItemsListElement) {
    playlistItemsListElement.textContent = "";
    for (const playlistItem of selectedItems) {
      const itemElement = document.createElement("li");
      itemElement.textContent = getPlaylistItemLabel(playlistItem);
      playlistItemsListElement.appendChild(itemElement);
    }
  }

  if (!playlistItemsStatusElement) {
    return;
  }

  if (!playlistItemsState.selectedPlaylistId) {
    playlistItemsStatusElement.textContent = "Select a playlist to view items.";
    return;
  }

  if (playlistItemsState.loading) {
    const playlistName =
      typeof playlistItemsState.selectedPlaylistName === "string" &&
      playlistItemsState.selectedPlaylistName.trim()
        ? playlistItemsState.selectedPlaylistName.trim()
        : "selected playlist";
    playlistItemsStatusElement.textContent = `Loading items for ${playlistName}...`;
    return;
  }

  if (playlistItemsState.notAvailable) {
    playlistItemsStatusElement.textContent = PLAYLIST_ITEMS_NOT_AVAILABLE_MESSAGE;
    return;
  }

  if (playlistItemsState.error) {
    playlistItemsStatusElement.textContent = playlistItemsState.error;
    return;
  }

  if (selectedItems.length === 0) {
    playlistItemsStatusElement.textContent = "No items found in this playlist.";
    return;
  }

  playlistItemsStatusElement.textContent = "";
}

function resetPlaylistItemsState() {
  playlistItemsState.selectedPlaylistId = "";
  playlistItemsState.selectedPlaylistName = "";
  playlistItemsState.items = [];
  playlistItemsState.loading = false;
  playlistItemsState.error = "";
  playlistItemsState.notAvailable = false;
  playlistItemsState.offset = 0;
  playlistItemsState.limit = PLAYLIST_ITEMS_PAGE_LIMIT;
  playlistItemsState.total = 0;
  playlistItemsRequestSequence += 1;
  renderPlaylistItems();
  renderSearchTracks();
  resetSifterState();
}

function getSearchResponsePage(payload) {
  const pageData =
    payload && typeof payload === "object" && payload.tracks && typeof payload.tracks === "object"
      ? payload.tracks
      : payload;

  if (!pageData || typeof pageData !== "object") {
    return null;
  }

  if (!Array.isArray(pageData.items)) {
    return null;
  }

  return {
    items: pageData.items,
    limit: clampSearchLimit(pageData.limit),
    offset: clampSearchOffset(pageData.offset),
    total: Math.max(0, toInteger(pageData.total, pageData.items.length)),
  };
}

function renderSearchTracks() {
  const tracks = Array.isArray(searchState.items) ? searchState.items : [];

  if (searchTracksResultsElement) {
    searchTracksResultsElement.textContent = "";
    for (const track of tracks) {
      const trackLabelElement = document.createElement("span");
      trackLabelElement.textContent = getSearchTrackLabel(track);

      const addButton = document.createElement("button");
      const trackUri = getTrackUri(track);
      const addDisabled =
        searchState.loading ||
        Boolean(searchState.addingTrackUri) ||
        !isPlaylistSelected() ||
        !trackUri;
      addButton.type = "button";
      addButton.textContent = searchState.addingTrackUri === trackUri ? "Adding..." : "Add";
      addButton.disabled = addDisabled;
      if (trackUri) {
        addButton.addEventListener("click", () => {
          void addTrackToSelectedPlaylist(track);
        });
      }

      const saveButton = document.createElement("button");
      const saveDisabled =
        searchState.loading ||
        Boolean(searchState.savingTrackUri) ||
        Boolean(searchState.addingTrackUri) ||
        !trackUri;
      saveButton.type = "button";
      saveButton.textContent = searchState.savingTrackUri === trackUri ? "Saving..." : "Save";
      saveButton.disabled = saveDisabled;
      if (trackUri) {
        saveButton.addEventListener("click", () => {
          void saveTrackToLibrary(track);
        });
      }

      const itemElement = document.createElement("li");
      itemElement.appendChild(trackLabelElement);
      itemElement.appendChild(document.createTextNode(" "));
      itemElement.appendChild(addButton);
      itemElement.appendChild(document.createTextNode(" "));
      itemElement.appendChild(saveButton);
      searchTracksResultsElement.appendChild(itemElement);
    }
  }

  if (searchTracksStatusElement) {
    if (searchState.loading) {
      searchTracksStatusElement.textContent = "Searching tracks...";
    } else if (searchState.error) {
      searchTracksStatusElement.textContent = searchState.error;
    } else if (!searchState.query) {
      searchTracksStatusElement.textContent = SEARCH_TRACKS_DEFAULT_MESSAGE;
    } else if (tracks.length === 0) {
      searchTracksStatusElement.textContent = "No tracks found.";
    } else if (searchState.feedback) {
      searchTracksStatusElement.textContent = searchState.feedback;
    } else if (!isPlaylistSelected()) {
      searchTracksStatusElement.textContent = "Select a playlist to enable Add.";
    } else {
      searchTracksStatusElement.textContent = "";
    }
  }

  if (searchTracksPageSummaryElement) {
    if (searchState.query && searchState.total > 0 && tracks.length > 0) {
      const start = searchState.offset + 1;
      const end = Math.min(searchState.offset + tracks.length, searchState.total);
      searchTracksPageSummaryElement.textContent = `Showing ${start}-${end} of ${searchState.total}`;
    } else {
      searchTracksPageSummaryElement.textContent = "Showing 0-0 of 0";
    }
  }

  if (searchTracksPrevButton) {
    searchTracksPrevButton.disabled =
      searchState.loading || !searchState.query || searchState.offset === 0;
  }
  if (searchTracksNextButton) {
    searchTracksNextButton.disabled =
      searchState.loading ||
      !searchState.query ||
      searchState.total === 0 ||
      searchState.offset + searchState.limit >= searchState.total;
  }
  if (searchTracksSubmitButton) {
    searchTracksSubmitButton.disabled =
      searchState.loading ||
      Boolean(searchState.addingTrackUri) ||
      Boolean(searchState.savingTrackUri);
  }
}

function resetSearchState() {
  searchState.query = "";
  searchState.limit = SEARCH_TRACKS_PAGE_LIMIT;
  searchState.offset = 0;
  searchState.total = 0;
  searchState.items = [];
  searchState.loading = false;
  searchState.error = "";
  searchState.feedback = "";
  searchState.addingTrackUri = "";
  searchState.savingTrackUri = "";
  searchRequestSequence += 1;
  if (searchTracksQueryInput) {
    searchTracksQueryInput.value = "";
  }
  renderSearchTracks();
}

function renderPlaylists() {
  const playlistItems = Array.isArray(playlistState.items) ? playlistState.items : [];

  if (playlistsListElement) {
    playlistsListElement.textContent = "";
    for (const playlist of playlistItems) {
      const itemElement = document.createElement("li");
      const playlistId = getPlaylistId(playlist);
      const itemsTotal = getPlaylistItemsTotal(playlist);
      const itemCountLabel = itemsTotal === null ? "" : ` (${itemsTotal} items)`;
      const playlistLabel = `${getPlaylistName(playlist)} - ${getPlaylistOwnerDisplayName(playlist)}${itemCountLabel}`;
      const isHighlightedPlaylist =
        Boolean(playlistState.highlightedPlaylistId) &&
        playlistId === playlistState.highlightedPlaylistId;
      const isSelectedPlaylist =
        Boolean(playlistItemsState.selectedPlaylistId) &&
        playlistId === playlistItemsState.selectedPlaylistId;

      const selectButton = document.createElement("button");
      selectButton.type = "button";
      selectButton.textContent = isHighlightedPlaylist ? `[New] ${playlistLabel}` : playlistLabel;
      selectButton.disabled = playlistState.loading || !playlistId;
      if (isHighlightedPlaylist || isSelectedPlaylist) {
        selectButton.style.fontWeight = "700";
      }
      if (isSelectedPlaylist) {
        selectButton.setAttribute("aria-current", "true");
      }
      if (playlistId) {
        selectButton.addEventListener("click", () => {
          void loadSelectedPlaylistItems(playlist);
        });
      }
      itemElement.appendChild(selectButton);
      if (playlistId) {
        const siftButton = document.createElement("button");
        siftButton.type = "button";
        siftButton.textContent = "Sift";
        siftButton.dataset.role = "sifter-row";
        siftButton.title = "Select this playlist and preview where its tracks belong";
        siftButton.disabled = playlistState.loading || sifterState.busy;
        siftButton.addEventListener("click", () => {
          void siftPlaylist(playlist);
        });
        itemElement.appendChild(siftButton);

        const skipLabel = document.createElement("label");
        skipLabel.title = "Never suggest copying tracks into this playlist";
        const skipBox = document.createElement("input");
        skipBox.type = "checkbox";
        skipBox.checked = sifterState.excludedPlaylistIds.has(playlistId);
        skipBox.addEventListener("change", () => {
          if (skipBox.checked) {
            sifterState.excludedPlaylistIds.add(playlistId);
          } else {
            sifterState.excludedPlaylistIds.delete(playlistId);
          }
          saveExclusions(sifterState.excludedPlaylistIds);
        });
        skipLabel.append(skipBox, " don't sift into");
        itemElement.appendChild(skipLabel);
      }
      playlistsListElement.appendChild(itemElement);
    }
  }

  if (playlistsStatusElement) {
    if (playlistState.loading) {
      playlistsStatusElement.textContent = "Loading playlists...";
    } else if (playlistState.error) {
      playlistsStatusElement.textContent = playlistState.error;
    } else if (playlistItems.length === 0) {
      playlistsStatusElement.textContent = "No playlists found.";
    } else if (filteredPlaylists !== null && allPlaylistsTruncated && allPlaylistsCache) {
      playlistsStatusElement.textContent =
        `Search covers only your first ${allPlaylistsCache.length} playlists; others are not listed.`;
    } else {
      playlistsStatusElement.textContent = "";
    }
  }

  if (playlistsPageSummaryElement) {
    if (playlistState.total > 0 && playlistItems.length > 0) {
      const start = playlistState.offset + 1;
      const end = Math.min(playlistState.offset + playlistItems.length, playlistState.total);
      playlistsPageSummaryElement.textContent = `Showing ${start}-${end} of ${playlistState.total}`;
    } else {
      playlistsPageSummaryElement.textContent = "Showing 0-0 of 0";
    }
  }

  if (playlistsPrevButton) {
    playlistsPrevButton.disabled = playlistState.loading || playlistState.offset === 0;
  }

  if (playlistsNextButton) {
    playlistsNextButton.disabled =
      playlistState.loading ||
      playlistState.total === 0 ||
      playlistState.offset + playlistState.limit >= playlistState.total;
  }
}

function clearPlaylistFilter() {
  playlistRequestSequence += 1;
  filteredPlaylists = null;
  allPlaylistsCache = null;
  if (playlistsSearchInput) {
    playlistsSearchInput.value = "";
  }
}

function resetPlaylistState() {
  clearPlaylistFilter();
  playlistState.limit = PLAYLISTS_PAGE_LIMIT;
  playlistState.offset = 0;
  playlistState.total = 0;
  playlistState.items = [];
  playlistState.loading = false;
  playlistState.error = "";
  clearPlaylistHighlight();
  resetPlaylistItemsState();
  resetSearchState();
  renderPlaylists();
}

function renderDisconnectedStep() {
  if (statusElement) {
    statusElement.textContent = "Not connected.";
  }
  setCreatePlaylistStatus("");
  setCreatePlaylistSubmitting(false);

  if (hasStepContainers) {
    showElement(disconnectedStepElement);
    hideElement(connectedStepElement);
    return;
  }

  showElement(connectButton);
  hideElement(disconnectButton);
}

function renderConnectedStep(displayName) {
  if (statusElement) {
    statusElement.textContent = `Connected as ${displayName}`;
  }
  if (connectedDisplayNameElement) {
    connectedDisplayNameElement.textContent = displayName;
  }

  if (hasStepContainers) {
    hideElement(disconnectedStepElement);
    showElement(connectedStepElement);
  } else {
    hideElement(connectButton);
    showElement(disconnectButton);
  }

  try {
    sessionStorage.setItem(SESSION_STORAGE_KEYS.displayName, displayName);
  } catch (error) {
    // Ignore session storage errors to keep UI transitions working.
  }

  setCreatePlaylistSubmitting(false);
  renderSearchTracks();
}

function renderStep(step, data = {}) {
  if (step === STEP_CONNECTED) {
    renderConnectedStep(data.displayName ?? "Spotify user");
    return;
  }

  renderDisconnectedStep();
}

function clearAppSessionStorage() {
  for (const key of Object.values(SESSION_STORAGE_KEYS)) {
    try {
      sessionStorage.removeItem(key);
    } catch (error) {
      // Ignore session storage errors to keep UI transitions working.
    }
  }
}

function clearUrlQueryString() {
  const cleanUrl = `${window.location.pathname}${window.location.hash}`;
  window.history.replaceState({}, document.title, cleanUrl);
}

async function parseJsonSafe(response) {
  const body = await response.text();
  if (!body) {
    return null;
  }

  try {
    return JSON.parse(body);
  } catch (error) {
    return null;
  }
}

function getErrorMessage(payload, fallback) {
  if (!payload || typeof payload !== "object") {
    return fallback;
  }

  if (typeof payload.detail === "string" && payload.detail) {
    return payload.detail;
  }

  if (typeof payload.message === "string" && payload.message) {
    return payload.message;
  }

  return fallback;
}

async function apiFetch(path, options = {}) {
  let response;
  try {
    response = await fetch(path, {
      credentials: "same-origin",
      ...options,
    });
  } catch (error) {
    throw { status: 0, message: "Network request failed" };
  }

  const payload = await parseJsonSafe(response);
  if (!response.ok) {
    const fallback = `Request failed with status ${response.status}`;
    throw {
      status: response.status,
      message: getErrorMessage(payload, fallback),
    };
  }

  return payload;
}

async function apiMe() {
  return apiFetch("/api/me", { method: "GET" });
}

async function apiGetMyPlaylists({ limit = PLAYLISTS_PAGE_LIMIT, offset = 0 } = {}) {
  const safeLimit = clampPlaylistLimit(limit);
  const safeOffset = clampPlaylistOffset(offset);
  const params = new URLSearchParams({
    limit: String(safeLimit),
    offset: String(safeOffset),
  });
  return apiFetch(`/api/me/playlists?${params.toString()}`, { method: "GET" });
}

async function apiGetPlaylistItems(playlistId, { limit = PLAYLIST_ITEMS_PAGE_LIMIT, offset = 0 } = {}) {
  const safePlaylistId = typeof playlistId === "string" ? playlistId.trim() : "";
  if (!safePlaylistId) {
    throw { status: 422, message: "Playlist ID is required." };
  }

  const safeLimit = Math.max(1, toInteger(limit, PLAYLIST_ITEMS_PAGE_LIMIT));
  const safeOffset = clampPlaylistOffset(offset);
  const params = new URLSearchParams({
    limit: String(safeLimit),
    offset: String(safeOffset),
  });
  return apiFetch(`/api/me/playlists/${encodeURIComponent(safePlaylistId)}/items?${params.toString()}`, {
    method: "GET",
  });
}

async function apiCreateMyPlaylist({ name, description = "", public: isPublic = false } = {}) {
  const safeName = typeof name === "string" ? name.trim() : "";
  if (!safeName) {
    throw { status: 422, message: "Playlist name is required." };
  }

  const payload = {
    name: safeName,
    public: Boolean(isPublic),
  };
  const safeDescription = typeof description === "string" ? description.trim() : "";
  if (safeDescription) {
    payload.description = safeDescription;
  }

  return apiFetch("/api/me/playlists", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
}

async function apiSearchTracks({ q, offset = 0 } = {}) {
  const safeQuery = typeof q === "string" ? q.trim() : "";
  if (!safeQuery) {
    throw { status: 422, message: "Search query is required." };
  }

  const safeOffset = clampSearchOffset(offset);
  const params = new URLSearchParams({
    q: safeQuery,
    type: "track",
    limit: String(SEARCH_TRACKS_PAGE_LIMIT),
    offset: String(safeOffset),
  });
  return apiFetch(`/api/search?${params.toString()}`, { method: "GET" });
}

function sanitizeSpotifyUris(uris) {
  const rawUris = Array.isArray(uris) ? uris : [];
  const safeUris = rawUris
    .map((uri) => (typeof uri === "string" ? uri.trim() : ""))
    .filter((uri) => Boolean(uri));

  if (safeUris.length === 0) {
    throw { status: 422, message: "At least one Spotify URI is required." };
  }

  return safeUris;
}

async function apiSaveToLibrary(uris = []) {
  const safeUris = sanitizeSpotifyUris(uris);
  return apiFetch("/api/library", {
    method: "PUT",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ uris: safeUris }),
  });
}

async function apiRemoveFromLibrary(uris = []) {
  const safeUris = sanitizeSpotifyUris(uris);
  return apiFetch("/api/library", {
    method: "DELETE",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ uris: safeUris }),
  });
}

async function apiAddTrackToPlaylist(playlistId, trackUri) {
  const safePlaylistId = typeof playlistId === "string" ? playlistId.trim() : "";
  if (!safePlaylistId) {
    throw { status: 422, message: "Playlist ID is required." };
  }

  const safeTrackUri = typeof trackUri === "string" ? trackUri.trim() : "";
  if (!safeTrackUri) {
    throw { status: 422, message: "Track URI is required." };
  }

  return apiFetch(`/api/playlists/${encodeURIComponent(safePlaylistId)}/items`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ uris: [safeTrackUri] }),
  });
}

function isPlaylistItemsUnavailableError(error) {
  const status = toInteger(error?.status, -1);
  if (status === 403 || status === 404) {
    return true;
  }

  const message = typeof error?.message === "string" ? error.message.toLowerCase() : "";
  return message.includes("not available") || message.includes("collaborat");
}

async function loadSearchTracks(query, offset = 0) {
  const safeQuery = typeof query === "string" ? query.trim() : "";
  if (!safeQuery) {
    searchState.query = "";
    searchState.offset = 0;
    searchState.total = 0;
    searchState.items = [];
    searchState.loading = false;
    searchState.error = "Enter a search term.";
    searchState.feedback = "";
    searchState.addingTrackUri = "";
    searchState.savingTrackUri = "";
    searchRequestSequence += 1;
    renderSearchTracks();
    return;
  }

  const safeOffset = clampSearchOffset(offset);
  const requestSequence = searchRequestSequence + 1;
  searchRequestSequence = requestSequence;

  searchState.query = safeQuery;
  searchState.loading = true;
  searchState.error = "";
  searchState.feedback = "";
  searchState.offset = safeOffset;
  renderSearchTracks();

  try {
    const payload = await apiSearchTracks({ q: safeQuery, offset: safeOffset });
    if (requestSequence !== searchRequestSequence) {
      return;
    }

    const page = getSearchResponsePage(payload);
    if (!page) {
      searchState.loading = false;
      searchState.error = "Spotify API returned invalid search data.";
      renderSearchTracks();
      return;
    }

    searchState.items = page.items;
    searchState.limit = page.limit;
    searchState.offset = page.offset;
    searchState.total = page.total;
    searchState.loading = false;
    searchState.error = "";
    renderSearchTracks();
  } catch (error) {
    if (requestSequence !== searchRequestSequence) {
      return;
    }

    searchState.loading = false;
    searchState.error =
      error && typeof error.message === "string" && error.message
        ? error.message
        : "Failed to search tracks.";
    renderSearchTracks();
  }
}

async function addTrackToSelectedPlaylist(track) {
  if (!isPlaylistSelected()) {
    searchState.error = "Select a playlist before adding tracks.";
    searchState.feedback = "";
    renderSearchTracks();
    return;
  }

  const selectedPlaylistId = playlistItemsState.selectedPlaylistId;
  const selectedPlaylistName = getSelectedPlaylistName();
  const trackUri = getTrackUri(track);
  if (!trackUri) {
    searchState.error = "This track cannot be added because its URI is unavailable.";
    searchState.feedback = "";
    renderSearchTracks();
    return;
  }

  searchState.addingTrackUri = trackUri;
  searchState.error = "";
  searchState.feedback = "";
  renderSearchTracks();

  try {
    await apiAddTrackToPlaylist(selectedPlaylistId, trackUri);
    const trackName = getTrackName(track);
    searchState.feedback = trackName
      ? `Added "${trackName}" to ${selectedPlaylistName}.`
      : `Track added to ${selectedPlaylistName}.`;
    await loadSelectedPlaylistItems({
      id: selectedPlaylistId,
      name: selectedPlaylistName,
    });
  } catch (error) {
    searchState.error =
      error && typeof error.message === "string" && error.message
        ? error.message
        : "Failed to add track to playlist.";
    searchState.feedback = "";
  } finally {
    searchState.addingTrackUri = "";
    renderSearchTracks();
  }
}

async function saveTrackToLibrary(track) {
  const trackUri = getTrackUri(track);
  if (!trackUri) {
    searchState.error = "This track cannot be saved because its URI is unavailable.";
    searchState.feedback = "";
    renderSearchTracks();
    return;
  }

  searchState.savingTrackUri = trackUri;
  searchState.error = "";
  searchState.feedback = "";
  renderSearchTracks();

  try {
    await apiSaveToLibrary([trackUri]);
    const trackName = getTrackName(track);
    searchState.feedback = trackName
      ? `Saved "${trackName}" to Liked Songs.`
      : "Track saved to Liked Songs.";
  } catch (error) {
    searchState.error =
      error && typeof error.message === "string" && error.message
        ? error.message
        : "Failed to save track to Liked Songs.";
    searchState.feedback = "";
  } finally {
    searchState.savingTrackUri = "";
    renderSearchTracks();
  }
}

async function loadSelectedPlaylistItems(playlist) {
  const selectedPlaylistId = getPlaylistId(playlist);
  if (!selectedPlaylistId) {
    return;
  }

  const requestSequence = playlistItemsRequestSequence + 1;
  playlistItemsRequestSequence = requestSequence;

  if (playlistItemsState.selectedPlaylistId !== selectedPlaylistId) {
    resetSifterState();
  }
  playlistItemsState.selectedPlaylistId = selectedPlaylistId;
  playlistItemsState.selectedPlaylistName = getPlaylistName(playlist);
  playlistItemsState.loading = true;
  playlistItemsState.error = "";
  playlistItemsState.notAvailable = false;
  playlistItemsState.items = [];
  playlistItemsState.offset = 0;
  playlistItemsState.total = 0;
  renderPlaylists();
  renderPlaylistItems();
  renderSearchTracks();

  try {
    const payload = await apiGetPlaylistItems(selectedPlaylistId, {
      limit: playlistItemsState.limit,
      offset: 0,
    });
    if (
      requestSequence !== playlistItemsRequestSequence ||
      playlistItemsState.selectedPlaylistId !== selectedPlaylistId
    ) {
      return;
    }

    const payloadItems = payload?.items;
    if (!Array.isArray(payloadItems)) {
      playlistItemsState.loading = false;
      playlistItemsState.error = "";
      playlistItemsState.notAvailable = true;
      playlistItemsState.items = [];
      playlistItemsState.offset = 0;
      playlistItemsState.total = 0;
      renderPlaylistItems();
      renderSearchTracks();
      return;
    }

    playlistItemsState.items = payloadItems;
    playlistItemsState.limit = Math.max(1, toInteger(payload?.limit, playlistItemsState.limit));
    playlistItemsState.offset = clampPlaylistOffset(payload?.offset);
    playlistItemsState.total = Math.max(0, toInteger(payload?.total, payloadItems.length));
    playlistItemsState.loading = false;
    playlistItemsState.error = "";
    playlistItemsState.notAvailable = false;
    renderPlaylistItems();
    renderSearchTracks();
  } catch (error) {
    if (
      requestSequence !== playlistItemsRequestSequence ||
      playlistItemsState.selectedPlaylistId !== selectedPlaylistId
    ) {
      return;
    }

    playlistItemsState.loading = false;
    playlistItemsState.items = [];
    playlistItemsState.total = 0;

    if (isPlaylistItemsUnavailableError(error)) {
      playlistItemsState.error = "";
      playlistItemsState.notAvailable = true;
    } else {
      playlistItemsState.error =
        error && typeof error.message === "string" && error.message
          ? error.message
          : "Failed to load playlist items.";
      playlistItemsState.notAvailable = false;
    }

    renderPlaylistItems();
    renderSearchTracks();
  }
}

// Playlist search: the picker is paged by Spotify (10 at a time), so searching loads the
// full list once and filters it here by name.
let allPlaylistsCache = null;
let allPlaylistsTruncated = false;
let filteredPlaylists = null;

function showFilteredPlaylists(offset) {
  const start = clampPlaylistOffset(offset);
  playlistRequestSequence += 1;
  playlistState.loading = false;
  playlistState.error = "";
  playlistState.limit = PLAYLISTS_PAGE_LIMIT;
  playlistState.offset = start;
  playlistState.total = filteredPlaylists.length;
  playlistState.items = filteredPlaylists.slice(start, start + PLAYLISTS_PAGE_LIMIT);
  renderPlaylists();
}

async function searchPlaylists() {
  const query = playlistsSearchInput ? playlistsSearchInput.value.trim().toLowerCase() : "";
  if (!query) {
    filteredPlaylists = null;
    allPlaylistsCache = null;
    await loadMyPlaylists(0, { clearHighlight: true, keepSelection: true });
    return;
  }

  if (allPlaylistsCache === null) {
    const requestSequence = ++playlistRequestSequence;
    playlistState.loading = true;
    playlistState.error = "";
    renderPlaylists();
    try {
      const payload = await apiFetch("/api/playlists", { method: "GET" });
      if (requestSequence !== playlistRequestSequence) {
        return;
      }
      allPlaylistsCache = payload && Array.isArray(payload.items) ? payload.items : [];
      allPlaylistsTruncated = Boolean(payload && payload.truncated);
    } catch (error) {
      if (requestSequence !== playlistRequestSequence) {
        return;
      }
      playlistState.loading = false;
      playlistState.error = error && error.message ? error.message : "Failed to load playlists.";
      renderPlaylists();
      return;
    }
  }

  // Ignore a stale result if the user kept typing while the list loaded.
  const current = playlistsSearchInput ? playlistsSearchInput.value.trim().toLowerCase() : "";
  if (current !== query) {
    return;
  }
  filteredPlaylists = allPlaylistsCache.filter((playlist) =>
    getPlaylistName(playlist).toLowerCase().includes(query),
  );
  showFilteredPlaylists(0);
}

async function siftPlaylist(playlist) {
  if (sifterState.busy) {
    return;
  }
  await loadSelectedPlaylistItems(playlist);
  // Checked again: a double click or the Preview button can start a sift while items load.
  if (!sifterState.busy && playlistItemsState.selectedPlaylistId === getPlaylistId(playlist)) {
    await previewSiftSuggestions();
  }
}

async function loadMyPlaylists(offset = 0, { clearHighlight = false, keepSelection = false } = {}) {
  const requestedOffset = clampPlaylistOffset(offset);
  const requestSequence = playlistRequestSequence + 1;
  playlistRequestSequence = requestSequence;
  if (clearHighlight) {
    clearPlaylistHighlight();
  }
  if (!keepSelection) {
    resetPlaylistItemsState();
  }

  playlistState.loading = true;
  playlistState.error = "";
  playlistState.offset = requestedOffset;
  playlistState.items = [];
  renderPlaylists();

  try {
    const payload = await apiGetMyPlaylists({
      limit: playlistState.limit,
      offset: requestedOffset,
    });
    if (requestSequence !== playlistRequestSequence) {
      return;
    }

    playlistState.items = payload && Array.isArray(payload.items) ? payload.items : [];
    playlistState.limit = clampPlaylistLimit(payload && payload.limit);
    playlistState.offset = clampPlaylistOffset(payload && payload.offset);
    playlistState.total = Math.max(0, toInteger(payload && payload.total, 0));
    playlistState.loading = false;
    playlistState.error = "";
    renderPlaylists();
  } catch (error) {
    if (requestSequence !== playlistRequestSequence) {
      return;
    }

    playlistState.loading = false;
    playlistState.error =
      error && typeof error.message === "string" && error.message
        ? error.message
        : "Failed to load playlists.";
    playlistState.items = [];
    playlistState.total = 0;
    renderPlaylists();
  }
}

async function refreshConnectionStatus() {
  try {
    const profile = await apiMe();
    const displayName =
      profile && typeof profile.display_name === "string" && profile.display_name
        ? profile.display_name
        : "Spotify user";
    renderStep(STEP_CONNECTED, { displayName });
    await loadMyPlaylists(0, { clearHighlight: true });
  } catch (error) {
    renderStep(STEP_DISCONNECTED);
    resetPlaylistState();
  }
}

async function connectSpotify() {
  window.location.assign("/api/auth/spotify/login");
}

async function disconnectSpotify() {
  try {
    await apiFetch("/api/auth/logout", { method: "GET" });
  } finally {
    clearAppSessionStorage();
    setCreatePlaylistStatus("");
    await refreshConnectionStatus();
  }
}

async function createPlaylist(event) {
  event.preventDefault();

  const nameValue = createPlaylistNameInput && typeof createPlaylistNameInput.value === "string"
    ? createPlaylistNameInput.value.trim()
    : "";
  const descriptionValue =
    createPlaylistDescriptionInput && typeof createPlaylistDescriptionInput.value === "string"
      ? createPlaylistDescriptionInput.value.trim()
      : "";
  const isPublic = Boolean(createPlaylistPublicInput && createPlaylistPublicInput.checked);

  if (!nameValue) {
    setCreatePlaylistStatus("Playlist name is required.");
    if (createPlaylistNameInput) {
      createPlaylistNameInput.focus();
    }
    return;
  }

  setCreatePlaylistSubmitting(true);
  setCreatePlaylistStatus("Creating playlist...");

  try {
    const createdPlaylist = await apiCreateMyPlaylist({
      name: nameValue,
      description: descriptionValue,
      public: isPublic,
    });
    clearPlaylistFilter();
    playlistState.highlightedPlaylistId = getPlaylistId(createdPlaylist);
    await loadMyPlaylists(0);
    if (createPlaylistFormElement) {
      createPlaylistFormElement.reset();
    }
    setCreatePlaylistStatus(`Created playlist "${getPlaylistName(createdPlaylist)}".`);
  } catch (error) {
    setCreatePlaylistStatus(
      error && typeof error.message === "string" && error.message
        ? error.message
        : "Failed to create playlist.",
    );
  } finally {
    setCreatePlaylistSubmitting(false);
  }
}

if (connectButton) {
  connectButton.addEventListener("click", () => {
    void connectSpotify();
  });
}
if (disconnectButton) {
  disconnectButton.addEventListener("click", () => {
    void disconnectSpotify();
  });
}
if (playlistsPrevButton) {
  playlistsPrevButton.addEventListener("click", () => {
    const previousOffset = Math.max(0, playlistState.offset - playlistState.limit);
    if (filteredPlaylists) {
      showFilteredPlaylists(previousOffset);
      return;
    }
    void loadMyPlaylists(previousOffset, { clearHighlight: true, keepSelection: true });
  });
}
if (playlistsNextButton) {
  playlistsNextButton.addEventListener("click", () => {
    const nextOffset = playlistState.offset + playlistState.limit;
    if (filteredPlaylists) {
      showFilteredPlaylists(nextOffset);
      return;
    }
    void loadMyPlaylists(nextOffset, { clearHighlight: true, keepSelection: true });
  });
}
if (playlistsSearchInput) {
  let searchTimer = null;
  playlistsSearchInput.addEventListener("input", () => {
    clearTimeout(searchTimer);
    searchTimer = setTimeout(() => void searchPlaylists(), 200);
  });
}
if (createPlaylistFormElement) {
  createPlaylistFormElement.addEventListener("submit", (event) => {
    void createPlaylist(event);
  });
}
if (searchTracksFormElement) {
  searchTracksFormElement.addEventListener("submit", (event) => {
    event.preventDefault();
    const queryValue =
      searchTracksQueryInput && typeof searchTracksQueryInput.value === "string"
        ? searchTracksQueryInput.value
        : "";
    void loadSearchTracks(queryValue, 0);
  });
}
if (searchTracksPrevButton) {
  searchTracksPrevButton.addEventListener("click", () => {
    void loadSearchTracks(searchState.query, Math.max(0, searchState.offset - searchState.limit));
  });
}
if (searchTracksNextButton) {
  searchTracksNextButton.addEventListener("click", () => {
    void loadSearchTracks(searchState.query, searchState.offset + searchState.limit);
  });
}

async function initializeApp() {
  const params = new URLSearchParams(window.location.search);
  if (params.has("code") || params.has("state") || params.has("error")) {
    clearUrlQueryString();
  }

  renderStep(STEP_DISCONNECTED);
  resetPlaylistState();
  await refreshConnectionStatus();
}

const sifterAnalyzeButton = document.getElementById("sifter-analyze-button");
const sifterPreviewButton = document.getElementById("sifter-preview-button");
const sifterStatusElement = document.getElementById("sifter-status");
const sifterProgressElement = document.getElementById("sifter-progress");
const sifterAnalysisElement = document.getElementById("sifter-analysis");
const sifterSuggestionsElement = document.getElementById("sifter-suggestions");
const sifterNewPlaylistsElement = document.getElementById("sifter-new-playlists");
const sifterApplyButton = document.getElementById("sifter-apply-button");
const sifterApplyStatusElement = document.getElementById("sifter-apply-status");

const SIFTER_ACTION_LABELS = {
  keep: "Keep",
  copy_to_playlist: "Copy to playlist",
  create_new_playlist: "Create new playlist",
  no_strong_fit: "No strong fit",
  possible_outlier: "Possible outlier",
};

const exclusionWarning = document.getElementById("exclusion-warning");

function loadExclusions() {
  try {
    const ids = JSON.parse(localStorage.getItem("siftExcludedPlaylists") ?? "[]");
    if (Array.isArray(ids) && ids.every(id => typeof id === "string")) {
      return new Set(ids);
    }
  } catch {
    // Storage can be blocked, or a saved list may no longer be valid.
  }
  exclusionWarning.textContent = "Saved exclusions could not be loaded. Check your playlists before running Sift.";
  exclusionWarning.hidden = false;
  return new Set();
}

function saveExclusions(ids) {
  try {
    localStorage.setItem("siftExcludedPlaylists", JSON.stringify([...ids]));
    exclusionWarning.hidden = true;
  } catch {
    exclusionWarning.textContent = "Playlist exclusions apply in this tab but could not be saved for your next visit.";
    exclusionWarning.hidden = false;
  }
}

const sifterState = {
  busy: false,
  statusMessage: "",
  sourcePlaylistId: "",
  sortOnly: true,
  suggestions: [],
  newPlaylistSuggestions: [],
  excludedPlaylistIds: loadExclusions(),
};

async function apiGetPlaylistAnalysis(playlistId) {
  return apiFetch(`/api/playlists/${encodeURIComponent(playlistId)}/analysis`, { method: "GET" });
}

async function apiSiftPreview(playlistId, options = {}) {
  return apiFetch(`/api/playlists/${encodeURIComponent(playlistId)}/sift-preview`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      includeLastFm: true,
      includeOutlierDetection: true,
      maxComparisonPlaylists: 50,
      ...options,
    }),
  });
}

// Streams newline-delimited JSON events; calls onProgress({percent, message}) and resolves with the result.
async function apiSiftPreviewStream(playlistId, onProgress, options = {}) {
  let response;
  try {
    response = await fetch(`/api/playlists/${encodeURIComponent(playlistId)}/sift-preview/stream`, {
      method: "POST",
      credentials: "same-origin",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        includeLastFm: true,
        includeOutlierDetection: true,
        maxComparisonPlaylists: 50,
        ...options,
      }),
    });
  } catch (error) {
    throw { status: 0, message: "Network request failed" };
  }
  if (!response.ok || !response.body) {
    const payload = await parseJsonSafe(response);
    throw {
      status: response.status,
      message: getErrorMessage(payload, `Request failed with status ${response.status}`),
    };
  }

  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";
  let result = null;
  const handleLine = (line) => {
    if (!line.trim()) {
      return;
    }
    const event = JSON.parse(line);
    if (event.type === "progress") {
      onProgress(event);
    } else if (event.type === "result") {
      result = event.result;
    } else if (event.type === "error") {
      throw { status: event.status, message: event.detail || "Sift preview failed" };
    }
  };

  for (;;) {
    const { done, value } = await reader.read().catch(() => {
      throw { status: 0, message: "Sift preview ended unexpectedly" };
    });
    buffer += decoder.decode(value || new Uint8Array(), { stream: !done });
    const lines = buffer.split("\n");
    buffer = lines.pop();
    lines.forEach(handleLine);
    if (done) {
      break;
    }
  }
  handleLine(buffer);
  if (result === null) {
    throw { status: 0, message: "Sift preview ended unexpectedly" };
  }
  return result;
}

async function apiSiftApply(payload) {
  return apiFetch("/api/sift/apply", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
}

// Says plainly when a Sift left playlists out, so a quiet cap never hides them.
function siftCoverageNote(comparison) {
  const skipped = (comparison && comparison.playlistsSkipped) || [];
  const unread = (comparison && comparison.playlistsUnread) || [];
  const list = (names) =>
    names.slice(0, 5).join(", ") + (names.length > 5 ? ` and ${names.length - 5} more` : "");
  const notes = [];
  if (unread.length > 0) {
    notes.push(`Spotify did not return these playlists, so they were not compared: ${list(unread)}.`);
  }
  if (skipped.length > 0) {
    notes.push(
      `Compared with ${comparison.playlistsCompared} playlists. Left out (limit reached): ${list(skipped)}. ` +
        "Tick \"don't sift into\" on playlists you do not need, then Sift again.",
    );
  }
  if (comparison && comparison.excludedNotRead > 0) {
    notes.push(
      `${comparison.excludedNotRead} excluded playlist${comparison.excludedNotRead === 1 ? " was" : "s were"} not read, ` +
        "so songs that fit only those may still be offered as a new playlist.",
    );
  }
  if (comparison && comparison.listTruncated) {
    notes.push("Your playlist list was cut off, so some playlists were not considered.");
  }
  return notes.length > 0 ? ` ${notes.join(" ")}` : "";
}

function setSifterStatus(message) {
  if (sifterStatusElement) {
    sifterStatusElement.textContent = message;
  }
}

function setSifterApplyStatus(message) {
  if (sifterApplyStatusElement) {
    sifterApplyStatusElement.textContent = message;
  }
}

function setSifterBusy(isBusy) {
  sifterState.busy = isBusy;
  if (sifterAnalyzeButton) {
    sifterAnalyzeButton.disabled = isBusy;
  }
  if (sifterPreviewButton) {
    sifterPreviewButton.disabled = isBusy;
  }
  if (sifterApplyButton) {
    sifterApplyButton.disabled = isBusy;
  }
  // Rows re-rendered mid-sift (search, paging, selecting) were drawn disabled.
  for (const button of playlistsListElement?.querySelectorAll('button[data-role="sifter-row"]') || []) {
    button.disabled = isBusy;
  }
}

function resetSifterState() {
  // A sift or analysis still running belongs to the old source: free the controls now.
  if (sifterState.pendingPreview) {
    sifterState.pendingPreview = null;
    hideElement(sifterProgressElement);
    setSifterBusy(false);
  }
  sifterState.sourcePlaylistId = "";
  sifterState.suggestions = [];
  sifterState.newPlaylistSuggestions = [];
  setSifterStatus("");
  setSifterApplyStatus("");
  if (sifterAnalysisElement) {
    sifterAnalysisElement.textContent = "";
  }
  if (sifterSuggestionsElement) {
    sifterSuggestionsElement.textContent = "";
  }
  if (sifterNewPlaylistsElement) {
    sifterNewPlaylistsElement.textContent = "";
  }
  hideElement(sifterApplyButton);
}

function appendNameCountList(container, heading, entries) {
  const rows = Array.isArray(entries) ? entries : [];
  if (rows.length === 0) {
    return;
  }

  const headingElement = document.createElement("p");
  const labels = rows
    .map((entry) => (entry && typeof entry.name === "string" ? `${entry.name} (${entry.count})` : ""))
    .filter((label) => Boolean(label));
  headingElement.textContent = `${heading}: ${labels.join(", ")}`;
  container.appendChild(headingElement);
}

function renderSifterAnalysis(analysis) {
  if (!sifterAnalysisElement) {
    return;
  }

  sifterAnalysisElement.textContent = "";
  const summary = document.createElement("p");
  summary.textContent = `Analyzed "${analysis.playlistName}": ${analysis.trackCount} tracks.`;
  sifterAnalysisElement.appendChild(summary);

  appendNameCountList(sifterAnalysisElement, "Top artists", analysis.dominantArtists);
  appendNameCountList(sifterAnalysisElement, "Top albums", analysis.dominantAlbums);
  appendNameCountList(sifterAnalysisElement, "Top genres", analysis.dominantGenres);
  appendNameCountList(sifterAnalysisElement, "Top tags", analysis.dominantTags);

  const enrichment = analysis.enrichment || {};
  const enrichmentElement = document.createElement("p");
  enrichmentElement.textContent = enrichment.lastFmEnabled
    ? `Last.fm enrichment: ${enrichment.cacheHits} cache hits, ${enrichment.requestsMade} requests, ${enrichment.failures} failures.`
    : "Last.fm enrichment disabled (no LASTFM_API_KEY).";
  sifterAnalysisElement.appendChild(enrichmentElement);
}

function isSelectableSuggestion(suggestion) {
  // Unsure tracks can still be routed by hand; only copy_to_playlist starts ticked.
  // Spotify cannot add local files, so they get no tick box.
  return (
    !String(suggestion.trackUri || "").startsWith("spotify:local:") &&
    Array.isArray(suggestion.alternatives) &&
    suggestion.alternatives.length > 0
  );
}

function setSifterCheckboxes(shouldCheck) {
  // Only suggested moves are ticked in bulk: for other rows, confidence is not about the target.
  const checkboxes = sifterSuggestionsElement
    ? sifterSuggestionsElement.querySelectorAll('input[data-role="sifter-copy"]')
    : [];
  let ticked = 0;
  const confidenceByUri = new Map(
    sifterState.suggestions
      .filter(({ action }) => action === "copy_to_playlist" || action === "possible_outlier")
      .map((suggestion) => [suggestion.trackUri, toInteger(suggestion.confidence, 0)]),
  );
  for (const checkbox of checkboxes) {
    const confidence = confidenceByUri.get(checkbox.dataset.trackUri);
    checkbox.checked = confidence !== undefined && shouldCheck(confidence);
    if (!checkbox.checked) checkbox.clearNewPlaylistTarget?.();
    ticked += checkbox.checked;
  }
  return ticked;
}

function buildSifterToolbar(suggestions) {
  const toolbar = document.createElement("div");

  const counts = {};
  for (const suggestion of suggestions) {
    counts[suggestion.action] = (counts[suggestion.action] || 0) + 1;
  }
  const summary = document.createElement("p");
  summary.textContent = Object.entries(counts)
    .map(([action, count]) => `${count} ${SIFTER_ACTION_LABELS[action] || action}`)
    .join(" · ");
  toolbar.appendChild(summary);

  const buttons = [
    ["Select all suggested", () => setSifterCheckboxes(() => true)],
    ["Select none", () => setSifterCheckboxes(() => false)],
    ["Select 80%+ confidence", () => {
      const ticked = setSifterCheckboxes((confidence) => confidence >= 80);
      if (!ticked) setSifterApplyStatus("No suggestions reach 80% confidence.");
    }],
  ];
  for (const [label, handler] of buttons) {
    const button = document.createElement("button");
    button.type = "button";
    button.textContent = label;
    button.addEventListener("click", handler);
    toolbar.appendChild(button);
  }
  return toolbar;
}

function renderSifterSuggestions() {
  if (!sifterSuggestionsElement) {
    return;
  }

  sifterSuggestionsElement.textContent = "";
  const suggestions = sifterState.suggestions;
  if (suggestions.length === 0) {
    return;
  }

  sifterSuggestionsElement.appendChild(buildSifterToolbar(suggestions));

  const table = document.createElement("table");
  const headerRow = document.createElement("tr");
  for (const label of ["Apply", "Track", "Action", "Target", "Confidence", "Reasons"]) {
    const cell = document.createElement("th");
    cell.textContent = label;
    headerRow.appendChild(cell);
  }
  table.appendChild(headerRow);

  const reviewOrder = [...suggestions].sort(
    (a, b) =>
      (b.action === "copy_to_playlist") - (a.action === "copy_to_playlist") ||
      (a.targetPlaylistName || "").localeCompare(b.targetPlaylistName || "") ||
      b.confidence - a.confidence,
  );
  for (const suggestion of reviewOrder) {
    const row = document.createElement("tr");

    const checkboxCell = document.createElement("td");
    let rowCheckbox = null;
    if (isSelectableSuggestion(suggestion)) {
      const checkbox = document.createElement("input");
      rowCheckbox = checkbox;
      checkbox.type = "checkbox";
      // Mixed playlist: copies start ticked. Not-mixed (does-not-belong) review: nothing does.
      checkbox.checked = sifterState.sortOnly && suggestion.action === "copy_to_playlist";
      checkbox.dataset.trackUri = suggestion.trackUri;
      checkbox.dataset.role = "sifter-copy";
      checkboxCell.appendChild(checkbox);
    }
    row.appendChild(checkboxCell);

    const trackCell = document.createElement("td");
    const artistNames = Array.isArray(suggestion.artistNames) ? suggestion.artistNames.join(", ") : "";
    trackCell.textContent = artistNames ? `${suggestion.trackName} - ${artistNames}` : suggestion.trackName;
    row.appendChild(trackCell);

    const actionCell = document.createElement("td");
    actionCell.textContent = SIFTER_ACTION_LABELS[suggestion.action] || suggestion.action;
    row.appendChild(actionCell);

    const targetCell = document.createElement("td");
    const alternatives = Array.isArray(suggestion.alternatives) ? suggestion.alternatives : [];
    if (isSelectableSuggestion(suggestion)) {
      // Let the user send the track to a runner-up playlist instead of the top pick.
      const targetSelect = document.createElement("select");
      targetSelect.dataset.trackUri = suggestion.trackUri;
      targetSelect.dataset.role = "sifter-target";
      targetSelect.setAttribute("aria-label", `Target playlist for ${suggestion.trackName}`);
      const isNewGroup = suggestion.action === "create_new_playlist";
      if (isNewGroup) {
        // The new playlist is created from its own box below, so this row has nothing to copy yet.
        const option = document.createElement("option");
        option.value = "";
        option.textContent = `New playlist: ${suggestion.targetPlaylistName} (tick below)`;
        option.selected = true;
        targetSelect.appendChild(option);
        rowCheckbox.disabled = true;
        // Unticked means "stay for the new playlist": the picker must not keep showing an existing one.
        rowCheckbox.clearNewPlaylistTarget = () => {
          targetSelect.value = "";
          rowCheckbox.disabled = true;
        };
        rowCheckbox.addEventListener("change", () => {
          if (!rowCheckbox.checked) rowCheckbox.clearNewPlaylistTarget();
        });
      }
      for (const alternative of alternatives) {
        const option = document.createElement("option");
        option.value = alternative.playlistId;
        option.textContent = `${alternative.playlistName} (${Math.round(alternative.fit * 100)}%)`;
        option.selected = !isNewGroup && alternative.playlistId === suggestion.targetPlaylistId;
        // No target yet: the first (best) option stays selected.
        targetSelect.appendChild(option);
      }
      // Picking a destination means "copy it there": no second tap on the tick box.
      targetSelect.addEventListener("change", () => {
        rowCheckbox.disabled = !targetSelect.value;
        rowCheckbox.checked = Boolean(targetSelect.value);
      });
      targetCell.appendChild(targetSelect);
    } else {
      targetCell.textContent = suggestion.targetPlaylistName || "";
    }
    row.appendChild(targetCell);

    const confidenceCell = document.createElement("td");
    confidenceCell.textContent = String(suggestion.confidence);
    row.appendChild(confidenceCell);

    const reasonsCell = document.createElement("td");
    reasonsCell.textContent = [
      ...(Array.isArray(suggestion.reasons) ? suggestion.reasons : []),
      ...(String(suggestion.trackUri || "").startsWith("spotify:local:") ? ["Local file: Spotify cannot add it, so it cannot be copied."] : []),
    ].join(" ");
    row.appendChild(reasonsCell);

    table.appendChild(row);
  }

  sifterSuggestionsElement.appendChild(table);
}

function renderSifterNewPlaylists() {
  if (!sifterNewPlaylistsElement) {
    return;
  }

  sifterNewPlaylistsElement.textContent = "";
  const newPlaylists = sifterState.newPlaylistSuggestions;
  if (newPlaylists.length === 0) {
    return;
  }

  const heading = document.createElement("p");
  heading.textContent = "Suggested new playlists:";
  sifterNewPlaylistsElement.appendChild(heading);

  const list = document.createElement("ul");
  newPlaylists.forEach((newPlaylist, index) => {
    const item = document.createElement("li");
    const label = document.createElement("label");
    const checkbox = document.createElement("input");
    checkbox.type = "checkbox";
    checkbox.checked = false; // creating playlists is opt-in
    checkbox.dataset.newPlaylistIndex = String(index);
    checkbox.dataset.role = "sifter-new-playlist";
    label.appendChild(checkbox);
    const trackCount = Array.isArray(newPlaylist.trackUris) ? newPlaylist.trackUris.length : 0;
    label.appendChild(
      document.createTextNode(
        ` Create "${newPlaylist.suggestedName}" with ${trackCount} tracks. ${newPlaylist.reason || ""}`,
      ),
    );
    item.appendChild(label);
    list.appendChild(item);
  });
  sifterNewPlaylistsElement.appendChild(list);
}

async function analyzeSelectedPlaylist() {
  if (!isPlaylistSelected()) {
    setSifterStatus("Select a playlist first.");
    return;
  }

  const runId = Symbol();
  sifterState.pendingPreview = runId;
  const isCurrent = () => sifterState.pendingPreview === runId;
  setSifterBusy(true);
  setSifterStatus(`Analyzing ${getSelectedPlaylistName()}...`);
  try {
    const analysis = await apiGetPlaylistAnalysis(playlistItemsState.selectedPlaylistId);
    if (!isCurrent()) return;
    renderSifterAnalysis(analysis);
    setSifterStatus("");
  } catch (error) {
    if (!isCurrent()) return;
    setSifterStatus(
      error && typeof error.message === "string" && error.message ? error.message : "Analysis failed.",
    );
  } finally {
    if (isCurrent()) {
      sifterState.pendingPreview = null;
      setSifterBusy(false);
    }
  }
}

async function previewSiftSuggestions() {
  if (!isPlaylistSelected()) {
    setSifterStatus("Select a playlist first.");
    return;
  }

  const sourcePlaylistId = playlistItemsState.selectedPlaylistId;
  const previewId = Symbol();
  sifterState.pendingPreview = previewId;
  const isCurrent = () => sifterState.pendingPreview === previewId &&
    playlistItemsState.selectedPlaylistId === sourcePlaylistId;
  setSifterBusy(true);
  setSifterStatus(`Building sift suggestions for ${getSelectedPlaylistName()}... This can take a moment.`);
  setSifterApplyStatus("");
  hideElement(sifterApplyButton);
  if (sifterProgressElement) {
    sifterProgressElement.value = 0;
    showElement(sifterProgressElement);
  }
  try {
    const sortOnly = Boolean(document.getElementById("sifter-sort-only")?.checked);
    const preview = await apiSiftPreviewStream(sourcePlaylistId, (event) => {
      if (!isCurrent()) return;
      if (sifterProgressElement) {
        sifterProgressElement.value = event.percent;
      }
      setSifterStatus(`${event.message}... (${event.percent}%)`);
    }, {
      excludedPlaylistIds: [...sifterState.excludedPlaylistIds],
      sortOnly,
    });
    if (!isCurrent()) return;
    sifterState.sourcePlaylistId = sourcePlaylistId;
    sifterState.sortOnly = sortOnly;
    sifterState.suggestions = Array.isArray(preview.suggestions) ? preview.suggestions : [];
    sifterState.newPlaylistSuggestions = Array.isArray(preview.newPlaylistSuggestions)
      ? preview.newPlaylistSuggestions
      : [];
    renderSifterSuggestions();
    renderSifterNewPlaylists();

    const hasSelectable =
      sifterState.suggestions.some((suggestion) => isSelectableSuggestion(suggestion)) ||
      sifterState.newPlaylistSuggestions.length > 0;
    if (hasSelectable) {
      showElement(sifterApplyButton);
    } else {
      hideElement(sifterApplyButton);
    }
    setSifterStatus(
      sifterState.suggestions.length === 0
        ? "No tracks to sift in this playlist."
        : `Loaded ${sifterState.suggestions.length} suggestions. Review and apply below.` +
          siftCoverageNote(preview.comparison),
    );
    if (sifterState.suggestions.length > 0) {
      const reduceMotion = globalThis.matchMedia?.("(prefers-reduced-motion: reduce)")?.matches;
      // The status line sits just above the results and names the playlists that were left out.
      sifterStatusElement?.scrollIntoView({ behavior: reduceMotion ? "auto" : "smooth", block: "start" });
    }
  } catch (error) {
    if (!isCurrent()) return;
    setSifterStatus(
      error && typeof error.message === "string" && error.message ? error.message : "Sift preview failed.",
    );
  } finally {
    // After a reset the controls are already free and may belong to a newer run.
    if (sifterState.pendingPreview === previewId) {
      sifterState.pendingPreview = null;
      hideElement(sifterProgressElement);
      setSifterBusy(false);
    }
  }
}

function collectSifterApplyPayload() {
  const copies = [];
  const suggestionsByUri = new Map(
    sifterState.suggestions.map((suggestion) => [suggestion.trackUri, suggestion]),
  );
  const copyCheckboxes = sifterSuggestionsElement
    ? sifterSuggestionsElement.querySelectorAll('input[data-role="sifter-copy"]:checked')
    : [];
  for (const checkbox of copyCheckboxes) {
    const suggestion = suggestionsByUri.get(checkbox.dataset.trackUri);
    if (suggestion) {
      const targetSelect = Array.from(
        sifterSuggestionsElement.querySelectorAll('select[data-role="sifter-target"]'),
      ).find((select) => select.dataset.trackUri === suggestion.trackUri);
      copies.push({
        trackUri: suggestion.trackUri,
        targetPlaylistId: targetSelect ? targetSelect.value : suggestion.targetPlaylistId,
      });
    }
  }

  // A track sent to an existing playlist by hand leaves its suggested new playlist.
  const copiedUris = new Set(copies.map((copy) => copy.trackUri));
  const newPlaylists = [];
  const newPlaylistCheckboxes = sifterNewPlaylistsElement
    ? sifterNewPlaylistsElement.querySelectorAll('input[data-role="sifter-new-playlist"]:checked')
    : [];
  const usedFailedIds = new Set();
  for (const checkbox of newPlaylistCheckboxes) {
    const suggestion = sifterState.newPlaylistSuggestions[toInteger(checkbox.dataset.newPlaylistIndex, -1)];
    const trackUris = suggestion ? suggestion.trackUris.filter((uri) => !copiedUris.has(uri)) : [];
    if (trackUris.length > 0) {
      // Same-name suggestions share a stored id; the server rejects a shared id, and remembers the playlist itself.
      const failedId = sifterState.failedNewPlaylistIds?.get(suggestion.suggestedName);
      const existingPlaylistId =
        failedId && failedId !== sifterState.sourcePlaylistId && !usedFailedIds.has(failedId) ? failedId : undefined;
      if (existingPlaylistId) usedFailedIds.add(existingPlaylistId);
      newPlaylists.push({
        name: suggestion.suggestedName,
        trackUris,
        public: false,
        // A first try that failed left this playlist behind: fill it, do not make another.
        existingPlaylistId,
      });
    }
  }

  return {
    sourcePlaylistId: sifterState.sourcePlaylistId,
    copies,
    newPlaylists,
    excludedPlaylistIds: [...sifterState.excludedPlaylistIds],
  };
}

async function applySifterSuggestions() {
  const payload = collectSifterApplyPayload();
  // A playlist can be excluded after the preview or while it is loading.
  if (payload.copies.some(({ targetPlaylistId }) => sifterState.excludedPlaylistIds.has(targetPlaylistId))) {
    setSifterApplyStatus("A selected destination is now excluded. Change the destination or run Sift again.");
    return;
  }
  if (payload.copies.length === 0 && payload.newPlaylists.length === 0) {
    setSifterApplyStatus("Nothing selected to apply.");
    return;
  }

  setSifterBusy(true);
  setSifterApplyStatus("Applying suggestions...");
  try {
    const result = await apiSiftApply(payload);
    const created = Array.isArray(result.createdPlaylists) ? result.createdPlaylists : [];
    // Tracks put into new playlists count as copied, even when the playlist was only partly filled.
    const copiedCount = [...(Array.isArray(result.copied) ? result.copied : []), ...created].reduce(
      (sum, entry) => sum + toInteger(entry.addedTrackCount, 0),
      0,
    );
    const createdCount = created.length;
    const errored = new Set((Array.isArray(result.errors) ? result.errors : []).map((e) => e.name));
    sifterState.failedNewPlaylistIds ??= new Map(); // kept across Sift runs so a retry reuses it
    for (const entry of created) {
      if (errored.has(entry.name)) sifterState.failedNewPlaylistIds.set(entry.name, entry.playlistId);
      else sifterState.failedNewPlaylistIds.delete(entry.name);
    }
    const errorCount = Array.isArray(result.errors) ? result.errors.length : 0;
    const plural = (count, word) => `${count} ${word}${count === 1 ? "" : "s"}`;
    const parts = [`Copied ${plural(copiedCount, "track")}.`];
    if (createdCount > 0) {
      allPlaylistsCache = null;
      // The list on screen, loading or not, lacks the new playlist; load it again.
      void searchPlaylists();
      parts.push(`Created ${plural(createdCount, "new playlist")}.`);
    }
    if (errorCount > 0) {
      const firstError = result.errors[0];
      const firstMessage = firstError && firstError.message ? String(firstError.message).replace(/\.$/, "") : "unknown";
      parts.push(`${plural(errorCount, "error")} (first: ${firstMessage}).`);
    }
    // A notice (local files left out) is not a failure: the playlist was filled, so it is not retried.
    for (const notice of Array.isArray(result.notices) ? result.notices : []) {
      if (notice && notice.message) parts.push(String(notice.message));
    }
    if (result.signedOut) {
      // Say where the tracks went. The refused batch was not copied, but an earlier error may have been.
      const names = new Map();
      for (const s of sifterState.suggestions || []) {
        for (const alt of s.alternatives || []) names.set(alt.playlistId, alt.playlistName);
        names.set(s.targetPlaylistId, s.targetPlaylistName);
      }
      const where = [
        ...(Array.isArray(result.copied) ? result.copied : []).map((entry) => ({
          name: names.get(entry.targetPlaylistId) || "a playlist",
          count: entry.addedTrackCount,
        })),
        ...created.map((entry) => ({ name: entry.name, count: entry.addedTrackCount })),
      ].map(({ name, count }) => `${name} (${toInteger(count, 0)})`);
      parts.length = 0;
      const nothing = copiedCount === 0 && created.length === 0 && errorCount <= 1;
      parts.push(
        nothing ? "Your Spotify sign-in ended. Nothing was copied." : `Your Spotify sign-in ended. Copied ${plural(copiedCount, "track")}${where.length ? ` to ${where.join(", ")}` : ""}. ${
          errorCount > 1
            ? "Other errors came first, so some of the rest may have been added too. Check your playlists."
            : "The rest were not copied."
        }`,
        "Sign in again, then run Sift again. It skips tracks a playlist already has.",
      );
      // Offer Connect without renderDisconnectedStep, which would hide this message and the results.
      statusElement.textContent = "Spotify sign-in ended.";
      showElement(disconnectedStepElement);
    }
    setSifterApplyStatus(parts.join(" "));
    hideElement(sifterApplyButton); // a second click would add every track again
  } catch (error) {
    // The server may have created a playlist before the reply was lost.
    if (payload.newPlaylists.length > 0) {
      allPlaylistsCache = null;
      void searchPlaylists();
    }
    const reason = error && typeof error.message === "string" && error.message ? error.message : "Apply failed.";
    // 400 and 422 are refused before the server writes anything. 409 means another run may be copying now.
    const refused = error && [400, 422].includes(error.status);
    setSifterApplyStatus(
      refused ? `${reason} Nothing was copied.` : `${reason} Some tracks may already be copied. Check your playlists before running Sift again.`,
    );
    hideElement(sifterApplyButton); // a retry could add the same tracks twice
  } finally {
    setSifterBusy(false);
  }
}

// Results belong to the mode they were made in: drop them like a source change does.
document.getElementById("sifter-sort-only")?.addEventListener("change", () => {
  if (!sifterState.pendingPreview && !sifterState.sourcePlaylistId) return;
  // Keep the result of an apply, which may warn that tracks were already copied.
  const applyStatus = sifterApplyStatusElement?.textContent || "";
  resetSifterState();
  setSifterApplyStatus(applyStatus);
  setSifterStatus("Mode changed. Run Sift again.");
});
if (sifterAnalyzeButton) {
  sifterAnalyzeButton.addEventListener("click", () => {
    void analyzeSelectedPlaylist();
  });
}
if (sifterPreviewButton) {
  sifterPreviewButton.addEventListener("click", () => {
    void previewSiftSuggestions();
  });
}
if (sifterApplyButton) {
  sifterApplyButton.addEventListener("click", () => {
    void applySifterSuggestions();
  });
}

window.apiMe = apiMe;
window.apiGetMyPlaylists = apiGetMyPlaylists;
window.apiGetPlaylistItems = apiGetPlaylistItems;
window.apiCreateMyPlaylist = apiCreateMyPlaylist;
window.apiSearchTracks = apiSearchTracks;
window.apiAddTrackToPlaylist = apiAddTrackToPlaylist;
window.apiSaveToLibrary = apiSaveToLibrary;
window.apiRemoveFromLibrary = apiRemoveFromLibrary;
window.apiGetPlaylistAnalysis = apiGetPlaylistAnalysis;
window.apiSiftPreview = apiSiftPreview;
window.apiSiftApply = apiSiftApply;

void initializeApp();

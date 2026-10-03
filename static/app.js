const AUTH_TOKEN_KEY = "legalllms_token";
// sessionStorage flag set when a 401 ends the session, so the login screen can say why once.
const SESSION_EXPIRED_KEY = "legalllms_session_expired";
// sessionStorage timestamp of the last session-ending reload (see endSession's loop guard).
const SESSION_RELOAD_AT_KEY = "legalllms_session_reload_at";
const MIN_MS_BETWEEN_SESSION_RELOADS = 5000;

const HEALTH_TIMEOUT_MS = 10000;
const READING_MESSAGE = "Reading the contract...";
const OFFLINE_MESSAGE = "You're offline. Check your connection.";
const NETWORK_MESSAGE = "Couldn't reach the server. Please try again in a moment.";
const TIMEOUT_MESSAGE = "The server took too long to answer. Please try again.";
const BAD_RESPONSE_MESSAGE = "The server sent an unexpected response. Please try again.";
const CHAT_TIMEOUT_MESSAGE = "This is taking longer than expected. Please try again, or ask a narrower question.";
const INCOMPLETE_MESSAGE = "This answer may be incomplete. Try a narrower question.";
// Used only if an at_capacity response somehow arrives without Retry-After.
const FALLBACK_CAPACITY_WAIT_SECONDS = 60;
// Chat failures that a plain resend can fix get a Retry button.
const RETRYABLE_CHAT_CODES = new Set(["busy", "unavailable", "sample_unavailable", "embedder_unavailable", "timeout", "offline", "network"]);
// Chat failures that read as "Error: ..."; the rest are expected, explainable conditions.
const ERROR_CHAT_CODES = new Set(["error", "server_error", "bad_response"]);

// Shown when a response has no usable `detail` (a proxy's HTML error page, an empty body).
const STATUS_MESSAGES = {
  400: "That request wasn't valid.",
  403: "You don't have access to that.",
  404: "That wasn't found.",
  408: "The server took too long to respond. Please try again.",
  413: "That file is too large to upload.",
  422: "That request wasn't valid.",
  429: "Too many requests. Please wait a moment and try again.",
  502: "The server is temporarily unavailable. Please try again in a moment.",
  503: "The server is temporarily unavailable. Please try again in a moment.",
  504: "The server took too long to respond. Please try again.",
};

document.addEventListener("DOMContentLoaded", () => {
  const backendBanner = document.getElementById("backendBanner");
  const authScreen = document.getElementById("authScreen");
  const appLayout = document.getElementById("appLayout");
  const authForm = document.getElementById("authForm");
  const authEmail = document.getElementById("authEmail");
  const authPassword = document.getElementById("authPassword");
  const authSubmitBtn = document.getElementById("authSubmitBtn");
  const authError = document.getElementById("authError");
  const authTitle = document.getElementById("authTitle");
  const authToggleText = document.getElementById("authToggleText");
  const authToggleBtn = document.getElementById("authToggleBtn");
  const logoutBtn = document.getElementById("logoutBtn");

  let authMode = "login"; // "login" | "signup"
  let authToken = localStorage.getItem(AUTH_TOKEN_KEY);

  const sidebar = document.getElementById("sidebar");
  const documentList = document.getElementById("documentList");
  const totalChunkBadge = document.getElementById("totalChunkBadge");
  const sampleNotice = document.getElementById("sampleNotice");
  const chatNotice = document.getElementById("chatNotice");
  const dropzone = document.getElementById("dropzone");
  const fileInput = document.getElementById("fileInput");
  const uploadLabel = document.getElementById("uploadLabel");
  const uploadMessage = document.getElementById("uploadMessage");
  const statusText = document.getElementById("statusText");
  const chatForm = document.getElementById("chatForm");
  const questionInput = document.getElementById("questionInput");
  const sendBtn = document.getElementById("sendBtn");
  const messagesViewport = document.getElementById("messagesViewport");
  const welcomeCard = document.getElementById("welcomeCard");
  const trySampleBtn = document.getElementById("trySampleBtn");
  const sampleMessage = document.getElementById("sampleMessage");
  const messagesList = document.getElementById("messagesList");
  const newChatBtn = document.getElementById("newChatBtn");
  const citationModal = document.getElementById("citationModal");
  const closeModalBtn = document.getElementById("closeModalBtn");
  const modalChunkId = document.getElementById("modalChunkId");
  const modalSectionTitle = document.getElementById("modalSectionTitle");
  const modalSourceDoc = document.getElementById("modalSourceDoc");
  const modalChunkNav = document.getElementById("modalChunkNav");
  const modalDocViewport = document.getElementById("modalDocViewport");
  const docSearchInput = document.getElementById("docSearchInput");
  const modalChunkCount = document.getElementById("modalChunkCount");
  const menuToggleBtn = document.getElementById("menuToggleBtn");
  const sidebarBackdrop = document.getElementById("sidebarBackdrop");

  let isProcessing = false;
  let isUploading = false;
  let currentIsPdf = false;
  let pdfTextLayers = [];
  // Server-side limits from /api/config. Until they arrive (or if they can't), chat
  // requests run without a client timeout rather than a guessed one.
  let clientConfig = null;
  let clientConfigReady = Promise.resolve();
  // at_capacity: no sending until this time (ms). daily_budget: no sending until reload.
  let sendCooldownUntil = 0;
  let sendCooldownTimer = null;
  let budgetLocked = false;

  if (window.pdfjsLib) {
    pdfjsLib.GlobalWorkerOptions.workerSrc =
      "/static/vendor/pdfjs/pdf.worker.min.js"; // same origin: a real worker, no blob: wrapper
  }

  // --- Requests ---

  // Wraps fetch() with the bearer token.
  //
  // On a 401 (missing/expired session) it calls endSession() and returns a promise
  // that NEVER settles. Why: the page is about to reload to the login screen, and a
  // rejected promise would let the caller render an error bubble, alert() or retry
  // into that dying page (or into the next user's session, if the reload is
  // skipped). The price: on a 401 the caller's then/catch AND finally blocks never
  // run. So callers must not rely on `finally` to reset UI state for the 401 case;
  // anything that must be reset then belongs in wipeWorkspace(), which endSession()
  // runs when it can't reload.
  async function authFetch(url, options = {}) {
    const headers = { ...(options.headers || {}), Authorization: `Bearer ${authToken}` };
    const res = await fetch(url, { ...options, headers });
    if (res.status === 401) {
      endSession({ expired: true });
      return new Promise(() => {});
    }
    return res;
  }

  // Every request goes through api(). It never throws: whatever comes back (our JSON,
  // a proxy's HTML error page, an empty body, a timeout, no network at all) becomes
  // { ok, status, data, code, message, retryAfter }, where `message` is always a
  // sentence a user can read. `auth: false` skips the token (login, signup, health).
  async function api(url, { auth = true, timeoutMs = 0, ...options } = {}) {
    const controller = timeoutMs > 0 ? new AbortController() : null;
    const timer = controller ? setTimeout(() => controller.abort(), timeoutMs) : null;
    const init = controller ? { ...options, signal: controller.signal } : options;
    let res;
    try {
      res = await (auth ? authFetch(url, init) : fetch(url, init));
    } catch (err) {
      if (err && err.name === "AbortError") return failure(0, "timeout", TIMEOUT_MESSAGE);
      return navigator.onLine === false
        ? failure(0, "offline", OFFLINE_MESSAGE)
        : failure(0, "network", NETWORK_MESSAGE);
    } finally {
      clearTimeout(timer);
    }

    const data = await readJson(res);
    const retryAfter = Number(res.headers.get("Retry-After")) || 0;
    if (res.ok) {
      if (data === null) return failure(res.status, "bad_response", BAD_RESPONSE_MESSAGE);
      return { ok: true, status: res.status, data, code: data.code || null, message: "", retryAfter };
    }
    const detail = data && typeof data.detail === "string" ? data.detail : "";
    const code = (data && typeof data.code === "string" && data.code) || codeForStatus(res.status);
    return { ok: false, status: res.status, data, code, message: detail || messageForStatus(res.status), retryAfter };
  }

  // The only place a response body is parsed; a body that isn't JSON comes back as null.
  async function readJson(res) {
    try {
      return await res.json();
    } catch (err) {
      return null;
    }
  }

  function failure(status, code, message) {
    return { ok: false, status, data: null, code, message, retryAfter: 0 };
  }

  function codeForStatus(status) {
    if (status === 413) return "too_large";
    if (status === 429) return "rate_limited";
    return status >= 500 ? "server_error" : "error";
  }

  function messageForStatus(status) {
    if (STATUS_MESSAGES[status]) return STATUS_MESSAGES[status];
    return status >= 500
      ? "Something went wrong on our side. Please try again."
      : `Something went wrong (HTTP ${status}). Please try again.`;
  }

  // --- Startup: is the backend there? ---

  // The page has to come from the backend itself. Opened as a file, or from another
  // server (e.g. VS Code Live Server), /api/health is missing or isn't our JSON: show
  // the banner and never the login form.
  async function backendIsRunning() {
    if (location.protocol === "file:") return false;
    const res = await api("/api/health", { auth: false, timeoutMs: HEALTH_TIMEOUT_MS, cache: "no-store" });
    // 503 "unhealthy" is still our backend answering, so it counts as running.
    return Boolean(res.data) && typeof res.data.status === "string";
  }

  async function startApp() {
    backendBanner.classList.add("checking"); // app.js decides now, not the CSS fallback
    if (!(await backendIsRunning())) {
      backendBanner.classList.remove("checking");
      backendBanner.classList.add("show");
      return;
    }
    backendBanner.hidden = true;
    if (authToken) {
      showApp();
    } else {
      setAuthMode("login");
      showAuthScreen();
      showSessionExpiredNoticeOnce();
    }
  }

  // --- Auth Gate ---

  function showApp() {
    authScreen.hidden = true;
    appLayout.hidden = false;
    clientConfigReady = loadClientConfig();
    initDocuments();
    questionInput.focus();
  }

  function showAuthScreen() {
    appLayout.hidden = true;
    renderAuthMode();
    authScreen.hidden = false;
  }

  async function loadClientConfig() {
    const res = await api("/api/config");
    clientConfig = res.ok ? res.data : null;
  }

  const SESSION_EXPIRED_MESSAGE = "Your session expired. Please log in again.";
  const TOKEN_NOT_CLEARED_MESSAGE =
    "We couldn't clear your session from this browser. Close this tab before anyone else uses it.";

  // Logout and every 401 end the session the same way: drop the token and reload,
  // so nothing from the previous user (messages, the inspector's text or PDF
  // canvas, pdfTextLayers, the sample notice) survives into the next login.
  // It does NOT reload when that can't help or could loop: if the token is still
  // there after clearing it, or if this tab already reloaded for this in the last
  // 5 seconds. Then it wipes the workspace in place and shows the login screen.
  function endSession({ expired }) {
    authToken = null;
    let tokenCleared = false;
    try {
      localStorage.removeItem(AUTH_TOKEN_KEY);
      tokenCleared = localStorage.getItem(AUTH_TOKEN_KEY) === null;
    } catch (err) {
      tokenCleared = false;
    }

    if (tokenCleared && claimSessionReload()) {
      if (expired) {
        try {
          sessionStorage.setItem(SESSION_EXPIRED_KEY, "1");
        } catch (err) {
          // The notice is optional.
        }
      }
      location.reload();
      return;
    }

    wipeWorkspace();
    setAuthMode("login");
    showAuthScreen();
    if (!tokenCleared) showAuthMessage(TOKEN_NOT_CLEARED_MESSAGE);
    else if (expired) showAuthMessage(SESSION_EXPIRED_MESSAGE);
  }

  // At most one session-ending reload per 5 s, tracked in sessionStorage so it
  // survives the reload. If sessionStorage is unusable, don't risk a loop.
  function claimSessionReload() {
    try {
      const last = Number(sessionStorage.getItem(SESSION_RELOAD_AT_KEY)) || 0;
      const now = Date.now();
      if (now - last < MIN_MS_BETWEEN_SESSION_RELOADS) return false;
      sessionStorage.setItem(SESSION_RELOAD_AT_KEY, String(now));
      return true;
    } catch (err) {
      return false;
    }
  }

  // endSession()'s no-reload fallback: remove everything the previous user could
  // have left on screen or in memory, and reset in-flight UI state (authFetch's
  // 401 promise never settles, so the callers' finally blocks won't do it).
  function wipeWorkspace() {
    messagesList.replaceChildren();
    welcomeCard.style.display = "flex";
    documentList.replaceChildren();
    totalChunkBadge.textContent = "0 Chunks";
    setSampleNotice(false);
    citationModal.classList.remove("active");
    modalChunkId.textContent = "";
    modalSectionTitle.textContent = "";
    modalSourceDoc.textContent = "";
    modalChunkNav.replaceChildren();
    modalDocViewport.replaceChildren();
    pdfTextLayers = [];
    questionInput.value = "";
    questionInput.disabled = false;
    clearInterval(sendCooldownTimer);
    sendCooldownTimer = null;
    sendCooldownUntil = 0;
    budgetLocked = false;
    showInlineMessage(chatNotice, "");
    setProcessing(false);
    setUploading(false);
    fileInput.value = "";
    showInlineMessage(uploadMessage, "");
    showInlineMessage(sampleMessage, "");
    trySampleBtn.disabled = false;
    clientConfig = null;
  }

  function showAuthMessage(text) {
    authError.textContent = text;
    authError.hidden = false;
  }

  // Shows "session expired" on the login screen once after a 401, then forgets it.
  function showSessionExpiredNoticeOnce() {
    let expired = false;
    try {
      expired = sessionStorage.getItem(SESSION_EXPIRED_KEY) === "1";
      sessionStorage.removeItem(SESSION_EXPIRED_KEY);
    } catch (err) {
      return;
    }
    if (expired) showAuthMessage(SESSION_EXPIRED_MESSAGE);
  }

  const authSubmitLabel = authSubmitBtn.querySelector(".btn-label");

  function setAuthMode(mode) {
    authMode = mode;
    authError.hidden = true;
    renderAuthMode();
  }

  // The card's title, button, toggle and autocomplete always follow `authMode`, and
  // showAuthScreen() re-renders them, so the card can't say one mode and be in another.
  function renderAuthMode() {
    const signup = authMode === "signup";
    authTitle.textContent = signup ? "Sign up" : "Log in";
    authSubmitLabel.textContent = signup ? "Sign up" : "Log in";
    authToggleText.textContent = signup ? "Already have an account?" : "Don't have an account?";
    authToggleBtn.textContent = signup ? "Log in" : "Sign up";
    authPassword.setAttribute("autocomplete", signup ? "new-password" : "current-password");
  }

  authToggleBtn.addEventListener("click", () => {
    setAuthMode(authMode === "login" ? "signup" : "login");
  });

  authForm.addEventListener("submit", async (e) => {
    e.preventDefault();
    authError.hidden = true;
    authSubmitBtn.disabled = true;
    authSubmitBtn.classList.add("loading");

    const endpoint = authMode === "signup" ? "/api/signup" : "/api/login";
    const res = await api(endpoint, {
      auth: false,
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ email: authEmail.value.trim(), password: authPassword.value }),
    });
    authSubmitBtn.disabled = false;
    authSubmitBtn.classList.remove("loading");

    if (!res.ok || typeof res.data.token !== "string") {
      showAuthMessage(res.message || BAD_RESPONSE_MESSAGE);
      return;
    }
    authToken = res.data.token;
    localStorage.setItem(AUTH_TOKEN_KEY, authToken);
    authForm.reset();
    // Back to login mode, so the card is right if the login screen shows again.
    setAuthMode("login");
    showApp();
  });

  logoutBtn.addEventListener("click", async () => {
    // Best effort: a failed /api/logout shouldn't block a client-side logout.
    await api("/api/logout", { method: "POST" });
    endSession({ expired: false });
  });

  // Mobile sidebar toggle: the sidebar is off-canvas below the 768px
  // breakpoint (see style.css), opened via the header hamburger button.
  function closeSidebar() {
    sidebar.classList.remove("open");
    sidebarBackdrop.classList.remove("open");
  }

  menuToggleBtn.addEventListener("click", () => {
    sidebar.classList.toggle("open");
    sidebarBackdrop.classList.toggle("open");
  });

  sidebarBackdrop.addEventListener("click", closeSidebar);

  // Auto-resize textarea
  function resizeQuestionInput() {
    questionInput.style.height = "auto";
    questionInput.style.height = `${Math.min(questionInput.scrollHeight, 160)}px`;
  }

  questionInput.addEventListener("input", resizeQuestionInput);

  // Enter sends the message, Shift+Enter inserts a newline
  questionInput.addEventListener("keydown", (e) => {
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      chatForm.requestSubmit();
    }
  });

  // Typing anywhere on the page (when no other control has focus) lands in
  // the chat input, so you never have to click into it first.
  const FOCUS_STEALING_TAGS = new Set(["INPUT", "TEXTAREA", "SELECT", "BUTTON"]);
  document.addEventListener("keydown", (e) => {
    if (appLayout.hidden) return;
    if (e.ctrlKey || e.metaKey || e.altKey || e.key.length !== 1) return;
    if (citationModal.classList.contains("active")) return;
    const active = document.activeElement;
    if (active && (FOCUS_STEALING_TAGS.has(active.tagName) || active.isContentEditable)) return;
    questionInput.focus();
  });

  // Suggestion Cards
  document.querySelectorAll(".suggestion-card").forEach((card) => {
    card.addEventListener("click", () => {
      const query = card.getAttribute("data-query");
      if (query && !isProcessing && !sendBlocked()) {
        questionInput.value = query;
        resizeQuestionInput();
        chatForm.requestSubmit();
      }
    });
  });

  // New Chat
  newChatBtn.addEventListener("click", () => {
    messagesList.innerHTML = "";
    welcomeCard.style.display = "flex";
    closeSidebar();
  });

  // Dropzone File Upload (one at a time: ignored while an upload is running)
  dropzone.addEventListener("click", () => {
    if (!isUploading) fileInput.click();
  });

  dropzone.addEventListener("dragover", (e) => {
    e.preventDefault();
    if (!isUploading) dropzone.classList.add("drag-over");
  });

  dropzone.addEventListener("dragleave", () => {
    dropzone.classList.remove("drag-over");
  });

  dropzone.addEventListener("drop", (e) => {
    e.preventDefault();
    dropzone.classList.remove("drag-over");
    if (e.dataTransfer.files && e.dataTransfer.files.length > 0) {
      handleFileUpload(e.dataTransfer.files[0]);
    }
  });

  fileInput.addEventListener("change", (e) => {
    if (e.target.files && e.target.files.length > 0) {
      handleFileUpload(e.target.files[0]);
    }
  });

  // Modal Close
  closeModalBtn.addEventListener("click", () => {
    citationModal.classList.remove("active");
  });

  citationModal.addEventListener("click", (e) => {
    if (e.target === citationModal) {
      citationModal.classList.remove("active");
    }
  });

  docSearchInput.addEventListener("input", () => {
    const term = docSearchInput.value.trim().toLowerCase();
    modalChunkNav.querySelectorAll(".nav-chunk-item").forEach((item) => {
      const matches = !term || item.textContent.toLowerCase().includes(term);
      item.style.display = matches ? "" : "none";
    });
  });

  // Chat Form Submit
  chatForm.addEventListener("submit", (e) => {
    e.preventDefault();
    const question = questionInput.value.trim();
    if (!question || isProcessing || sendBlocked()) return;

    welcomeCard.style.display = "none";
    closeSidebar();
    appendUserMessage(question);
    runChat(question, appendBotSkeleton());
  });

  // --- Functions ---

  // Sends `question` and renders the outcome into `botRow` (Retry reuses the row).
  // The question stays in the input until the request succeeds, so a failure never
  // loses it.
  async function runChat(question, botRow) {
    setProcessing(true);
    await clientConfigReady;
    const res = await api("/api/chat", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      // The server chooses the provider and model (routing policy); the client sends neither.
      body: JSON.stringify({ question, top_k: 5 }),
      // A little longer than the server can take (it computes this from its own config).
      timeoutMs: clientConfig ? clientConfig.chat_timeout_seconds * 1000 : 0,
    });
    setProcessing(false);

    if (res.ok) {
      updateBotMessage(botRow, res.data);
      // Only if it's still the question that was sent: the user may have typed the next one.
      if (questionInput.value.trim() === question) {
        questionInput.value = "";
        resizeQuestionInput();
      }
    } else {
      renderChatError(botRow, question, res);
    }
    if (!questionInput.disabled) questionInput.focus();
  }

  async function initDocuments() {
    const res = await api("/api/documents");
    if (!res.ok) {
      renderDocumentListMessage(`Could not load your contracts. ${res.message}`);
      return;
    }
    renderDocumentList(res.data.documents, res.data.total_chunks);
    setSampleNotice(res.data.sample_only);
  }

  // The server says whether this user's questions currently go to free third-party
  // providers (i.e. only the bundled sample is indexed). Show the "don't enter
  // confidential information" notice above the chat input exactly then.
  function setSampleNotice(sampleOnly) {
    sampleNotice.hidden = !sampleOnly;
  }

  // Sets (or, with empty text, hides) one of the inline status lines that replaced alert().
  function showInlineMessage(element, text, kind = "") {
    element.textContent = text;
    element.classList.toggle("error", kind === "error");
    element.classList.toggle("success", kind === "success");
    element.hidden = !text;
  }

  function renderDocumentListMessage(text) {
    const message = document.createElement("div");
    message.className = "doc-skeleton";
    message.textContent = text;
    documentList.replaceChildren(message);
  }

  function renderDocumentList(docs, totalChunks) {
    totalChunkBadge.textContent = `${totalChunks} Chunks`;
    if (!docs || docs.length === 0) {
      documentList.innerHTML = `<div class="doc-skeleton">No contracts uploaded yet</div>`;
      return;
    }

    documentList.innerHTML = "";
    docs.forEach((doc) => {
      const item = document.createElement("div");
      item.className = "doc-item clickable";
      item.title = `View ${doc.source}`;

      const main = document.createElement("div");
      main.className = "doc-item-main";

      const icon = document.createElement("span");
      icon.className = "doc-file-icon";
      icon.innerHTML =
        '<svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2">' +
        '<path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z"></path>' +
        '<polyline points="14 2 14 8 20 8"></polyline></svg>';

      const name = document.createElement("span");
      name.className = "doc-name";
      name.title = doc.source;
      name.textContent = doc.source;

      main.append(icon, name);

      const count = document.createElement("span");
      count.className = "doc-count";
      count.textContent = `${doc.chunk_count} chunks`;

      item.append(main, count);
      item.addEventListener("click", () => openDocumentInspector(doc.source));
      documentList.appendChild(item);
    });
  }

  // Shared by handleFileUpload and handleTrySample — both endpoints return
  // the same {filename, indexed_chunks, documents, sample_only} shape on success.
  function applyUploadResult(data) {
    renderDocumentList(data.documents, data.documents.reduce((acc, d) => acc + d.chunk_count, 0));
    setSampleNotice(data.sample_only);
    statusText.textContent = `Added ${data.filename}`;
  }

  function setUploading(uploading, label = "") {
    isUploading = uploading;
    dropzone.classList.toggle("busy", uploading);
    dropzone.setAttribute("aria-busy", String(uploading));
    uploadLabel.textContent = uploading ? label : "Upload Contract";
  }

  async function handleFileUpload(file) {
    if (isUploading) {
      fileInput.value = "";
      return;
    }
    setUploading(true, `Uploading ${file.name}...`);
    showInlineMessage(uploadMessage, "");
    statusText.textContent = `Uploading ${file.name}...`;
    const formData = new FormData();
    formData.append("file", file);

    const res = await api("/api/upload", { method: "POST", body: formData });
    // Reset so choosing the same file again fires `change` (after an edit, or a failure).
    fileInput.value = "";
    setUploading(false);
    if (res.ok) {
      applyUploadResult(res.data);
      showInlineMessage(uploadMessage, `Added ${res.data.filename}.`, "success");
    } else {
      showInlineMessage(uploadMessage, `Couldn't add ${file.name}. ${res.message}`, "error");
      statusText.textContent = "Upload failed";
    }
  }

  async function handleTrySample() {
    trySampleBtn.disabled = true;
    showInlineMessage(sampleMessage, "");
    statusText.textContent = "Loading sample contract...";

    const res = await api("/api/sample-contract", { method: "POST" });
    trySampleBtn.disabled = false;
    if (res.ok) {
      applyUploadResult(res.data);
      showInlineMessage(sampleMessage, "Sample contract loaded. Ask a question below.", "success");
    } else {
      showInlineMessage(sampleMessage, `Couldn't load the sample contract. ${res.message}`, "error");
      statusText.textContent = "Sample contract failed to load";
    }
  }

  trySampleBtn.addEventListener("click", handleTrySample);

  function setProcessing(processing) {
    isProcessing = processing;
    statusText.textContent = processing ? READING_MESSAGE : "System Ready";
    updateSendButton();
  }

  function sendBlocked() {
    return budgetLocked || sendCooldownUntil > Date.now();
  }

  function updateSendButton() {
    sendBtn.disabled = isProcessing || sendBlocked();
  }

  // at_capacity: honor the server's Retry-After with a visible countdown.
  function startSendCooldown(seconds) {
    sendCooldownUntil = Date.now() + seconds * 1000;
    clearInterval(sendCooldownTimer);
    const tick = () => {
      const left = Math.ceil((sendCooldownUntil - Date.now()) / 1000);
      if (left <= 0) {
        clearInterval(sendCooldownTimer);
        sendCooldownTimer = null;
        sendCooldownUntil = 0;
        showInlineMessage(chatNotice, "");
      } else {
        showInlineMessage(chatNotice, `We're at capacity right now. You can ask again in ${formatWait(left)}.`, "error");
      }
      updateSendButton();
    };
    sendCooldownTimer = setInterval(tick, 1000);
    tick();
  }

  // daily_budget: every question until the reset would be refused, so the input stays
  // disabled, with the reset message, until the page is reloaded.
  function lockForDailyBudget(message) {
    budgetLocked = true;
    questionInput.disabled = true;
    showInlineMessage(chatNotice, message, "error");
    updateSendButton();
  }

  function formatWait(seconds) {
    if (seconds < 60) return `${seconds}s`;
    return `${Math.floor(seconds / 60)}:${String(seconds % 60).padStart(2, "0")}`;
  }

  function appendUserMessage(text) {
    const row = document.createElement("div");
    row.className = "message-row user";
    const bubble = document.createElement("div");
    bubble.className = "message-bubble";
    bubble.textContent = text;
    row.appendChild(bubble);
    messagesList.appendChild(row);
    scrollToBottom();
  }

  function appendBotSkeleton() {
    const row = document.createElement("div");
    row.className = "message-row assistant";
    row.innerHTML = `<div class="avatar bot">AI</div><div class="message-bubble"></div>`;
    resetToSkeleton(row);
    messagesList.appendChild(row);
    scrollToBottom();
    return row;
  }

  function resetToSkeleton(row) {
    const text = document.createElement("div");
    text.className = "text-content";
    text.textContent = READING_MESSAGE;
    row.querySelector(".message-bubble").replaceChildren(text);
  }

  function updateBotMessage(row, data) {
    const bubble = row.querySelector(".message-bubble");
    bubble.innerHTML = "";

    // Answer Text
    const textDiv = document.createElement("div");
    textDiv.className = "text-content";
    textDiv.textContent = data.answer;
    bubble.appendChild(textDiv);

    // The agent ran out of rounds, time or token budget and answered with what it had.
    if (data.incomplete) {
      const note = document.createElement("p");
      note.className = "answer-note";
      note.textContent = INCOMPLETE_MESSAGE;
      bubble.appendChild(note);
    }

    // Citations
    if (data.citations && data.citations.length > 0) {
      const citationsBox = document.createElement("div");
      citationsBox.className = "citations-box";
      citationsBox.innerHTML = `<span class="citations-label">Sources:</span>`;
      data.citations.forEach((c, i) => citationsBox.appendChild(citationChip(c, data.citations, i)));
      bubble.appendChild(citationsBox);
    }

    scrollToBottom();
  }

  // A citation reads as its section heading (plus the document when an answer cites
  // several); repeats of the same label get "(2)", "(3)". Never the raw chunk id,
  // which embeds the owner id; the chip keeps it in data-chunk-id for the inspector.
  function citationChip(c, all, index) {
    const multipleDocs = new Set(all.map((x) => x.source)).size > 1;
    const labelOf = (x) => {
      const section = x.parent_section || "Cited clause";
      return multipleDocs && x.source ? `${section} · ${x.source}` : section;
    };
    const label = labelOf(c);
    const repeat = all.slice(0, index + 1).filter((x) => labelOf(x) === label).length;

    const chip = document.createElement("button");
    chip.type = "button";
    chip.className = "citation-chip";
    chip.textContent = repeat > 1 ? `${label} (${repeat})` : label;
    chip.dataset.chunkId = c.chunk_id;
    if (c.source) {
      chip.title = `Open in ${c.source}`;
      chip.addEventListener("click", () =>
        openDocumentInspector(c.source, chip.dataset.chunkId, c.parent_section || "Cited clause"),
      );
    } else {
      chip.disabled = true;
      chip.title = "The source document for this citation is no longer available.";
    }
    return chip;
  }

  function renderChatError(row, question, res) {
    const text = document.createElement("div");
    text.className = "text-content error";
    if (res.code === "timeout") text.textContent = CHAT_TIMEOUT_MESSAGE;
    else text.textContent = ERROR_CHAT_CODES.has(res.code) ? `Error: ${res.message}` : res.message;
    const parts = [text];

    if (RETRYABLE_CHAT_CODES.has(res.code)) {
      const retry = document.createElement("button");
      retry.type = "button";
      retry.className = "retry-btn";
      retry.textContent = "Retry";
      retry.addEventListener("click", () => {
        if (isProcessing || sendBlocked()) return;
        resetToSkeleton(row);
        runChat(question, row);
      });
      parts.push(retry);
    }
    row.querySelector(".message-bubble").replaceChildren(...parts);

    if (res.code === "at_capacity") startSendCooldown(res.retryAfter || FALLBACK_CAPACITY_WAIT_SECONDS);
    if (res.code === "daily_budget") lockForDailyBudget(res.message);
    scrollToBottom();
  }

  async function openDocumentInspector(source, highlightChunkId = null, highlightLabel = null) {
    modalChunkId.textContent = highlightChunkId ? "Cited clause" : "Document";
    modalSectionTitle.textContent = highlightLabel || source;
    modalSourceDoc.textContent = `Source: ${source}`;
    modalChunkCount.textContent = "0 Chunks";
    docSearchInput.value = "";
    modalChunkNav.innerHTML = `<div class="doc-skeleton">Loading sections...</div>`;
    modalDocViewport.innerHTML = `<div class="doc-skeleton">Loading document...</div>`;
    citationModal.classList.add("active");

    currentIsPdf = source.toLowerCase().endsWith(".pdf");
    pdfTextLayers = [];

    const res = await api(`/api/documents/${encodeURIComponent(source)}`);
    if (!res.ok) {
      showInspectorError(res.message);
      return;
    }
    modalChunkCount.textContent = `${res.data.total_chunks} Chunks`;
    renderChunkNav(res.data.chunks, highlightChunkId);

    if (!currentIsPdf) {
      renderDocViewport(res.data.chunks, highlightChunkId);
      return;
    }
    try {
      await renderPdfViewport(source, res.data.chunks, highlightChunkId);
    } catch (err) {
      // pdf.js fetches the raw file itself, so its 401 never passes through authFetch.
      if (err && err.status === 401) {
        endSession({ expired: true });
        return;
      }
      showInspectorError(err && err.status ? messageForStatus(err.status) : "This PDF couldn't be displayed.");
    }
  }

  function showInspectorError(text) {
    modalChunkNav.innerHTML = "";
    const failure = document.createElement("div");
    failure.className = "doc-skeleton";
    failure.textContent = `Could not load document: ${text}`;
    modalDocViewport.replaceChildren(failure);
  }

  function renderChunkNav(chunks, highlightChunkId) {
    modalChunkNav.innerHTML = "";
    chunks.forEach((c, idx) => {
      const item = document.createElement("button");
      item.type = "button";
      item.className = "nav-chunk-item";
      if (c.chunk_id === highlightChunkId) item.classList.add("active");

      const title = document.createElement("span");
      title.className = "nav-chunk-title";
      title.textContent = c.parent_section || `Clause ${idx + 1}`;

      const preview = document.createElement("span");
      preview.className = "nav-chunk-preview";
      preview.textContent = c.text.slice(0, 90).replace(/\s+/g, " ");

      item.append(title, preview);
      item.addEventListener("click", () => {
        modalChunkNav.querySelectorAll(".nav-chunk-item.active").forEach((el) => el.classList.remove("active"));
        item.classList.add("active");
        if (currentIsPdf) {
          highlightAndScrollPdf(c.text);
        } else {
          scrollToChunk(c.chunk_id);
        }
      });
      modalChunkNav.appendChild(item);
    });
  }

  function renderDocViewport(chunks, highlightChunkId) {
    modalDocViewport.innerHTML = "";
    chunks.forEach((c) => {
      const block = document.createElement("div");
      block.className = "doc-chunk-block";
      block.id = `docchunk-${c.chunk_id}`;

      if (c.chunk_id === highlightChunkId) {
        const mark = document.createElement("mark");
        mark.className = "source-highlight-mark";
        mark.textContent = c.text;
        block.appendChild(mark);
      } else {
        block.textContent = c.text;
      }
      modalDocViewport.appendChild(block);
    });

    if (highlightChunkId) {
      scrollToChunk(highlightChunkId);
    }
  }

  function scrollToChunk(chunkId) {
    const el = document.getElementById(`docchunk-${chunkId}`);
    if (el) el.scrollIntoView({ behavior: "smooth", block: "center" });
  }

  async function renderPdfViewport(source, chunks, highlightChunkId) {
    const container = document.createElement("div");
    container.className = "pdf-scroll-container";

    const loadingTask = pdfjsLib.getDocument({
      url: `/api/documents/${encodeURIComponent(source)}/file`,
      httpHeaders: { Authorization: `Bearer ${authToken}` },
      // CVE-2024-4367: pdf.js before 4.2.67 can run script from a crafted font
      // when eval is allowed. On 3.x, PDF content must never be evaluated.
      isEvalSupported: false,
    });
    const pdf = await loadingTask.promise;

    modalDocViewport.innerHTML = "";
    modalDocViewport.appendChild(container);

    const containerWidth = modalDocViewport.clientWidth - 48;

    for (let pageNum = 1; pageNum <= pdf.numPages; pageNum++) {
      const page = await pdf.getPage(pageNum);
      const baseViewport = page.getViewport({ scale: 1 });
      const scale = Math.min(2, Math.max(0.6, containerWidth / baseViewport.width));
      const viewport = page.getViewport({ scale });

      const pageDiv = document.createElement("div");
      pageDiv.className = "pdf-page";
      pageDiv.style.width = `${viewport.width}px`;
      pageDiv.style.height = `${viewport.height}px`;
      pageDiv.style.setProperty("--scale-factor", scale);

      const canvas = document.createElement("canvas");
      canvas.width = viewport.width;
      canvas.height = viewport.height;
      pageDiv.appendChild(canvas);

      const textLayerDiv = document.createElement("div");
      textLayerDiv.className = "textLayer";
      pageDiv.appendChild(textLayerDiv);

      container.appendChild(pageDiv);

      await page.render({ canvasContext: canvas.getContext("2d"), viewport }).promise;

      const textContent = await page.getTextContent();
      await pdfjsLib.renderTextLayer({
        textContentSource: textContent,
        container: textLayerDiv,
        viewport,
        textDivs: [],
      }).promise;

      pdfTextLayers.push(buildPdfSearchIndex(textLayerDiv));
    }

    if (highlightChunkId) {
      const target = chunks.find((c) => c.chunk_id === highlightChunkId);
      if (target) highlightAndScrollPdf(target.text);
    }
  }

  function buildPdfSearchIndex(textLayerDiv) {
    const spans = Array.from(textLayerDiv.querySelectorAll("span"));
    let text = "";
    const ranges = [];
    spans.forEach((span) => {
      const norm = (span.textContent || "").replace(/\s+/g, " ");
      const start = text.length;
      text += `${norm} `;
      ranges.push({ span, start, end: text.length });
    });
    return { text: text.toLowerCase(), ranges };
  }

  function highlightAndScrollPdf(chunkText) {
    document
      .querySelectorAll(".textLayer .pdf-highlight-mark")
      .forEach((el) => el.classList.remove("pdf-highlight-mark"));

    const words = chunkText.replace(/\s+/g, " ").trim().toLowerCase().split(" ");
    const fingerprint = words.slice(0, 14).join(" ");
    if (!fingerprint) return;

    for (const layer of pdfTextLayers) {
      const idx = layer.text.indexOf(fingerprint);
      if (idx === -1) continue;

      const end = idx + fingerprint.length;
      let firstSpan = null;
      layer.ranges.forEach((r) => {
        if (r.end > idx && r.start < end) {
          r.span.classList.add("pdf-highlight-mark");
          if (!firstSpan) firstSpan = r.span;
        }
      });
      (firstSpan || layer.ranges[0]?.span)?.scrollIntoView({ behavior: "smooth", block: "center" });
      return;
    }
  }

  function scrollToBottom() {
    messagesViewport.scrollTop = messagesViewport.scrollHeight;
  }

  startApp();
});

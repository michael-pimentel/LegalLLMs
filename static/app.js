const AUTH_TOKEN_KEY = "legalllms_token";
// sessionStorage flag set when a 401 ends the session, so the login screen can say why once.
const SESSION_EXPIRED_KEY = "legalllms_session_expired";
// sessionStorage timestamp of the last session-ending reload (see endSession's loop guard).
const SESSION_RELOAD_AT_KEY = "legalllms_session_reload_at";
const MIN_MS_BETWEEN_SESSION_RELOADS = 5000;

document.addEventListener("DOMContentLoaded", () => {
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
  const dropzone = document.getElementById("dropzone");
  const fileInput = document.getElementById("fileInput");
  const statusText = document.getElementById("statusText");
  const chatForm = document.getElementById("chatForm");
  const questionInput = document.getElementById("questionInput");
  const sendBtn = document.getElementById("sendBtn");
  const messagesViewport = document.getElementById("messagesViewport");
  const welcomeCard = document.getElementById("welcomeCard");
  const trySampleBtn = document.getElementById("trySampleBtn");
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
  let currentIsPdf = false;
  let pdfTextLayers = [];

  if (window.pdfjsLib) {
    pdfjsLib.GlobalWorkerOptions.workerSrc =
      "https://cdnjs.cloudflare.com/ajax/libs/pdf.js/3.11.174/pdf.worker.min.js";
  }

  // --- Auth Gate ---

  function showApp() {
    authScreen.style.display = "none";
    appLayout.style.display = "flex";
    initDocuments();
    questionInput.focus();
  }

  function showAuthScreen() {
    appLayout.style.display = "none";
    authScreen.style.display = "flex";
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
    setProcessing(false);
    trySampleBtn.disabled = false;
  }

  function showAuthMessage(text) {
    authError.textContent = text;
    authError.style.display = "block";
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
    authError.style.display = "none";
    if (mode === "signup") {
      authTitle.textContent = "Sign up";
      authSubmitLabel.textContent = "Sign up";
      authToggleText.textContent = "Already have an account?";
      authToggleBtn.textContent = "Log in";
      authPassword.setAttribute("autocomplete", "new-password");
    } else {
      authTitle.textContent = "Log in";
      authSubmitLabel.textContent = "Log in";
      authToggleText.textContent = "Don't have an account?";
      authToggleBtn.textContent = "Sign up";
      authPassword.setAttribute("autocomplete", "current-password");
    }
  }

  authToggleBtn.addEventListener("click", () => {
    setAuthMode(authMode === "login" ? "signup" : "login");
  });

  authForm.addEventListener("submit", async (e) => {
    e.preventDefault();
    authError.style.display = "none";
    authSubmitBtn.disabled = true;
    authSubmitBtn.classList.add("loading");

    const endpoint = authMode === "signup" ? "/api/signup" : "/api/login";
    try {
      const res = await fetch(endpoint, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ email: authEmail.value.trim(), password: authPassword.value }),
      });
      const data = await res.json();
      if (!res.ok) {
        throw new Error(data.detail || "Authentication failed");
      }
      authToken = data.token;
      localStorage.setItem(AUTH_TOKEN_KEY, authToken);
      authForm.reset();
      showApp();
    } catch (err) {
      authError.textContent = err.message;
      authError.style.display = "block";
    } finally {
      authSubmitBtn.disabled = false;
      authSubmitBtn.classList.remove("loading");
    }
  });

  logoutBtn.addEventListener("click", async () => {
    try {
      await fetch("/api/logout", {
        method: "POST",
        headers: { Authorization: `Bearer ${authToken}` },
      });
    } catch (err) {
      // Network error talking to /api/logout shouldn't block a client-side logout.
    }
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

  // Initialize Data
  if (authToken) {
    showApp();
  } else {
    setAuthMode("login");
    showAuthScreen();
    showSessionExpiredNoticeOnce();
  }

  // Auto-resize textarea
  questionInput.addEventListener("input", () => {
    questionInput.style.height = "auto";
    questionInput.style.height = `${Math.min(questionInput.scrollHeight, 160)}px`;
  });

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
      if (query && !isProcessing) {
        questionInput.value = query;
        questionInput.dispatchEvent(new Event("input"));
        chatForm.dispatchEvent(new Event("submit"));
      }
    });
  });

  // New Chat
  newChatBtn.addEventListener("click", () => {
    messagesList.innerHTML = "";
    welcomeCard.style.display = "flex";
    closeSidebar();
  });

  // Dropzone File Upload
  dropzone.addEventListener("click", () => fileInput.click());

  dropzone.addEventListener("dragover", (e) => {
    e.preventDefault();
    dropzone.classList.add("drag-over");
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
  chatForm.addEventListener("submit", async (e) => {
    e.preventDefault();
    const question = questionInput.value.trim();
    if (!question || isProcessing) return;

    // Hide welcome card
    welcomeCard.style.display = "none";

    // Add User Message
    appendUserMessage(question);
    questionInput.value = "";
    questionInput.style.height = "auto";
    closeSidebar();

    // Add Assistant Skeleton
    const botRow = appendBotSkeleton();
    setProcessing(true);

    try {
      const response = await authFetch("/api/chat", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          // The server chooses the provider and model (routing policy); the
          // client no longer sends either.
          question: question,
          top_k: 5,
        }),
      });

      if (!response.ok) {
        const errorData = await response.json().catch(() => ({}));
        const failure = new Error(errorData.detail || "Error completing request");
        failure.code = errorData.code;
        throw failure;
      }

      const data = await response.json();
      updateBotMessage(botRow, data);
    } catch (err) {
      updateBotMessageError(botRow, err.message, err.code);
    } finally {
      setProcessing(false);
      questionInput.focus();
    }
  });

  // --- Functions ---

  async function initDocuments() {
    try {
      const res = await authFetch("/api/documents");
      const data = await res.json();
      renderDocumentList(data.documents, data.total_chunks);
      setSampleNotice(data.sample_only);
    } catch (err) {
      documentList.innerHTML = `<div class="doc-skeleton">Could not load documents</div>`;
    }
  }

  // The server says whether this user's questions currently go to free third-party
  // providers (i.e. only the bundled sample is indexed). Show the "don't enter
  // confidential information" notice above the chat input exactly then.
  function setSampleNotice(sampleOnly) {
    sampleNotice.hidden = !sampleOnly;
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
  // the same {filename, indexed_chunks, documents} shape on success.
  function applyUploadResult(data) {
    renderDocumentList(data.documents, data.documents.reduce((acc, d) => acc + d.chunk_count, 0));
    setSampleNotice(data.sample_only);
    statusText.textContent = `Ingested ${data.filename} (${data.indexed_chunks} chunks)`;
  }

  async function handleFileUpload(file) {
    statusText.textContent = `Uploading ${file.name}...`;
    const formData = new FormData();
    formData.append("file", file);

    try {
      const res = await authFetch("/api/upload", {
        method: "POST",
        body: formData,
      });

      if (!res.ok) {
        const err = await res.json();
        throw new Error(err.detail || "Upload failed");
      }

      applyUploadResult(await res.json());
    } catch (err) {
      alert(`Upload error: ${err.message}`);
      statusText.textContent = "Upload failed";
    }
  }

  async function handleTrySample() {
    trySampleBtn.disabled = true;
    statusText.textContent = "Loading sample contract...";

    try {
      const res = await authFetch("/api/sample-contract", { method: "POST" });

      if (!res.ok) {
        const err = await res.json();
        throw new Error(err.detail || "Could not load the sample contract");
      }

      applyUploadResult(await res.json());
    } catch (err) {
      alert(`Sample contract error: ${err.message}`);
      statusText.textContent = "Sample contract failed to load";
    } finally {
      trySampleBtn.disabled = false;
    }
  }

  trySampleBtn.addEventListener("click", handleTrySample);

  function setProcessing(processing) {
    isProcessing = processing;
    sendBtn.disabled = processing;
    if (processing) {
      statusText.textContent = "Agent reasoning & querying ChromaDB...";
    } else {
      statusText.textContent = "System Ready";
    }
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
    row.innerHTML = `
      <div class="avatar bot">AI</div>
      <div class="message-bubble">
        <div class="text-content">Thinking & searching contract clauses...</div>
      </div>
    `;
    messagesList.appendChild(row);
    scrollToBottom();
    return row;
  }

  function updateBotMessage(row, data) {
    const bubble = row.querySelector(".message-bubble");
    bubble.innerHTML = "";

    // Answer Text
    const textDiv = document.createElement("div");
    textDiv.className = "text-content";
    textDiv.textContent = data.answer;
    bubble.appendChild(textDiv);

    // Citations
    if (data.citations && data.citations.length > 0) {
      const citationsBox = document.createElement("div");
      citationsBox.className = "citations-box";
      citationsBox.innerHTML = `<span class="citations-label">Sources:</span>`;

      data.citations.forEach((c) => {
        const chip = document.createElement("button");
        chip.className = "citation-chip";
        chip.textContent = `${c.chunk_id} (${c.parent_section || "Clause"})`;
        chip.addEventListener("click", () => {
          if (!c.source) {
            alert("Source document for this citation could not be located.");
            return;
          }
          openDocumentInspector(c.source, c.chunk_id, c.parent_section);
        });
        citationsBox.appendChild(chip);
      });

      bubble.appendChild(citationsBox);
    }

    scrollToBottom();
  }

  // "busy" / "at_capacity" / "daily_budget" are expected, retryable or
  // explainable conditions, so they read as plain messages; only a real
  // failure gets the "Error:" prefix.
  function updateBotMessageError(row, errorMsg, code) {
    const bubble = row.querySelector(".message-bubble");
    const prefix = !code || code === "error" ? "Error: " : "";
    const text = document.createElement("div");
    text.className = "text-content error";
    text.textContent = `${prefix}${errorMsg}`;
    bubble.replaceChildren(text);
  }

  async function openDocumentInspector(source, highlightChunkId = null, highlightLabel = null) {
    modalChunkId.textContent = highlightChunkId || "Browsing";
    modalSectionTitle.textContent = highlightLabel || source;
    modalSourceDoc.textContent = `Source: ${source}`;
    modalChunkCount.textContent = "0 Chunks";
    docSearchInput.value = "";
    modalChunkNav.innerHTML = `<div class="doc-skeleton">Loading sections...</div>`;
    modalDocViewport.innerHTML = `<div class="doc-skeleton">Loading document...</div>`;
    citationModal.classList.add("active");

    currentIsPdf = source.toLowerCase().endsWith(".pdf");
    pdfTextLayers = [];

    try {
      const res = await authFetch(`/api/documents/${encodeURIComponent(source)}`);
      if (!res.ok) throw new Error("Document not found in index");
      const data = await res.json();

      modalChunkCount.textContent = `${data.total_chunks} Chunks`;
      renderChunkNav(data.chunks, highlightChunkId);

      if (currentIsPdf) {
        await renderPdfViewport(source, data.chunks, highlightChunkId);
      } else {
        renderDocViewport(data.chunks, highlightChunkId);
      }
    } catch (err) {
      // pdf.js fetches the raw file itself, so its 401 never passes through authFetch.
      if (err && err.status === 401) {
        endSession({ expired: true });
        return;
      }
      modalChunkNav.innerHTML = "";
      const failure = document.createElement("div");
      failure.className = "doc-skeleton";
      failure.textContent = `Could not load document: ${err.message}`;
      modalDocViewport.replaceChildren(failure);
    }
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

      const id = document.createElement("span");
      id.className = "nav-chunk-id";
      id.textContent = c.chunk_id;

      const preview = document.createElement("span");
      preview.className = "nav-chunk-preview";
      preview.textContent = c.text.slice(0, 90).replace(/\s+/g, " ");

      item.append(title, id, preview);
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
});

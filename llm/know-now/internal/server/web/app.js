(() => {
  "use strict";

  const POLL_ACTIVE_MS = 2000;
  const POLL_IDLE_MS = 10000;

  const state = {
    mode: "hybrid",
    sources: [],
    dirs: [],
    collections: [],
    selectedCollection: "",
    selectedIDs: new Set(),
    knownSourceIDs: new Set(),
    llmEnabled: true,
    models: null,
    modelsLoading: false,
    isIndexing: false,
    indexing: null,
    syncInFlight: false,
    refreshInFlight: false,
    refreshPromise: null,
    pollTimer: null,
    lastDirsSig: "",
    lastSourcesSig: "",
    lastCollectionsSig: "",
    abortController: null,
    currentHits: [],
  };

  const el = {
    pillLLM: document.getElementById("pillLLM"),
    pillEmbed: document.getElementById("pillEmbed"),
    pillStats: document.getElementById("pillStats"),
    pillModels: document.getElementById("pillModels"),
    pillModelsSpinner: document.getElementById("pillModelsSpinner"),
    pillModelsText: document.getElementById("pillModelsText"),
    pillIndexing: document.getElementById("pillIndexing"),
    pillIndexingText: document.getElementById("pillIndexingText"),
    btnSync: document.getElementById("btnSync"),
    btnTheme: document.getElementById("btnTheme"),
    dirForm: document.getElementById("dirForm"),
    dirPathInput: document.getElementById("dirPathInput"),
    btnAddDir: document.getElementById("btnAddDir"),
    dirList: document.getElementById("dirList"),
    collectionFilter: document.getElementById("collectionFilter"),
    indexingBanner: document.getElementById("indexingBanner"),
    indexingBannerText: document.getElementById("indexingBannerText"),
    indexingProgressFill: document.getElementById("indexingProgressFill"),
    modelsBanner: document.getElementById("modelsBanner"),
    modelsBannerSpinner: document.getElementById("modelsBannerSpinner"),
    modelsBannerText: document.getElementById("modelsBannerText"),
    modelsProgressTrack: document.getElementById("modelsProgressTrack"),
    scopeSummary: document.getElementById("scopeSummary"),
    btnSelectAll: document.getElementById("btnSelectAll"),
    btnSelectNone: document.getElementById("btnSelectNone"),
    sourceList: document.getElementById("sourceList"),
    modeHybrid: document.getElementById("modeHybrid"),
    modeAgentic: document.getElementById("modeAgentic"),
    chkThinking: document.getElementById("chkThinking"),
    btnClearChat: document.getElementById("btnClearChat"),
    chatFeed: document.getElementById("chatFeed"),
    emptyState: document.getElementById("emptyState"),
    chatForm: document.getElementById("chatForm"),
    questionInput: document.getElementById("questionInput"),
    modeHint: document.getElementById("modeHint"),
    btnStop: document.getElementById("btnStop"),
    btnCompare: document.getElementById("btnCompare"),
    btnSend: document.getElementById("btnSend"),
    evidenceCount: document.getElementById("evidenceCount"),
    evidenceList: document.getElementById("evidenceList"),
    optTopK: document.getElementById("optTopK"),
    valTopK: document.getElementById("valTopK"),
    optAlpha: document.getElementById("optAlpha"),
    valAlpha: document.getElementById("valAlpha"),
    optDim: document.getElementById("optDim"),
    optVisionBudget: document.getElementById("optVisionBudget"),
    previewQuery: document.getElementById("previewQuery"),
    btnSearchOnly: document.getElementById("btnSearchOnly"),
    previewModal: document.getElementById("previewModal"),
    modalTitle: document.getElementById("modalTitle"),
    modalBody: document.getElementById("modalBody"),
    btnCloseModal: document.getElementById("btnCloseModal"),
    toast: document.getElementById("toast"),
  };

  function showToast(msg) {
    el.toast.textContent = msg;
    el.toast.classList.remove("hidden");
    clearTimeout(showToast.timer);
    showToast.timer = setTimeout(() => el.toast.classList.add("hidden"), 3200);
  }

  function escapeHTML(str) {
    return String(str)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");
  }

  function renderAnswerHTML(text) {
    let safe = escapeHTML(text || "");
    safe = safe.replace(/`([^`]+)`/g, "<code>$1</code>");
    safe = safe.replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>");
    safe = safe.replace(/\[(img-\d+|\d+)\]/g, (_, ref) => {
      return `<button type="button" class="cite-btn" data-cite="${escapeHTML(ref)}">[${escapeHTML(ref)}]</button>`;
    });
    return safe;
  }

  function initTheme() {
    const saved = localStorage.getItem("know-now-theme") || "dark";
    applyTheme(saved);
    el.btnTheme.addEventListener("click", () => {
      const next = document.documentElement.dataset.theme === "dark" ? "light" : "dark";
      applyTheme(next);
      localStorage.setItem("know-now-theme", next);
    });
  }

  function applyTheme(theme) {
    document.documentElement.dataset.theme = theme;
    el.btnTheme.textContent = theme === "dark" ? "Light" : "Dark";
  }

  function computeSourcesSig() {
    return JSON.stringify([
      state.sources.length === 0 ? state.isIndexing : "",
      state.selectedCollection,
      state.sources.map((s) => [
        s.id,
        s.updated_at || s.created_at || "",
        s.chunk_count,
        s.collection || "",
        s.size_bytes,
      ]),
    ]);
  }

  function renderModelsStatus(models) {
    const loading = Boolean(models && models.loading);
    const failed = Boolean(models && models.phase === "error");
    const showBanner = loading || failed;

    el.pillModels.classList.toggle("hidden", !showBanner);
    el.modelsBanner.classList.toggle("hidden", !showBanner);
    el.pillModels.classList.toggle("is-error", failed);
    el.modelsBanner.classList.toggle("is-error", failed);
    el.pillModelsSpinner.classList.toggle("hidden", failed);
    el.modelsBannerSpinner.classList.toggle("hidden", failed);
    el.modelsProgressTrack.classList.toggle("hidden", failed);

    if (failed) {
      const errText = (models && models.error) ? models.error : "unknown error";
      el.pillModelsText.textContent = "Models: error";
      el.modelsBannerText.textContent = `Model setup failed: ${errText}`;
    } else if (loading) {
      const msg = (models && models.message) ? models.message : "Provisioning and loading local models...";
      el.pillModelsText.textContent = msg;
      el.modelsBannerText.textContent = msg;
    }

    el.pillLLM.classList.toggle("pill-loading", Boolean(state.llmEnabled && loading && !(models && models.llm_ready)));
    el.pillEmbed.classList.toggle("pill-loading", Boolean(loading && !(models && models.embedder_ready)));
  }

  function renderIndexingStatus(idx) {
    const active = Boolean(idx && idx.active);
    el.pillIndexing.classList.toggle("hidden", !active);
    el.indexingBanner.classList.toggle("hidden", !active);

    if (el.btnSync) {
      el.btnSync.disabled = state.modelsLoading || active || state.syncInFlight;
      if (state.modelsLoading) {
        el.btnSync.textContent = "Waiting for models...";
      } else if (active) {
        el.btnSync.textContent = "Indexing...";
      } else if (state.syncInFlight) {
        el.btnSync.textContent = "Syncing...";
      } else {
        el.btnSync.textContent = "Sync Folders";
      }
    }

    if (!active) {
      el.indexingProgressFill.classList.remove("indeterminate");
      el.indexingProgressFill.style.width = "0%";
      el.indexingBanner.title = "";
      return;
    }

    const total = idx.total || 0;
    const processed = idx.processed || 0;
    const curPath = idx.current_path || "";

    if (total > 0) {
      const pct = Math.min(100, Math.round((processed / total) * 100));
      el.pillIndexingText.textContent = `Indexing ${processed}/${total}`;
      el.indexingBannerText.textContent = `Indexing ${processed}/${total}${curPath ? ` · ${curPath}` : ""}`;
      el.indexingProgressFill.classList.remove("indeterminate");
      el.indexingProgressFill.style.width = `${pct}%`;
    } else {
      el.pillIndexingText.textContent = "Indexing...";
      el.indexingBannerText.textContent = curPath ? `Indexing ${curPath}...` : "Scanning files...";
      el.indexingProgressFill.classList.add("indeterminate");
      el.indexingProgressFill.style.width = "";
    }

    const detailParts = [];
    if (curPath) detailParts.push(curPath);
    detailParts.push(`${idx.indexed || 0} added, ${idx.updated || 0} updated, ${idx.unchanged || 0} unchanged`);
    el.indexingBanner.title = detailParts.join(" — ");
  }

  function scheduleNextPoll(delayOverride) {
    clearTimeout(state.pollTimer);
    state.pollTimer = null;
    if (document.hidden) {
      return;
    }
    const delay = typeof delayOverride === "number"
      ? delayOverride
      : ((state.modelsLoading || state.isIndexing || state.syncInFlight) ? POLL_ACTIVE_MS : POLL_IDLE_MS);
    state.pollTimer = setTimeout(() => {
      refreshStatusAndSources({ silent: true });
    }, delay);
  }

  async function refreshStatusAndSources(opts = {}) {
    if (state.refreshPromise) {
      if (opts.silent) {
        return;
      }
      try {
        await state.refreshPromise;
      } catch (_) {}
    }

    const run = (async () => {
      state.refreshInFlight = true;
      const wasModelsLoading = state.modelsLoading;
      const wasIndexing = state.isIndexing;
      try {
        const [statusRes, srcRes] = await Promise.all([
          fetch("/api/status", { cache: "no-store" }),
          fetch("/api/sources", { cache: "no-store" }),
        ]);
        if (statusRes.ok) {
          const st = await statusRes.json();
          state.llmEnabled = st.llm_enabled !== false;
          state.collections = st.collections || [];
          state.dirs = st.sync_dirs || [];
          state.models = st.models || null;
          state.modelsLoading = Boolean(state.models && state.models.loading);
          state.indexing = st.indexing || null;
          state.isIndexing = Boolean(state.indexing && state.indexing.active);
          el.btnSync.classList.toggle("hidden", !(st.sync_sources > 0));
          const dirsSig = JSON.stringify(state.dirs.map((d) => [d.path, d.from_config]));
          if (dirsSig !== state.lastDirsSig) {
            state.lastDirsSig = dirsSig;
            renderDirs();
          }
          renderModelsStatus(state.models);
          renderIndexingStatus(state.indexing);
          const m = state.models;
          if (state.llmEnabled) {
            if (m && m.phase === "error" && !m.llm_ready) {
              el.pillLLM.textContent = "LLM: unavailable";
            } else if (m && !m.llm_ready && m.loading) {
              el.pillLLM.textContent = "LLM: loading...";
            } else {
              const llmMods = (st.llm.modalities || []).join("+");
              el.pillLLM.textContent = `LLM: ${st.llm.name || "ready"} (${st.llm.backend}${llmMods ? " · " + llmMods : ""})`;
            }
            const busyStreaming = Boolean(state.abortController);
            el.btnSend.disabled = busyStreaming;
            el.btnCompare.disabled = busyStreaming;
            el.chkThinking.disabled = false;
            el.modeAgentic.disabled = false;
          } else {
            el.pillLLM.textContent = "LLM: disabled (search-only)";
            el.btnSend.disabled = true;
            el.btnCompare.disabled = true;
            el.chkThinking.disabled = true;
            el.modeAgentic.disabled = true;
            el.modeHint.textContent = "Search-only mode (-no-llm): use Direct Document Search on the right.";
          }
          if (m && m.phase === "error" && !m.embedder_ready) {
            el.pillEmbed.textContent = "Embed: unavailable";
          } else if (m && !m.embedder_ready && m.loading) {
            el.pillEmbed.textContent = "Embed: loading...";
          } else {
            el.pillEmbed.textContent = `Embed: ${st.embedder.name || "ready"}`;
          }
          el.pillStats.textContent = `${st.stats.sources} sources · ${st.stats.chunks} chunks`;
          const collectionsSig = JSON.stringify(state.collections.map((c) => [c.name, c.sources, c.chunks]));
          if (collectionsSig !== state.lastCollectionsSig) {
            state.lastCollectionsSig = collectionsSig;
            renderCollectionFilter();
          }
        }
        if (srcRes.ok) {
          const data = await srcRes.json();
          state.sources = data.sources || [];
          const currentIDs = new Set(state.sources.map((s) => s.id));
          for (const id of Array.from(state.selectedIDs)) {
            if (!currentIDs.has(id)) {
              state.selectedIDs.delete(id);
            }
          }
          for (const id of Array.from(state.knownSourceIDs)) {
            if (!currentIDs.has(id)) {
              state.knownSourceIDs.delete(id);
            }
          }
          for (const s of state.sources) {
            if (!state.knownSourceIDs.has(s.id)) {
              state.knownSourceIDs.add(s.id);
              state.selectedIDs.add(s.id);
            }
          }
          if (computeSourcesSig() !== state.lastSourcesSig) {
            renderSources();
          }
        }
        if (wasModelsLoading && !state.modelsLoading) {
          if (state.models && state.models.phase === "error") {
            showToast("Model loading failed");
          } else {
            showToast("Models ready");
          }
        } else if (wasIndexing && !state.isIndexing && !state.syncInFlight && !opts.suppressCompleteToast) {
          if (state.indexing && state.indexing.last_error) {
            showToast(`Indexing finished with error: ${state.indexing.last_error}`);
          } else {
            showToast(`Indexing complete (${state.sources.length} sources)`);
          }
        }
      } catch (err) {
        if (!opts.silent) {
          showToast(`Status error: ${err.message}`);
        }
      } finally {
        state.refreshInFlight = false;
        state.refreshPromise = null;
        scheduleNextPoll();
      }
    })();

    state.refreshPromise = run;
    return run;
  }

  function folderBaseName(fullPath) {
    const trimmed = String(fullPath || "").replace(/[\\/]+$/, "");
    if (!trimmed) return fullPath || "/";
    const parts = trimmed.split(/[\\/]/);
    return parts[parts.length - 1] || trimmed;
  }

  function shortDirPath(fullPath) {
    const trimmed = String(fullPath || "").replace(/[\\/]+$/, "");
    if (!trimmed) return fullPath || "/";
    const sep = trimmed.includes("\\") ? "\\" : "/";
    const parts = trimmed.split(/[\\/]/).filter(Boolean);
    if (parts.length <= 2) {
      return trimmed;
    }
    return `…${sep}${parts[parts.length - 2]}${sep}${parts[parts.length - 1]}`;
  }

  function renderDirs() {
    el.dirList.innerHTML = "";
    if (state.dirs.length === 0) {
      el.dirList.classList.add("hidden");
      return;
    }
    el.dirList.classList.remove("hidden");
    for (const d of state.dirs) {
      const li = document.createElement("li");
      li.className = "dir-item";

      const info = document.createElement("div");
      info.className = "dir-info";
      const label = folderBaseName(d.path);
      const shortPath = shortDirPath(d.path);
      info.innerHTML = `<span class="dir-name" title="${escapeHTML(d.path)}">${escapeHTML(shortPath)}</span>`;
      li.appendChild(info);

      if (d.from_config) {
        const tag = document.createElement("span");
        tag.className = "dir-tag";
        tag.title = "Configured via -dir or config file";
        tag.textContent = "CLI";
        li.appendChild(tag);
      } else {
        const rm = document.createElement("button");
        rm.type = "button";
        rm.className = "icon-del";
        rm.title = `Remove ${d.path} and its indexed records`;
        rm.textContent = "×";
        rm.addEventListener("click", async () => {
          const res = await fetch(`/api/dirs?path=${encodeURIComponent(d.path)}&prune=true`, { method: "DELETE" });
          if (res.ok) {
            await refreshStatusAndSources({ suppressCompleteToast: true });
            showToast(`Removed ${label}`);
          } else {
            const errData = await res.json().catch(() => ({ error: "remove failed" }));
            showToast(errData.error || "remove failed");
          }
        });
        li.appendChild(rm);
      }
      el.dirList.appendChild(li);
    }
  }

  function renderCollectionFilter() {
    const prev = state.selectedCollection;
    el.collectionFilter.innerHTML = `<option value="">All folders</option>`;
    let foundPrev = prev === "";
    for (const col of state.collections) {
      const opt = document.createElement("option");
      opt.value = col.name;
      opt.title = col.name;
      opt.textContent = `${shortDirPath(col.name)} (${col.sources})`;
      if (col.name === prev) {
        opt.selected = true;
        foundPrev = true;
      }
      el.collectionFilter.appendChild(opt);
    }
    if (!foundPrev) {
      state.selectedCollection = "";
    }
  }

  function filteredSources() {
    if (!state.selectedCollection) {
      return state.sources;
    }
    return state.sources.filter((s) => (s.collection || "") === state.selectedCollection);
  }

  function renderSources() {
    state.lastSourcesSig = computeSourcesSig();
    el.sourceList.innerHTML = "";
    const visible = filteredSources();
    if (visible.length === 0) {
      if (state.sources.length === 0 && state.isIndexing) {
        el.scopeSummary.textContent = "Indexing sources...";
      } else {
        el.scopeSummary.textContent = state.sources.length === 0 ? "No sources indexed yet" : "No sources in selected folder";
      }
      return;
    }

    for (const src of visible) {
      const li = document.createElement("li");
      li.className = "source-item";

      const cb = document.createElement("input");
      cb.type = "checkbox";
      cb.checked = state.selectedIDs.has(src.id);
      cb.addEventListener("change", () => {
        if (cb.checked) state.selectedIDs.add(src.id);
        else state.selectedIDs.delete(src.id);
        updateScopeLabel();
      });

      const main = document.createElement("div");
      main.className = "source-main";
      main.addEventListener("click", () => openSourcePreview(src));

      const badgeLabel = src.kind === "image" ? "IMG" : src.kind === "audio" ? "AUD" : src.kind === "video" ? "VID" : "MD";
      const badgeClass = `kind-badge kind-${src.kind}`;
      const colName = src.collection || "";
      const colBadge = colName
        ? `<span class="collection-badge" title="${escapeHTML(colName)}">${escapeHTML(folderBaseName(colName))}</span>`
        : "";
      const pathTitle = src.source_path ? `${src.name} (${src.source_path})` : src.name;
      main.innerHTML = `
        <div class="source-title-row">
          <span class="${badgeClass}">${badgeLabel}</span>
          <span class="source-name" title="${escapeHTML(pathTitle)}">${escapeHTML(src.name)}</span>
        </div>
        <div class="source-meta">${colBadge}${src.chunk_count} chunk${src.chunk_count === 1 ? "" : "s"} · ${formatBytes(src.size_bytes)}</div>
      `;

      const del = document.createElement("button");
      del.type = "button";
      del.className = "icon-del";
      del.title = "Delete source";
      del.textContent = "×";
      del.addEventListener("click", async () => {
        const res = await fetch(`/api/sources/${encodeURIComponent(src.id)}`, { method: "DELETE" });
        if (res.ok) {
          state.selectedIDs.delete(src.id);
          await refreshStatusAndSources();
          showToast(`Deleted ${src.name}`);
        }
      });

      li.append(cb, main, del);
      el.sourceList.appendChild(li);
    }
    updateScopeLabel();
  }

  function updateScopeLabel() {
    if (state.sources.length === 0) {
      el.scopeSummary.textContent = "No sources indexed";
      return;
    }
    if (state.selectedIDs.size === state.sources.length) {
      el.scopeSummary.textContent = `All ${state.sources.length} sources scoped`;
    } else if (state.selectedIDs.size === 0) {
      el.scopeSummary.textContent = "0 scoped (searching all)";
    } else {
      el.scopeSummary.textContent = `${state.selectedIDs.size} of ${state.sources.length} scoped`;
    }
  }

  function getScopedSourceIDs() {
    if (state.selectedIDs.size === 0 || state.selectedIDs.size === state.sources.length) {
      return [];
    }
    return Array.from(state.selectedIDs);
  }

  async function openSourcePreview(src) {
    el.modalTitle.textContent = `${src.name} (${src.kind})`;
    el.modalBody.innerHTML = "Loading...";
    el.previewModal.classList.remove("hidden");

    const rawURL = `/api/sources/${encodeURIComponent(src.id)}/raw`;
    if (src.kind === "image") {
      el.modalBody.innerHTML = `<img src="${rawURL}" alt="${escapeHTML(src.name)}">`;
      return;
    }
    if (src.kind === "video") {
      el.modalBody.innerHTML = `<video controls style="width:100%;max-height:70vh" src="${rawURL}"></video><pre style="margin-top:12px">${escapeHTML(src.summary || "")}</pre>`;
      return;
    }
    if (src.kind === "audio") {
      el.modalBody.innerHTML = `<audio controls style="width:100%" src="${rawURL}"></audio><pre style="margin-top:12px">${escapeHTML(src.summary)}</pre>`;
      return;
    }
    const res = await fetch(rawURL);
    const txt = await res.text();
    const pre = document.createElement("pre");
    pre.textContent = txt;
    el.modalBody.innerHTML = "";
    el.modalBody.appendChild(pre);
  }

  function openFramePreview(title, frameURL, caption) {
    el.modalTitle.textContent = title;
    el.modalBody.innerHTML = `<img src="${frameURL}" alt="${escapeHTML(title)}"><pre style="margin-top:12px">${escapeHTML(caption || "")}</pre>`;
    el.previewModal.classList.remove("hidden");
  }

  async function addDirectory(e) {
    e.preventDefault();
    const dirPath = el.dirPathInput.value.trim();
    if (!dirPath) return;

    el.btnAddDir.disabled = true;
    el.btnAddDir.textContent = "Adding...";
    try {
      const res = await fetch("/api/dirs", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ path: dirPath }),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.error || "failed to add folder");
      el.dirPathInput.value = "";
      await refreshStatusAndSources({ suppressCompleteToast: true });
      if (data.indexing) {
        scheduleNextPoll(350);
        showToast(`Indexing ${data.dir.path}...`);
      } else {
        showToast("Folder added — indexing will start once models finish loading");
      }
    } catch (err) {
      showToast(err.message);
    } finally {
      el.btnAddDir.disabled = false;
      el.btnAddDir.textContent = "Add";
    }
  }

  function getRetrievalParams() {
    return {
      top_k: Number(el.optTopK.value),
      alpha: Number(el.optAlpha.value),
      dim: Number(el.optDim.value),
      visual_token_budget: Number(el.optVisionBudget.value),
      source_ids: getScopedSourceIDs(),
      collections: state.selectedCollection ? [state.selectedCollection] : [],
    };
  }

  function renderEvidence(hits) {
    state.currentHits = hits || [];
    el.evidenceCount.textContent = `${state.currentHits.length} hits`;
    el.evidenceList.innerHTML = "";

    if (state.currentHits.length === 0) {
      el.evidenceList.innerHTML = `<div class="evidence-empty">No matching passages found for the current query and scope.</div>`;
      return;
    }

    let imgOrdinal = 0;
    state.currentHits.forEach((h, i) => {
      const refNum = i + 1;
      let imgTag = "";
      if (h.kind === "image" && imgOrdinal < 2) {
        imgOrdinal += 1;
        imgTag = `img-${imgOrdinal}`;
      }

      const card = document.createElement("div");
      card.className = "evidence-card";
      card.dataset.ref = String(refNum);
      if (imgTag) card.dataset.imgRef = imgTag;

      const lexBadge = h.lexical_rank ? `<span class="badge badge-muted">BM25 #${h.lexical_rank}</span>` : "";
      const vecBadge = h.vector_rank ? `<span class="badge badge-muted">Vec #${h.vector_rank} (${h.cosine.toFixed(3)})</span>` : "";
      const imgBadge = imgTag ? `<span class="badge">[${imgTag}]</span>` : "";

      let mediaHTML = "";
      const rawURL = `/api/sources/${encodeURIComponent(h.source_id)}/raw`;
      const frameURL = `/api/chunks/${encodeURIComponent(h.chunk_id)}/frame`;
      if (h.kind === "image") {
        mediaHTML = `<img class="ev-thumb" src="${rawURL}" alt="${escapeHTML(h.source_name)}">`;
      } else if (h.kind === "video") {
        mediaHTML = `<img class="ev-thumb" src="${frameURL}" alt="${escapeHTML(h.source_name)} ${escapeHTML(h.heading || "")}">`;
      } else if (h.kind === "audio") {
        mediaHTML = `<audio class="ev-audio" controls src="${rawURL}"></audio>`;
      }

      card.innerHTML = `
        <div class="ev-head">
          <span class="ev-title"><span class="badge">[${refNum}]</span> ${escapeHTML(h.source_name)}</span>
          ${imgBadge}
        </div>
        <div class="ev-badges">
          <span class="badge">RRF ${h.score.toFixed(4)}</span>
          ${lexBadge}
          ${vecBadge}
        </div>
        <div class="ev-snippet"><strong>${escapeHTML(h.heading || "Passage")}:</strong> ${escapeHTML(h.content)}</div>
        ${mediaHTML}
      `;

      const thumb = card.querySelector(".ev-thumb");
      if (thumb) {
        thumb.addEventListener("click", () => {
          if (h.kind === "video") {
            openFramePreview(`${h.source_name} (${h.heading || "video"})`, frameURL, h.content);
          } else {
            openSourcePreview({ id: h.source_id, name: h.source_name, kind: "image" });
          }
        });
      }
      el.evidenceList.appendChild(card);
    });
  }

  function highlightEvidenceRef(ref) {
    const selector = ref.startsWith("img-")
      ? `.evidence-card[data-img-ref="${ref}"]`
      : `.evidence-card[data-ref="${ref}"]`;
    const card = el.evidenceList.querySelector(selector);
    if (!card) return;
    card.scrollIntoView({ behavior: "smooth", block: "nearest" });
    card.classList.add("highlight");
    setTimeout(() => card.classList.remove("highlight"), 1800);
  }

  function formatTelemetry(tel) {
    if (!tel) return "";
    const parts = [];
    if (tel.time_to_first_token_ms) parts.push(`TTFT ${tel.time_to_first_token_ms} ms`);
    if (tel.token_count) parts.push(`KV ${tel.token_count} tok`);
    if (tel.decode_tok_per_sec) parts.push(`Decode ${tel.decode_tok_per_sec.toFixed(1)} tok/s`);
    if (tel.duration_ms) parts.push(`Wall ${(tel.duration_ms / 1000).toFixed(2)}s`);
    return parts.join(" · ");
  }

  function setBusy(busy) {
    el.btnSend.disabled = busy;
    el.btnCompare.disabled = busy;
    el.btnStop.classList.toggle("hidden", !busy);
  }

  async function streamSSE(url, payload, onEvent) {
    state.abortController = new AbortController();
    setBusy(true);
    try {
      const res = await fetch(url, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
        signal: state.abortController.signal,
      });
      if (!res.ok) {
        const errObj = await res.json().catch(() => ({ error: res.statusText }));
        const err = new Error(errObj.error || res.statusText);
        err.code = errObj.code || "";
        throw err;
      }

      const reader = res.body.getReader();
      const decoder = new TextDecoder();
      let buffer = "";

      while (true) {
        const { value, done } = await reader.read();
        if (done) break;
        buffer += decoder.decode(value, { stream: true });
        const frames = buffer.split("\n\n");
        buffer = frames.pop() || "";
        for (const frame of frames) {
          parseSSEFrame(frame, onEvent);
        }
      }
      if (buffer.trim()) {
        parseSSEFrame(buffer, onEvent);
      }
    } finally {
      state.abortController = null;
      setBusy(false);
    }
  }

  function parseSSEFrame(frame, onEvent) {
    let eventName = "message";
    const dataLines = [];
    for (const line of frame.split("\n")) {
      if (line.startsWith("event:")) {
        eventName = line.slice(6).trim();
      } else if (line.startsWith("data:")) {
        dataLines.push(line.slice(5).trim());
      }
    }
    if (dataLines.length === 0) return;
    try {
      const data = JSON.parse(dataLines.join("\n"));
      onEvent(eventName, data);
    } catch {
      // Ignore partial frames.
    }
  }

  function appendUserMessage(text) {
    el.emptyState.classList.add("hidden");
    const div = document.createElement("div");
    div.className = "msg msg-user";
    div.innerHTML = `<div class="msg-header"><span>You</span></div><div class="msg-body">${escapeHTML(text)}</div>`;
    el.chatFeed.appendChild(div);
    el.chatFeed.scrollTop = el.chatFeed.scrollHeight;
  }

  function appendNoticeMessage(title, body) {
    el.emptyState.classList.add("hidden");
    const div = document.createElement("div");
    div.className = "msg msg-assistant msg-notice";
    div.innerHTML = `<div class="msg-header"><span>${escapeHTML(title)}</span></div><div class="msg-body">${escapeHTML(body)}</div>`;
    el.chatFeed.appendChild(div);
    el.chatFeed.scrollTop = el.chatFeed.scrollHeight;
  }

  function modelsNotReadyReply() {
    const m = state.models;
    if (!m) {
      return null;
    }
    if (m.phase === "error") {
      return {
        title: "know-now · Models Unavailable",
        text: `Local models could not be loaded (${m.error || "unknown error"}). Check the server logs and restart know-now.`,
      };
    }
    if (m.loading || !m.embedder_ready || (state.llmEnabled && !m.llm_ready)) {
      const detail = m.message ? ` (${m.message})` : "";
      return {
        title: "know-now · Models Loading",
        text: `Models are not available yet${detail}. Please wait until model loading completes, then ask your question again.`,
      };
    }
    return null;
  }

  async function runChat(question) {
    appendUserMessage(question);
    const notice = modelsNotReadyReply();
    if (notice) {
      appendNoticeMessage(notice.title, notice.text);
      return;
    }
    const params = getRetrievalParams();
    const thinking = el.chkThinking.checked;

    const msg = document.createElement("div");
    msg.className = "msg msg-assistant";
    const modeLabel = state.mode === "agentic" ? "Agentic Tools" : "Grounded Search";
    msg.innerHTML = `
      <div class="msg-header">
        <span>Gemma 4 · ${modeLabel}${thinking ? " + Thinking" : ""}</span>
      </div>
      <div class="tool-traces hidden"></div>
      <div class="msg-body">Thinking...</div>
      <div class="msg-telemetry hidden"></div>
    `;
    el.chatFeed.appendChild(msg);
    el.chatFeed.scrollTop = el.chatFeed.scrollHeight;

    const headerSpan = msg.querySelector(".msg-header span");
    const tracesEl = msg.querySelector(".tool-traces");
    const bodyEl = msg.querySelector(".msg-body");
    const telEl = msg.querySelector(".msg-telemetry");
    let rawText = "";

    try {
      await streamSSE("/api/chat", {
        question,
        mode: state.mode,
        thinking,
        ...params,
      }, (evName, ev) => {
        if (evName === "evidence" || ev.type === "evidence") {
          renderEvidence(ev.payload || []);
        } else if (ev.type === "tool_call") {
          tracesEl.classList.remove("hidden");
          const pill = document.createElement("div");
          pill.className = "tool-pill";
          pill.textContent = `tool -> ${ev.tool_name}(${ev.tool_args || "{}"})`;
          tracesEl.appendChild(pill);
        } else if (ev.type === "tool_result") {
          tracesEl.classList.remove("hidden");
          const pill = document.createElement("div");
          pill.className = "tool-pill";
          pill.textContent = `result <- ${ev.tool_name}: ${ev.tool_summary || "ok"}`;
          tracesEl.appendChild(pill);
        } else if (ev.type === "token") {
          rawText += ev.text || "";
          bodyEl.innerHTML = renderAnswerHTML(rawText);
          el.chatFeed.scrollTop = el.chatFeed.scrollHeight;
        } else if (ev.type === "done") {
          if (ev.text && !rawText) rawText = ev.text;
          bodyEl.innerHTML = renderAnswerHTML(rawText || "(empty reply)");
          const telStr = formatTelemetry(ev.telemetry);
          if (telStr) {
            telEl.textContent = telStr;
            telEl.classList.remove("hidden");
          }
        } else if (ev.type === "error") {
          bodyEl.textContent = `Error: ${ev.error}`;
        }
      });
    } catch (err) {
      if (err.name === "AbortError") {
        bodyEl.innerHTML = renderAnswerHTML(rawText + "\n[stopped]");
      } else if (err.code === "models_loading" || err.code === "models_failed") {
        msg.classList.add("msg-notice");
        if (headerSpan) {
          headerSpan.textContent = err.code === "models_failed"
            ? "know-now · Models Unavailable"
            : "know-now · Models Loading";
        }
        bodyEl.textContent = err.message;
      } else {
        bodyEl.textContent = `Error: ${err.message}`;
      }
    }
  }

  async function runCompare(question) {
    appendUserMessage(`[Compare Fast vs. Thinking] ${question}`);
    const notice = modelsNotReadyReply();
    if (notice) {
      appendNoticeMessage(notice.title, notice.text);
      return;
    }
    const params = getRetrievalParams();

    const grid = document.createElement("div");
    grid.className = "compare-grid";
    grid.innerHTML = `
      <div class="compare-lane" data-lane="fast">
        <div class="msg-header"><span>Pass 1 · Fast (No Thinking)</span></div>
        <div class="msg-body">Waiting...</div>
        <div class="msg-telemetry hidden"></div>
      </div>
      <div class="compare-lane" data-lane="thinking">
        <div class="msg-header"><span>Pass 2 · Reasoned (WithThinking)</span></div>
        <div class="msg-body">Queued after Fast pass...</div>
        <div class="msg-telemetry hidden"></div>
      </div>
    `;
    el.chatFeed.appendChild(grid);
    el.chatFeed.scrollTop = el.chatFeed.scrollHeight;

    const laneState = {
      fast: { text: "", body: grid.querySelector('[data-lane="fast"] .msg-body'), tel: grid.querySelector('[data-lane="fast"] .msg-telemetry') },
      thinking: { text: "", body: grid.querySelector('[data-lane="thinking"] .msg-body'), tel: grid.querySelector('[data-lane="thinking"] .msg-telemetry') },
    };

    try {
      await streamSSE("/api/compare", {
        question,
        ...params,
      }, (_, ev) => {
        if (ev.lane === "shared" && ev.type === "evidence") {
          renderEvidence(ev.payload || []);
          return;
        }
        const target = laneState[ev.lane];
        if (!target) return;
        if (ev.type === "token") {
          target.text += ev.text || "";
          target.body.innerHTML = renderAnswerHTML(target.text);
          el.chatFeed.scrollTop = el.chatFeed.scrollHeight;
        } else if (ev.type === "done") {
          if (ev.text && !target.text) target.text = ev.text;
          target.body.innerHTML = renderAnswerHTML(target.text || "(empty reply)");
          const telStr = formatTelemetry(ev.telemetry);
          if (telStr) {
            target.tel.textContent = telStr;
            target.tel.classList.remove("hidden");
          }
        } else if (ev.type === "error") {
          target.body.textContent = `Error: ${ev.error}`;
        }
      });
    } catch (err) {
      if (err.code === "models_loading" || err.code === "models_failed") {
        grid.remove();
        appendNoticeMessage(
          err.code === "models_failed" ? "know-now · Models Unavailable" : "know-now · Models Loading",
          err.message
        );
      } else {
        showToast(err.name === "AbortError" ? "Comparison stopped" : `Compare failed: ${err.message}`);
      }
    }
  }

  function formatBytes(n) {
    if (!n) return "0 B";
    if (n < 1024) return `${n} B`;
    if (n < 1024 * 1024) return `${(n / 1024).toFixed(1)} KB`;
    return `${(n / (1024 * 1024)).toFixed(1)} MB`;
  }

  async function syncFolders() {
    state.syncInFlight = true;
    renderIndexingStatus(state.indexing);
    scheduleNextPoll(400);
    try {
      const res = await fetch("/api/sync", { method: "POST" });
      const data = await res.json();
      if (!res.ok) throw new Error(data.error || "sync failed");
      const reps = data.reports || [];
      let idx = 0;
      let upd = 0;
      let unch = 0;
      let prn = 0;
      for (const r of reps) {
        idx += r.indexed || 0;
        upd += r.updated || 0;
        unch += r.unchanged || 0;
        prn += r.pruned || 0;
      }
      await refreshStatusAndSources({ suppressCompleteToast: true });
      showToast(`Sync complete: ${idx} added, ${upd} updated, ${unch} unchanged, ${prn} pruned`);
    } catch (err) {
      showToast(`Sync failed: ${err.message}`);
    } finally {
      state.syncInFlight = false;
      renderIndexingStatus(state.indexing);
      scheduleNextPoll();
    }
  }

  function bindEvents() {
    document.addEventListener("visibilitychange", () => {
      if (document.hidden) {
        clearTimeout(state.pollTimer);
        state.pollTimer = null;
      } else {
        refreshStatusAndSources({ silent: true });
      }
    });
    el.btnSync.addEventListener("click", syncFolders);
    el.collectionFilter.addEventListener("change", () => {
      state.selectedCollection = el.collectionFilter.value;
      renderSources();
    });

    el.dirForm.addEventListener("submit", addDirectory);

    el.btnSelectAll.addEventListener("click", () => {
      state.sources.forEach((s) => state.selectedIDs.add(s.id));
      renderSources();
    });
    el.btnSelectNone.addEventListener("click", () => {
      state.selectedIDs.clear();
      renderSources();
    });

    const setMode = (mode) => {
      state.mode = mode;
      el.modeHybrid.classList.toggle("active", mode === "hybrid");
      el.modeAgentic.classList.toggle("active", mode === "agentic");
      el.modeHint.textContent = mode === "agentic"
        ? "Agentic mode lets Gemma 4 invoke list_sources, search_knowledge, and read_document tools autonomously."
        : "Grounded mode retrieves top passages + matched diagrams via RRF before Gemma 4 streams.";
    };
    el.modeHybrid.addEventListener("click", () => setMode("hybrid"));
    el.modeAgentic.addEventListener("click", () => setMode("agentic"));

    el.btnClearChat.addEventListener("click", () => {
      Array.from(el.chatFeed.querySelectorAll(".msg, .compare-grid")).forEach((n) => n.remove());
      el.emptyState.classList.remove("hidden");
    });

    el.chatFeed.addEventListener("click", (e) => {
      const chip = e.target.closest(".chip");
      if (chip) {
        el.questionInput.value = chip.dataset.prompt || "";
        el.questionInput.focus();
        return;
      }
      const cite = e.target.closest(".cite-btn");
      if (cite && cite.dataset.cite) {
        highlightEvidenceRef(cite.dataset.cite);
      }
    });

    el.questionInput.addEventListener("keydown", (e) => {
      if (e.key === "Enter" && !e.shiftKey) {
        e.preventDefault();
        el.chatForm.requestSubmit();
      }
    });

    el.chatForm.addEventListener("submit", (e) => {
      e.preventDefault();
      const q = el.questionInput.value.trim();
      if (!q) return;
      el.questionInput.value = "";
      runChat(q);
    });

    el.btnCompare.addEventListener("click", () => {
      const q = el.questionInput.value.trim();
      if (!q) {
        showToast("Enter a question first to compare Fast vs. Thinking");
        return;
      }
      el.questionInput.value = "";
      runCompare(q);
    });

    el.btnStop.addEventListener("click", () => {
      if (state.abortController) state.abortController.abort();
    });

    el.optTopK.addEventListener("input", () => { el.valTopK.textContent = el.optTopK.value; });
    el.optAlpha.addEventListener("input", () => { el.valAlpha.textContent = Number(el.optAlpha.value).toFixed(2); });

    el.btnSearchOnly.addEventListener("click", async () => {
      const q = el.previewQuery.value.trim();
      if (!q) return;
      const res = await fetch("/api/search", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ query: q, ...getRetrievalParams() }),
      });
      const data = await res.json();
      if (!res.ok) {
        showToast(data.error || "search failed");
        return;
      }
      renderEvidence(data.hits || []);
    });

    el.btnCloseModal.addEventListener("click", () => el.previewModal.classList.add("hidden"));
    el.previewModal.addEventListener("click", (e) => {
      if (e.target === el.previewModal) el.previewModal.classList.add("hidden");
    });
  }

  initTheme();
  bindEvents();
  refreshStatusAndSources();
})();

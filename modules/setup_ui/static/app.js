(function () {
  const errorEl = document.getElementById("error-banner");
  const gpuWarningEl = document.getElementById("gpu-warning");
  const statusEl = document.getElementById("status");
  const saveBtn = document.getElementById("save-btn");
  const runBtn = document.getElementById("run-btn");
  const agentContainer = document.getElementById("agent-container");
  const modelsDirHint = document.getElementById("models-dir-hint");
  const runtimeLink = document.getElementById("runtime-link");

  let agents = [];
  let agentIdCounter = 1;
  let catalog = { models: [], mmproj: [] };
  let gpuBackends = { backends: [], recommended: "auto" };
  let agentColumns = new Map();
  let pollTimer = null;
  let redirectAfterRun = false;

  function defaultDraft() {
    return {
      main_model: "",
      main_mmproj: "",
      gpu_backend: "auto",
      build_mode: "rebuild",
      LLAMA_PORT: "8080",
      LLAMA_CTX_SIZE: "",
      LLAMA_BATCH_SIZE: "",
      LLAMA_NGL: "",
      LLAMA_SPEC_TYPE: "0",
      LLAMA_MODEL_DRAFT: "",
      LLAMA_SPEC_DRAFT_N_MAX: "",
      LLAMA_NP: "",
      LLAMA_MAX_TOKENS: "6000",
    };
  }

  function newAgentId() {
    const id = `agent-${agentIdCounter}`;
    agentIdCounter += 1;
    return id;
  }

  function isMtpEnabled(specValue) {
    const lower = String(specValue || "").toLowerCase().trim();
    return ["1", "true", "yes", "on", "y", "draft-mtp", "mtp"].includes(lower);
  }

  function showError(msg) {
    if (!msg) {
      errorEl.hidden = true;
      errorEl.textContent = "";
      return;
    }
    errorEl.hidden = false;
    errorEl.textContent = msg;
  }

  function updateGpuWarning() {
    if (!gpuWarningEl) return;
    const gpuAgents = agents.filter((a) => {
      const backend = (a.draft.gpu_backend || "auto").toLowerCase();
      return backend === "nvidia" || backend === "vulkan" || backend === "auto";
    });
    if (gpuAgents.length >= 2) {
      gpuWarningEl.hidden = false;
      gpuWarningEl.textContent =
        `${gpuAgents.length} agents may use GPU acceleration. Multiple GPU agents can exhaust VRAM — consider CPU for some agents or lower GPU layers.`;
      return;
    }
    gpuWarningEl.hidden = true;
    gpuWarningEl.textContent = "";
  }

  function optionLabel(file) {
    const name = file.name || file.rel_path || "";
    const size = file.size_label ? ` (${file.size_label})` : "";
    return `${name}${size}`;
  }

  function dirPrefixFromSegments(segments) {
    if (!segments.length) return "";
    return segments.join("/") + "/";
  }

  function listDirContents(files, dirPrefix) {
    const prefix = dirPrefix ? dirPrefix.replace(/\/?$/, "/") : "";
    const folders = new Set();
    const filesHere = [];

    for (const file of files) {
      const rel = (file.rel_path || "").replace(/\\/g, "/");
      if (prefix && !rel.startsWith(prefix)) continue;
      const rest = prefix ? rel.slice(prefix.length) : rel;
      if (!rest) continue;
      const slash = rest.indexOf("/");
      if (slash === -1) {
        filesHere.push(file);
      } else {
        folders.add(rest.slice(0, slash));
      }
    }

    return {
      folders: [...folders].sort((a, b) => a.localeCompare(b)),
      files: filesHere.sort((a, b) => (a.name || "").localeCompare(b.name || "")),
    };
  }

  function segmentsFromPath(relPath) {
    if (!relPath) return [];
    const parts = relPath.replace(/\\/g, "/").split("/");
    return parts.length > 1 ? parts.slice(0, -1) : [];
  }

  function createPathBrowser(container, options) {
    const files = options.files || [];
    let segments = [];
    let file = "";

    function syncFromPath(relPath) {
      const path = (relPath || "").replace(/\\/g, "/");
      if (!path) {
        segments = [];
        file = "";
        return;
      }
      segments = segmentsFromPath(path);
      file = path;
    }

    function render() {
      container.innerHTML = "";
      const levelCount = segments.length + 1;

      for (let i = 0; i < levelCount; i += 1) {
        const prefix = dirPrefixFromSegments(segments.slice(0, i));
        const { folders, files: filesHere } = listDirContents(files, prefix);

        const level = document.createElement("label");
        level.className = "field path-level select-field";

        const span = document.createElement("span");
        if (i === 0) {
          span.textContent = options.rootLabel || "Location";
        } else {
          span.textContent = `Inside ${segments[i - 1]}`;
        }

        const select = document.createElement("select");
        const emptyLabel = i === 0
          ? (options.optional ? "— None —" : "— Select folder or file —")
          : "— Back —";
        select.innerHTML = `<option value="">${emptyLabel}</option>`;

        folders.forEach((name) => {
          const opt = document.createElement("option");
          opt.value = `dir:${name}`;
          opt.textContent = `${name}/`;
          if (i < segments.length && segments[i] === name) {
            opt.selected = true;
          }
          select.appendChild(opt);
        });

        filesHere.forEach((entry) => {
          const value = entry.rel_path || "";
          const opt = document.createElement("option");
          opt.value = `file:${value}`;
          opt.textContent = optionLabel(entry);
          if (file === value) opt.selected = true;
          select.appendChild(opt);
        });

        if (file && i === levelCount - 1) {
          const known = files.some((f) => (f.rel_path || "") === file);
          if (!known && !filesHere.some((f) => (f.rel_path || "") === file)) {
            const opt = document.createElement("option");
            opt.value = `file:${file}`;
            opt.textContent = file;
            opt.selected = true;
            select.appendChild(opt);
          }
        }

        select.addEventListener("change", () => {
          const val = select.value;
          if (!val) {
            segments = segments.slice(0, i);
            file = "";
          } else if (val.startsWith("dir:")) {
            const name = val.slice(4);
            segments = segments.slice(0, i).concat(name);
            file = "";
          } else if (val.startsWith("file:")) {
            const path = val.slice(5);
            file = path;
            segments = segmentsFromPath(path);
          }
          render();
        });

        level.appendChild(span);
        level.appendChild(select);
        container.appendChild(level);
      }

      if (file) {
        const summary = document.createElement("p");
        summary.className = "path-selected";
        summary.textContent = `Selected: ${file}`;
        container.appendChild(summary);
      }
    }

    syncFromPath(options.initial || "");
    render();

    return {
      getValue() {
        return file;
      },
      setValue(relPath) {
        syncFromPath(relPath || "");
        render();
      },
    };
  }

  function fillGpuBackends(selectEl, selected) {
    selectEl.innerHTML = "";
    (gpuBackends.backends || []).forEach((b) => {
      const opt = document.createElement("option");
      opt.value = b.id;
      opt.textContent = b.available ? b.label : `${b.label} (unavailable)`;
      opt.disabled = !b.available;
      if (b.id === (selected || gpuBackends.recommended || "auto")) {
        opt.selected = true;
      }
      selectEl.appendChild(opt);
    });
  }

  async function fetchJson(url, options) {
    const resp = await fetch(url, options);
    const data = await resp.json().catch(() => ({}));
    if (!resp.ok) {
      throw new Error(data.error || `Request failed (${resp.status})`);
    }
    return data;
  }

  async function postJson(url, body) {
    return fetchJson(url, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    });
  }

  function validatePort(val) {
    const s = String(val || "").trim();
    if (!s) return "";
    if (!/^\d+$/.test(s)) return "Port must be a number.";
    const n = parseInt(s, 10);
    if (n < 1 || n > 65535) return "Port must be between 1 and 65535.";
    return "";
  }

  function readAgentFromColumn(agent) {
    const col = agentColumns.get(agent.id);
    if (!col) return;
    const draft = agent.draft;
    draft.main_model = col.mainModelBrowser.getValue();
    draft.main_mmproj = col.mmprojBrowser.getValue();
    draft.LLAMA_MODEL_DRAFT = col.draftModelBrowser.getValue();
    draft.gpu_backend = col.gpuBackendSelect.value || "auto";
    draft.build_mode = col.buildModeSelect.value || "rebuild";
    draft.LLAMA_SPEC_TYPE = col.mtpToggle.checked ? "1" : "0";

    col.section.querySelectorAll("[data-key]").forEach((el) => {
      const key = el.getAttribute("data-key");
      if (key) draft[key] = el.value.trim();
    });
    agent.label = col.labelInput.value.trim() || agent.label;
  }

  function readAgentsFromDOM() {
    agents.forEach(readAgentFromColumn);
    updateGpuWarning();
  }

  function applyAgentToColumn(agent) {
    const col = agentColumns.get(agent.id);
    if (!col) return;
    const draft = agent.draft;
    col.labelInput.value = agent.label || "";
    col.mainModelBrowser.setValue(draft.main_model || "");
    col.mmprojBrowser.setValue(draft.main_mmproj || "");
    col.draftModelBrowser.setValue(draft.LLAMA_MODEL_DRAFT || "");
    fillGpuBackends(col.gpuBackendSelect, draft.gpu_backend || "auto");
    col.buildModeSelect.value = draft.build_mode || "rebuild";

    const mtpOn = isMtpEnabled(draft.LLAMA_SPEC_TYPE);
    col.mtpToggle.checked = mtpOn;
    col.mtpPanel.hidden = !mtpOn;

    col.section.querySelectorAll("[data-key]").forEach((el) => {
      const key = el.getAttribute("data-key");
      if (key && draft[key] !== undefined) {
        el.value = draft[key];
      }
    });
    updateAgentStatusUI(agent);
  }

  function nextAvailablePort() {
    const used = new Set(agents.map((a) => String(a.draft.LLAMA_PORT || "").trim()).filter(Boolean));
    let port = 8080;
    while (used.has(String(port))) port += 1;
    return String(port);
  }

  function validateAgents() {
    readAgentsFromDOM();
    if (!agents.length) return "Add at least one agent.";
    const seenPorts = new Map();
    for (const agent of agents) {
      const label = agent.label || agent.id;
      if (!agent.draft.main_model) return `${label}: choose a language model.`;
      const portErr = validatePort(agent.draft.LLAMA_PORT);
      if (portErr) return `${label} host port: ${portErr}`;
      const port = String(agent.draft.LLAMA_PORT).trim();
      if (seenPorts.has(port)) {
        return `Duplicate host port ${port} (${seenPorts.get(port)} and ${label}).`;
      }
      seenPorts.set(port, label);
    }
    return "";
  }

  function agentsPayload() {
    return {
      agents: agents.map((agent) => ({
        id: agent.id,
        label: agent.label,
        draft: { ...agent.draft },
      })),
    };
  }

  function isRuntimeReady(status) {
    if (status.healthy_count > 0) return true;
    return status.phase === "running" && status.llama_healthy;
  }

  function updateRuntimeLink(status) {
    if (!runtimeLink) return;
    runtimeLink.hidden = !isRuntimeReady(status);
  }

  function maybeRedirectToRuntime(status) {
    if (!redirectAfterRun || !isRuntimeReady(status)) return;
    redirectAfterRun = false;
    window.location.href = "/runtime";
  }

  function updateAgentStatusUI(agent) {
    const col = agentColumns.get(agent.id);
    if (!col) return;
    const dot = col.statusDot;
    const phase = agent.phase || "idle";
    dot.className = "agent-status-dot";
    if (phase === "running" && agent.llama_healthy) {
      dot.classList.add("ok");
      col.statusText.textContent = `:${agent.llama_port || agent.draft.LLAMA_PORT}`;
    } else if (phase === "running") {
      dot.classList.add("starting");
      col.statusText.textContent = "starting";
    } else if (phase === "starting") {
      dot.classList.add("starting");
      col.statusText.textContent = "starting";
    } else if (phase === "error") {
      dot.classList.add("bad");
      col.statusText.textContent = "error";
    } else {
      col.statusText.textContent = "idle";
    }
  }

  function updateStatus(status) {
    const phase = status.phase || "idle";
    const healthy = status.healthy_count || 0;
    const total = status.agent_count || agents.length || 1;
    updateRuntimeLink(status);

    (status.agents || []).forEach((remote) => {
      const local = agents.find((a) => a.id === remote.id);
      if (local) {
        local.phase = remote.phase;
        local.llama_healthy = remote.llama_healthy;
        local.llama_port = remote.llama_port;
        local.error = remote.error;
        updateAgentStatusUI(local);
      }
    });

    if (phase === "running" && healthy > 0) {
      statusEl.textContent = healthy === total
        ? `Running (${healthy}/${total} agents healthy)`
        : `Running (${healthy}/${total} agents healthy)`;
      statusEl.className = "status ok";
      return;
    }
    if (phase === "running") {
      statusEl.textContent = `Starting agents…`;
      statusEl.className = "status";
      return;
    }
    if (phase === "starting") {
      statusEl.textContent = "Starting Docker containers…";
      statusEl.className = "status";
      return;
    }
    if (phase === "error") {
      statusEl.textContent = status.error || "Error";
      statusEl.className = "status bad";
      return;
    }
    statusEl.textContent = "Ready";
    statusEl.className = "status";
  }

  async function pollStatus() {
    try {
      const status = await fetchJson("/api/status");
      if (Array.isArray(status.agents) && status.agents.length) {
        status.agents.forEach((remote) => {
          const local = agents.find((a) => a.id === remote.id);
          if (local && remote.draft) {
            Object.assign(local.draft, remote.draft);
            local.label = remote.label || local.label;
          }
        });
      }
      updateStatus(status);
      maybeRedirectToRuntime(status);
      if (status.phase === "running" && (status.healthy_count || 0) < (status.agent_count || 1)) {
        if (!pollTimer) pollTimer = setInterval(pollStatus, 2000);
      } else if (status.phase === "starting") {
        if (!pollTimer) pollTimer = setInterval(pollStatus, 2000);
      } else {
        if (pollTimer) {
          clearInterval(pollTimer);
          pollTimer = null;
        }
      }
      if (status.error && status.phase === "error") {
        showError(status.error);
      }
    } catch (_) {
      /* ignore transient poll errors */
    }
  }

  function createAgentColumn(agent) {
    const section = document.createElement("section");
    section.className = "agent-column card";
    section.dataset.agentId = agent.id;

    section.innerHTML = `
      <header class="agent-column-header">
        <span class="agent-status-dot" aria-hidden="true"></span>
        <input type="text" class="agent-label-input" value="${agent.label || ""}" aria-label="Agent label">
        <span class="agent-status-text"></span>
        <button type="button" class="agent-remove-btn btn secondary" title="Remove agent">×</button>
      </header>

      <div class="agent-section">
        <h2>Model</h2>
        <div class="path-browser main-model-browser" aria-label="Language model browser"></div>
      </div>

      <div class="agent-section">
        <h2>Server options</h2>
        <div class="options-grid compact-grid">
          <label class="field option-field">
            <span>Host port</span>
            <input type="text" data-key="LLAMA_PORT" placeholder="8080">
          </label>
          <label class="field option-field">
            <span>Context size</span>
            <input type="text" data-key="LLAMA_CTX_SIZE" placeholder="model default">
          </label>
          <label class="field option-field">
            <span>Batch size</span>
            <input type="text" data-key="LLAMA_BATCH_SIZE" placeholder="2048">
          </label>
          <label class="field option-field">
            <span>GPU layers</span>
            <input type="text" data-key="LLAMA_NGL" placeholder="auto">
          </label>
          <label class="field option-field">
            <span>Parallel count</span>
            <input type="text" data-key="LLAMA_NP" placeholder="1">
          </label>
        </div>
        <label class="field select-field">
          <span>GPU backend</span>
          <select class="gpu-backend-select"></select>
        </label>
        <label class="field select-field">
          <span>Docker build</span>
          <select class="build-mode-select">
            <option value="existing">Use existing image</option>
            <option value="rebuild" selected>Rebuild image</option>
            <option value="no-cache">Full rebuild (no cache)</option>
          </select>
        </label>
      </div>

      <div class="agent-section">
        <h2>MTP</h2>
        <label class="toggle-field">
          <input type="checkbox" class="mtp-toggle">
          <span>Enable MTP</span>
        </label>
        <div class="mtp-panel mtp-draft-panel" hidden>
          <label class="field option-field">
            <span>Spec draft n-max</span>
            <input type="text" data-key="LLAMA_SPEC_DRAFT_N_MAX" placeholder="1">
          </label>
          <div class="path-browser-wrap">
            <span class="field-label">Draft model (.gguf)</span>
            <div class="path-browser draft-model-browser" aria-label="Draft model browser"></div>
          </div>
        </div>
      </div>

      <div class="agent-section">
        <h2>Vision / mmproj</h2>
        <div class="path-browser-wrap">
          <div class="path-browser mmproj-browser" aria-label="mmproj browser"></div>
        </div>
      </div>

      <div class="agent-section">
        <h2>Output tokens</h2>
        <label class="field option-field">
          <span>Max output tokens</span>
          <input type="text" data-key="LLAMA_MAX_TOKENS" placeholder="6000">
        </label>
      </div>`;

    const col = {
      section,
      labelInput: section.querySelector(".agent-label-input"),
      statusDot: section.querySelector(".agent-status-dot"),
      statusText: section.querySelector(".agent-status-text"),
      removeBtn: section.querySelector(".agent-remove-btn"),
      gpuBackendSelect: section.querySelector(".gpu-backend-select"),
      buildModeSelect: section.querySelector(".build-mode-select"),
      mtpToggle: section.querySelector(".mtp-toggle"),
      mtpPanel: section.querySelector(".mtp-panel"),
      mainModelBrowser: createPathBrowser(section.querySelector(".main-model-browser"), {
        files: catalog.models || [],
        rootLabel: "Models folder",
        initial: agent.draft.main_model,
      }),
      draftModelBrowser: createPathBrowser(section.querySelector(".draft-model-browser"), {
        files: catalog.models || [],
        rootLabel: "Draft model folder",
        optional: true,
        initial: agent.draft.LLAMA_MODEL_DRAFT,
      }),
      mmprojBrowser: createPathBrowser(section.querySelector(".mmproj-browser"), {
        files: catalog.mmproj || [],
        rootLabel: "mmproj folder",
        optional: true,
        initial: agent.draft.main_mmproj,
      }),
    };

    fillGpuBackends(col.gpuBackendSelect, agent.draft.gpu_backend || "auto");
    col.buildModeSelect.value = agent.draft.build_mode || "rebuild";

    col.mtpToggle.addEventListener("change", () => {
      col.mtpPanel.hidden = !col.mtpToggle.checked;
      if (!col.mtpToggle.checked) {
        agent.draft.LLAMA_SPEC_TYPE = "0";
        agent.draft.LLAMA_MODEL_DRAFT = "";
        col.draftModelBrowser.setValue("");
      } else {
        agent.draft.LLAMA_SPEC_TYPE = "1";
      }
      showError("");
    });

    col.gpuBackendSelect.addEventListener("change", updateGpuWarning);
    col.removeBtn.addEventListener("click", () => removeAgent(agent.id));
    col.removeBtn.disabled = agents.length <= 1;

    agentColumns.set(agent.id, col);
    applyAgentToColumn(agent);
    return section;
  }

  function createAddPlaceholder() {
    const section = document.createElement("section");
    section.className = "agent-column agent-add-placeholder";
    section.innerHTML = `
      <div class="agent-add-inner">
        <span class="agent-add-icon">+</span>
        <p class="agent-add-title">Add Agent</p>
        <p class="hint">Clone config from last agent with next port</p>
      </div>`;
    section.addEventListener("click", () => addAgent());
    return section;
  }

  function renderAgents() {
    agentColumns.clear();
    agentContainer.innerHTML = "";
    agents.forEach((agent) => {
      agentContainer.appendChild(createAgentColumn(agent));
    });
    agentContainer.appendChild(createAddPlaceholder());
    updateGpuWarning();
  }

  function addAgent() {
    readAgentsFromDOM();
    const source = agents[agents.length - 1];
    const draft = source ? JSON.parse(JSON.stringify(source.draft)) : defaultDraft();
    draft.LLAMA_PORT = nextAvailablePort();
    const id = newAgentId();
    const agent = {
      id,
      label: `Agent ${agents.length + 1}`,
      draft,
      phase: "idle",
      llama_healthy: false,
    };
    agents.push(agent);

    const placeholder = agentContainer.querySelector(".agent-add-placeholder");
    const col = createAgentColumn(agent);
    agents.forEach((a) => {
      const c = agentColumns.get(a.id);
      if (c) c.removeBtn.disabled = agents.length <= 1;
    });
    if (placeholder) {
      agentContainer.insertBefore(col, placeholder);
    } else {
      agentContainer.appendChild(col);
    }
    col.scrollIntoView({ behavior: "smooth", inline: "end", block: "nearest" });
    updateGpuWarning();
  }

  function removeAgent(agentId) {
    if (agents.length <= 1) return;
    agents = agents.filter((a) => a.id !== agentId);
    agentColumns.delete(agentId);
    renderAgents();
  }

  function mergeDefaultsIntoDraft(draft, defaults) {
    if (defaults.main_model) draft.main_model = defaults.main_model;
    if (defaults.main_mmproj) draft.main_mmproj = defaults.main_mmproj;
    if (defaults.llama_port) draft.LLAMA_PORT = defaults.llama_port;
    if (defaults.gpu_backend) draft.gpu_backend = defaults.gpu_backend;
    if (defaults.draft_model) draft.LLAMA_MODEL_DRAFT = defaults.draft_model;

    const lang = defaults.language || {};
    (lang.fields || []).forEach((f) => {
      if (lang.values && lang.values[f.key] !== undefined && !draft[f.key]) {
        draft[f.key] = lang.values[f.key];
      }
    });

    const agentDefaults = defaults.flow_agent || {};
    (agentDefaults.fields || []).forEach((f) => {
      if (agentDefaults.values && agentDefaults.values[f.key]) {
        draft[f.key] = agentDefaults.values[f.key];
      }
    });
  }

  function initAgentsFromStatus(status, defaults) {
    if (Array.isArray(status.agents) && status.agents.length) {
      agents = status.agents.map((remote, idx) => ({
        id: remote.id || `agent-${idx + 1}`,
        label: remote.label || `Agent ${idx + 1}`,
        draft: { ...defaultDraft(), ...(remote.draft || {}) },
        phase: remote.phase || "idle",
        llama_healthy: Boolean(remote.llama_healthy),
        llama_port: remote.llama_port,
      }));
    } else {
      const draft = defaultDraft();
      mergeDefaultsIntoDraft(draft, defaults);
      if (status.draft && Object.keys(status.draft).length) {
        Object.assign(draft, status.draft);
      }
      agents = [{ id: "agent-1", label: "Agent 1", draft, phase: status.phase || "idle", llama_healthy: false }];
    }

    agents.forEach((agent) => {
      const match = /^agent-(\d+)$/.exec(agent.id);
      if (match) {
        agentIdCounter = Math.max(agentIdCounter, parseInt(match[1], 10) + 1);
      }
    });
  }

  function initHorizontalScroll() {
    agentContainer.addEventListener("wheel", (evt) => {
      if (evt.deltaY !== 0) {
        evt.preventDefault();
        agentContainer.scrollLeft += evt.deltaY;
      }
    }, { passive: false });
  }

  async function loadCatalog() {
    const [models, defaults, gpu, status] = await Promise.all([
      fetchJson("/api/models"),
      fetchJson("/api/config/defaults"),
      fetchJson("/api/config/gpu-backends"),
      fetchJson("/api/status"),
    ]);

    catalog = models;
    gpuBackends = gpu;
    modelsDirHint.textContent = `Models directory: ${models.models_dir || "(not found)"}`;
    initAgentsFromStatus(status, defaults);
    renderAgents();
    updateStatus(status);
    initHorizontalScroll();
  }

  saveBtn.addEventListener("click", async () => {
    const err = validateAgents();
    if (err) {
      showError(err);
      return;
    }
    showError("");
    saveBtn.disabled = true;
    try {
      await postJson("/api/configure", agentsPayload());
      statusEl.textContent = "Configuration saved";
    } catch (e) {
      showError(e.message);
    } finally {
      saveBtn.disabled = false;
    }
  });

  runBtn.addEventListener("click", async () => {
    const err = validateAgents();
    if (err) {
      showError(err);
      return;
    }
    showError("");
    runBtn.disabled = true;
    saveBtn.disabled = true;
    try {
      const result = await postJson("/api/run", agentsPayload());
      statusEl.textContent = result.message || "Starting…";
      redirectAfterRun = true;
      await pollStatus();
      if (!pollTimer) pollTimer = setInterval(pollStatus, 2000);
    } catch (e) {
      showError(e.message);
    } finally {
      runBtn.disabled = false;
      saveBtn.disabled = false;
    }
  });

  loadCatalog().catch((e) => {
    showError(e.message);
    statusEl.textContent = "Failed to load";
    statusEl.className = "status bad";
  });
})();

(function () {
  const THREADS_STORAGE_KEY = "harness_runtime_threads";
  const LEGACY_STORAGE_KEY = "harness_runtime_chat";
  const BANNER_DISMISS_KEY = "harness_metrics_banner_dismiss";
  const HISTORY_MAX = 60;
  const TYPEWRITER_MS = 5;

  const threadContainer = document.getElementById("thread-container");
  const addThreadBtn = document.getElementById("add-thread-btn");
  const broadcastInput = document.getElementById("broadcast-input");
  const broadcastBtn = document.getElementById("broadcast-btn");
  const statusPill = document.getElementById("runtime-status-pill");
  const statusText = document.getElementById("runtime-status-text");
  const metricsBanner = document.getElementById("metrics-banner");
  const metricsBannerDismiss = document.getElementById("metrics-banner-dismiss");

  let threads = [];
  let nextThreadNum = 1;
  let lastRequest = null;
  let draft = {};
  let availableAgents = [];
  let modelId = "";
  let pollTimer = null;
  let lastTelemetry = null;
  let threadIdCounter = 1;
  let openConfigThreadId = null;

  const history = {
    slotUtil: [],
    promptVel: [],
    genVel: [],
  };

  const STAT_TIPS = {
    path: "Filesystem path to the GGUF model loaded by llama-server.",
    params: "Parameter count from the model metadata.",
    size: "On-disk size of the loaded model file.",
    "ctx-current": "Active context window (n_ctx) configured for this server instance.",
    "ctx-train": "Maximum context length the model was trained for.",
    "total-slots": "Number of parallel request slots (-np).",
    "slot-util": "Share of slots currently processing requests.",
    "slot-p95": "95th percentile slot utilization over the last ~60 seconds.",
    "slot-peak": "Highest slot utilization seen in the rolling window.",
    "queue-pressure": "Deferred requests relative to total slot capacity.",
    processing: "Number of requests actively being processed right now.",
    deferred: "Number of requests waiting in the queue.",
    sleeping: "Whether the server is in idle sleep mode to save resources.",
    "busy-slots": "Average number of busy slots per decode step.",
    "batching-eff": "How fully available slots are utilized during decode.",
    "decode-total": "Cumulative decode operations since server start.",
    "tokens-max": "Peak token count seen in a single batch.",
    "prompt-vel": "Prompt tokens processed per second (global metrics or last request).",
    "prompt-total": "Total prompt tokens processed since server start.",
    "prompt-lat": "Average milliseconds per prompt token.",
    "gen-vel": "Generated tokens produced per second.",
    "gen-total": "Total generated tokens since server start.",
    "gen-lat": "Average milliseconds per generated token.",
    "cache-reuse": "Share of prompt tokens served from the KV cache instead of recomputed.",
    "tokens-used": "Context tokens used by the most recent chat request.",
    "total-req-tokens": "Prompt plus completion tokens for the most recent request.",
    "slot-id-task": "Slot index and internal task identifier.",
    "slot-dec-rem": "Tokens decoded versus remaining in the active slot.",
    "slot-state": "Whether the slot is actively processing or idle.",
    "slot-params": "Request parameters: max_tokens, temperature, and LoRA adapter.",
    "req-cache-n": "Tokens read from KV cache for the last request.",
    "req-prompt-n": "Prompt tokens computed (not cached) for the last request.",
    "req-pred-n": "Tokens generated in the last request.",
    "req-p-per-s": "Prompt processing speed for the last request.",
    "req-g-per-s": "Generation speed for the last request.",
    "req-cached-pct": "Percentage of prompt tokens served from cache.",
    "req-stop-type": "Why generation stopped (length, stop token, etc.).",
    "req-truncated": "Whether the request was truncated due to context limits.",
  };

  function initStatTips() {
    const tip = document.getElementById("stat-tooltip");
    if (!tip) return;

    const margin = 8;

    function hideTip() {
      tip.classList.add("hidden");
      tip.setAttribute("aria-hidden", "true");
    }

    function positionTip(anchor) {
      const rect = anchor.getBoundingClientRect();
      tip.style.visibility = "hidden";
      tip.classList.remove("hidden");
      const tipRect = tip.getBoundingClientRect();

      let left = rect.left - tipRect.width - margin;
      let top = rect.top + rect.height / 2 - tipRect.height / 2;

      if (left < margin) {
        left = rect.right + margin;
      }
      if (left + tipRect.width > window.innerWidth - margin) {
        left = Math.max(margin, window.innerWidth - tipRect.width - margin);
      }
      if (top < margin) {
        top = rect.bottom + margin;
      }
      if (top + tipRect.height > window.innerHeight - margin) {
        top = rect.top - tipRect.height - margin;
      }
      top = Math.max(margin, Math.min(top, window.innerHeight - tipRect.height - margin));

      tip.style.left = `${left}px`;
      tip.style.top = `${top}px`;
      tip.style.visibility = "visible";
    }

    document.querySelectorAll("[data-stat-tip]").forEach((el) => {
      el.addEventListener("mouseenter", () => {
        const text = STAT_TIPS[el.getAttribute("data-stat-tip")];
        if (!text) return;
        tip.textContent = text;
        tip.setAttribute("aria-hidden", "false");
        positionTip(el);
      });
      el.addEventListener("mouseleave", hideTip);
    });
  }

  function $(id) {
    return document.getElementById(id);
  }

  function newThreadId() {
    const id = `thread-${threadIdCounter}`;
    threadIdCounter += 1;
    return id;
  }

  function getThread(threadId) {
    return threads.find((t) => t.id === threadId);
  }

  function threadStatus(thread) {
    if (thread.streaming) return "processing";
    const hasAssistant = thread.messages.some((m) => m.role === "assistant");
    if (hasAssistant) return "complete";
    return "idle";
  }

  function statusLabel(status) {
    if (status === "processing") return "PROCESSING";
    if (status === "complete") return "COMPLETE";
    return "IDLE";
  }

  function statusBadgeClasses(status) {
    if (status === "processing") {
      return "border-primary/30 text-primary";
    }
    if (status === "complete") {
      return "border-outline text-outline";
    }
    return "border-outline-variant text-on-surface-variant";
  }

  function createTypewriter(onUpdate) {
    let full = "";
    let shown = 0;
    let timer = null;
    let streamEnded = false;
    let drainResolve = null;

    function tick() {
      if (shown < full.length) {
        shown += 1;
        onUpdate(full.slice(0, shown));
        timer = setTimeout(tick, TYPEWRITER_MS);
        return;
      }
      timer = null;
      if (streamEnded && drainResolve) {
        const resolve = drainResolve;
        drainResolve = null;
        resolve();
      }
    }

    function startIfNeeded() {
      if (!timer && shown < full.length) tick();
    }

    return {
      append(text) {
        if (!text) return;
        full += text;
        startIfNeeded();
      },
      setInstant(text) {
        full = text || "";
        shown = full.length;
        if (timer) clearTimeout(timer);
        timer = null;
        streamEnded = false;
        drainResolve = null;
        onUpdate(full);
      },
      markStreamEnded() {
        streamEnded = true;
        if (shown >= full.length && drainResolve) {
          const resolve = drainResolve;
          drainResolve = null;
          resolve();
        }
      },
      drain() {
        streamEnded = true;
        if (shown >= full.length) return Promise.resolve();
        return new Promise((resolve) => {
          drainResolve = resolve;
          startIfNeeded();
        });
      },
      stop() {
        if (timer) clearTimeout(timer);
        timer = null;
        streamEnded = true;
        if (drainResolve) {
          const resolve = drainResolve;
          drainResolve = null;
          resolve();
        }
      },
      getFull() {
        return full;
      },
      getShown() {
        return full.slice(0, shown);
      },
    };
  }

  function extractReasoningDelta(chunk) {
    return chunk.choices?.[0]?.delta?.reasoning_content || "";
  }

  function splitReasoningTags(text) {
    if (!text) return { reasoning: "", content: "" };
    const openThink = "<" + "think" + ">";
    const closeThink = "<" + "/" + "think" + ">";
    const thinkRe = new RegExp(openThink + "([\\s\\S]*?)" + closeThink, "i");
    const thinkBlock = text.match(thinkRe);
    if (thinkBlock) {
      return {
        reasoning: thinkBlock[1].trim(),
        content: (text.slice(0, thinkBlock.index) + text.slice(thinkBlock.index + thinkBlock[0].length)).trim(),
      };
    }
    const redactedMatch = text.match(/<think>([\s\S]*?)<\/redacted_thinking>/i);
    if (redactedMatch) {
      return {
        reasoning: redactedMatch[1].trim(),
        content: (text.slice(0, redactedMatch.index) + text.slice(redactedMatch.index + redactedMatch[0].length)).trim(),
      };
    }
    return { reasoning: "", content: text };
  }

  function normalizeAssistantFields(reasoning, content) {
    let r = reasoning || "";
    let c = content || "";
    if (!r && c) {
      const split = splitReasoningTags(c);
      if (split.reasoning) {
        r = split.reasoning;
        c = split.content;
      }
    }
    return { reasoning: r, content: c };
  }

  function createAssistantBubbleParts(bubble) {
    const wrap = document.createElement("div");
    wrap.className = "assistant-body";

    const reasoningBlock = document.createElement("div");
    reasoningBlock.className = "reasoning-block hidden";

    const reasoningHeader = document.createElement("div");
    reasoningHeader.className = "flex items-center gap-2 mb-2 opacity-60";
    reasoningHeader.innerHTML = '<span class="material-symbols-outlined text-[14px]">psychology</span><span class="text-[10px] font-label-caps uppercase tracking-wider">Reasoning</span>';

    const reasoningBox = document.createElement("div");
    reasoningBox.className = "bg-surface-container-low/50 border border-outline-variant/10 rounded-xl p-4 mb-4";

    const reasoningText = document.createElement("p");
    reasoningText.className = "reasoning-text font-body-md text-on-surface-variant/80 leading-relaxed italic m-0 whitespace-pre-wrap";

    reasoningBox.appendChild(reasoningText);
    reasoningBlock.appendChild(reasoningHeader);
    reasoningBlock.appendChild(reasoningBox);

    const answerText = document.createElement("p");
    answerText.className = "answer-body font-body-md text-on-surface leading-relaxed m-0 whitespace-pre-wrap";

    wrap.appendChild(reasoningBlock);
    wrap.appendChild(answerText);
    bubble.appendChild(wrap);

    return { reasoningBlock, reasoningText, answerText };
  }

  function updateAssistantBubbleParts(parts, reasoning, content) {
    if (!parts) return;
    const hasReasoning = Boolean(reasoning);
    parts.reasoningBlock.classList.toggle("hidden", !hasReasoning);
    parts.reasoningText.textContent = reasoning || "";
    parts.answerText.textContent = content || "";
  }

  function dash(val, formatter) {
    if (val === null || val === undefined || val === "") return "—";
    return formatter ? formatter(val) : String(val);
  }

  function abbrev(n) {
    if (n === null || n === undefined) return "—";
    const v = Number(n);
    if (Number.isNaN(v)) return "—";
    if (v >= 1_000_000) return `${(v / 1_000_000).toFixed(1)}M`;
    if (v >= 1_000) return `${(v / 1_000).toFixed(1)}k`;
    return String(Math.round(v));
  }

  function formatPct(ratio, decimals) {
    if (ratio === null || ratio === undefined) return "—";
    const d = decimals !== undefined ? decimals : 0;
    return `${(ratio * 100).toFixed(d)}%`;
  }

  function formatTokensPerSec(n) {
    if (n === null || n === undefined) return "—";
    if (n >= 1000) return `${(n / 1000).toFixed(1)}k t/s`;
    return `${Math.round(n)} t/s`;
  }

  function formatMsPerToken(ms) {
    if (ms === null || ms === undefined) return "—";
    if (ms < 1) return `${ms.toFixed(2)}ms/t`;
    return `${ms.toFixed(1)}ms/t`;
  }

  function formatCount(n) {
    return abbrev(n);
  }

  function formatQueuePressure(ratio, deferred) {
    if (ratio === null || ratio === undefined) return "—";
    const d = Number(deferred) || 0;
    if (d > 0 && ratio >= 0.5) return `High (${d})`;
    const label = ratio < 0.5 ? "Low" : "Med";
    return `${label} (${ratio.toFixed(2)})`;
  }

  function formatTaskId(id) {
    if (id === null || id === undefined) return "—";
    const hex = Number(id).toString(16);
    return `T:${hex.slice(-4)}`;
  }

  function formatLora(lora) {
    if (!lora || (Array.isArray(lora) && lora.length === 0)) return "none";
    if (Array.isArray(lora)) {
      return lora.map((l) => (typeof l === "string" ? l : l.name || l.path || "lora")).join(", ");
    }
    return String(lora);
  }

  function formatStopType(st) {
    if (!st || st === "none") return "—";
    const map = { eos: "EoS", limit: "Limit", word: "Word" };
    return map[st] || String(st);
  }

  function formatMaxTokens(n) {
    if (n === null || n === undefined || n < 0) return "∞";
    return abbrev(n);
  }

  function formatTemp(t) {
    if (t === null || t === undefined) return "—";
    return `${Number(t).toFixed(1)}t`;
  }

  function pushHistory(arr, val) {
    if (val === null || val === undefined) return;
    arr.push(Number(val));
    if (arr.length > HISTORY_MAX) arr.shift();
  }

  function percentile(arr, p) {
    if (!arr.length) return null;
    const sorted = [...arr].sort((a, b) => a - b);
    const idx = Math.min(sorted.length - 1, Math.floor(p * sorted.length));
    return sorted[idx];
  }

  function sparklinePath(values, height) {
    if (!values.length) return "";
    const h = height || 40;
    const max = Math.max(...values, 0.001);
    const step = 100 / Math.max(values.length - 1, 1);
    const pts = values.map((v, i) => {
      const x = i * step;
      const y = h - (v / max) * (h - 4) - 2;
      return `${i === 0 ? "M" : "L"}${x.toFixed(1)} ${y.toFixed(1)}`;
    });
    return pts.join(" ");
  }

  function setSparkline(svgId, values, color) {
    const svg = $(svgId);
    if (!svg) return;
    svg.innerHTML = "";
    if (!values.length) return;
    const path = document.createElementNS("http://www.w3.org/2000/svg", "path");
    path.setAttribute("d", sparklinePath(values));
    path.setAttribute("fill", "none");
    path.setAttribute("stroke", color || "#4cd7f6");
    path.setAttribute("stroke-width", "1.5");
    path.setAttribute("class", "opacity-80");
    svg.appendChild(path);
  }

  function setVisualizerBars(containerId, value, colorClass) {
    const el = $(containerId);
    if (!el) return;
    el.innerHTML = "";
    const base = value !== null && value !== undefined ? Math.min(value / 2000, 1) : 0.3;
    for (let i = 0; i < 3; i += 1) {
      const bar = document.createElement("div");
      bar.className = `visualizer-bar ${colorClass || ""}`;
      const h = 20 + Math.random() * 60 * (base + 0.2);
      bar.style.height = `${h}%`;
      bar.style.animationDelay = `${(i * 0.15).toFixed(1)}s`;
      el.appendChild(bar);
    }
  }

  function nowTime() {
    return new Date().toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" });
  }

  function sessionStamp() {
    const d = new Date();
    const pad = (n) => String(n).padStart(2, "0");
    return `${d.getFullYear()}.${pad(d.getMonth() + 1)}.${pad(d.getDate())}_${pad(d.getHours())}:${pad(d.getMinutes())}:${pad(d.getSeconds())}`;
  }

  function agentLabel(agentId) {
    const agent = availableAgents.find((a) => a.id === agentId);
    return agent?.label || agentId || "default";
  }

  function agentDraftForThread(thread) {
    const agent = availableAgents.find((a) => a.id === thread.agentId);
    return agent?.draft || draft;
  }

  function fillAgentSelect(selectEl, selectedId) {
    if (!selectEl) return;
    selectEl.innerHTML = "";
    if (!availableAgents.length) {
      const opt = document.createElement("option");
      opt.value = "";
      opt.textContent = "Default agent";
      selectEl.appendChild(opt);
      return;
    }
    availableAgents.forEach((agent) => {
      const opt = document.createElement("option");
      opt.value = agent.id;
      const port = agent.llama_port || agent.draft?.LLAMA_PORT || "";
      opt.textContent = port ? `${agent.label} (:${port})` : agent.label;
      if (agent.id === selectedId) opt.selected = true;
      selectEl.appendChild(opt);
    });
  }

  function syncThreadAgentUI(thread) {
    const col = document.querySelector(`[data-thread-id="${thread.id}"]`);
    if (!col) return;
    const titleEl = col.querySelector(".thread-title");
    const baseTitle = thread.title || agentLabel(thread.agentId);
    if (titleEl) {
      const suffix = thread.agentId && availableAgents.length > 1 ? ` · ${agentLabel(thread.agentId)}` : "";
      titleEl.textContent = `${baseTitle}${suffix}`;
    }
    const agentSelect = col.querySelector(".thread-agent-select");
    if (agentSelect) fillAgentSelect(agentSelect, thread.agentId);
  }

  function syncAgentsFromStatus(status) {
    availableAgents = Array.isArray(status.agents) ? status.agents : [];
    threads.forEach(syncThreadAgentUI);
  }

  function bootstrapThreadsFromAgents() {
    if (!availableAgents.length) return;
    const onlyDefault = threads.length === 1
      && !threads[0].messages.length
      && !threads[0].agentId;
    if (!onlyDefault && threads.every((t) => t.agentId)) return;

    if (availableAgents.length > 1 && onlyDefault) {
      threads = availableAgents.map((agent, idx) => ({
        id: newThreadId(),
        title: agent.label || `Agent ${idx + 1}`,
        agentId: agent.id,
        messages: [],
        sessionLabel: null,
        thinkingEnabled: true,
        streaming: false,
      }));
      nextThreadNum = threads.length + 1;
      saveThreads();
      return;
    }

    if (availableAgents.length === 1 && onlyDefault) {
      threads[0].agentId = availableAgents[0].id;
      threads[0].title = availableAgents[0].label || threads[0].title;
      saveThreads();
    }
  }

  function saveThreads() {
    try {
      const payload = threads.map((t) => ({
        id: t.id,
        title: t.title,
        messages: t.messages,
        sessionLabel: t.sessionLabel,
        thinkingEnabled: t.thinkingEnabled !== false,
        agentId: t.agentId || null,
      }));
      sessionStorage.setItem(THREADS_STORAGE_KEY, JSON.stringify(payload));
    } catch (_) { /* ignore */ }
  }

  function loadThreads() {
    try {
      const raw = sessionStorage.getItem(THREADS_STORAGE_KEY);
      if (raw) {
        const parsed = JSON.parse(raw);
        if (Array.isArray(parsed) && parsed.length) {
          threads = parsed.map((t) => ({
            id: t.id || newThreadId(),
            title: t.title || "Stream",
            messages: Array.isArray(t.messages) ? t.messages : [],
            sessionLabel: t.sessionLabel || null,
            thinkingEnabled: t.thinkingEnabled !== false,
            agentId: t.agentId || null,
            streaming: false,
          }));
          const nums = threads
            .map((t) => /^Stream (\d+)$/.exec(t.title))
            .filter(Boolean)
            .map((m) => parseInt(m[1], 10));
          nextThreadNum = nums.length ? Math.max(...nums) + 1 : threads.length + 1;
          const maxId = threads.reduce((max, t) => {
            const n = parseInt(String(t.id).replace(/\D/g, ""), 10);
            return Number.isNaN(n) ? max : Math.max(max, n);
          }, 0);
          threadIdCounter = maxId + 1;
          return;
        }
      }

      const legacy = sessionStorage.getItem(LEGACY_STORAGE_KEY);
      if (legacy) {
        const parsed = JSON.parse(legacy);
        if (Array.isArray(parsed) && parsed.length) {
          threads = [{
            id: newThreadId(),
            title: "Stream 1",
            messages: parsed,
            sessionLabel: sessionStamp(),
            thinkingEnabled: true,
            streaming: false,
          }];
          nextThreadNum = 2;
          saveThreads();
          sessionStorage.removeItem(LEGACY_STORAGE_KEY);
          return;
        }
      }
    } catch (_) {
      threads = [];
    }

    if (!threads.length) {
      threads = [{
        id: newThreadId(),
        title: "Stream 1",
        messages: [],
        sessionLabel: null,
        thinkingEnabled: true,
        streaming: false,
      }];
      nextThreadNum = 2;
    }
  }

  function ensureSessionLabel(thread) {
    if (!thread.sessionLabel && thread.messages.length) {
      thread.sessionLabel = sessionStamp();
    }
  }

  function renderSessionLabel(thread) {
    ensureSessionLabel(thread);
    if (!thread.sessionLabel) return null;
    const el = document.createElement("div");
    el.className = "flex justify-center";
    el.innerHTML = `<span class="font-label-caps text-label-caps text-on-surface-variant/50 bg-surface-container px-3 py-1 rounded text-[10px]">Session: ${thread.sessionLabel}</span>`;
    return el;
  }

  function createMessageEl(msg) {
    const isUser = msg.role === "user";
    const row = document.createElement("div");
    row.className = `flex ${isUser ? "justify-end" : "justify-start"} gap-sm`;

    const avatar = document.createElement("div");
    avatar.className = `w-7 h-7 rounded-full flex items-center justify-center border shrink-0 ${isUser ? "bg-primary/20 border-primary/40 order-2" : "bg-tertiary/20 border-tertiary/40"}`;
    avatar.innerHTML = `<span class="material-symbols-outlined ${isUser ? "text-primary" : "text-tertiary"} text-xs">${isUser ? "person" : "smart_toy"}</span>`;

    const bubble = document.createElement("div");
    bubble.className = `max-w-[90%] p-sm rounded-xl border ${isUser
      ? "bg-secondary-container/20 border-secondary-container/30 rounded-tr-none"
      : "bg-surface-container border-outline-variant/30 rounded-tl-none"}`;

    if (isUser) {
      const text = document.createElement("p");
      text.className = "font-body-md text-on-background m-0 whitespace-pre-wrap text-sm";
      text.textContent = msg.content || "";
      bubble.appendChild(text);
    } else {
      const parts = createAssistantBubbleParts(bubble);
      const fields = normalizeAssistantFields(msg.reasoning, msg.content);
      updateAssistantBubbleParts(parts, fields.reasoning, fields.content);
    }

    const time = document.createElement("span");
    time.className = `block mt-1 font-label-caps text-[9px] uppercase ${isUser ? "text-primary/60 text-right" : "text-on-surface-variant/60"}`;
    time.textContent = msg.time || "";
    bubble.appendChild(time);

    if (!isUser && msg.stats) {
      const stats = document.createElement("div");
      stats.className = "flex justify-end mt-1";
      stats.innerHTML = `<span class="font-label-caps text-[8px] text-on-surface-variant/40 tracking-widest">${msg.stats}</span>`;
      bubble.appendChild(stats);
    }

    if (isUser) {
      row.appendChild(bubble);
      row.appendChild(avatar);
    } else {
      row.appendChild(avatar);
      row.appendChild(bubble);
    }
    return row;
  }

  function getThreadMessagesEl(threadId) {
    const col = threadContainer.querySelector(`[data-thread-id="${threadId}"]`);
    return col ? col.querySelector(".thread-messages") : null;
  }

  function renderThreadMessages(thread) {
    const container = getThreadMessagesEl(thread.id);
    if (!container) return;
    container.innerHTML = "";
    const label = renderSessionLabel(thread);
    if (label) container.appendChild(label);
    thread.messages.forEach((msg) => container.appendChild(createMessageEl(msg)));
    container.scrollTop = container.scrollHeight;
  }

  function updateThreadStatusUI(thread) {
    const col = threadContainer.querySelector(`[data-thread-id="${thread.id}"]`);
    if (!col) return;
    const status = threadStatus(thread);
    const dot = col.querySelector(".thread-status-dot");
    const badge = col.querySelector(".thread-status-badge");
    if (dot) {
      dot.className = `thread-status-dot ${status}`;
    }
    if (badge) {
      badge.textContent = statusLabel(status);
      badge.className = `thread-status-badge font-label-caps text-label-caps px-2 py-0.5 border rounded text-[10px] ${statusBadgeClasses(status)}`;
    }
    const title = col.querySelector(".thread-title");
    if (title) {
      title.classList.toggle("text-primary", status === "processing");
      title.classList.toggle("text-on-surface-variant", status !== "processing");
    }
  }

  function syncThreadConfigUI(thread) {
    const col = threadContainer.querySelector(`[data-thread-id="${thread.id}"]`);
    if (!col) return;
    const configBtn = col.querySelector(".thread-config-btn");
    const thinkingOn = thread.thinkingEnabled !== false;
    col.querySelectorAll(".thread-thinking-option").forEach((btn) => {
      const active = btn.dataset.thinking === (thinkingOn ? "on" : "off");
      btn.classList.toggle("is-active", active);
      btn.setAttribute("aria-pressed", active ? "true" : "false");
    });
    if (configBtn) {
      configBtn.classList.toggle("thread-config-btn--thinking-off", !thinkingOn);
      configBtn.title = thinkingOn ? "Stream settings (thinking on)" : "Stream settings (direct mode)";
    }
  }

  function closeThreadConfig() {
    if (!openConfigThreadId) return;
    const col = threadContainer.querySelector(`[data-thread-id="${openConfigThreadId}"]`);
    const popover = col?.querySelector(".thread-config-popover");
    if (popover) popover.classList.add("hidden");
    openConfigThreadId = null;
  }

  function openThreadConfig(threadId, anchorEl) {
    if (openConfigThreadId === threadId) {
      closeThreadConfig();
      return;
    }
    closeThreadConfig();
    const col = threadContainer.querySelector(`[data-thread-id="${threadId}"]`);
    const popover = col?.querySelector(".thread-config-popover");
    if (!popover || !anchorEl) return;
    popover.classList.remove("hidden");
    openConfigThreadId = threadId;
    const thread = getThread(threadId);
    if (thread) syncThreadConfigUI(thread);
  }

  function initThreadConfigHandlers() {
    document.addEventListener("click", (e) => {
      if (!openConfigThreadId) return;
      if (e.target.closest(".thread-config-popover") || e.target.closest(".thread-config-btn")) return;
      closeThreadConfig();
    });
    document.addEventListener("keydown", (e) => {
      if (e.key === "Escape") closeThreadConfig();
    });
  }

  function createThreadColumn(thread) {
    const status = threadStatus(thread);
    const section = document.createElement("section");
    section.className = "thread-column flex flex-col bg-surface-container/40 border border-outline-variant/30 rounded-lg glass-panel";
    section.dataset.threadId = thread.id;

    section.innerHTML = `
      <header class="p-md bg-surface-container-high/50 border-b border-outline-variant/30 flex items-center justify-between shrink-0">
        <div class="flex items-center gap-sm min-w-0">
          <div class="thread-status-dot ${status}"></div>
          <span class="thread-title font-headline-sm text-headline-sm uppercase tracking-widest truncate ${status === "processing" ? "text-primary" : "text-on-surface-variant"}">${thread.title}</span>
        </div>
        <div class="flex items-center gap-xs shrink-0">
          <span class="thread-status-badge font-label-caps text-label-caps px-2 py-0.5 border rounded text-[10px] ${statusBadgeClasses(status)}">${statusLabel(status)}</span>
          <button type="button" class="thread-clear-btn text-on-surface-variant hover:text-primary transition-colors p-0.5" title="Clear history">
            <span class="material-symbols-outlined text-sm">history</span>
          </button>
          <button type="button" class="thread-close-btn text-on-surface-variant hover:text-error transition-colors p-0.5" title="Close stream">
            <span class="material-symbols-outlined text-sm">close</span>
          </button>
        </div>
      </header>
      <div class="thread-messages flex-1 overflow-y-auto p-md custom-scrollbar"></div>
      <footer class="p-sm bg-surface-container-high/30 border-t border-outline-variant/30 shrink-0 relative">
        <div class="thread-config-popover hidden glass-panel" role="dialog" aria-label="Stream configuration">
          <p class="thread-config-popover-title font-label-caps text-label-caps text-on-surface-variant uppercase tracking-widest">Stream settings</p>

          <div class="thread-config-field">
            <span class="thread-config-field-label">
              <span class="material-symbols-outlined thread-config-field-icon">smart_toy</span>
              Agent backend
            </span>
            <div class="thread-agent-select-wrap">
              <select class="thread-agent-select" aria-label="Agent backend"></select>
              <span class="thread-agent-select-chevron material-symbols-outlined" aria-hidden="true">expand_more</span>
            </div>
          </div>

          <div class="thread-config-field">
            <span class="thread-config-field-label">
              <span class="material-symbols-outlined thread-config-field-icon">psychology</span>
              Reasoning mode
            </span>
            <div class="thread-thinking-toggle" role="group" aria-label="Reasoning mode">
              <button type="button" class="thread-thinking-option is-active" data-thinking="on">
                <span class="material-symbols-outlined">lightbulb</span>
                <span>Thinking</span>
              </button>
              <button type="button" class="thread-thinking-option" data-thinking="off">
                <span class="material-symbols-outlined">bolt</span>
                <span>Direct</span>
              </button>
            </div>
          </div>
        </div>
        <div class="flex items-center gap-xs bg-surface-container-lowest rounded px-sm py-xs border border-outline-variant/50 focus-within:border-primary transition-all">
          <button type="button" class="thread-config-btn text-on-surface-variant hover:text-primary transition-colors p-0.5 shrink-0" title="Stream configuration (thinking on)">
            <span class="material-symbols-outlined text-sm">tune</span>
          </button>
          <input type="text" class="thread-input flex-1 bg-transparent border-none focus:ring-0 text-body-md font-body-md text-sm" placeholder="Refine thread..." />
          <button type="button" class="thread-send-btn material-symbols-outlined text-primary hover:scale-110 transition-transform">send</button>
        </div>
      </footer>`;

    const input = section.querySelector(".thread-input");
    const sendBtn = section.querySelector(".thread-send-btn");
    const closeBtn = section.querySelector(".thread-close-btn");
    const clearBtn = section.querySelector(".thread-clear-btn");
    const configBtn = section.querySelector(".thread-config-btn");
    const thinkingGroup = section.querySelector(".thread-thinking-toggle");
    const agentSelect = section.querySelector(".thread-agent-select");

    fillAgentSelect(agentSelect, thread.agentId);

    configBtn.addEventListener("click", (e) => {
      e.stopPropagation();
      openThreadConfig(thread.id, configBtn);
    });

    thinkingGroup?.querySelectorAll(".thread-thinking-option").forEach((btn) => {
      btn.addEventListener("click", (e) => {
        e.stopPropagation();
        const on = btn.dataset.thinking === "on";
        thread.thinkingEnabled = on;
        saveThreads();
        syncThreadConfigUI(thread);
      });
    });

    agentSelect.addEventListener("change", () => {
      thread.agentId = agentSelect.value || null;
      saveThreads();
      syncThreadAgentUI(thread);
      syncThreadConfigUI(thread);
    });

    syncThreadConfigUI(thread);
    syncThreadAgentUI(thread);

    input.addEventListener("keydown", (e) => {
      if (e.key === "Enter" && !e.shiftKey) {
        e.preventDefault();
        const text = input.value.trim();
        if (text) {
          input.value = "";
          sendToThread(thread.id, text);
        }
      }
    });

    sendBtn.addEventListener("click", () => {
      const text = input.value.trim();
      if (!text) return;
      input.value = "";
      sendToThread(thread.id, text);
    });

    closeBtn.addEventListener("click", () => removeThread(thread.id));
    clearBtn.addEventListener("click", () => clearThread(thread.id));

    renderThreadMessages(thread);
    return section;
  }

  function createAddPlaceholder() {
    const section = document.createElement("section");
    section.className = "thread-column thread-add-placeholder flex flex-col bg-surface-container border border-dashed border-primary rounded-lg overflow-hidden items-center justify-center glass-panel";
    section.innerHTML = `
      <div class="flex flex-col items-center gap-md p-xl">
        <div class="w-16 h-16 rounded-full border-2 border-dashed border-primary flex items-center justify-center group-hover:scale-110 transition-transform">
          <span class="material-symbols-outlined text-primary" style="font-size:40px">add</span>
        </div>
        <div class="text-center">
          <p class="font-headline-sm text-primary uppercase tracking-widest text-sm">Add Stream</p>
          <p class="text-xs text-on-surface-variant/60 mt-1">Deploy new model instance</p>
        </div>
      </div>`;
    section.addEventListener("click", () => createThread());
    return section;
  }

  function renderThreads() {
    if (!threadContainer) return;
    closeThreadConfig();
    threadContainer.innerHTML = "";
    threads.forEach((thread) => {
      threadContainer.appendChild(createThreadColumn(thread));
    });
    threadContainer.appendChild(createAddPlaceholder());
  }

  function createThread(title, agentId) {
    const defaultAgent = availableAgents.find((a) => a.id === agentId) || availableAgents[0];
    const thread = {
      id: newThreadId(),
      title: title || defaultAgent?.label || `Stream ${nextThreadNum}`,
      agentId: agentId || defaultAgent?.id || null,
      messages: [],
      sessionLabel: null,
      thinkingEnabled: true,
      streaming: false,
    };
    nextThreadNum += 1;
    threads.push(thread);
    saveThreads();

    const placeholder = threadContainer.querySelector(".thread-add-placeholder");
    const col = createThreadColumn(thread);
    if (placeholder) {
      threadContainer.insertBefore(col, placeholder);
    } else {
      threadContainer.appendChild(col);
    }
    col.scrollIntoView({ behavior: "smooth", inline: "end", block: "nearest" });
    return thread;
  }

  function clearThread(threadId) {
    const thread = getThread(threadId);
    if (!thread || thread.streaming) return;
    thread.messages = [];
    thread.sessionLabel = null;
    saveThreads();
    renderThreadMessages(thread);
    updateThreadStatusUI(thread);
  }

  function removeThread(threadId) {
    const thread = getThread(threadId);
    if (!thread) return;
    if (thread.streaming) return;
    if (thread.messages.length && !window.confirm(`Close "${thread.title}" and discard its history?`)) {
      return;
    }
    if (threads.length <= 1) {
      clearThread(threadId);
      return;
    }
    threads = threads.filter((t) => t.id !== threadId);
    saveThreads();
    const col = threadContainer.querySelector(`[data-thread-id="${threadId}"]`);
    if (col) col.remove();
  }

  function showTyping(threadId) {
    removeTyping(threadId);
    const container = getThreadMessagesEl(threadId);
    if (!container) return;
    const row = document.createElement("div");
    row.className = "flex justify-start gap-sm typing-row";
    row.innerHTML = `
      <div class="w-7 h-7 rounded-full bg-tertiary/20 flex items-center justify-center border border-tertiary/40">
        <span class="material-symbols-outlined text-tertiary text-xs">smart_toy</span>
      </div>
      <div class="bg-surface-container border border-outline-variant/30 p-sm rounded-xl rounded-tl-none flex items-center gap-1.5 min-w-[40px] min-h-[32px]">
        <div class="w-1.5 h-1.5 bg-primary rounded-full animate-bounce"></div>
        <div class="w-1.5 h-1.5 bg-primary rounded-full animate-bounce" style="animation-delay:0.15s"></div>
        <div class="w-1.5 h-1.5 bg-primary rounded-full animate-bounce" style="animation-delay:0.3s"></div>
      </div>`;
    container.appendChild(row);
    container.scrollTop = container.scrollHeight;
  }

  function removeTyping(threadId) {
    const container = getThreadMessagesEl(threadId);
    if (!container) return;
    container.querySelectorAll(".typing-row").forEach((el) => el.remove());
  }

  function mergeLastRequest(timings, usage, choice) {
    const t = timings || {};
    const u = usage || {};
    const c = choice || {};
    const cacheN = Number(t.cache_n) || 0;
    const promptN = Number(t.prompt_n) || 0;
    const predictedN = Number(t.predicted_n) || 0;
    const denom = cacheN + promptN;
    const promptTok = Number(u.prompt_tokens) || 0;
    const completionTok = Number(u.completion_tokens) || 0;
    const totalReq = promptTok + completionTok || null;

    lastRequest = {
      cache_n: cacheN,
      prompt_n: promptN,
      predicted_n: predictedN,
      prompt_per_second: t.prompt_per_second ?? null,
      predicted_per_second: t.predicted_per_second ?? null,
      prompt_per_token_ms: t.prompt_per_token_ms ?? null,
      predicted_per_token_ms: t.predicted_per_token_ms ?? null,
      cached_tokens: cacheN,
      total_tokens: totalReq,
      total_request_tokens: totalReq,
      stop_type: c.stop_type ?? t.stop_type ?? null,
      truncated: c.truncated ?? t.truncated ?? null,
      context_tokens_used: cacheN + promptN + predictedN,
      cache_reuse_ratio: denom > 0 ? cacheN / denom : null,
      predicted_ms: t.predicted_ms ?? null,
    };
    renderRequestDetail();
    if (lastTelemetry) renderTelemetry(lastTelemetry);
  }

  function renderRequestDetail() {
    const row = $("request-detail-row");
    if (!lastRequest) {
      if (row) row.classList.add("hidden");
      return;
    }
    if (row) row.classList.remove("hidden");
    const r = lastRequest;
    $("req-cache-n").textContent = dash(r.cache_n, formatCount);
    $("req-prompt-n").textContent = dash(r.prompt_n, formatCount);
    $("req-pred-n").textContent = dash(r.predicted_n, formatCount);
    $("req-p-per-s").textContent = formatTokensPerSec(r.prompt_per_second);
    $("req-g-per-s").textContent = formatTokensPerSec(r.predicted_per_second);
    $("req-cached-pct").textContent = formatPct(r.cache_reuse_ratio, 1);
    $("req-stop-type").textContent = formatStopType(r.stop_type);
    $("req-truncated").textContent = r.truncated === true ? "Yes" : r.truncated === false ? "No" : "—";
  }

  function renderDerivedFromRequest() {
    if (!lastRequest) return;
    const r = lastRequest;
    $("stat-cache-reuse").textContent = formatPct(r.cache_reuse_ratio, 1);
    const cachePct = r.cache_reuse_ratio !== null ? r.cache_reuse_ratio * 100 : 0;
    $("stat-cache-bar").style.width = `${cachePct}%`;
    $("stat-context-used").textContent = r.context_tokens_used ? abbrev(r.context_tokens_used) : "—";
    $("stat-total-req-tokens").textContent = abbrev(r.total_request_tokens);
    if (r.prompt_per_token_ms !== null) {
      $("stat-prompt-lat").textContent = formatMsPerToken(r.prompt_per_token_ms);
    }
    if (r.predicted_per_token_ms !== null) {
      $("stat-gen-lat").textContent = formatMsPerToken(r.predicted_per_token_ms);
    }
    if (r.prompt_per_second !== null) {
      $("stat-prompt-vel").textContent = formatTokensPerSec(r.prompt_per_second);
    }
    if (r.predicted_per_second !== null) {
      $("stat-gen-vel").textContent = formatTokensPerSec(r.predicted_per_second);
    }
  }

  function renderTelemetry(data) {
    if (!data || !data.ok) return;
    lastTelemetry = data;

    const model = data.model || {};
    const server = data.server || {};
    const throughput = data.throughput || {};
    const derived = data.derived || {};

    if (!sessionStorage.getItem(BANNER_DISMISS_KEY) && data.metrics_available === false) {
      metricsBanner.classList.remove("hidden");
      metricsBanner.classList.add("flex");
    }

    const name = (model.id || model.model_path || "Model").split("/").pop();
    $("stat-model-name").textContent = name;
    $("stat-model-id").textContent = `ID: ${dash(model.id)}`;
    $("stat-path").textContent = dash(model.model_path);
    $("stat-params").textContent = model.n_params_label
      ? `${model.n_params_label} (n_params)`
      : dash(model.n_params);
    $("stat-size").textContent = dash(model.size_label || model.size);
    $("stat-ctx").textContent = model.n_ctx != null ? `${formatCount(model.n_ctx)} (n_ctx)` : "—";
    $("stat-ctx-train").textContent = model.n_ctx_train != null
      ? `${formatCount(model.n_ctx_train)} (n_ctx_train)`
      : "—";
    $("stat-total-slots").textContent = model.total_slots != null
      ? `${model.total_slots} (total_slots)`
      : "—";

    const slotUtil = derived.slot_utilization;
    pushHistory(history.slotUtil, slotUtil);
    $("stat-slot-util").textContent = formatPct(slotUtil, 1);
    $("stat-slot-util-bar").style.width = slotUtil != null ? `${slotUtil * 100}%` : "0%";
    $("stat-slot-p95").textContent = formatPct(percentile(history.slotUtil, 0.95), 0);
    $("stat-slot-peak").textContent = formatPct(history.slotUtil.length ? Math.max(...history.slotUtil) : null, 0);
    setSparkline("sparkline-slot-util", history.slotUtil, "#4cd7f6");

    const qp = derived.queue_pressure;
    $("stat-queue-pressure").textContent = formatQueuePressure(qp, server.requests_deferred);
    $("stat-queue-bar").style.width = qp != null ? `${Math.min(qp * 100, 100)}%` : "0%";

    $("stat-processing").textContent = dash(server.requests_processing, (n) => String(Math.round(n)));
    $("stat-deferred").textContent = dash(server.requests_deferred, (n) => String(Math.round(n)));
    $("stat-sleeping").textContent = server.is_sleeping === true ? "Yes" : server.is_sleeping === false ? "No" : "—";

    $("stat-busy-slots").textContent = dash(server.n_busy_slots_per_decode, (n) => Number(n).toFixed(1));
    $("stat-batching-eff").textContent = formatPct(derived.batching_efficiency, 1);
    $("stat-decode-total").textContent = abbrev(server.n_decode_total);
    $("stat-tokens-max").textContent = abbrev(server.n_tokens_max);

    const promptVel = throughput.prompt_tokens_seconds;
    const genVel = throughput.predicted_tokens_seconds;
    pushHistory(history.promptVel, promptVel);
    pushHistory(history.genVel, genVel);

    if (!lastRequest || lastRequest.prompt_per_second === null) {
      $("stat-prompt-vel").textContent = formatTokensPerSec(promptVel);
    }
    if (!lastRequest || lastRequest.predicted_per_second === null) {
      $("stat-gen-vel").textContent = formatTokensPerSec(genVel);
    }
    $("stat-prompt-total").textContent = abbrev(throughput.prompt_tokens_total);
    $("stat-gen-total").textContent = abbrev(throughput.tokens_predicted_total);

    setSparkline("sparkline-prompt", history.promptVel, "#4cd7f6");
    setVisualizerBars("viz-prompt-bars", promptVel, "text-primary");
    setVisualizerBars("viz-gen-bars", genVel, "text-tertiary");

    renderDerivedFromRequest();

    const tbody = $("slot-table-body");
    tbody.innerHTML = "";
    const slots = data.slots || [];
    if (!slots.length) {
      tbody.innerHTML = '<tr><td colspan="4" class="py-2 text-on-surface-variant/40">No slots</td></tr>';
    } else {
      slots.forEach((slot) => {
        const tr = document.createElement("tr");
        tr.className = "border-b border-outline-variant/10 group hover:bg-surface-container-highest/20";
        const idle = !slot.is_processing;
        const stop = slot.stop_type || (lastRequest && lastRequest.stop_type);
        const trun = slot.truncated ?? (lastRequest && lastRequest.truncated);
        const lora = formatLora(slot.params?.lora);
        tr.innerHTML = `
          <td class="py-2 pr-2">
            <div class="text-primary font-bold ${idle ? "opacity-40" : ""}">#${String(slot.id).padStart(2, "0")}</div>
            <div class="text-[8px] opacity-40">${formatTaskId(slot.id_task)}</div>
          </td>
          <td class="py-2 px-2">
            <div>${idle ? "—" : `${dash(slot.n_decoded, formatCount)} / ${dash(slot.n_remain, formatCount)}`}</div>
            <div class="text-[8px] opacity-40">${slot.n_ctx ? `${formatCount(slot.n_ctx)} context` : ""}</div>
          </td>
          <td class="py-2 px-2">
            <div class="flex items-center gap-1">
              ${idle ? "" : '<div class="w-1.5 h-1.5 rounded-full bg-primary animate-pulse"></div>'}
              <span>${slot.is_processing ? "Active" : "Idle"}</span>
            </div>
            <div class="text-[8px] opacity-40">${trun === true ? "Trun: Yes" : trun === false ? "Trun: No" : ""}${stop ? ` Stop: ${formatStopType(stop)}` : ""}</div>
          </td>
          <td class="py-2 pl-2 text-right">
            <div>${formatMaxTokens(slot.params?.max_tokens)} / ${formatTemp(slot.params?.temperature)}</div>
            <div class="text-[8px] opacity-40">LoRA: ${lora}</div>
          </td>`;
        tbody.appendChild(tr);
      });
    }

    if (data.llama_port) {
      statusPill.classList.remove("hidden");
      statusPill.classList.add("flex");
      const label = data.agent_label ? `${data.agent_label} ` : "";
      statusText.textContent = `${label}:${data.llama_port}`;
    }
  }

  async function fetchJson(url, options) {
    const resp = await fetch(url, options);
    const data = await resp.json().catch(() => ({}));
    if (!resp.ok) throw new Error(data.error || `Request failed (${resp.status})`);
    return data;
  }

  async function pollTelemetry() {
    if (document.visibilityState === "hidden") return;
    try {
      const telemetryAgentId = threads.find((t) => t.agentId)?.agentId || availableAgents[0]?.id;
      const url = telemetryAgentId
        ? `/api/runtime/telemetry?agent_id=${encodeURIComponent(telemetryAgentId)}`
        : "/api/runtime/telemetry";
      const data = await fetchJson(url);
      if (data.draft) draft = data.draft;
      if (data.model && data.model.id) modelId = data.model.id;
      renderTelemetry(data);
    } catch (err) {
      statusPill.classList.remove("hidden");
      statusPill.classList.add("flex");
      statusText.textContent = err.message || "Unavailable";
    }
  }

  function startPolling() {
    if (pollTimer) return;
    pollTelemetry();
    pollTimer = setInterval(pollTelemetry, 1000);
  }

  function stopPolling() {
    if (pollTimer) {
      clearInterval(pollTimer);
      pollTimer = null;
    }
  }

  document.addEventListener("visibilitychange", () => {
    if (document.visibilityState === "hidden") stopPolling();
    else startPolling();
  });

  if (metricsBannerDismiss) {
    metricsBannerDismiss.addEventListener("click", () => {
      metricsBanner.classList.add("hidden");
      metricsBanner.classList.remove("flex");
      sessionStorage.setItem(BANNER_DISMISS_KEY, "1");
    });
  }

  function buildChatBody(messages, thread) {
    const payload = messages
      .filter((m) => m.role === "user" || (m.role === "assistant" && m.content))
      .map((m) => ({ role: m.role, content: m.content }));
    const threadDraft = agentDraftForThread(thread);
    const body = {
      model: modelId || threadDraft.main_model || draft.main_model || "default",
      messages: payload,
      stream: true,
    };
    if (thread.agentId) body.agent_id = thread.agentId;
    const maxTok = String(threadDraft.LLAMA_MAX_TOKENS || draft.LLAMA_MAX_TOKENS || "").trim();
    if (maxTok && /^\d+$/.test(maxTok)) body.max_tokens = parseInt(maxTok, 10);
    body.chat_template_kwargs = { enable_thinking: thread.thinkingEnabled !== false };
    return body;
  }

  function extractChoice(chunk) {
    const c0 = chunk.choices?.[0];
    if (!c0) return {};
    return {
      stop_type: c0.stop_type ?? c0.finish_reason,
      truncated: c0.truncated,
    };
  }

  function buildMsgStats(req) {
    if (!req) return null;
    const vel = req.predicted_per_second ? formatTokensPerSec(req.predicted_per_second) : null;
    const dur = req.predicted_ms ? `${(req.predicted_ms / 1000).toFixed(1)}s` : null;
    if (vel && dur) return `${vel} · ${dur}`;
    if (vel) return vel;
    return null;
  }

  async function sendToThread(threadId, text) {
    const thread = getThread(threadId);
    if (!thread || !text || thread.streaming) return;

    ensureSessionLabel(thread);
    thread.messages.push({ role: "user", content: text, time: nowTime() });
    saveThreads();
    renderThreadMessages(thread);

    const requestBody = buildChatBody(thread.messages, thread);
    thread.streaming = true;
    updateThreadStatusUI(thread);
    setThreadInputDisabled(threadId, true);
    showTyping(threadId);

    const assistantMsg = { role: "assistant", content: "", reasoning: "", time: nowTime(), stats: null };
    thread.messages.push(assistantMsg);

    const messagesEl = getThreadMessagesEl(threadId);
    let assistantEl = null;
    let bubbleParts = null;

    function revealAssistantBubble(reasoning, content) {
      if (!reasoning && !content) return;
      removeTyping(threadId);
      if (!assistantEl) {
        assistantEl = createMessageEl(assistantMsg);
        bubbleParts = {
          reasoningBlock: assistantEl.querySelector(".reasoning-block"),
          reasoningText: assistantEl.querySelector(".reasoning-text"),
          answerText: assistantEl.querySelector(".answer-body"),
        };
        messagesEl.appendChild(assistantEl);
      }
      updateAssistantBubbleParts(bubbleParts, reasoning, content);
      messagesEl.scrollTop = messagesEl.scrollHeight;
    }

    const reasoningTypewriter = createTypewriter((reasoning) => {
      revealAssistantBubble(reasoning, contentTypewriter.getShown());
    });
    const contentTypewriter = createTypewriter((content) => {
      revealAssistantBubble(reasoningTypewriter.getShown(), content);
    });

    function finalizeAssistantMessage() {
      const fields = normalizeAssistantFields(
        reasoningTypewriter.getFull(),
        contentTypewriter.getFull(),
      );
      assistantMsg.reasoning = fields.reasoning;
      assistantMsg.content = fields.content;
    }

    try {
      const resp = await fetch("/api/runtime/chat", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(requestBody),
      });

      if (!resp.ok) {
        const errData = await resp.json().catch(() => ({}));
        throw new Error(errData.error || `Chat failed (${resp.status})`);
      }

      const contentType = resp.headers.get("content-type") || "";
      if (!contentType.includes("text/event-stream")) {
        const data = await resp.json();
        const message = data.choices?.[0]?.message;
        const fields = normalizeAssistantFields(
          message?.reasoning_content || "",
          message?.content || "",
        );
        assistantMsg.reasoning = fields.reasoning;
        assistantMsg.content = fields.content;
        reasoningTypewriter.append(fields.reasoning);
        contentTypewriter.append(fields.content);
        reasoningTypewriter.markStreamEnded();
        contentTypewriter.markStreamEnded();
        await Promise.all([reasoningTypewriter.drain(), contentTypewriter.drain()]);
        mergeLastRequest(data.timings, data.usage, extractChoice(data));
        assistantMsg.stats = buildMsgStats(lastRequest);
        saveThreads();
        renderThreadMessages(thread);
        return;
      }

      const reader = resp.body.getReader();
      const decoder = new TextDecoder();
      let buffer = "";
      let finalTimings = null;
      let finalUsage = null;
      let finalChoice = {};

      while (true) {
        const { done, value } = await reader.read();
        if (done) break;
        buffer += decoder.decode(value, { stream: true });
        const lines = buffer.split("\n");
        buffer = lines.pop() || "";

        for (const line of lines) {
          if (!line.startsWith("data: ")) continue;
          const payload = line.slice(6).trim();
          if (payload === "[DONE]") continue;
          try {
            const chunk = JSON.parse(payload);
            const deltaReasoning = extractReasoningDelta(chunk);
            const deltaContent = chunk.choices?.[0]?.delta?.content;
            if (deltaReasoning) {
              assistantMsg.reasoning += deltaReasoning;
              reasoningTypewriter.append(deltaReasoning);
            }
            if (deltaContent) {
              assistantMsg.content += deltaContent;
              contentTypewriter.append(deltaContent);
            }
            if (chunk.timings) finalTimings = chunk.timings;
            if (chunk.usage) finalUsage = chunk.usage;
            finalChoice = { ...finalChoice, ...extractChoice(chunk) };
          } catch (_) { /* ignore */ }
        }
      }

      reasoningTypewriter.markStreamEnded();
      contentTypewriter.markStreamEnded();
      await Promise.all([reasoningTypewriter.drain(), contentTypewriter.drain()]);
      finalizeAssistantMessage();
      if (!assistantMsg.reasoning && !assistantMsg.content) {
        removeTyping(threadId);
        revealAssistantBubble("", "");
      }
      mergeLastRequest(finalTimings, finalUsage, finalChoice);
      assistantMsg.stats = buildMsgStats(lastRequest);
      saveThreads();
      renderThreadMessages(thread);
    } catch (err) {
      reasoningTypewriter.stop();
      contentTypewriter.stop();
      removeTyping(threadId);
      assistantMsg.content = `Error: ${err.message}`;
      assistantMsg.reasoning = "";
      revealAssistantBubble("", assistantMsg.content);
      saveThreads();
      renderThreadMessages(thread);
    } finally {
      thread.streaming = false;
      updateThreadStatusUI(thread);
      setThreadInputDisabled(threadId, false);
      const container = getThreadMessagesEl(threadId);
      if (container) container.scrollTop = container.scrollHeight;
    }
  }

  function setThreadInputDisabled(threadId, disabled) {
    const col = threadContainer.querySelector(`[data-thread-id="${threadId}"]`);
    if (!col) return;
    const input = col.querySelector(".thread-input");
    const sendBtn = col.querySelector(".thread-send-btn");
    if (input) input.disabled = disabled;
    if (sendBtn) sendBtn.disabled = disabled;
  }

  async function broadcastMessage() {
    const text = broadcastInput.value.trim();
    if (!text) return;

    const idleThreads = threads.filter((t) => !t.streaming);
    if (!idleThreads.length) return;

    broadcastInput.value = "";
    broadcastInput.style.height = "auto";
    broadcastBtn.disabled = true;

    try {
      await Promise.all(idleThreads.map((t) => sendToThread(t.id, text)));
    } finally {
      broadcastBtn.disabled = false;
    }
  }

  function initHorizontalScroll() {
    if (!threadContainer) return;
    threadContainer.addEventListener("wheel", (evt) => {
      if (evt.deltaY !== 0) {
        evt.preventDefault();
        threadContainer.scrollLeft += evt.deltaY;
      }
    }, { passive: false });
  }

  function initBroadcastInput() {
    if (!broadcastInput) return;
    broadcastInput.addEventListener("input", function () {
      this.style.height = "auto";
      this.style.height = `${this.scrollHeight}px`;
    });
    broadcastInput.addEventListener("keydown", (e) => {
      if (e.key === "Enter" && !e.shiftKey) {
        e.preventDefault();
        broadcastMessage();
      }
    });
  }

  if (addThreadBtn) {
    addThreadBtn.addEventListener("click", () => createThread());
  }

  if (broadcastBtn) {
    broadcastBtn.addEventListener("click", broadcastMessage);
  }

  async function init() {
    loadThreads();
    initThreadConfigHandlers();
    initHorizontalScroll();
    initBroadcastInput();
    try {
      const status = await fetchJson("/api/status");
      if (status.draft) draft = status.draft;
      syncAgentsFromStatus(status);
      bootstrapThreadsFromAgents();
      const healthy = status.healthy_count > 0 || (status.phase === "running" && status.llama_healthy);
      if (!healthy) {
        statusPill.classList.remove("hidden");
        statusPill.classList.add("flex");
        statusText.textContent = "Waiting for model…";
      }
    } catch (_) { /* ignore */ }
    renderThreads();
    startPolling();
    initStatTips();
  }

  init();
})();

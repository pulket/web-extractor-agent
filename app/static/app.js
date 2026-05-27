// Open Extractor Agent — frontend orchestrator
// Builds a live flow diagram and narrates agent thinking as a stream from /api/run/stream.

const $ = (sel) => document.querySelector(sel);

const form = $("#extractor-form");
const submit = $("#submit");
const stopRun = $("#stop-run");
const statusEl = $("#status");
const answerEl = $("#answer");
const answerCard = $("#answer-card");
const planEl = $("#plan");
const codeEl = $("#code");
const agentsEl = $("#agents");
const traceEl = $("#trace");
const flowSub = $("#flow-sub");
const flowSvg = $("#flow-svg");
const flowEmpty = $("#flow-empty");
const parallelEl = $("#parallel-counter");
const parallelCount = $("#parallel-count");
const outputCard = $("#output-card");
const outputBody = $("#output-body");
const outputSub = $("#output-sub");
const outputActions = $("#output-actions");
const tokenMeter = $("#token-meter");
const tokenTotal = $("#token-total");
const tokenBreakdown = $("#token-breakdown");

const providerSel = $("#provider");
const modelInput = $("#model");
const apiKeyInput = $("#api-key");
const baseUrlInput = $("#base-url");
const baseUrlField = $("#base-url-field");

const SVG_NS = "http://www.w3.org/2000/svg";
let currentRun = null;

// ---------------- Persistence ----------------
const LS_KEY = "extractor.config.v1";
function saveConfig() {
  const cfg = {
    provider: providerSel.value,
    model: modelInput.value.trim(),
    base_url: baseUrlInput.value.trim(),
    url: $("#url").value.trim(),
    goal: $("#goal").value.trim(),
    max_pages: $("#max-pages").value,
    use_browser: $("#use-browser").checked,
    run_code: $("#run-code").checked,
    autonomous: $("#autonomous").checked,
  };
  try { localStorage.setItem(LS_KEY, JSON.stringify(cfg)); } catch {}
}
function loadConfig() {
  try {
    const cfg = JSON.parse(localStorage.getItem(LS_KEY) || "{}");
    if (cfg.provider) providerSel.value = cfg.provider;
    if (cfg.model) modelInput.value = cfg.model;
    if (cfg.base_url) baseUrlInput.value = cfg.base_url;
    if (cfg.url) $("#url").value = cfg.url;
    if (cfg.goal) $("#goal").value = cfg.goal;
    if (cfg.max_pages) $("#max-pages").value = cfg.max_pages;
    if (typeof cfg.use_browser === "boolean") $("#use-browser").checked = cfg.use_browser;
    if (typeof cfg.run_code === "boolean") $("#run-code").checked = cfg.run_code;
    if (typeof cfg.autonomous === "boolean") $("#autonomous").checked = cfg.autonomous;
  } catch {}
}

function updateBaseUrlVisibility() {
  const show = providerSel.value === "custom";
  baseUrlField.hidden = !show;
  baseUrlField.parentElement?.classList.toggle("has-base", show);
}
providerSel.addEventListener("change", () => { updateBaseUrlVisibility(); saveConfig(); });
[modelInput, baseUrlInput, $("#url"), $("#goal"), $("#max-pages")].forEach((el) =>
  el.addEventListener("input", saveConfig)
);
[$("#use-browser"), $("#run-code"), $("#autonomous")].forEach((el) => el.addEventListener("change", saveConfig));

// ---------------- Health ----------------
async function refreshHealth() {
  try {
    const health = await fetch("/api/health").then((r) => r.json());
    if (health.llm_configured) {
      statusEl.textContent = `${health.provider} · ${health.model}`;
      statusEl.classList.add("status-ok");
      statusEl.classList.remove("status-warn", "status-err");
    } else {
      statusEl.textContent = "No server LLM key — pick a provider or use fallback mode";
      statusEl.classList.add("status-warn");
      statusEl.classList.remove("status-ok", "status-err");
    }
  } catch {
    statusEl.textContent = "Backend unreachable";
    statusEl.classList.add("status-err");
    statusEl.classList.remove("status-ok", "status-warn");
  }
}

// ---------------- Flow diagram ----------------
const NODE_W = 200;
const NODE_H = 78;
const COL_GAP = 90;
const ROW_GAP = 22;
const MARGIN = 24;

const flow = {
  nodes: new Map(), // id -> { id, label, kind, detail, status, col, row, parents:[], el, fo }
  columns: new Map(), // col -> count
};

function resetFlow() {
  flow.nodes.clear();
  flow.columns.clear();
  flowSvg.innerHTML = "";
  flowEmpty.hidden = false;
  updateParallelCounter();
}

function ensureColumn(col) {
  if (!flow.columns.has(col)) flow.columns.set(col, 0);
}

function addNode({ id, label, kind = "agent", detail = "", col = 0, parents = [] }) {
  if (flow.nodes.has(id)) return flow.nodes.get(id);
  ensureColumn(col);
  const row = flow.columns.get(col);
  flow.columns.set(col, row + 1);
  const node = { id, label, kind, detail, status: "pending", col, row, parents: [...parents], el: null, fo: null };
  flow.nodes.set(id, node);
  flowEmpty.hidden = true;
  renderFlow();
  return node;
}

function setNodeStatus(id, status, detail) {
  const node = flow.nodes.get(id);
  if (!node) return;
  node.status = status;
  if (detail != null) node.detail = detail;
  renderFlow();
  updateParallelCounter();
}

function setNodeDetail(id, detail) {
  const node = flow.nodes.get(id);
  if (!node) return;
  node.detail = detail;
  renderFlow();
}

function updateParallelCounter() {
  const active = [...flow.nodes.values()].filter((n) => n.status === "active").length;
  parallelCount.textContent = String(active);
  parallelEl.classList.toggle("live", active > 0);
  parallelEl.classList.toggle("idle", active === 0);
}

function renderFlow() {
  while (flowSvg.firstChild) flowSvg.removeChild(flowSvg.firstChild);
  // Calculate canvas size
  const cols = [...flow.columns.keys()];
  const maxCol = cols.length ? Math.max(...cols) : 0;
  const colHeights = new Map();
  cols.forEach((c) => colHeights.set(c, flow.columns.get(c)));
  const maxRows = Math.max(1, ...[...colHeights.values()]);
  const width = MARGIN * 2 + (maxCol + 1) * NODE_W + maxCol * COL_GAP;
  const height = MARGIN * 2 + maxRows * NODE_H + (maxRows - 1) * ROW_GAP;
  flowSvg.setAttribute("viewBox", `0 0 ${width} ${height}`);
  flowSvg.setAttribute("width", width);
  flowSvg.setAttribute("height", height);

  // Position lookup
  const positions = new Map();
  for (const node of flow.nodes.values()) {
    const x = MARGIN + node.col * (NODE_W + COL_GAP);
    const y = MARGIN + node.row * (NODE_H + ROW_GAP);
    positions.set(node.id, { x, y, cx: x + NODE_W / 2, cy: y + NODE_H / 2 });
  }

  // Edges first so they sit behind nodes
  for (const node of flow.nodes.values()) {
    const to = positions.get(node.id);
    for (const parentId of node.parents) {
      const from = positions.get(parentId);
      if (!from) continue;
      const path = document.createElementNS(SVG_NS, "path");
      const x1 = from.x + NODE_W;
      const y1 = from.cy;
      const x2 = to.x;
      const y2 = to.cy;
      const mx = (x1 + x2) / 2;
      const d = `M ${x1} ${y1} C ${mx} ${y1}, ${mx} ${y2}, ${x2} ${y2}`;
      path.setAttribute("d", d);
      const parent = flow.nodes.get(parentId);
      let cls = "edge";
      if (node.status === "active" || parent?.status === "active") cls += " active";
      else if (node.status === "done" && parent?.status === "done") cls += " done";
      path.setAttribute("class", cls);
      flowSvg.appendChild(path);
    }
  }

  // Nodes via foreignObject so we get CSS layout
  for (const node of flow.nodes.values()) {
    const pos = positions.get(node.id);
    const fo = document.createElementNS(SVG_NS, "foreignObject");
    fo.setAttribute("x", pos.x);
    fo.setAttribute("y", pos.y);
    fo.setAttribute("width", NODE_W);
    fo.setAttribute("height", NODE_H);
    const div = document.createElement("div");
    div.setAttribute("xmlns", "http://www.w3.org/1999/xhtml");
    div.className = `node ${node.status}`;
    div.innerHTML = `
      <span class="node-kind">${escapeHtml(node.kind)}</span>
      <span class="node-label">${escapeHtml(node.label)}</span>
      ${node.detail ? `<span class="node-detail">${escapeHtml(node.detail)}</span>` : ""}
    `;
    fo.appendChild(div);
    flowSvg.appendChild(fo);
  }
}

// ---------------- Trace ----------------
function appendTrace(line, inline = false) {
  if (traceEl.textContent === "No run yet.") traceEl.textContent = "";
  traceEl.textContent += inline ? line : `${line}\n`;
  traceEl.scrollTop = traceEl.scrollHeight;
}

// ---------------- Output rendering ----------------
let lastOutput = null;

function chooseFormat(format, data) {
  if (format && format !== "auto") return format;
  if (Array.isArray(data) && data.length && typeof data[0] === "object") return "table";
  if (data && Array.isArray(data.rows) && data.columns) return "table";
  if (data && Array.isArray(data.items) && data.items.length && typeof data.items[0] === "object") return "table";
  return "json";
}

function rowsFromData(data) {
  if (Array.isArray(data) && data.length && typeof data[0] === "object" && !Array.isArray(data[0])) {
    return { columns: Object.keys(mergeKeys(data)), rows: data };
  }
  if (data && Array.isArray(data.items) && data.items.length && typeof data.items[0] === "object") {
    return { columns: Object.keys(mergeKeys(data.items)), rows: data.items };
  }
  if (data && Array.isArray(data.rows) && Array.isArray(data.columns)) {
    return { columns: data.columns, rows: data.rows };
  }
  return null;
}

function mergeKeys(arr) {
  const out = {};
  for (const row of arr) {
    if (row && typeof row === "object") {
      for (const k of Object.keys(row)) out[k] = true;
    }
  }
  return out;
}

function renderTable(table) {
  const { columns, rows } = table;
  const head = `<tr>${columns.map((c) => `<th>${escapeHtml(c)}</th>`).join("")}</tr>`;
  const body = rows
    .map((r) => {
      const cells = Array.isArray(r)
        ? r.map((v) => `<td>${escapeHtml(formatCell(v))}</td>`).join("")
        : columns.map((c) => `<td>${escapeHtml(formatCell(r?.[c]))}</td>`).join("");
      return `<tr>${cells}</tr>`;
    })
    .join("");
  return `<table><thead>${head}</thead><tbody>${body}</tbody></table>`;
}

function formatCell(v) {
  if (v == null) return "";
  if (typeof v === "object") return JSON.stringify(v);
  return String(v);
}

function toCsv(table) {
  const esc = (s) => {
    const t = s == null ? "" : String(s);
    if (/[",\n]/.test(t)) return `"${t.replaceAll('"', '""')}"`;
    return t;
  };
  const lines = [table.columns.map(esc).join(",")];
  for (const r of table.rows) {
    if (Array.isArray(r)) lines.push(r.map((v) => esc(formatCell(v))).join(","));
    else lines.push(table.columns.map((c) => esc(formatCell(r?.[c]))).join(","));
  }
  return lines.join("\n");
}

function download(filename, content, mime = "text/plain") {
  const blob = new Blob([content], { type: mime });
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = filename;
  a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 1500);
}

function renderOutput(data, requestedFormat) {
  lastOutput = data;
  outputCard.hidden = false;
  outputActions.innerHTML = "";

  const fmt = chooseFormat(requestedFormat, data);
  const table = rowsFromData(data);

  if ((fmt === "table" || fmt === "html" || fmt === "csv" || fmt === "excel") && table) {
    outputBody.innerHTML = renderTable(table);
    outputSub.textContent = `${table.rows.length} rows · ${table.columns.length} columns · format: ${fmt}`;
    addDownloadButton("Download CSV", () => download("extracted.csv", toCsv(table), "text/csv"));
    addDownloadButton("Download JSON", () => download("extracted.json", JSON.stringify(data, null, 2), "application/json"));
    addDownloadButton("Copy HTML", async () => {
      await navigator.clipboard.writeText(outputBody.innerHTML);
    });
    return;
  }

  if (fmt === "csv" || fmt === "excel") {
    const text = typeof data === "string" ? data : JSON.stringify(data, null, 2);
    outputBody.innerHTML = `<pre>${escapeHtml(text)}</pre>`;
    addDownloadButton("Download", () => download("extracted.csv", text, "text/csv"));
    outputSub.textContent = `format: ${fmt}`;
    return;
  }

  if (fmt === "html") {
    const text = typeof data === "string" ? data : JSON.stringify(data, null, 2);
    outputBody.innerHTML = `<pre>${escapeHtml(text)}</pre>`;
    addDownloadButton("Download HTML", () => download("extracted.html", text, "text/html"));
    outputSub.textContent = `format: html`;
    return;
  }

  if (fmt === "markdown") {
    const text = typeof data === "string" ? data : JSON.stringify(data, null, 2);
    outputBody.innerHTML = `<pre>${escapeHtml(text)}</pre>`;
    addDownloadButton("Download .md", () => download("extracted.md", text, "text/markdown"));
    outputSub.textContent = `format: markdown`;
    return;
  }

  // default JSON
  outputBody.innerHTML = `<pre>${escapeHtml(JSON.stringify(data, null, 2))}</pre>`;
  addDownloadButton("Download JSON", () => download("extracted.json", JSON.stringify(data, null, 2), "application/json"));
  if (table) {
    addDownloadButton("Download CSV", () => download("extracted.csv", toCsv(table), "text/csv"));
  }
  outputSub.textContent = `format: json`;
}

function addDownloadButton(label, onClick) {
  const btn = document.createElement("button");
  btn.type = "button";
  btn.textContent = label;
  btn.addEventListener("click", onClick);
  outputActions.appendChild(btn);
}

// ---------------- Token meter ----------------
function resetTokenMeter() {
  tokenMeter.hidden = true;
  tokenTotal.textContent = "0";
  tokenBreakdown.textContent = "0 in / 0 out";
}

function renderTokenUsage(data) {
  tokenMeter.hidden = false;
  const prompt = data.prompt_tokens || 0;
  const completion = data.completion_tokens || 0;
  const total = data.total_tokens || prompt + completion;
  tokenTotal.textContent = total.toLocaleString();
  tokenBreakdown.textContent = `${prompt.toLocaleString()} in / ${completion.toLocaleString()} out${data.estimated ? " · est." : ""}`;
}

// ---------------- Stream events ----------------
function handleStreamEvent({ event, data }) {
  switch (event) {
    case "thinking":
      // Ignored — the UI no longer narrates agent reasoning.
      break;
    case "flow_node":
      addNode({
        id: data.id,
        label: data.label,
        kind: data.kind || "agent",
        detail: data.detail || "",
        col: data.col ?? 0,
        parents: data.parents || [],
      });
      if (data.status) setNodeStatus(data.id, data.status, data.detail);
      break;
    case "flow_status":
      setNodeStatus(data.id, data.status, data.detail);
      break;
    case "flow_detail":
      setNodeDetail(data.id, data.detail);
      break;
    case "snapshot":
      appendTrace(`[snapshot] ${data.final_url} title="${data.title}" links=${data.links} forms=${data.forms} apis=${data.apis}`);
      break;
    case "sub_agents":
      agentsEl.textContent = JSON.stringify(data, null, 2);
      break;
    case "goal_memory":
      appendTrace(`[goal] ${data.goal || ""}`);
      appendTrace(`[goal] success=${(data.success_criteria || []).join(" | ")}`);
      break;
    case "interaction_plan":
      appendTrace(`[interaction-plan] needs=${data.needs_interaction} actions=${(data.actions || []).length} query="${data.search_query || ""}"`);
      break;
    case "evaluation":
      appendTrace(`[evaluation] passed=${data.passed} score=${data.score} next="${data.next_fix || ""}"`);
      break;
    case "plan":
      planEl.textContent = JSON.stringify(data, null, 2);
      break;
    case "script":
      codeEl.textContent = data.code || "";
      break;
    case "run":
      // Inspector — raw run dump
      appendTrace(`[run] ok=${data.ok}`);
      if (data.stderr) appendTrace(`[stderr] ${data.stderr}`);
      break;
    case "token_usage":
      renderTokenUsage(data);
      break;
    case "output":
      renderOutput(data.data, data.format);
      break;
    case "answer":
      answerCard.hidden = false;
      answerEl.textContent = data.text || data;
      break;
    case "answer_chunk":
      answerCard.hidden = false;
      if (!answerEl._initialized) { answerEl.textContent = ""; answerEl._initialized = true; }
      answerEl.textContent += data.text;
      break;
    case "llm_start":
      appendTrace(`[llm:${data.agent}] ${data.message || ""}`);
      break;
    case "llm_chunk":
      appendTrace(data.text, true);
      break;
    case "run_log":
      appendTrace(`[log] ${data.message}`);
      break;
    case "error":
      appendTrace(`[error] ${data.message}`);
      flowSub.textContent = `Error: ${data.message}`;
      break;
    case "cancelled":
      appendTrace(`[cancelled] ${data.message || "Run stopped."}`);
      flowSub.textContent = "Stopped.";
      break;
    case "done":
      appendTrace("[done] Run complete.");
      flowSub.textContent = "Run complete.";
      break;
  }
}

async function streamRun(body, signal) {
  const response = await fetch("/api/run/stream", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
    signal,
  });
  if (!response.ok || !response.body) {
    const text = await response.text();
    throw new Error(text || response.statusText);
  }
  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";
  while (true) {
    const { value, done } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });
    const lines = buffer.split("\n");
    buffer = lines.pop() || "";
    for (const line of lines) {
      if (!line.trim()) continue;
      try { handleStreamEvent(JSON.parse(line)); }
      catch (e) { appendTrace(`[parse-error] ${line}`); }
    }
  }
  if (buffer.trim()) {
    try { handleStreamEvent(JSON.parse(buffer)); } catch {}
  }
}

async function requestStop() {
  if (!currentRun) return;
  const { runId, controller } = currentRun;
  stopRun.disabled = true;
  stopRun.textContent = "Stopping…";
  appendTrace("[stop] Stop requested.");
  try {
    await fetch(`/api/run/${encodeURIComponent(runId)}/cancel`, { method: "POST" });
  } catch {}
  controller.abort();
}

stopRun.addEventListener("click", requestStop);

// ---------------- Form ----------------
form.addEventListener("submit", async (event) => {
  event.preventDefault();
  saveConfig();
  submit.disabled = true;
  stopRun.hidden = false;
  stopRun.disabled = false;
  stopRun.textContent = "Stop";
  submit.querySelector("span").textContent = "Working…";

  // Reset UI
  resetFlow();
  outputCard.hidden = true;
  outputBody.innerHTML = "";
  outputActions.innerHTML = "";
  outputSub.textContent = "";
  answerCard.hidden = true;
  answerEl.textContent = "";
  answerEl._initialized = false;
  planEl.textContent = "{}";
  codeEl.textContent = "# waiting for generated script";
  agentsEl.textContent = "{}";
  traceEl.textContent = "";
  flowSub.textContent = "Building flow…";
  resetTokenMeter();

  const runId = crypto?.randomUUID ? crypto.randomUUID() : `${Date.now()}-${Math.random().toString(16).slice(2)}`;
  const controller = new AbortController();
  currentRun = { runId, controller };

  const body = {
    run_id: runId,
    url: $("#url").value.trim(),
    extraction_goal: $("#goal").value.trim(),
    max_pages: Math.max(1, parseInt($("#max-pages").value, 10) || 1),
    use_browser: $("#use-browser").checked,
    run_generated_code: $("#run-code").checked,
    autonomous: $("#autonomous").checked,
    max_interaction_steps: 8,
    provider: providerSel.value,
    model: modelInput.value.trim(),
    api_key: apiKeyInput.value.trim(),
    base_url: baseUrlInput.value.trim(),
  };

  try {
    await streamRun(body, controller.signal);
  } catch (error) {
    if (error.name === "AbortError") {
      appendTrace("[cancelled] Browser stream aborted.");
      flowSub.textContent = "Stopped.";
    } else {
      appendTrace(`[error] ${error.message}`);
      flowSub.textContent = `Error: ${error.message}`;
    }
  } finally {
    currentRun = null;
    submit.disabled = false;
    stopRun.hidden = true;
    stopRun.disabled = false;
    stopRun.textContent = "Stop";
    submit.querySelector("span").textContent = "Extract data";
  }
});

// ---------------- Utils ----------------
function escapeHtml(s) {
  return String(s ?? "").replace(/[&<>"']/g, (c) => ({
    "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;",
  }[c]));
}

// ---------------- Init ----------------
loadConfig();
updateBaseUrlVisibility();
updateParallelCounter();
resetTokenMeter();
refreshHealth();

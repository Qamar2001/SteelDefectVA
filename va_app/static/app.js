/* SteelDefectVA — Coordinated 5-View Client Logic */
const CLASSES = ["crazing", "inclusion", "patches", "pitted_surface", "rolled-in_scale", "scratches"];
const SHORT_CLS = ["crz", "inc", "pat", "pit", "rol", "scr"];
const CLS_COLORS = {
  crazing: "#f97316",
  inclusion: "#a855f7",
  patches: "#10b981",
  pitted_surface: "#06b6d4",
  "rolled-in_scale": "#ef4444",
  scratches: "#3b82f6",
};

let ALL_RUNS = [];
let ACTIVE_RUN_ID = null;
let BASE_RUN_ID = null;
let ACTIVE_DATA = null;     // { meta, umap, eval }
let ACTIVE_THRESHOLDS = {}; // class -> {conf, iou}
let V2_MODE = "cm";
let FILTER_STATE = { brushedStems: null, cmCell: null };
let EDITED_STEMS = new Set();

// View 3 Interactive Canvas State
let CURRENT_DETAIL = null;
let WORKING_GT = [];
let SELECTED_GT_IDX = -1;
let DRAG_STATE = null;
let CANVAS_IMG = new Image();
let RECOMPUTE_TIMER = null;
let RETRAIN_POLL = null;

// ---------------------------------------------------------------------------
// Initialization
// ---------------------------------------------------------------------------
async function initApp() {
  const histSel = document.getElementById("histClassSelect");
  CLASSES.forEach(c => {
    const opt = document.createElement("option");
    opt.value = c;
    opt.textContent = c;
    histSel.appendChild(opt);
  });
  histSel.value = "crazing";

  setupCanvasEvents();
  setupDragAndDrop();
  await refreshRunsList();
}

function showToast(msg) {
  const t = document.getElementById("toast");
  if (!t) return;
  t.textContent = msg;
  t.classList.remove("hidden");
  clearTimeout(window._toastTimer);
  window._toastTimer = setTimeout(() => t.classList.add("hidden"), 2600);
}

function setupDragAndDrop() {
  const dz = document.getElementById("dropZone");
  if (!dz) return;
  ["dragenter", "dragover"].forEach(ev => dz.addEventListener(ev, e => { e.preventDefault(); dz.classList.add("dragover"); }));
  ["dragleave", "drop"].forEach(ev => dz.addEventListener(ev, e => { e.preventDefault(); dz.classList.remove("dragover"); }));
  dz.addEventListener("drop", e => {
    const f = e.dataTransfer.files && e.dataTransfer.files[0];
    if (f) runUploadPredict(f, f.name);
  });
}

async function refreshRunsList(selectRunId = null) {
  const res = await fetch("/api/runs");
  const data = await res.json();
  ALL_RUNS = data.runs || [];

  const hw = data.hardware;
  const hwText = document.getElementById("hwText");
  if (hwText) hwText.textContent = hw.cuda_available ? `GPU: ${hw.device_name}` : "CPU Portable Mode";

  EDITED_STEMS = new Set(data.feedback_summary.edited_stems || []);
  document.getElementById("kpiEdits").textContent = data.feedback_summary.total_edits;
  document.getElementById("kpiHard").textContent = `${data.feedback_summary.hard_flagged_count} hard cases flagged`;

  const runSel = document.getElementById("runSelect");
  const baseSel = document.getElementById("baseRunSelect");
  runSel.innerHTML = "";
  baseSel.innerHTML = "";

  ALL_RUNS.forEach(r => {
    const o1 = document.createElement("option");
    o1.value = r.run_id;
    o1.textContent = r.label;
    runSel.appendChild(o1);

    const o2 = document.createElement("option");
    o2.value = r.run_id;
    o2.textContent = r.label;
    baseSel.appendChild(o2);
  });

  if (ALL_RUNS.length === 0) {
    document.getElementById("retrainMsg").textContent = "Waiting for experimental runs to finish generating in runs_store/...";
    return;
  }

  BASE_RUN_ID = ALL_RUNS[0].run_id;
  ACTIVE_RUN_ID = selectRunId || ALL_RUNS[ALL_RUNS.length - 1].run_id;
  runSel.value = ACTIVE_RUN_ID;
  baseSel.value = BASE_RUN_ID;

  runSel.onchange = () => loadRun(runSel.value);
  baseSel.onchange = () => { BASE_RUN_ID = baseSel.value; loadDeltaView(); };

  await loadRun(ACTIVE_RUN_ID);
}

async function loadRun(runId) {
  ACTIVE_RUN_ID = runId;
  const res = await fetch(`/api/run/${runId}`);
  ACTIVE_DATA = await res.json();
  ACTIVE_THRESHOLDS = JSON.parse(JSON.stringify(ACTIVE_DATA.meta.thresholds));
  FILTER_STATE = { brushedStems: null, cmCell: null };

  renderKPIs(ACTIVE_DATA.eval);
  renderUMAP();
  renderV2();
  buildSlidersUI();
  renderConfHist();
  renderPriorityQueue();
  renderProvenanceChain();
  await loadDeltaView();

  const q = ACTIVE_DATA.eval.priority_queue || [];
  if (q.length > 0) {
    await loadImageDetail(q[0].stem);
  }
}

function switchTab(tab) {
  document.getElementById("vaTab").classList.toggle("hidden", tab !== "va");
  document.getElementById("uploadTab").classList.toggle("hidden", tab !== "upload");
  document.getElementById("tabVaBtn").classList.toggle("active", tab === "va");
  document.getElementById("tabUploadBtn").classList.toggle("active", tab === "upload");
}

// ---------------------------------------------------------------------------
// KPIs
// ---------------------------------------------------------------------------
function renderKPIs(ev) {
  const ov = ev.overall;
  document.getElementById("latencyPill").textContent = `NMS: ${ev.eval_latency_ms.toFixed(1)} ms`;
  document.getElementById("kpiMap").textContent = `${(ov.mAP50 * 100).toFixed(1)}%`;
  document.getElementById("kpiMap95").textContent = `mAP@0.5:0.95: ${((ov.mAP50_95 || 0) * 100).toFixed(1)}%`;
  document.getElementById("kpiRecall").textContent = `${(ov.recall * 100).toFixed(1)}%`;
  document.getElementById("kpiFnr").textContent = `Missed Rate (FNR): ${ov.FNR_percent.toFixed(1)}%`;
  document.getElementById("kpiPrec").textContent = `${(ov.precision * 100).toFixed(1)}%`;
  document.getElementById("kpiFdr").textContent = `False Discovery (FDR): ${ov.FDR_percent.toFixed(1)}%`;
  document.getElementById("kpiF1").textContent = `${(ov.f1 * 100).toFixed(1)}%`;
  document.getElementById("kpiTpFn").textContent = `TP: ${ov.tp} | FN: ${ov.fn}`;
  document.getElementById("kpiLoc").textContent = `${ov.loc_conflict}`;
  document.getElementById("kpiFpSub").textContent = `out of ${ov.fp} Total FPs (${ov.fp > 0 ? Math.round(ov.loc_conflict * 100 / ov.fp) : 0}%)`;
}

// ---------------------------------------------------------------------------
// VIEW 1: 2D UMAP Embedding with Linked Brushing
// ---------------------------------------------------------------------------
function renderUMAP() {
  const rows = ACTIVE_DATA.umap || [];
  const traces = [];
  const symbols = { correct: "circle", loc_conflict: "diamond", false_positive: "x", misclassified: "square" };

  CLASSES.forEach(cls => {
    const sub = rows.filter(r => r.predicted_class === cls);
    if (sub.length === 0) return;
    traces.push({
      type: "scattergl",
      mode: "markers",
      name: cls,
      x: sub.map(r => r.x),
      y: sub.map(r => r.y),
      customdata: sub.map(r => r.stem),
      text: sub.map(r => `${r.image}<br>Pred: ${r.predicted_class} (${r.confidence})<br>GT: ${r.matched_gt_class}<br>IoU: ${r.iou} | ${r.error_type}`),
      hoverinfo: "text",
      marker: {
        size: sub.map(r => r.error_type === "correct" ? 6 : 9),
        color: CLS_COLORS[cls],
        symbol: sub.map(r => symbols[r.error_type] || "circle"),
        opacity: 0.82,
        line: { width: 0.6, color: "#0f172a" },
      },
    });
  });

  const layout = {
    paper_bgcolor: "rgba(0,0,0,0)",
    plot_bgcolor: "rgba(7,11,20,0.65)",
    margin: { l: 18, r: 10, t: 8, b: 18 },
    dragmode: "lasso",
    legend: { orientation: "h", y: -0.05, font: { color: "#cbd5e1", size: 10 } },
    xaxis: { showgrid: false, zeroline: false, showticklabels: false },
    yaxis: { showgrid: false, zeroline: false, showticklabels: false },
  };

  Plotly.newPlot("umapPlot", traces, layout, { responsive: true, displayModeBar: true, modeBarButtonsToRemove: ["toImage", "autoScale2d"] });

  const umapDiv = document.getElementById("umapPlot");
  umapDiv.on("plotly_selected", evt => {
    if (!evt || !evt.points || evt.points.length === 0) return;
    const stems = new Set(evt.points.map(p => p.customdata));
    FILTER_STATE.brushedStems = stems;
    FILTER_STATE.cmCell = null;
    updateFilterBanner(`UMAP Brushed Slice: ${stems.size} unique images selected`);
    renderPriorityQueue();
  });
  umapDiv.on("plotly_click", evt => {
    if (evt && evt.points && evt.points.length > 0) {
      loadImageDetail(evt.points[0].customdata);
    }
  });
}

// ---------------------------------------------------------------------------
// VIEW 2: Interactive Confusion Matrix & TIDE Breakdown
// ---------------------------------------------------------------------------
function setV2Mode(mode) {
  V2_MODE = mode;
  document.getElementById("v2CmBtn").classList.toggle("btn-teal", mode === "cm");
  document.getElementById("v2TideBtn").classList.toggle("btn-teal", mode === "tide");
  renderV2();
}

function renderV2() {
  if (V2_MODE === "cm") {
    const cm = ACTIVE_DATA.eval.confusion_matrix;
    const labels = [...SHORT_CLS, "Bkg/Miss"];
    const zText = cm.map(row => row.map(v => v > 0 ? String(v) : ""));

    const trace = {
      type: "heatmap",
      z: cm,
      x: labels,
      y: labels,
      text: zText,
      texttemplate: "%{text}",
      textfont: { size: 11 },
      colorscale: "YlGnBu",
      showscale: false,
      hovertemplate: "Pred: %{y}<br>True: %{x}<br>Count: %{z}<extra></extra>",
    };
    const layout = {
      paper_bgcolor: "#111827",
      plot_bgcolor: "#0f172a",
      margin: { l: 64, r: 10, t: 10, b: 56 },
      xaxis: { title: { text: "Ground Truth (Right col = FPs)", font: { color: "#94a3b8", size: 11 } }, tickfont: { color: "#e2e8f0", size: 10 } },
      yaxis: { title: { text: "Predicted (Bottom row = Missed)", font: { color: "#94a3b8", size: 11 } }, autorange: "reversed", tickfont: { color: "#e2e8f0", size: 10 } },
    };
    Plotly.newPlot("cmPlot", [trace], layout, { responsive: true, displayModeBar: false });

    const cmDiv = document.getElementById("cmPlot");
    cmDiv.on("plotly_click", evt => {
      if (!evt || !evt.points || evt.points.length === 0) return;
      const pt = evt.points[0];
      const predIdx = labels.indexOf(pt.y);
      const trueIdx = labels.indexOf(pt.x);
      FILTER_STATE.cmCell = { predIdx, trueIdx, predLbl: pt.y, trueLbl: pt.x };
      FILTER_STATE.brushedStems = null;
      updateFilterBanner(`Confusion Cell: Pred=${pt.y} vs True=${pt.x} (${pt.z} instances)`);
      renderPriorityQueue();
    });
  } else {
    // TIDE Error Breakdown Stacked Horizontal Bars
    const pc = ACTIVE_DATA.eval.per_class;
    const traces = [
      { name: "Correct (TP)", type: "bar", orientation: "h", y: CLASSES, x: CLASSES.map(c => pc[c].tp), marker: { color: "#10b981" } },
      { name: "LocConflict (0.1-0.5)", type: "bar", orientation: "h", y: CLASSES, x: CLASSES.map(c => pc[c].loc_conflict), marker: { color: "#f59e0b" } },
      { name: "Background FP", type: "bar", orientation: "h", y: CLASSES, x: CLASSES.map(c => pc[c].bkg_fp), marker: { color: "#a855f7" } },
      { name: "Missed GT (FN)", type: "bar", orientation: "h", y: CLASSES, x: CLASSES.map(c => pc[c].fn), marker: { color: "#ef4444" } },
    ];
    const layout = {
      barmode: "stack",
      paper_bgcolor: "#111827",
      plot_bgcolor: "#0f172a",
      margin: { l: 98, r: 12, t: 10, b: 44 },
      legend: { orientation: "h", y: -0.18, font: { color: "#cbd5e1", size: 10 } },
      xaxis: { tickfont: { color: "#cbd5e1", size: 10 }, gridcolor: "#1e293b" },
      yaxis: { autorange: "reversed", tickfont: { color: "#e2e8f0", size: 10 } },
    };
    Plotly.newPlot("cmPlot", traces, layout, { responsive: true, displayModeBar: false });
  }
}

function updateFilterBanner(msg) {
  const b = document.getElementById("filterBanner");
  document.getElementById("filterText").textContent = msg;
  b.classList.remove("hidden");
}

function clearFilters() {
  FILTER_STATE = { brushedStems: null, cmCell: null };
  document.getElementById("filterBanner").classList.add("hidden");
  renderPriorityQueue();
}

// ---------------------------------------------------------------------------
// VIEW 3: Priority Queue & Interactive HTML5 Canvas Box Editor
// ---------------------------------------------------------------------------
function renderPriorityQueue() {
  let queue = ACTIVE_DATA.eval.priority_queue || [];
  const dets = ACTIVE_DATA.eval.detections || [];

  if (FILTER_STATE.brushedStems) {
    queue = queue.filter(q => FILTER_STATE.brushedStems.has(q.stem));
  } else if (FILTER_STATE.cmCell) {
    const { predIdx, trueIdx } = FILTER_STATE.cmCell;
    const matchStems = new Set();
    dets.forEach(d => {
      const pIdx = d.predicted_class === "NONE" ? 6 : CLASSES.indexOf(d.predicted_class);
      const tIdx = (d.error_type === "false_positive" || d.error_type === "loc_conflict") ? 6 : CLASSES.indexOf(d.matched_gt_class);
      if (pIdx === predIdx && tIdx === trueIdx) matchStems.add(d.stem);
    });
    queue = queue.filter(q => matchStems.has(q.stem));
  }

  const hideEdited = document.getElementById("hideEditedCheck")?.checked;
  if (hideEdited) {
    queue = queue.filter(q => !EDITED_STEMS.has(q.stem));
  }

  document.getElementById("queueCount").textContent = queue.length;
  const listEl = document.getElementById("queueList");
  listEl.innerHTML = "";

  const displayLimit = (FILTER_STATE.brushedStems || FILTER_STATE.cmCell) ? queue.length : 120;
  queue.slice(0, displayLimit).forEach(item => {
    const isEdited = EDITED_STEMS.has(item.stem);
    const div = document.createElement("div");
    div.className = "queue-item" + (isEdited ? " edited" : "") + (CURRENT_DETAIL && CURRENT_DETAIL.stem === item.stem ? " selected" : "");
    div.onclick = () => loadImageDetail(item.stem);
    div.innerHTML = `
      <div class="q-stem">${item.stem}</div>
      <div class="q-badges">
        ${isEdited ? `<span class="b-done">&#10003; Edited</span>` : ""}
        ${item.missed > 0 ? `<span class="b-miss">Miss:${item.missed}</span>` : ""}
        ${item.loc_conflict > 0 ? `<span class="b-loc">Loc:${item.loc_conflict}</span>` : ""}
        ${item.false_positive > 0 ? `<span class="b-fp">FP:${item.false_positive}</span>` : ""}
      </div>
    `;
    listEl.appendChild(div);
  });

  if (queue.length > 0 && (!CURRENT_DETAIL || !queue.some(q => q.stem === CURRENT_DETAIL.stem))) {
    loadImageDetail(queue[0].stem);
  }
}

async function loadImageDetail(stem) {
  const thParam = encodeURIComponent(JSON.stringify(ACTIVE_THRESHOLDS));
  const res = await fetch(`/api/image_detail/${ACTIVE_RUN_ID}/${stem}?thresholds_json=${thParam}`);
  CURRENT_DETAIL = await res.json();
  WORKING_GT = JSON.parse(JSON.stringify(CURRENT_DETAIL.gt_boxes));
  SELECTED_GT_IDX = WORKING_GT.length > 0 ? 0 : -1;

  document.getElementById("v3StemTag").textContent = stem + (CURRENT_DETAIL.is_edited ? " (Edited)" : "");
  const hardBtn = document.getElementById("hardFlagBtn");
  hardBtn.classList.toggle("btn-red", CURRENT_DETAIL.is_hard_flagged);
  hardBtn.textContent = CURRENT_DETAIL.is_hard_flagged ? "Hard Flagged" : "Flag Hard Error";

  // Highlight selected in queue
  document.querySelectorAll(".queue-item").forEach(el => {
    el.classList.toggle("selected", el.querySelector(".q-stem").textContent === stem);
  });

  // Render nearest true-positive neighbor crops
  const nbDiv = document.getElementById("neighborsContainer");
  nbDiv.innerHTML = "";
  (CURRENT_DETAIL.neighbors || []).forEach(nb => {
    const d = document.createElement("div");
    d.className = "nb-thumb";
    d.onclick = () => loadImageDetail(nb.stem);
    d.innerHTML = `<img src="/api/image_file/${nb.stem}" title="${nb.stem} (${nb.predicted_class}, conf=${nb.confidence})" /><span>${nb.predicted_class.slice(0, 6)}</span>`;
    nbDiv.appendChild(d);
  });

  CANVAS_IMG = new Image();
  CANVAS_IMG.onload = () => redrawCanvas();
  CANVAS_IMG.src = CURRENT_DETAIL.image_url;
}

function computeIoUJS(b1, b2) {
  const x1 = Math.max(b1[0], b2[0]), y1 = Math.max(b1[1], b2[1]);
  const x2 = Math.min(b1[2], b2[2]), y2 = Math.min(b1[3], b2[3]);
  const inter = Math.max(0, x2 - x1) * Math.max(0, y2 - y1);
  const a1 = Math.max(0, b1[2] - b1[0]) * Math.max(0, b1[3] - b1[1]);
  const a2 = Math.max(0, b2[2] - b2[0]) * Math.max(0, b2[3] - b2[1]);
  const u = a1 + a2 - inter;
  return u > 0 ? inter / u : 0;
}

function redrawCanvas() {
  const canvas = document.getElementById("boxCanvas");
  const ctx = canvas.getContext("2d");
  const S = 276 / 200;
  ctx.clearRect(0, 0, 276, 276);
  if (CANVAS_IMG.complete && CANVAS_IMG.naturalWidth > 0) {
    ctx.drawImage(CANVAS_IMG, 0, 0, 276, 276);
  }

  // Optional Blind 10px Rule Preview
  if (document.getElementById("showRulePreview").checked && CURRENT_DETAIL) {
    ctx.save();
    ctx.strokeStyle = "#c084fc";
    ctx.lineWidth = 2;
    ctx.setLineDash([3, 3]);
    (CURRENT_DETAIL.rule_clean_boxes || []).forEach(b => {
      const [x1, y1, x2, y2] = b.box;
      ctx.strokeRect(x1 * S, y1 * S, (x2 - x1) * S, (y2 - y1) * S);
    });
    ctx.restore();
  }

  // Ground-Truth Editable Boxes (Green; selected has yellow corner handles)
  WORKING_GT.forEach((g, idx) => {
    const [x1, y1, x2, y2] = g.box;
    const isSel = idx === SELECTED_GT_IDX;
    ctx.strokeStyle = isSel ? "#22c55e" : "#10b981";
    ctx.lineWidth = isSel ? 2.6 : 1.8;
    ctx.setLineDash([]);
    ctx.strokeRect(x1 * S, y1 * S, (x2 - x1) * S, (y2 - y1) * S);

    ctx.fillStyle = "rgba(16, 185, 129, 0.85)";
    ctx.fillRect(x1 * S, Math.max(0, y1 * S - 14), 78, 14);
    ctx.fillStyle = "#fff";
    ctx.font = "bold 10px Inter, sans-serif";
    ctx.fillText(`GT: ${g.cls_name.slice(0, 8)}`, x1 * S + 3, Math.max(11, y1 * S - 3));

    if (isSel) {
      ctx.fillStyle = "#facc15";
      [[x1, y1], [x2, y1], [x1, y2], [x2, y2]].forEach(([hx, hy]) => {
        ctx.fillRect(hx * S - 4, hy * S - 4, 8, 8);
      });
    }
  });

  // Model Predictions (Dashed Amber/Red) + Live Recalculated IoU!
  let maxIouText = [];
  if (CURRENT_DETAIL) {
    (CURRENT_DETAIL.predictions || []).forEach(p => {
      const [x1, y1, x2, y2] = p.box;
      let bestIou = 0;
      WORKING_GT.forEach(g => { bestIou = Math.max(bestIou, computeIoUJS(p.box, g.box)); });
      const col = bestIou >= 0.5 ? "#38bdf8" : "#f59e0b";
      ctx.save();
      ctx.strokeStyle = col;
      ctx.lineWidth = 2;
      ctx.setLineDash([5, 3]);
      ctx.strokeRect(x1 * S, y1 * S, (x2 - x1) * S, (y2 - y1) * S);
      ctx.restore();

      ctx.fillStyle = col;
      const ty = Math.min(266, y2 * S);
      ctx.fillRect(x1 * S, ty, 92, 13);
      ctx.fillStyle = "#0f172a";
      ctx.font = "bold 9.5px Inter, sans-serif";
      ctx.fillText(`${p.cls_name.slice(0, 6)} ${p.conf.toFixed(2)} IoU:${bestIou.toFixed(2)}`, x1 * S + 2, ty + 10);
      maxIouText.push(`${p.cls_name}(${p.conf.toFixed(2)}): IoU=${bestIou.toFixed(2)}`);
    });
  }

  document.getElementById("liveIouBar").textContent =
    maxIouText.length > 0 ? `Live IoU: ${maxIouText.slice(0, 2).join(" | ")}` : "No predictions above active class threshold (Missed GT)";
}

function setupCanvasEvents() {
  const canvas = document.getElementById("boxCanvas");
  const S = 276 / 200;

  canvas.addEventListener("mousedown", e => {
    const rect = canvas.getBoundingClientRect();
    const mx = (e.clientX - rect.left) / S;
    const my = (e.clientY - rect.top) / S;

    // Check corner handle of selected box first
    if (SELECTED_GT_IDX >= 0 && WORKING_GT[SELECTED_GT_IDX]) {
      const b = WORKING_GT[SELECTED_GT_IDX].box;
      const corners = [
        { k: "tl", x: b[0], y: b[1] }, { k: "tr", x: b[2], y: b[1] },
        { k: "bl", x: b[0], y: b[3] }, { k: "br", x: b[2], y: b[3] },
      ];
      for (const c of corners) {
        if (Math.hypot(mx - c.x, my - c.y) < 10) {
          DRAG_STATE = { mode: c.k, idx: SELECTED_GT_IDX, startX: mx, startY: my, orig: [...b] };
          return;
        }
      }
    }

    // Check if clicking inside any GT box to select & drag
    for (let i = 0; i < WORKING_GT.length; i++) {
      const b = WORKING_GT[i].box;
      if (mx >= b[0] && mx <= b[2] && my >= b[1] && my <= b[3]) {
        SELECTED_GT_IDX = i;
        document.getElementById("relabelSelect").value = WORKING_GT[i].cls_name;
        DRAG_STATE = { mode: "move", idx: i, startX: mx, startY: my, orig: [...b] };
        redrawCanvas();
        return;
      }
    }
  });

  window.addEventListener("mousemove", e => {
    if (!DRAG_STATE) return;
    const rect = canvas.getBoundingClientRect();
    const mx = Math.max(0, Math.min(200, (e.clientX - rect.left) / S));
    const my = Math.max(0, Math.min(200, (e.clientY - rect.top) / S));
    const b = WORKING_GT[DRAG_STATE.idx].box;
    const o = DRAG_STATE.orig;

    if (DRAG_STATE.mode === "move") {
      const dx = mx - DRAG_STATE.startX, dy = my - DRAG_STATE.startY;
      const w = o[2] - o[0], h = o[3] - o[1];
      b[0] = Math.max(0, Math.min(200 - w, o[0] + dx));
      b[1] = Math.max(0, Math.min(200 - h, o[1] + dy));
      b[2] = b[0] + w;
      b[3] = b[1] + h;
    } else if (DRAG_STATE.mode === "tl") { b[0] = Math.min(mx, b[2] - 4); b[1] = Math.min(my, b[3] - 4); }
    else if (DRAG_STATE.mode === "tr") { b[2] = Math.max(mx, b[0] + 4); b[1] = Math.min(my, b[3] - 4); }
    else if (DRAG_STATE.mode === "bl") { b[0] = Math.min(mx, b[2] - 4); b[3] = Math.max(my, b[1] + 4); }
    else if (DRAG_STATE.mode === "br") { b[2] = Math.max(mx, b[0] + 4); b[3] = Math.max(my, b[1] + 4); }
    redrawCanvas();
  });

  window.addEventListener("mouseup", () => { DRAG_STATE = null; });
}

function acceptTopPred() {
  if (!CURRENT_DETAIL || !CURRENT_DETAIL.predictions.length) return;
  const p = CURRENT_DETAIL.predictions[0];
  WORKING_GT.push({ cls_id: p.cls_id, cls_name: p.cls_name, box: [...p.box] });
  SELECTED_GT_IDX = WORKING_GT.length - 1;
  redrawCanvas();
}

function mergeOverlappingGT() {
  if (WORKING_GT.length < 2) return;
  const merged = [];
  const used = new Array(WORKING_GT.length).fill(false);
  for (let i = 0; i < WORKING_GT.length; i++) {
    if (used[i]) continue;
    let cur = { ...WORKING_GT[i], box: [...WORKING_GT[i].box] };
    for (let j = i + 1; j < WORKING_GT.length; j++) {
      if (used[j] || WORKING_GT[j].cls_id !== cur.cls_id) continue;
      if (computeIoUJS(cur.box, WORKING_GT[j].box) > 0.05) {
        cur.box = [
          Math.min(cur.box[0], WORKING_GT[j].box[0]),
          Math.min(cur.box[1], WORKING_GT[j].box[1]),
          Math.max(cur.box[2], WORKING_GT[j].box[2]),
          Math.max(cur.box[3], WORKING_GT[j].box[3]),
        ];
        used[j] = true;
      }
    }
    merged.push(cur);
  }
  WORKING_GT = merged;
  SELECTED_GT_IDX = 0;
  redrawCanvas();
}

function relabelSelectedGT() {
  if (SELECTED_GT_IDX < 0 || !WORKING_GT[SELECTED_GT_IDX]) return;
  const newCls = document.getElementById("relabelSelect").value;
  WORKING_GT[SELECTED_GT_IDX].cls_name = newCls;
  WORKING_GT[SELECTED_GT_IDX].cls_id = CLASSES.indexOf(newCls);
  redrawCanvas();
}

function deleteSelectedGT() {
  if (SELECTED_GT_IDX < 0) return;
  WORKING_GT.splice(SELECTED_GT_IDX, 1);
  SELECTED_GT_IDX = WORKING_GT.length > 0 ? 0 : -1;
  redrawCanvas();
}

async function toggleHardFlag() {
  if (!CURRENT_DETAIL) return;
  const nextFlag = !CURRENT_DETAIL.is_hard_flagged;
  CURRENT_DETAIL.is_hard_flagged = nextFlag;
  const res = await fetch("/api/save_box_edits", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      stem: CURRENT_DETAIL.stem,
      gt_boxes: WORKING_GT,
      op: nextFlag ? "flag_hard_error" : "unflag_hard_error",
      detail: nextFlag ? "Flagged for hard-example oversampling" : "Unflagged",
      hard_flagged: nextFlag,
    }),
  });
  const out = await res.json();
  document.getElementById("kpiEdits").textContent = out.total_edits;
  document.getElementById("kpiHard").textContent = `${out.hard_flagged_count} hard examples flagged`;
  const hardBtn = document.getElementById("hardFlagBtn");
  hardBtn.classList.toggle("btn-red", nextFlag);
  hardBtn.textContent = nextFlag ? "Hard Flagged" : "Flag Hard Error";
}

async function commitBoxEdits() {
  if (!CURRENT_DETAIL) return;
  const res = await fetch("/api/save_box_edits", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      stem: CURRENT_DETAIL.stem,
      gt_boxes: WORKING_GT,
      op: "edit_gt_boxes",
      detail: `Saved ${WORKING_GT.length} boxes via View 3 Canvas`,
    }),
  });
  const out = await res.json();
  EDITED_STEMS.add(CURRENT_DETAIL.stem);
  document.getElementById("kpiEdits").textContent = out.total_edits;
  document.getElementById("v3StemTag").textContent = `${CURRENT_DETAIL.stem} (Saved)`;
  renderPriorityQueue();
  showToast(`Saved ${WORKING_GT.length} edited boxes for ${CURRENT_DETAIL.stem}`);
}

// ---------------------------------------------------------------------------
// VIEW 4: Per-Class Confidence & NMS IoU Sliders (<50ms live recomputation)
// ---------------------------------------------------------------------------
function buildSlidersUI() {
  const grid = document.getElementById("slidersGrid");
  grid.innerHTML = "";

  CLASSES.forEach(c => {
    const th = ACTIVE_THRESHOLDS[c] || { conf: 0.25, iou: 0.60 };
    const pc = ACTIVE_DATA.eval.per_class[c];
    const box = document.createElement("div");
    box.className = "slider-box";
    box.innerHTML = `
      <div class="slider-head">
        <span style="color:${CLS_COLORS[c]};">${c}</span>
        <span id="stat_${c}" style="color:#cbd5e1;font-size:10.5px;">R:${(pc.recall*100).toFixed(0)}% P:${(pc.precision*100).toFixed(0)}%</span>
      </div>
      <div class="slider-row">
        <span style="width:28px;">Conf</span>
        <input type="range" min="0.05" max="0.75" step="0.01" value="${th.conf}" id="conf_${c}" oninput="onSliderChange('${c}')" />
        <span id="confVal_${c}" style="width:28px;text-align:right;font-weight:700;">${th.conf.toFixed(2)}</span>
      </div>
      <div class="slider-row">
        <span style="width:28px;">NMS</span>
        <input type="range" min="0.20" max="0.85" step="0.05" value="${th.iou}" id="iou_${c}" oninput="onSliderChange('${c}')" />
        <span id="iouVal_${c}" style="width:28px;text-align:right;">${th.iou.toFixed(2)}</span>
      </div>
    `;
    grid.appendChild(box);
  });
}

function onSliderChange(cls) {
  const cVal = parseFloat(document.getElementById(`conf_${cls}`).value);
  const iVal = parseFloat(document.getElementById(`iou_${cls}`).value);
  document.getElementById(`confVal_${cls}`).textContent = cVal.toFixed(2);
  document.getElementById(`iouVal_${cls}`).textContent = iVal.toFixed(2);
  ACTIVE_THRESHOLDS[cls] = { conf: cVal, iou: iVal };
  document.getElementById("histClassSelect").value = cls;

  clearTimeout(RECOMPUTE_TIMER);
  RECOMPUTE_TIMER = setTimeout(recomputeLiveThresholds, 60);
}

async function recomputeLiveThresholds() {
  const res = await fetch("/api/recompute_thresholds", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ run_id: ACTIVE_RUN_ID, thresholds: ACTIVE_THRESHOLDS }),
  });
  const ev = await res.json();
  ACTIVE_DATA.eval = ev;

  renderKPIs(ev);
  renderV2();
  CLASSES.forEach(c => {
    const pc = ev.per_class[c];
    const el = document.getElementById(`stat_${c}`);
    if (el) el.textContent = `R:${(pc.recall*100).toFixed(0)}% P:${(pc.precision*100).toFixed(0)}%`;
  });
  renderConfHist();
  renderPriorityQueue();
  if (CURRENT_DETAIL) loadImageDetail(CURRENT_DETAIL.stem);
}

function resetGlobalThresholds() {
  CLASSES.forEach(c => { ACTIVE_THRESHOLDS[c] = { conf: 0.25, iou: 0.60 }; });
  buildSlidersUI();
  recomputeLiveThresholds();
}

async function saveActiveThresholds() {
  await fetch("/api/save_thresholds", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ run_id: ACTIVE_RUN_ID, thresholds: ACTIVE_THRESHOLDS }),
  });
  const cur = parseInt(document.getElementById("kpiEdits").textContent || "0", 10);
  document.getElementById("kpiEdits").textContent = cur + 1;
  showToast("Saved active per-class thresholds to disk");
}

function renderConfHist() {
  const cls = document.getElementById("histClassSelect").value || "crazing";
  const hist = (ACTIVE_DATA.eval.conf_hist || {})[cls] || { tp: [], fp: [], below_thresh: [] };
  const th = (ACTIVE_THRESHOLDS[cls] || { conf: 0.25 }).conf;

  const traces = [
    { name: "True Positives", type: "histogram", x: hist.tp, xbins: { start: 0.05, end: 1.0, size: 0.05 }, marker: { color: "rgba(16,185,129,0.75)" } },
    { name: "FPs / LocConflicts", type: "histogram", x: hist.fp, xbins: { start: 0.05, end: 1.0, size: 0.05 }, marker: { color: "rgba(239,68,68,0.70)" } },
    { name: "Below Slider (Suppressed)", type: "histogram", x: hist.below_thresh, xbins: { start: 0.05, end: 1.0, size: 0.05 }, marker: { color: "rgba(245,158,11,0.50)" } },
  ];
  const layout = {
    barmode: "overlay",
    paper_bgcolor: "rgba(0,0,0,0)",
    plot_bgcolor: "rgba(7,11,20,0.65)",
    margin: { l: 38, r: 10, t: 8, b: 32 },
    legend: { orientation: "h", y: 1.15, font: { color: "#cbd5e1", size: 10 } },
    xaxis: { range: [0.04, 0.98], tickfont: { color: "#cbd5e1", size: 10 }, title: { text: `${cls} Confidence Score`, font: { color: "#94a3b8", size: 10 } } },
    yaxis: { tickfont: { color: "#cbd5e1", size: 10 }, gridcolor: "#1e293b" },
    shapes: [
      { type: "line", x0: 0.25, x1: 0.25, y0: 0, y1: 1, yref: "paper", line: { color: "#94a3b8", width: 1.5, dash: "dash" } },
      { type: "line", x0: th, x1: th, y0: 0, y1: 1, yref: "paper", line: { color: "#facc15", width: 2.5 } },
    ],
  };
  Plotly.newPlot("confHistPlot", traces, layout, { responsive: true, displayModeBar: false });
}

// ---------------------------------------------------------------------------
// VIEW 5: Provenance Chain, Delta Chart & Live Retraining Trigger
// ---------------------------------------------------------------------------
function renderProvenanceChain() {
  const el = document.getElementById("provChain");
  el.innerHTML = "";
  ALL_RUNS.forEach((r, idx) => {
    const node = document.createElement("div");
    node.className = "prov-node" + (r.run_id === ACTIVE_RUN_ID ? " active" : "");
    node.onclick = () => { document.getElementById("runSelect").value = r.run_id; loadRun(r.run_id); };
    node.innerHTML = `
      <div class="prov-node-title">${r.label}</div>
      <div class="prov-node-stat">mAP50: ${(r.overall.mAP50*100).toFixed(1)}% | R: ${(r.overall.recall*100).toFixed(1)}%</div>
      <div class="prov-node-stat">FNR: ${r.overall.FNR_percent.toFixed(1)}% | F1: ${(r.overall.f1*100).toFixed(1)}%</div>
    `;
    el.appendChild(node);
    if (idx < ALL_RUNS.length - 1) {
      const arr = document.createElement("span");
      arr.className = "prov-arrow";
      arr.textContent = "→";
      el.appendChild(arr);
    }
  });
}

async function loadDeltaView() {
  if (!BASE_RUN_ID || !ACTIVE_RUN_ID) return;
  const res = await fetch(`/api/delta/${BASE_RUN_ID}/${ACTIVE_RUN_ID}`);
  const d = await res.json();

  const xLabels = ["Overall\nmAP50", "Overall\nRecall", "Overall\nF1", "Crazing\nRecall", "Rolled-in\nRecall", "Overall\nFNR (↓)"];
  const yVals = [
    d.overall_delta.mAP50,
    d.overall_delta.recall,
    d.overall_delta.f1,
    d.per_class_delta.crazing.recall,
    d.per_class_delta["rolled-in_scale"].recall,
    d.overall_delta.FNR_percent,
  ];
  const colors = yVals.map((v, i) => {
    if (i === 5) return v <= 0 ? "#10b981" : "#ef4444"; // Negative FNR delta is GOOD!
    return v >= 0 ? "#14b8a6" : "#ef4444";
  });

  const trace = {
    type: "bar",
    x: xLabels,
    y: yVals,
    text: yVals.map(v => `${v >= 0 ? "+" : ""}${v.toFixed(1)}%`),
    textposition: "outside",
    textfont: { color: "#f8fafc", size: 10 },
    marker: { color: colors },
  };
  const yMin = Math.min(-22, Math.min(...yVals) - 10);
  const yMax = Math.max(25, Math.max(...yVals) + 12);
  const layout = {
    paper_bgcolor: "rgba(0,0,0,0)",
    plot_bgcolor: "rgba(7,11,20,0.65)",
    margin: { l: 38, r: 10, t: 28, b: 42 },
    title: { text: `Delta (Δ): ${d.target.label} minus ${d.base.label}`, font: { color: "#fde68a", size: 11 } },
    xaxis: { tickfont: { color: "#cbd5e1", size: 9.5 } },
    yaxis: { range: [yMin, yMax], tickfont: { color: "#cbd5e1", size: 10 }, zeroline: true, zerolinecolor: "#94a3b8", gridcolor: "#1e293b" },
  };
  Plotly.newPlot("deltaPlot", [trace], layout, { responsive: true, displayModeBar: false });
}

async function triggerRetrain() {
  const mode = document.getElementById("retrainMode").value;
  document.getElementById("retrainBtn").disabled = true;
  await fetch("/api/retrain", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ base_run_id: ACTIVE_RUN_ID, mode, thresholds: ACTIVE_THRESHOLDS }),
  });

  clearInterval(RETRAIN_POLL);
  RETRAIN_POLL = setInterval(async () => {
    const r = await fetch("/api/retrain/status");
    const st = await r.json();
    document.getElementById("retrainMsg").textContent = st.message;
    document.getElementById("retrainProgress").style.width = `${st.progress}%`;
    if (!st.running) {
      clearInterval(RETRAIN_POLL);
      document.getElementById("retrainBtn").disabled = false;
      if (st.new_run_id) {
        await refreshRunsList(st.new_run_id);
      }
    }
  }, 1500);
}

// ---------------------------------------------------------------------------
// TAB 2: Live Image Upload + Steel Surface Domain Gate
// ---------------------------------------------------------------------------
async function runUploadPredict(customBlob = null, customName = "sample.jpg") {
  const input = document.getElementById("uploadInput");
  const file = customBlob || (input.files && input.files[0]);
  if (!file) {
    alert("Please choose an image file first (or click one of the Quick Test Sample buttons).");
    return;
  }

  const fd = new FormData();
  fd.append("file", file, customName);
  fd.append("va_run_id", ACTIVE_RUN_ID || "run_3_va_closed_loop");
  fd.append("baseline_run_id", BASE_RUN_ID || "run_0_baseline_raw");
  fd.append("thresholds_json", JSON.stringify(ACTIVE_THRESHOLDS));
  fd.append("override_ood", document.getElementById("overrideOodCheck").checked ? "true" : "false");

  const res = await fetch("/api/predict_upload", { method: "POST", body: fd });
  const out = await res.json();

  const banner = document.getElementById("oodBanner");
  const grid = document.getElementById("uploadResultsGrid");
  banner.classList.remove("hidden");

  if (!out.accepted) {
    grid.classList.add("hidden");
    const d = out.ood.diagnostics;
    banner.className = "ood-warning";
    banner.innerHTML = `
      <div style="font-size:15px;font-weight:800;margin-bottom:6px;">&#9888; Non-Steel Image Detected — Please Upload a Steel Surface Image</div>
      <div style="margin-bottom:8px;">${out.ood.message}</div>
      <div style="font-size:11.5px;color:#fca5a5;">
        Diagnostics: Resolution=${d.resolution} | Mean Saturation=${d.mean_saturation} | RGB Channel Diff=${d.rgb_channel_diff} | Extreme White/Black=${d.extreme_pixel_pct}% | Texture Gradient=${d.texture_gradient}
      </div>
      <div style="margin-top:10px;"><img src="${out.preview_b64}" style="max-height:180px;border-radius:6px;border:1px solid #ef4444;" /></div>
    `;
    return;
  }

  banner.className = "ood-ok";
  banner.innerHTML = `<strong>&#10004; Steel Surface Verified:</strong> ${out.ood.message} (Sat=${out.ood.diagnostics.mean_saturation}, RGB Diff=${out.ood.diagnostics.rgb_channel_diff}, Gradient=${out.ood.diagnostics.texture_gradient})`;

  grid.classList.remove("hidden");
  document.getElementById("baseUploadMeta").textContent = `${out.baseline_run_id} | ${out.baseline_detections.length} detections | ${out.baseline_ms} ms`;
  document.getElementById("vaUploadMeta").textContent = `${out.va_run_id} (Live Thresholds) | ${out.va_detections.length} detections | ${out.va_ms} ms`;
  document.getElementById("baseUploadImg").src = out.baseline_image_b64;
  document.getElementById("vaUploadImg").src = out.va_image_b64;

  renderDetTable("baseUploadTable", out.baseline_detections);
  renderDetTable("vaUploadTable", out.va_detections);
}

function renderDetTable(elId, dets) {
  const tbl = document.getElementById(elId);
  if (!dets.length) {
    tbl.innerHTML = "<tr><td style='color:#94a3b8;'>No defects detected above threshold.</td></tr>";
    return;
  }
  let html = "<tr><th>Defect Class</th><th>Confidence</th><th>Bounding Box [x1,y1,x2,y2]</th></tr>";
  dets.forEach(d => {
    html += `<tr><td style="color:${CLS_COLORS[d.cls_name] || '#fff'};font-weight:700;">${d.cls_name}</td><td>${(d.conf*100).toFixed(1)}%</td><td>[${d.box.map(v => Math.round(v)).join(", ")}]</td></tr>`;
  });
  tbl.innerHTML = html;
}

async function testSampleStem(stem) {
  const r = await fetch(`/api/image_file/${stem}`);
  const blob = await r.blob();
  await runUploadPredict(blob, `${stem}.jpg`);
}

window.addEventListener("DOMContentLoaded", initApp);

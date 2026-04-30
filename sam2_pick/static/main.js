// State will be expanded in later tasks.
const state = {
  info: null,
  image: null,            // HTMLImageElement (resized)
  inferenceSize: null,    // {w, h}
  originalSize: null,     // {w, h}
  imageBasename: null,
  canvases: {},
  ctxs: {},
  zoom: 1.0,
};
function applyZoom() {
  if (!state.inferenceSize) return;
  const w = state.inferenceSize.w * state.zoom;
  const h = state.inferenceSize.h * state.zoom;
  for (const id of ["image-canvas", "overlay-canvas", "markers-canvas"]) {
    const c = state.canvases[id];
    if (!c) continue;
    c.style.width = w + "px";
    c.style.height = h + "px";
  }
  const wrap = document.querySelector(".canvas-wrap");
  if (wrap) { wrap.style.width = w + "px"; wrap.style.height = h + "px"; }
  const pct = Math.round(state.zoom * 100);
  document.getElementById("zoom-label").textContent = pct + "%";
  const slider = document.getElementById("zoom-slider");
  if (slider && Number(slider.value) !== pct) slider.value = String(pct);
}

function fitZoom() {
  if (!state.inferenceSize) return;
  const scroll = document.querySelector(".canvas-scroll");
  if (!scroll) return;
  const padding = 16;
  const availW = scroll.clientWidth - padding;
  const availH = scroll.clientHeight - padding;
  const z = Math.min(availW / state.inferenceSize.w, availH / state.inferenceSize.h);
  state.zoom = Math.max(0.25, Math.min(4, z));
  applyZoom();
}

async function loadImageFromServer() {
  state.info = await fetch("/api/info").then(r => r.json());
  state.inferenceSize = { w: state.info.inference_size[0], h: state.info.inference_size[1] };
  state.originalSize = { w: state.info.original_size[0], h: state.info.original_size[1] };
  state.imageBasename = state.info.image_basename;

  const img = new Image();
  // bust the browser cache when re-fetching after a swap
  await new Promise((res, rej) => {
    img.onload = res; img.onerror = rej;
    img.src = "/api/image?t=" + Date.now();
  });
  state.image = img;

  for (const id of ["image-canvas", "overlay-canvas", "markers-canvas"]) {
    const c = document.getElementById(id);
    c.width = state.inferenceSize.w;
    c.height = state.inferenceSize.h;
    state.canvases[id] = c;
    state.ctxs[id] = c.getContext("2d");
    state.ctxs[id].clearRect(0, 0, c.width, c.height);
  }
  state.ctxs["image-canvas"].drawImage(img, 0, 0);
  document.getElementById("image-name").textContent = state.imageBasename || "";
  // Fit on first load and after each swap, then user can adjust.
  fitZoom();
}

function clearSessionState() {
  state.currentClicks = [];
  state.currentCandidates = [];
  state.currentCandidateIdx = 0;
  for (const item of state.collection || []) URL.revokeObjectURL(item.thumbnailUrl);
  state.collection = [];
  state.selectedCollectionIds = new Set();
  collectionCounter = 0;
  if (state.ctxs["overlay-canvas"]) {
    state.ctxs["overlay-canvas"].clearRect(0, 0, state.inferenceSize.w, state.inferenceSize.h);
    state.ctxs["markers-canvas"].clearRect(0, 0, state.inferenceSize.w, state.inferenceSize.h);
  }
  updateCandidateLabel();
  renderCollection();
}

loadImageFromServer().catch(e => { console.error(e); alert("init failed: " + e.message); });

// Currently active selection
state.currentClicks = [];          // [{x, y, label}] in inference coords
state.currentCandidates = [];       // [{mask_id, score, bbox}]
state.currentCandidateIdx = 0;

function eventToInferenceCoords(ev) {
  const c = state.canvases["image-canvas"];
  const rect = c.getBoundingClientRect();
  const x = Math.round((ev.clientX - rect.left) * (c.width / rect.width));
  const y = Math.round((ev.clientY - rect.top) * (c.height / rect.height));
  return { x, y };
}

async function fetchMaskImage(maskId) {
  const blob = await fetch(`/api/mask/${maskId}`).then(r => r.blob());
  const img = new Image();
  const url = URL.createObjectURL(blob);
  img.src = url;
  await img.decode();
  URL.revokeObjectURL(url);
  return img;
}

function drawMarkers() {
  const ctx = state.ctxs["markers-canvas"];
  ctx.clearRect(0, 0, ctx.canvas.width, ctx.canvas.height);
  for (const click of state.currentClicks) {
    ctx.save();
    ctx.translate(click.x, click.y);
    ctx.fillStyle = click.label === 1 ? "yellow" : "#ff453a";
    ctx.strokeStyle = "black"; ctx.lineWidth = 1.5;
    ctx.beginPath();
    for (let i = 0; i < 10; i++) {
      const r = i % 2 === 0 ? 8 : 4;
      const a = (i / 10) * Math.PI * 2 - Math.PI / 2;
      const px = Math.cos(a) * r, py = Math.sin(a) * r;
      i === 0 ? ctx.moveTo(px, py) : ctx.lineTo(px, py);
    }
    ctx.closePath(); ctx.fill(); ctx.stroke();
    ctx.restore();
  }
}

async function drawCurrentOverlay() {
  const ctx = state.ctxs["overlay-canvas"];
  ctx.clearRect(0, 0, ctx.canvas.width, ctx.canvas.height);
  if (!state.currentCandidates.length) return;
  const c = state.currentCandidates[state.currentCandidateIdx];
  const img = await fetchMaskImage(c.mask_id);
  ctx.globalAlpha = 0.55;
  ctx.drawImage(img, 0, 0);
  ctx.globalAlpha = 1.0;
}

async function runPredict() {
  if (!state.currentClicks.length) return;
  const body = { clicks: state.currentClicks };
  // Refining: pass the currently displayed mask so SAM2 carves it iteratively
  // (negative clicks would otherwise have minimal visible effect).
  if (state.currentClicks.length > 1 && state.currentCandidates.length > 0) {
    body.prev_mask_id = state.currentCandidates[state.currentCandidateIdx].mask_id;
  }
  const r = await fetch("/api/predict", {
    method: "POST",
    headers: { "content-type": "application/json" },
    body: JSON.stringify(body),
  });
  if (!r.ok) { console.error(await r.text()); return; }
  const data = await r.json();
  state.currentCandidates = data.candidates;
  state.currentCandidateIdx = 0;
  let best = -1;
  data.candidates.forEach((c, i) => { if (c.score > best) { best = c.score; state.currentCandidateIdx = i; } });
  await drawCurrentOverlay();
  drawMarkers();
  updateCandidateLabel();
}

state.canvases["markers-canvas"] = document.getElementById("markers-canvas");
state.canvases["markers-canvas"].style.pointerEvents = "auto";
state.canvases["markers-canvas"].addEventListener("click", async (ev) => {
  const { x, y } = eventToInferenceCoords(ev);
  if (ev.shiftKey) {
    state.currentClicks.push({ x, y, label: 1 });
  } else if (ev.altKey) {
    if (!state.currentClicks.length) return;  // negative needs an existing positive
    state.currentClicks.push({ x, y, label: 0 });
  } else {
    state.currentClicks = [{ x, y, label: 1 }];
  }
  await runPredict();
});
// Right-click acts as ⌥ Option+click: add negative refinement (and suppress browser menu).
state.canvases["markers-canvas"].addEventListener("contextmenu", async (ev) => {
  ev.preventDefault();
  if (!state.currentClicks.length) return;  // negative needs an existing positive
  const { x, y } = eventToInferenceCoords(ev);
  state.currentClicks.push({ x, y, label: 0 });
  await runPredict();
});

function updateCandidateLabel() {
  const el = document.getElementById("candidate-label");
  if (!state.currentCandidates.length) { el.textContent = "— / —"; return; }
  const c = state.currentCandidates[state.currentCandidateIdx];
  el.textContent = `${state.currentCandidateIdx + 1} / ${state.currentCandidates.length}  iou=${c.score.toFixed(2)}`;
}

document.getElementById("btn-prev").addEventListener("click", async () => {
  if (!state.currentCandidates.length) return;
  state.currentCandidateIdx = (state.currentCandidateIdx - 1 + state.currentCandidates.length) % state.currentCandidates.length;
  await drawCurrentOverlay();
  updateCandidateLabel();
});
document.getElementById("btn-next").addEventListener("click", async () => {
  if (!state.currentCandidates.length) return;
  state.currentCandidateIdx = (state.currentCandidateIdx + 1) % state.currentCandidates.length;
  await drawCurrentOverlay();
  updateCandidateLabel();
});
document.getElementById("btn-reset").addEventListener("click", () => {
  state.currentClicks = [];
  state.currentCandidates = [];
  state.currentCandidateIdx = 0;
  state.ctxs["overlay-canvas"].clearRect(0, 0, state.inferenceSize.w, state.inferenceSize.h);
  state.ctxs["markers-canvas"].clearRect(0, 0, state.inferenceSize.w, state.inferenceSize.h);
  updateCandidateLabel();
});

state.collection = [];           // [{id, mask_id, thumbnailUrl}]
state.selectedCollectionIds = new Set();
let collectionCounter = 0;

async function fetchThumbnail(maskId) {
  // Cropped to the mask's bbox so the 64x64 cell shows the object, not a sea of transparency.
  const blob = await fetch("/api/copy", {
    method: "POST",
    headers: { "content-type": "application/json" },
    body: JSON.stringify({ mask_ids: [maskId], crop: true }),
  }).then(r => r.blob());
  return URL.createObjectURL(blob);
}

function renderCollection() {
  const ul = document.getElementById("collection-list");
  ul.innerHTML = "";
  for (const item of state.collection) {
    const li = document.createElement("li");
    li.dataset.id = item.id;
    if (state.selectedCollectionIds.has(item.id)) li.classList.add("selected");
    const img = document.createElement("img");
    img.src = item.thumbnailUrl;
    const actions = document.createElement("div");
    actions.className = "actions";
    const copyBtn = document.createElement("button");
    copyBtn.textContent = "⎘ Copy";
    copyBtn.dataset.action = "copy";
    const saveBtn = document.createElement("button");
    saveBtn.textContent = "⤓ Save";
    saveBtn.dataset.action = "save";
    actions.append(copyBtn, saveBtn);
    li.append(img, actions);
    ul.append(li);
  }
  updateUnionButtons();
}

function updateUnionButtons() {
  const has = state.selectedCollectionIds.size > 0;
  document.getElementById("btn-copy-union").disabled = !has;
  document.getElementById("btn-save-union").disabled = !has;
}

document.getElementById("btn-add").addEventListener("click", async () => {
  if (!state.currentCandidates.length) return;
  const cand = state.currentCandidates[state.currentCandidateIdx];
  const id = `c_${++collectionCounter}`;
  const thumbnailUrl = await fetchThumbnail(cand.mask_id);
  state.collection.push({ id, mask_id: cand.mask_id, thumbnailUrl });
  renderCollection();
});

function showToast(msg, ms = 2400) {
  const t = document.getElementById("toast");
  t.textContent = msg;
  t.hidden = false;
  clearTimeout(t._timer);
  t._timer = setTimeout(() => { t.hidden = true; }, ms);
}

async function copyMaskIdsToClipboard(maskIds) {
  const blob = await fetch("/api/copy", {
    method: "POST",
    headers: { "content-type": "application/json" },
    body: JSON.stringify({ mask_ids: maskIds, crop: true }),
  }).then(r => r.blob());
  await navigator.clipboard.write([new ClipboardItem({ "image/png": blob })]);
}

async function saveMaskIds(maskIds) {
  const r = await fetch("/api/save", {
    method: "POST",
    headers: { "content-type": "application/json" },
    body: JSON.stringify({ mask_ids: maskIds, crop: true }),
  });
  if (!r.ok) throw new Error(await r.text());
  return r.json();
}

document.getElementById("collection-list").addEventListener("click", async (ev) => {
  const li = ev.target.closest("li");
  if (!li) return;
  const item = state.collection.find(c => c.id === li.dataset.id);
  if (!item) return;
  const action = ev.target.dataset?.action;
  if (action === "copy") {
    try {
      await copyMaskIdsToClipboard([item.mask_id]);
      showToast("Copied to clipboard");
    } catch (e) {
      showToast("Copy failed: " + e.message);
    }
    return;
  }
  if (action === "save") {
    try {
      const { filename } = await saveMaskIds([item.mask_id]);
      showToast(`Saved ${filename}`);
    } catch (e) {
      showToast("Save failed: " + e.message);
    }
    return;
  }
  // Click on the row (not a button) → toggle selection
  if (ev.metaKey || ev.ctrlKey) {
    if (state.selectedCollectionIds.has(item.id)) state.selectedCollectionIds.delete(item.id);
    else state.selectedCollectionIds.add(item.id);
  } else {
    state.selectedCollectionIds.clear();
    state.selectedCollectionIds.add(item.id);
  }
  renderCollection();
});

document.getElementById("btn-copy-union").addEventListener("click", async () => {
  const ids = [...state.selectedCollectionIds]
    .map(id => state.collection.find(c => c.id === id)?.mask_id)
    .filter(Boolean);
  if (!ids.length) return;
  try {
    await copyMaskIdsToClipboard(ids);
    showToast(`Copied union of ${ids.length}`);
  } catch (e) {
    showToast("Copy failed: " + e.message);
  }
});

document.getElementById("btn-save-union").addEventListener("click", async () => {
  const ids = [...state.selectedCollectionIds]
    .map(id => state.collection.find(c => c.id === id)?.mask_id)
    .filter(Boolean);
  if (!ids.length) return;
  try {
    const { filename } = await saveMaskIds(ids);
    showToast(`Saved union → ${filename}`);
  } catch (e) {
    showToast("Save failed: " + e.message);
  }
});

document.getElementById("zoom-slider").addEventListener("input", (ev) => {
  state.zoom = Number(ev.target.value) / 100;
  applyZoom();
});
document.getElementById("zoom-label").addEventListener("click", fitZoom);

// Middle-mouse drag to pan when zoomed in. The canvas-scroll element provides
// the overflow viewport; we just programmatically set scrollLeft/scrollTop.
{
  const scroll = document.querySelector(".canvas-scroll");
  let pan = null;
  scroll.addEventListener("mousedown", (ev) => {
    if (ev.button !== 1) return;
    ev.preventDefault();  // suppress macOS autoscroll bubble
    pan = {
      x: ev.clientX, y: ev.clientY,
      sl: scroll.scrollLeft, st: scroll.scrollTop,
    };
    scroll.style.cursor = "grabbing";
  });
  // Listen on window so a drag that leaves the viewport still updates / ends.
  window.addEventListener("mousemove", (ev) => {
    if (!pan) return;
    scroll.scrollLeft = pan.sl - (ev.clientX - pan.x);
    scroll.scrollTop  = pan.st - (ev.clientY - pan.y);
  });
  const endPan = () => { if (pan) { pan = null; scroll.style.cursor = ""; } };
  window.addEventListener("mouseup", endPan);
  window.addEventListener("blur", endPan);
}

const fileInput = document.getElementById("file-input");
const btnLoad = document.getElementById("btn-load");
btnLoad.addEventListener("click", () => fileInput.click());

async function uploadImageFile(f) {
  if (!f || !f.type.startsWith("image/")) {
    showToast("Not an image file");
    return;
  }
  btnLoad.disabled = true;
  showToast(`Loading ${f.name}…`, 60_000);
  try {
    const fd = new FormData();
    fd.append("file", f);
    const r = await fetch("/api/load_image", { method: "POST", body: fd });
    if (!r.ok) throw new Error(await r.text());
    clearSessionState();
    await loadImageFromServer();
    showToast(`Loaded ${state.imageBasename}`);
  } catch (e) {
    showToast("Load failed: " + e.message);
  } finally {
    btnLoad.disabled = false;
  }
}

fileInput.addEventListener("change", async () => {
  const f = fileInput.files?.[0];
  if (!f) return;
  try { await uploadImageFile(f); } finally {
    fileInput.value = "";  // allow re-selecting the same file
  }
});

// Drag-and-drop anywhere onto the page to swap image.
{
  const dropOverlay = document.createElement("div");
  dropOverlay.id = "drop-overlay";
  dropOverlay.textContent = "Drop image to load";
  document.body.appendChild(dropOverlay);

  let dragDepth = 0;
  const isImageDrag = (ev) => {
    const items = ev.dataTransfer?.items;
    if (items && items.length) {
      for (const it of items) if (it.kind === "file") return true;
    }
    // Fallback: some browsers don't expose items during dragenter — accept any with Files type
    const types = ev.dataTransfer?.types;
    return !!types && Array.from(types).includes("Files");
  };
  window.addEventListener("dragenter", (ev) => {
    if (!isImageDrag(ev)) return;
    ev.preventDefault();
    dragDepth++;
    dropOverlay.classList.add("active");
  });
  window.addEventListener("dragover", (ev) => {
    if (!isImageDrag(ev)) return;
    ev.preventDefault();
    ev.dataTransfer.dropEffect = "copy";
  });
  window.addEventListener("dragleave", (ev) => {
    if (!isImageDrag(ev)) return;
    dragDepth = Math.max(0, dragDepth - 1);
    if (dragDepth === 0) dropOverlay.classList.remove("active");
  });
  window.addEventListener("drop", async (ev) => {
    if (!isImageDrag(ev)) return;
    ev.preventDefault();
    dragDepth = 0;
    dropOverlay.classList.remove("active");
    const f = ev.dataTransfer?.files?.[0];
    if (f) await uploadImageFile(f);
  });
}

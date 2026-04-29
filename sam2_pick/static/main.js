// State will be expanded in later tasks.
const state = {
  info: null,
  image: null,            // HTMLImageElement (resized)
  inferenceSize: null,    // {w, h}
  originalSize: null,     // {w, h}
  imageBasename: null,
  canvases: {},
  ctxs: {},
};

async function init() {
  state.info = await fetch("/api/info").then(r => r.json());
  state.inferenceSize = { w: state.info.inference_size[0], h: state.info.inference_size[1] };
  state.originalSize = { w: state.info.original_size[0], h: state.info.original_size[1] };
  state.imageBasename = state.info.image_basename;

  const img = new Image();
  await new Promise((res, rej) => {
    img.onload = res; img.onerror = rej;
    img.src = "/api/image";
  });
  state.image = img;

  for (const id of ["image-canvas", "overlay-canvas", "markers-canvas"]) {
    const c = document.getElementById(id);
    c.width = state.inferenceSize.w;
    c.height = state.inferenceSize.h;
    state.canvases[id] = c;
    state.ctxs[id] = c.getContext("2d");
  }
  state.ctxs["image-canvas"].drawImage(img, 0, 0);
  console.log("sam2_pick ready", state.info);
}

init().catch(e => { console.error(e); alert("init failed: " + e.message); });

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
  img.src = URL.createObjectURL(blob);
  await img.decode();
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
  const r = await fetch("/api/predict", {
    method: "POST",
    headers: { "content-type": "application/json" },
    body: JSON.stringify({ clicks: state.currentClicks }),
  });
  if (!r.ok) { console.error(await r.text()); return; }
  const data = await r.json();
  state.currentCandidates = data.candidates;
  // Pick highest-scoring as default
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
  // Only plain click in this task. Modifiers handled in Task 10.
  if (ev.shiftKey || ev.altKey) return;
  const { x, y } = eventToInferenceCoords(ev);
  state.currentClicks = [{ x, y, label: 1 }];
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

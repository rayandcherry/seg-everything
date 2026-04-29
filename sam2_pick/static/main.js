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

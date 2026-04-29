# SAM2 Local Pick Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a local CLI (`python -m sam2_pick <image>`) that opens a browser UI for click-prompt segmentation with SAM2, exporting masks as full-resolution alpha PNGs.

**Architecture:** Single Python process — FastAPI serves both static frontend (vanilla HTML/JS) and JSON API. SAM2 model + image state held in memory. Frontend talks to localhost via fetch. Inference runs on a downscaled (≤1024 long edge) copy; output upscales mask back to original resolution.

**Tech Stack:** Python 3.10+, PyTorch + SAM2 (already installed in `.venv`), FastAPI, uvicorn, vanilla HTML/CSS/JS in browser.

**Spec:** `docs/superpowers/specs/2026-04-28-sam2-local-pick-design.md`

---

## File Layout

```
sam2_pick/
  __init__.py          # version, package marker
  __main__.py          # CLI: argparse → start uvicorn
  inference.py         # SAM2Picker class: load model, set_image, predict, mask store
  output.py            # mask upscale, alpha-PNG encoding, filename incrementing, union
  server.py            # FastAPI app factory and route handlers
  static/
    index.html         # layout
    main.js            # canvas + click handlers + sidebar logic
    style.css          # styling
```

Each module has one responsibility:

- `inference.py` — only knows about SAM2 + numpy. No web framework imports.
- `output.py` — pure functions on numpy + filesystem. No SAM2 imports.
- `server.py` — only HTTP. Holds an `inference.SAM2Picker` instance and dispatches to `output` for serialization.
- `__main__.py` — only CLI parsing. Constructs `SAM2Picker`, hands to `server.create_app()`, runs uvicorn.

Per the spec, **v1 has no automated tests**. Each task ends with a smoke check (curl / browser action) plus a commit. The full manual test checklist runs in the final task.

---

## Task 1: Project skeleton + CLI argparse + dependencies

**Files:**
- Create: `sam2_pick/__init__.py`
- Create: `sam2_pick/__main__.py`

**Steps:**

- [ ] **Step 1.1: Install FastAPI and uvicorn into the existing venv**

```bash
uv pip install --python .venv/bin/python "fastapi>=0.110" "uvicorn[standard]>=0.27"
```

Expected: installs cleanly, no error. Verify:

```bash
.venv/bin/python -c "import fastapi, uvicorn; print(fastapi.__version__, uvicorn.__version__)"
```

- [ ] **Step 1.2: Create the package marker**

`sam2_pick/__init__.py`:
```python
__version__ = "0.1.0"
```

- [ ] **Step 1.3: Create CLI entry with argparse stub**

`sam2_pick/__main__.py`:
```python
"""sam2_pick CLI: local click-prompt segmentation tool."""
import argparse
import sys
from pathlib import Path


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        prog="python -m sam2_pick",
        description="Local SAM2 click-prompt segmentation tool.",
    )
    p.add_argument("image", type=Path, help="path to input image")
    p.add_argument("--port", type=int, default=7777, help="HTTP port (default 7777)")
    p.add_argument("--output", type=Path, default=Path("./sam2_output"),
                   help="output directory for saved masks")
    p.add_argument("--model", choices=["tiny", "small", "base_plus", "large"],
                   default="base_plus", help="SAM2 model size")
    p.add_argument("--max-side", type=int, default=1024,
                   help="resize image to this max long-edge for inference")
    p.add_argument("--no-browser", action="store_true",
                   help="do not auto-open browser")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if not args.image.exists():
        print(f"error: image not found: {args.image}", file=sys.stderr)
        return 1
    args.output.mkdir(parents=True, exist_ok=True)
    print(f"loaded args: image={args.image} port={args.port} model={args.model}")
    # TODO (next tasks): build SAM2Picker, start FastAPI server.
    return 0


if __name__ == "__main__":
    sys.exit(main())
```

- [ ] **Step 1.4: Smoke check the CLI**

```bash
.venv/bin/python -m sam2_pick --help
```
Expected: shows the argparse usage block including `image`, `--port`, `--output`, `--model`, `--max-side`, `--no-browser`.

```bash
.venv/bin/python -m sam2_pick notebooks/images/cars.jpg
```
Expected: `loaded args: image=notebooks/images/cars.jpg port=7777 model=base_plus` and exits 0. `./sam2_output/` directory now exists.

```bash
.venv/bin/python -m sam2_pick nonexistent.png
```
Expected: stderr says `error: image not found: nonexistent.png`, exit code 1.

- [ ] **Step 1.5: Commit**

```bash
git add sam2_pick/__init__.py sam2_pick/__main__.py
git commit -m "scaffold sam2_pick CLI entry point"
```

---

## Task 2: Inference module (SAM2Picker class)

**Files:**
- Create: `sam2_pick/inference.py`

This module wraps `SAM2ImagePredictor` and tracks generated masks by id so the server can return ids and clients can later reference them for output.

**Steps:**

- [ ] **Step 2.1: Implement the SAM2Picker class**

`sam2_pick/inference.py`:
```python
"""SAM2 click-prompt wrapper. Holds image + embedding + mask store in memory."""
import os
from pathlib import Path
from typing import Iterable

import cv2
import numpy as np
import torch
from PIL import Image

from sam2.build_sam import build_sam2
from sam2.sam2_image_predictor import SAM2ImagePredictor


_MODEL_CFG = {
    "tiny":      "configs/sam2.1/sam2.1_hiera_t.yaml",
    "small":     "configs/sam2.1/sam2.1_hiera_s.yaml",
    "base_plus": "configs/sam2.1/sam2.1_hiera_b+.yaml",
    "large":     "configs/sam2.1/sam2.1_hiera_l.yaml",
}
_MODEL_CKPT = {
    "tiny":      "checkpoints/sam2.1_hiera_tiny.pt",
    "small":     "checkpoints/sam2.1_hiera_small.pt",
    "base_plus": "checkpoints/sam2.1_hiera_base_plus.pt",
    "large":     "checkpoints/sam2.1_hiera_large.pt",
}


def _pick_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


class SAM2Picker:
    """Holds one image's state. Single-image scope per process (v1)."""

    def __init__(self, model_size: str = "base_plus", device: torch.device | None = None):
        os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
        self.device = device or _pick_device()
        sam2 = build_sam2(_MODEL_CFG[model_size], _MODEL_CKPT[model_size],
                          device=self.device, apply_postprocessing=False)
        self.predictor = SAM2ImagePredictor(sam2)
        # populated by load_image
        self.image_orig: np.ndarray | None = None       # (H_orig, W_orig, 3) uint8
        self.image_resized: np.ndarray | None = None    # (H_inf, W_inf, 3) uint8
        self.original_size: tuple[int, int] | None = None    # (W_orig, H_orig)
        self.inference_size: tuple[int, int] | None = None   # (W_inf, H_inf)
        # mask store: id -> mask at inference resolution (binary uint8)
        self._masks: dict[str, np.ndarray] = {}
        self._next_mask_id = 1

    def load_image(self, path: Path, max_side: int = 1024) -> None:
        pil = Image.open(path).convert("RGB")
        self.image_orig = np.array(pil)
        self.original_size = pil.size  # (W, H)
        w, h = pil.size
        scale = min(1.0, max_side / max(w, h))
        if scale < 1.0:
            new_w, new_h = int(round(w * scale)), int(round(h * scale))
            pil_resized = pil.resize((new_w, new_h), Image.LANCZOS)
        else:
            pil_resized = pil
        self.image_resized = np.array(pil_resized)
        self.inference_size = pil_resized.size
        self.predictor.set_image(self.image_resized)

    def predict(self, clicks: list[tuple[int, int, int]]) -> list[dict]:
        """clicks: list of (x, y, label) at inference resolution. label: 1=positive, 0=negative.

        Returns 3 candidate dicts: {mask_id, score, bbox: [x, y, w, h]}.
        Stores each candidate mask in self._masks.
        """
        if not clicks:
            raise ValueError("predict requires at least one click")
        coords = np.array([[x, y] for x, y, _ in clicks], dtype=np.float32)
        labels = np.array([lab for _, _, lab in clicks], dtype=np.int32)
        masks, scores, _ = self.predictor.predict(
            point_coords=coords, point_labels=labels, multimask_output=True,
        )
        # masks: (3, H_inf, W_inf) bool
        out = []
        for i in range(masks.shape[0]):
            mask = masks[i].astype(np.uint8)
            mask_id = f"m_{self._next_mask_id:04d}"
            self._next_mask_id += 1
            self._masks[mask_id] = mask
            ys, xs = np.where(mask > 0)
            if xs.size == 0:
                bbox = [0, 0, 0, 0]
            else:
                bbox = [int(xs.min()), int(ys.min()),
                        int(xs.max() - xs.min() + 1), int(ys.max() - ys.min() + 1)]
            out.append({"mask_id": mask_id, "score": float(scores[i]), "bbox": bbox})
        return out

    def get_mask(self, mask_id: str) -> np.ndarray:
        if mask_id not in self._masks:
            raise KeyError(mask_id)
        return self._masks[mask_id]

    def upscale_mask(self, mask: np.ndarray) -> np.ndarray:
        """Inference-resolution mask → original-resolution binary mask."""
        assert self.original_size is not None
        w_orig, h_orig = self.original_size
        upscaled = cv2.resize(mask, (w_orig, h_orig), interpolation=cv2.INTER_NEAREST)
        return (upscaled > 0).astype(np.uint8)

    def union_masks(self, mask_ids: Iterable[str]) -> np.ndarray:
        """OR multiple inference-resolution masks. Returns binary uint8."""
        ids = list(mask_ids)
        if not ids:
            raise ValueError("union_masks requires at least one mask_id")
        out = np.zeros_like(self._masks[ids[0]])
        for mid in ids:
            out |= self._masks[mid]
        return (out > 0).astype(np.uint8)
```

- [ ] **Step 2.2: Smoke check inference end-to-end**

Run this throwaway script to verify the wrapper works:

```bash
PYTORCH_ENABLE_MPS_FALLBACK=1 .venv/bin/python - <<'PY'
from pathlib import Path
from sam2_pick.inference import SAM2Picker

p = SAM2Picker(model_size="base_plus")
p.load_image(Path("notebooks/images/cars.jpg"), max_side=1024)
print(f"orig={p.original_size} inf={p.inference_size}")

cands = p.predict([(500, 400, 1)])
for c in cands:
    print(c)

m = p.get_mask(cands[0]["mask_id"])
print(f"mask shape={m.shape} sum={m.sum()}")

up = p.upscale_mask(m)
print(f"upscaled shape={up.shape}")

uni = p.union_masks([c["mask_id"] for c in cands])
print(f"union sum={uni.sum()}")
PY
```

Expected (rough): `orig=(2250, 1500) inf=(1024, 682)`, three candidate dicts with `score` between 0 and 1, mask shape `(682, 1024)`, upscaled shape `(1500, 2250)`, union sum > any single mask sum.

- [ ] **Step 2.3: Commit**

```bash
git add sam2_pick/inference.py
git commit -m "add SAM2Picker inference wrapper"
```

---

## Task 3: Output module (alpha PNG + filename incrementing + union helper)

**Files:**
- Create: `sam2_pick/output.py`

Pure functions on numpy + filesystem; no SAM2 dependency. Used by the server to serialize masks for /save and /copy.

**Steps:**

- [ ] **Step 3.1: Implement output helpers**

`sam2_pick/output.py`:
```python
"""Mask → alpha PNG encoding and filename allocation."""
import io
import re
from pathlib import Path

import numpy as np
from PIL import Image


def to_alpha_png(image_orig: np.ndarray, mask_orig: np.ndarray) -> bytes:
    """Compose a full-canvas RGBA PNG: original RGB inside mask, transparent outside.

    image_orig: (H, W, 3) uint8 at original resolution
    mask_orig:  (H, W) uint8 binary (0 or 1) at original resolution
    """
    assert image_orig.shape[:2] == mask_orig.shape, \
        f"shape mismatch: image {image_orig.shape[:2]} vs mask {mask_orig.shape}"
    h, w = image_orig.shape[:2]
    rgba = np.zeros((h, w, 4), dtype=np.uint8)
    inside = mask_orig > 0
    rgba[inside, :3] = image_orig[inside]
    rgba[inside, 3] = 255
    buf = io.BytesIO()
    Image.fromarray(rgba, mode="RGBA").save(buf, format="PNG", optimize=False)
    return buf.getvalue()


_PATTERN = re.compile(r"^(?P<base>.+)_mask_(?P<num>\d{3,})\.png$")


def next_filename(output_dir: Path, basename: str) -> Path:
    """Find the next available `{basename}_mask_NNN.png` in output_dir.

    NNN starts at 001 and increments past any existing matching files.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    max_num = 0
    for f in output_dir.iterdir():
        if not f.is_file():
            continue
        m = _PATTERN.match(f.name)
        if m and m.group("base") == basename:
            n = int(m.group("num"))
            if n > max_num:
                max_num = n
    return output_dir / f"{basename}_mask_{max_num + 1:03d}.png"
```

- [ ] **Step 3.2: Smoke check the output helpers**

```bash
.venv/bin/python - <<'PY'
import numpy as np
from pathlib import Path
import tempfile, shutil

from sam2_pick.output import to_alpha_png, next_filename

# alpha PNG
img = (np.ones((10, 20, 3), dtype=np.uint8) * 200)
mask = np.zeros((10, 20), dtype=np.uint8); mask[2:8, 5:15] = 1
png = to_alpha_png(img, mask)
print(f"alpha png: {len(png)} bytes")
assert png.startswith(b"\x89PNG"), "not a PNG"

# filename
tmp = Path(tempfile.mkdtemp())
try:
    print(next_filename(tmp, "home"))   # should be home_mask_001.png
    (tmp / "home_mask_001.png").write_bytes(b"x")
    print(next_filename(tmp, "home"))   # 002
    (tmp / "home_mask_007.png").write_bytes(b"x")
    print(next_filename(tmp, "home"))   # 008 (skips ahead)
    print(next_filename(tmp, "other"))  # other_mask_001.png (different basename)
finally:
    shutil.rmtree(tmp)
PY
```

Expected output:
```
alpha png: <some number> bytes
.../home_mask_001.png
.../home_mask_002.png
.../home_mask_008.png
.../other_mask_001.png
```

- [ ] **Step 3.3: Commit**

```bash
git add sam2_pick/output.py
git commit -m "add output helpers for alpha-PNG encoding and filename allocation"
```

---

## Task 4: FastAPI server skeleton + image endpoint

**Files:**
- Create: `sam2_pick/server.py`
- Modify: `sam2_pick/__main__.py`

The server holds a `SAM2Picker` instance, an `output_dir`, and the input image's basename. We expose three things in this task: the index page, the static directory, and `/api/image` (resized PNG used by the canvas).

**Steps:**

- [ ] **Step 4.1: Create server module**

`sam2_pick/server.py`:
```python
"""FastAPI app factory and route handlers for sam2_pick."""
import io
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
from PIL import Image

from sam2_pick.inference import SAM2Picker


_STATIC_DIR = Path(__file__).parent / "static"


def create_app(picker: SAM2Picker, output_dir: Path, image_basename: str) -> FastAPI:
    app = FastAPI(title="sam2_pick")

    app.mount("/static", StaticFiles(directory=_STATIC_DIR), name="static")

    @app.get("/")
    def index():
        return FileResponse(_STATIC_DIR / "index.html")

    @app.get("/api/image")
    def api_image():
        if picker.image_resized is None:
            raise HTTPException(500, "image not loaded")
        buf = io.BytesIO()
        Image.fromarray(picker.image_resized).save(buf, format="PNG")
        return Response(content=buf.getvalue(), media_type="image/png")

    @app.get("/api/info")
    def api_info():
        return {
            "original_size": picker.original_size,
            "inference_size": picker.inference_size,
            "image_basename": image_basename,
            "output_dir": str(output_dir),
        }

    return app
```

- [ ] **Step 4.2: Create the static directory with a placeholder index**

```bash
mkdir -p sam2_pick/static
```

`sam2_pick/static/index.html`:
```html
<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>sam2_pick</title>
</head>
<body>
<p>sam2_pick is running. Frontend not implemented yet.</p>
<p><img id="img" alt="loaded image"/></p>
<script>document.getElementById("img").src = "/api/image";</script>
</body>
</html>
```

- [ ] **Step 4.3: Wire CLI to start the server**

Replace the body of `sam2_pick/__main__.py`'s `main` with:
```python
def main(argv: list[str] | None = None) -> int:
    import socket
    import uvicorn
    from sam2_pick.inference import SAM2Picker
    from sam2_pick.server import create_app

    args = parse_args(argv)
    if not args.image.exists():
        print(f"error: image not found: {args.image}", file=sys.stderr)
        return 1
    args.output.mkdir(parents=True, exist_ok=True)

    print(f"loading SAM2 ({args.model})...", flush=True)
    picker = SAM2Picker(model_size=args.model)
    print(f"computing image embedding for {args.image}...", flush=True)
    picker.load_image(args.image, max_side=args.max_side)

    image_basename = args.image.stem
    app = create_app(picker, args.output, image_basename)

    port = _find_free_port(args.port)
    if port != args.port:
        print(f"port {args.port} busy, using {port}", file=sys.stderr)
    print(f"sam2_pick running at http://localhost:{port}", flush=True)
    uvicorn.run(app, host="127.0.0.1", port=port, log_level="warning")
    return 0


def _find_free_port(start: int, limit: int = 32) -> int:
    import socket
    for offset in range(limit):
        port = start + offset
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            try:
                s.bind(("127.0.0.1", port))
                return port
            except OSError:
                continue
    raise RuntimeError(f"no free port found in [{start}, {start + limit})")
```

- [ ] **Step 4.4: Smoke check — start server, hit /api/image and /**

In one terminal:
```bash
.venv/bin/python -m sam2_pick notebooks/images/cars.jpg
```
Expected output line: `sam2_pick running at http://localhost:7777`.

In another terminal:
```bash
curl -sf http://localhost:7777/api/info
curl -sf -o /tmp/cars_resized.png http://localhost:7777/api/image && file /tmp/cars_resized.png
curl -sf http://localhost:7777/ | head -3
```
Expected: JSON info; PNG with width ≤ 1024; HTML containing `<title>sam2_pick</title>`.

Stop with Ctrl-C.

- [ ] **Step 4.5: Commit**

```bash
git add sam2_pick/server.py sam2_pick/static/index.html sam2_pick/__main__.py
git commit -m "add FastAPI server skeleton + /api/image endpoint"
```

---

## Task 5: Server predict + per-mask PNG endpoint

**Files:**
- Modify: `sam2_pick/server.py`

**Steps:**

- [ ] **Step 5.1: Add /api/predict and /api/mask/<id>**

Add to `sam2_pick/server.py` (inside `create_app`, before `return app`):

```python
    from pydantic import BaseModel, Field

    class Click(BaseModel):
        x: int
        y: int
        label: int = Field(..., ge=0, le=1)

    class PredictReq(BaseModel):
        clicks: list[Click]

    @app.post("/api/predict")
    def api_predict(req: PredictReq):
        if not req.clicks:
            raise HTTPException(400, "clicks must not be empty")
        if not any(c.label == 1 for c in req.clicks):
            raise HTTPException(400, "at least one positive click required")
        w, h = picker.inference_size or (0, 0)
        for c in req.clicks:
            if not (0 <= c.x < w and 0 <= c.y < h):
                raise HTTPException(400, f"click out of range: ({c.x},{c.y}) in {w}x{h}")
        cands = picker.predict([(c.x, c.y, c.label) for c in req.clicks])
        return {"candidates": cands}

    @app.get("/api/mask/{mask_id}")
    def api_mask(mask_id: str):
        try:
            m = picker.get_mask(mask_id)
        except KeyError:
            raise HTTPException(404, f"mask not found: {mask_id}")
        # Return a binary PNG (white inside, transparent outside) for canvas overlay
        h, w = m.shape
        rgba = (m[..., None] * [255, 255, 255, 180]).astype("uint8")
        # Where mask is 0, fully transparent
        rgba[m == 0] = 0
        buf = io.BytesIO()
        Image.fromarray(rgba, mode="RGBA").save(buf, format="PNG")
        return Response(content=buf.getvalue(), media_type="image/png")
```

Add `from pydantic import BaseModel, Field` to the top-level imports (alongside the FastAPI imports). Pydantic ships with FastAPI, no separate install needed.

- [ ] **Step 5.2: Smoke check**

Restart the server (`.venv/bin/python -m sam2_pick notebooks/images/cars.jpg`).

```bash
curl -sf -X POST http://localhost:7777/api/predict \
  -H 'content-type: application/json' \
  -d '{"clicks":[{"x":500,"y":350,"label":1}]}' | python -m json.tool
```
Expected: JSON with three candidate objects, each with `mask_id`, `score`, `bbox`.

```bash
# substitute the first mask_id from the predict response
curl -sf -o /tmp/m.png http://localhost:7777/api/mask/m_0001 && file /tmp/m.png
```
Expected: PNG, mode RGBA, width matches inference size.

Bad-input checks:
```bash
curl -i -X POST http://localhost:7777/api/predict -H 'content-type: application/json' \
  -d '{"clicks":[{"x":-1,"y":0,"label":1}]}'         # 400 out of range
curl -i -X POST http://localhost:7777/api/predict -H 'content-type: application/json' \
  -d '{"clicks":[{"x":10,"y":10,"label":0}]}'        # 400 needs positive
curl -i http://localhost:7777/api/mask/m_9999        # 404
```

- [ ] **Step 5.3: Commit**

```bash
git add sam2_pick/server.py
git commit -m "add /api/predict and /api/mask endpoints"
```

---

## Task 6: Server save + copy endpoints

**Files:**
- Modify: `sam2_pick/server.py`

Both endpoints share the path: take `mask_ids`, union them at inference resolution, upscale to original, encode to alpha PNG. `/save` writes to disk and returns the path; `/copy` returns the bytes for browser-side `Clipboard.write`.

**Steps:**

- [ ] **Step 6.1: Add /api/save and /api/copy**

Add to `sam2_pick/server.py` inside `create_app` (after `/api/mask`):

```python
    from sam2_pick.output import to_alpha_png, next_filename

    class SaveReq(BaseModel):
        mask_ids: list[str]

    def _compose_alpha_png(mask_ids: list[str]) -> bytes:
        if not mask_ids:
            raise HTTPException(400, "mask_ids must not be empty")
        for mid in mask_ids:
            try:
                picker.get_mask(mid)
            except KeyError:
                raise HTTPException(404, f"mask not found: {mid}")
        union_inf = picker.union_masks(mask_ids)
        union_orig = picker.upscale_mask(union_inf)
        return to_alpha_png(picker.image_orig, union_orig)

    @app.post("/api/save")
    def api_save(req: SaveReq):
        png = _compose_alpha_png(req.mask_ids)
        path = next_filename(output_dir, image_basename)
        path.write_bytes(png)
        return {"path": str(path), "filename": path.name}

    @app.post("/api/copy")
    def api_copy(req: SaveReq):
        png = _compose_alpha_png(req.mask_ids)
        return Response(content=png, media_type="image/png")
```

- [ ] **Step 6.2: Smoke check**

Restart server. First make a mask via predict (note the mask_id), then:

```bash
# adjust mask_id to whatever predict returned
curl -sf -X POST http://localhost:7777/api/save \
  -H 'content-type: application/json' \
  -d '{"mask_ids":["m_0001"]}'
```
Expected: `{"path": "sam2_output/cars_mask_001.png", "filename": "cars_mask_001.png"}`. Verify the file exists and has alpha:

```bash
file sam2_output/cars_mask_001.png
.venv/bin/python -c "from PIL import Image; im=Image.open('sam2_output/cars_mask_001.png'); print(im.mode, im.size)"
```
Expected: `PNG image data`, mode `RGBA`, size equal to original (e.g. 2250x1500 for cars.jpg).

```bash
curl -sf -X POST http://localhost:7777/api/copy \
  -H 'content-type: application/json' -d '{"mask_ids":["m_0001"]}' \
  -o /tmp/copy.png && file /tmp/copy.png
```
Expected: PNG bytes, original size.

Run save again to verify auto-numbering:
```bash
curl -sf -X POST http://localhost:7777/api/save -H 'content-type: application/json' \
  -d '{"mask_ids":["m_0001"]}'
ls sam2_output/
```
Expected: `cars_mask_002.png` exists.

Empty / unknown id:
```bash
curl -i -X POST http://localhost:7777/api/save -H 'content-type: application/json' \
  -d '{"mask_ids":[]}'                # 400
curl -i -X POST http://localhost:7777/api/save -H 'content-type: application/json' \
  -d '{"mask_ids":["m_9999"]}'        # 404
```

- [ ] **Step 6.3: Commit**

```bash
git add sam2_pick/server.py
git commit -m "add /api/save and /api/copy endpoints"
```

---

## Task 7: Frontend HTML + CSS skeleton

**Files:**
- Modify: `sam2_pick/static/index.html`
- Create: `sam2_pick/static/style.css`
- Create: `sam2_pick/static/main.js` (empty stub)

Lay out the canvas + sidebar shell. No interaction yet.

**Steps:**

- [ ] **Step 7.1: Replace index.html with the layout**

`sam2_pick/static/index.html`:
```html
<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>sam2_pick</title>
<link rel="stylesheet" href="/static/style.css">
</head>
<body>
<main>
  <section class="canvas-area">
    <div class="canvas-wrap">
      <canvas id="image-canvas"></canvas>
      <canvas id="overlay-canvas"></canvas>
      <canvas id="markers-canvas"></canvas>
    </div>
    <div class="controls">
      <button id="btn-reset">Reset</button>
      <button id="btn-prev">◀</button>
      <span id="candidate-label">— / —</span>
      <button id="btn-next">▶</button>
      <button id="btn-add">Add ★</button>
    </div>
    <div class="hint">
      Click: new selection · ⇧ Shift+Click: add positive · ⌥ Option+Click: add negative
    </div>
  </section>
  <aside class="sidebar">
    <h2>Collection</h2>
    <ul id="collection-list"></ul>
    <div class="union-controls">
      <button id="btn-copy-union" disabled>Copy ∪</button>
      <button id="btn-save-union" disabled>Save ∪</button>
    </div>
    <div id="toast" class="toast" hidden></div>
  </aside>
</main>
<script src="/static/main.js" type="module"></script>
</body>
</html>
```

- [ ] **Step 7.2: Create style.css**

`sam2_pick/static/style.css`:
```css
* { box-sizing: border-box; }
html, body { margin: 0; height: 100%; font-family: -apple-system, BlinkMacSystemFont, "Helvetica Neue", sans-serif; background: #1c1c1e; color: #f2f2f7; }
main { display: flex; height: 100vh; }
.canvas-area { flex: 1; display: flex; flex-direction: column; align-items: center; padding: 16px; gap: 12px; }
.canvas-wrap { position: relative; line-height: 0; }
.canvas-wrap canvas { position: absolute; top: 0; left: 0; }
.canvas-wrap canvas:first-child { position: relative; }
.controls { display: flex; gap: 8px; align-items: center; }
.controls button { padding: 6px 12px; background: #2c2c2e; color: #f2f2f7; border: 1px solid #48484a; border-radius: 6px; cursor: pointer; font-size: 13px; }
.controls button:hover { background: #3a3a3c; }
.controls button:disabled { opacity: 0.4; cursor: not-allowed; }
#candidate-label { font-variant-numeric: tabular-nums; min-width: 64px; text-align: center; }
.hint { font-size: 11px; color: #8e8e93; }

.sidebar { width: 280px; background: #2c2c2e; padding: 16px; display: flex; flex-direction: column; gap: 12px; overflow: hidden; }
.sidebar h2 { margin: 0 0 4px 0; font-size: 14px; color: #8e8e93; text-transform: uppercase; letter-spacing: 0.5px; }
#collection-list { list-style: none; padding: 0; margin: 0; flex: 1; overflow-y: auto; display: flex; flex-direction: column; gap: 8px; }
#collection-list li { background: #1c1c1e; border: 1px solid transparent; border-radius: 8px; padding: 8px; display: flex; gap: 8px; align-items: center; cursor: pointer; }
#collection-list li.selected { border-color: #0a84ff; }
#collection-list li img { width: 64px; height: 64px; object-fit: contain; background: repeating-conic-gradient(#3a3a3c 0% 25%, #2c2c2e 0% 50%) 50% / 12px 12px; border-radius: 4px; }
#collection-list li .actions { display: flex; flex-direction: column; gap: 4px; margin-left: auto; }
#collection-list li button { padding: 4px 8px; font-size: 12px; }
.union-controls { display: flex; gap: 8px; }
.union-controls button { flex: 1; padding: 6px; }
.toast { position: fixed; bottom: 16px; left: 50%; transform: translateX(-50%); background: #0a84ff; color: white; padding: 8px 16px; border-radius: 6px; font-size: 13px; }
```

- [ ] **Step 7.3: Create main.js bootstrap that loads the image and sizes canvases**

`sam2_pick/static/main.js`:
```js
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
```

- [ ] **Step 7.4: Smoke check**

Restart server. Open `http://localhost:7777` in your browser.

Expected: dark page with the cars image rendered into a canvas, sidebar on the right showing "Collection" heading and disabled union buttons, hint line under the canvas. Open dev tools console — `sam2_pick ready {...}` should be logged. No errors.

- [ ] **Step 7.5: Commit**

```bash
git add sam2_pick/static/index.html sam2_pick/static/style.css sam2_pick/static/main.js
git commit -m "scaffold sam2_pick frontend layout"
```

---

## Task 8: Frontend click → /api/predict → mask overlay

**Files:**
- Modify: `sam2_pick/static/main.js`

Plain click sends a single positive click. Show the best-scoring mask as a translucent blue overlay. Render a yellow star at the click point.

**Steps:**

- [ ] **Step 8.1: Add click handler, mask fetch, and overlay rendering**

Append to `sam2_pick/static/main.js`:

```js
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
```

The markers canvas is the topmost element (index.html order: image, overlay, markers) and receives clicks. CSS already stacks them with `position: absolute`.

- [ ] **Step 8.2: Smoke check**

Restart server. Browser refresh. Click on a car. Expected: yellow star at click point, blue translucent mask overlay covering the clicked object. Dev console should show no errors. Click on another spot — overlay updates.

- [ ] **Step 8.3: Commit**

```bash
git add sam2_pick/static/main.js
git commit -m "frontend: click → predict → mask overlay"
```

---

## Task 9: Candidate switcher (1/3 ◀ ▶) + Reset

**Files:**
- Modify: `sam2_pick/static/main.js`

**Steps:**

- [ ] **Step 9.1: Wire up the existing buttons**

Append to `sam2_pick/static/main.js`:

```js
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
```

Also call `updateCandidateLabel()` at the end of `runPredict`. Find the existing `runPredict` function and append `updateCandidateLabel();` after `drawMarkers();`.

- [ ] **Step 9.2: Smoke check**

Click on an object. Press ▶ — overlay changes to a different candidate; label says `2 / 3 iou=...`. Press ▶ again → 3/3. Press ◀ twice → back to 1/3. Press Reset — overlay and star disappear, label resets to `— / —`.

- [ ] **Step 9.3: Commit**

```bash
git add sam2_pick/static/main.js
git commit -m "frontend: candidate switcher and reset"
```

---

## Task 10: Refinement clicks (Shift / Option) + Add to collection

**Files:**
- Modify: `sam2_pick/static/main.js`

**Steps:**

- [ ] **Step 10.1: Update the click handler to read modifier keys**

Replace the existing click handler block (the one starting `state.canvases["markers-canvas"].addEventListener("click", ...`) with:

```js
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
// Prevent context menu on Option+click on macOS just in case
state.canvases["markers-canvas"].addEventListener("contextmenu", (ev) => ev.preventDefault());
```

- [ ] **Step 10.2: Implement Add ★ button**

Append to `sam2_pick/static/main.js`:

```js
state.collection = [];           // [{id, mask_id, thumbnailUrl}]
state.selectedCollectionIds = new Set();
let collectionCounter = 0;

async function fetchThumbnail(maskId) {
  // Use /api/copy with single id to get a cropped-feel thumbnail.
  // (The API returns full-canvas alpha PNG; the browser renders fine via CSS object-fit.)
  const blob = await fetch("/api/copy", {
    method: "POST",
    headers: { "content-type": "application/json" },
    body: JSON.stringify({ mask_ids: [maskId] }),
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
```

- [ ] **Step 10.3: Smoke check**

Click on the body of a car → mask appears. ⇧ Shift-click on the windshield → mask grows. ⌥ Option-click on a region you want to exclude → mask shrinks. Press Add ★ — a thumbnail of the cutout appears in the right sidebar. Click on a different car (plain click) — current selection resets (clicks list replaced). Add that one too.

- [ ] **Step 10.4: Commit**

```bash
git add sam2_pick/static/main.js
git commit -m "frontend: shift/option refinement and Add to collection"
```

---

## Task 11: Per-item Copy + Save + selection toggle

**Files:**
- Modify: `sam2_pick/static/main.js`

**Steps:**

- [ ] **Step 11.1: Add toast helper, per-item copy/save, click-to-select**

Append to `sam2_pick/static/main.js`:

```js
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
    body: JSON.stringify({ mask_ids: maskIds }),
  }).then(r => r.blob());
  await navigator.clipboard.write([new ClipboardItem({ "image/png": blob })]);
}

async function saveMaskIds(maskIds) {
  const r = await fetch("/api/save", {
    method: "POST",
    headers: { "content-type": "application/json" },
    body: JSON.stringify({ mask_ids: maskIds }),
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
```

- [ ] **Step 11.2: Smoke check**

Add at least two items to the collection. Per item, click ⎘ Copy → see "Copied to clipboard" toast → open Preview, ⌘N then ⌘V → masked cutout pastes in. Per item, click ⤓ Save → see "Saved cars_mask_NNN.png" toast → check that the file exists in `./sam2_output/` and opens correctly. Plain click an item → it gets a blue border (selected). ⌘-click another → both selected.

- [ ] **Step 11.3: Commit**

```bash
git add sam2_pick/static/main.js
git commit -m "frontend: per-item copy/save and selection toggle"
```

---

## Task 12: Union Copy / Union Save

**Files:**
- Modify: `sam2_pick/static/main.js`

**Steps:**

- [ ] **Step 12.1: Wire union buttons**

Append to `sam2_pick/static/main.js`:

```js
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
```

- [ ] **Step 12.2: Smoke check**

With at least two items in the collection, ⌘-click both so both have blue borders → "Copy ∪" and "Save ∪" become enabled. Click "Save ∪" → toast `Saved union → cars_mask_NNN.png`. Open the file: it should contain both objects on a transparent background, full original resolution.

Click "Copy ∪" → paste in Preview to verify both objects appear.

- [ ] **Step 12.3: Commit**

```bash
git add sam2_pick/static/main.js
git commit -m "frontend: union copy/save"
```

---

## Task 13: Auto-open browser and final CLI polish

**Files:**
- Modify: `sam2_pick/__main__.py`

**Steps:**

- [ ] **Step 13.1: Open browser after server is ready**

Replace the `uvicorn.run(...)` line in `main()` with:

```python
    if not args.no_browser:
        import threading, webbrowser
        url = f"http://localhost:{port}"
        threading.Timer(0.6, lambda: webbrowser.open(url)).start()
    uvicorn.run(app, host="127.0.0.1", port=port, log_level="warning")
```

- [ ] **Step 13.2: Improve checkpoint-missing error**

Insert at the top of `main`, after the `image.exists()` check:

```python
    from sam2_pick.inference import _MODEL_CKPT
    ckpt_path = Path(_MODEL_CKPT[args.model])
    if not ckpt_path.exists():
        print(f"error: checkpoint not found at {ckpt_path}", file=sys.stderr)
        print(f"hint: run `cd checkpoints && ./download_ckpts.sh` to download all sizes,", file=sys.stderr)
        print(f"      or download just this one: {ckpt_path.name}", file=sys.stderr)
        return 1
```

- [ ] **Step 13.3: Smoke check**

Run from a clean state:
```bash
.venv/bin/python -m sam2_pick notebooks/images/cars.jpg
```
Expected: browser opens automatically to localhost:7777 within ~3s of "running at" line.

```bash
.venv/bin/python -m sam2_pick notebooks/images/cars.jpg --no-browser
```
Expected: server runs but no browser opens.

```bash
.venv/bin/python -m sam2_pick notebooks/images/cars.jpg --model large
```
Expected: error message about missing `sam2.1_hiera_large.pt` and download hint, exit 1 (since we only downloaded base_plus).

- [ ] **Step 13.4: Commit**

```bash
git add sam2_pick/__main__.py
git commit -m "auto-open browser and friendlier checkpoint-missing error"
```

---

## Task 14: Manual acceptance test

Run through the full checklist from the spec to verify v1 is shippable.

**Steps:**

- [ ] **14.1 Cold start ≤ 3s to browser**

```bash
time .venv/bin/python -m sam2_pick notebooks/images/cars.jpg --no-browser &
```
Wait for `running at http://localhost:7777`. Should appear in ~2-3s after model load + set_image. Kill with `kill %1`.

- [ ] **14.2 Basic click**

Start with default. Open browser. Click a car. Mask overlay appears. Console: candidate score > 0.7 (look at the candidate-label text).

- [ ] **14.3 Refinement**

⇧ Shift-click on a car part not yet covered → mask grows. ⌥ Option-click on something incorrectly included → mask shrinks.

- [ ] **14.4 Candidate switcher**

Press ◀/▶ — overlay visibly changes between three different masks for the same click set. Label updates.

- [ ] **14.5 Reset**

Press Reset — overlay disappears, star disappears, label says `— / —`.

- [ ] **14.6 Add + Save single**

Click a car → Add ★ → Save (per-row button). Verify:
```bash
ls sam2_output/
.venv/bin/python -c "from PIL import Image; im=Image.open('sam2_output/cars_mask_001.png'); print(im.mode, im.size)"
```
Expected: `RGBA (2250, 1500)` (matches original cars.jpg resolution).

- [ ] **14.7 Copy single**

Click a car → Add ★ → Copy on the row → ⌘N (new doc in Preview) → ⌘V. Cutout pastes onto transparent background.

- [ ] **14.8 Multi-select union**

Add two different cars. ⌘-click both rows. Click Save ∪. Open the resulting file: two cars on transparent background, original resolution.

- [ ] **14.9 Filename auto-increment**

Run `ls sam2_output/` after multiple saves. Numbers should be `_001`, `_002`, `_003`, ... no collisions.

- [ ] **14.10 Port conflict**

In one terminal: `.venv/bin/python -m sam2_pick notebooks/images/cars.jpg`. In another, same command. Expected: second instance prints `port 7777 busy, using 7778` and runs on 7778.

- [ ] **14.11 Bad image path**

```bash
.venv/bin/python -m sam2_pick nonexistent.png
```
Expected: stderr `error: image not found: nonexistent.png`, exit code 1.

- [ ] **14.12 Final commit (if anything was tweaked during testing)**

```bash
git status
# if nothing to commit, skip
```

---

## Self-Review Notes

Spec coverage check:

- ✅ CLI args (image, --port, --output, --model, --max-side, --no-browser): Task 1
- ✅ Model load + set_image: Task 2
- ✅ Click prediction with 3 candidates: Task 2 (inference) + Task 5 (server) + Task 8 (frontend)
- ✅ Mask store with id-based references: Task 2
- ✅ Output as full-canvas alpha PNG at original resolution: Task 3 + Task 6
- ✅ Filename `{basename}_mask_NNN.png` with auto-increment: Task 3
- ✅ Union of multiple masks: Task 2 + Task 6 + Task 12
- ✅ Frontend layout (canvas + sidebar): Task 7
- ✅ 1/3 candidate switcher + Reset: Task 9
- ✅ Shift / Option modifier semantics: Task 10
- ✅ Add ★ button: Task 10
- ✅ Per-item Copy / Save: Task 11
- ✅ Cmd-click multi-select + Union Copy/Save: Task 11 + Task 12
- ✅ Auto-open browser + port fallback: Task 4 (port) + Task 13 (browser)
- ✅ Error handling (image missing, checkpoint missing, port busy, bad coords, unknown mask): Task 1 + Task 5 + Task 13 + Task 4
- ✅ Manual test checklist (11 spec items): Task 14

No placeholders. All steps include the actual code or commands.

Type / name consistency check:
- `mask_id` string format `m_NNNN` — Task 2 (`_next_mask_id`) and used consistently in 5/6/8/10/11/12.
- `image_basename` (without extension via `args.image.stem`) — Task 4 (`__main__.py`) and Task 6 (server).
- `inference_size`, `original_size` as `(w, h)` tuples — Task 2 (PIL convention) and consumed correctly by Task 3 (`upscale_mask`).
- `collection` items have `{id, mask_id, thumbnailUrl}` consistently — Task 10/11/12.
- Button ids match between HTML (Task 7) and JS event listeners (Tasks 9, 10, 11, 12).

Plan is ready to execute.

"""FastAPI app factory and route handlers for sam2_pick."""
import io
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
from PIL import Image, UnidentifiedImageError

from sam2_pick.inference import SAM2Picker


_STATIC_DIR = Path(__file__).parent / "static"


def create_app(picker: SAM2Picker, output_dir: Path) -> FastAPI:
    app = FastAPI(title="sam2_pick")

    app.mount("/static", StaticFiles(directory=_STATIC_DIR), name="static")

    # Local dev tool — never cache the SPA shell or its static assets,
    # so frontend edits show up on a normal reload (no ⌘⇧R needed).
    @app.middleware("http")
    async def no_cache_static(request, call_next):
        resp = await call_next(request)
        path = request.url.path
        if path == "/" or path.startswith("/static/"):
            resp.headers["cache-control"] = "no-store"
        return resp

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
            "image_basename": picker.image_basename,
            "output_dir": str(output_dir),
        }

    @app.post("/api/load_image")
    async def api_load_image(file: UploadFile = File(...)):
        data = await file.read()
        if not data:
            raise HTTPException(400, "empty file")
        basename = Path(file.filename or "image").stem or "image"
        try:
            picker.load_image_bytes(data, basename)
        except UnidentifiedImageError:
            raise HTTPException(400, "not a recognizable image")
        return {
            "original_size": picker.original_size,
            "inference_size": picker.inference_size,
            "image_basename": picker.image_basename,
        }

    from pydantic import BaseModel, Field

    class Click(BaseModel):
        x: int
        y: int
        label: int = Field(..., ge=0, le=1)

    class PredictReq(BaseModel):
        clicks: list[Click]
        prev_mask_id: str | None = None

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
        try:
            cands = picker.predict(
                [(c.x, c.y, c.label) for c in req.clicks],
                prev_mask_id=req.prev_mask_id,
            )
        except KeyError:
            raise HTTPException(404, f"prev_mask_id not found: {req.prev_mask_id}")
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

    from sam2_pick.output import to_alpha_png, next_filename

    class SaveReq(BaseModel):
        mask_ids: list[str]
        crop: bool = False  # if true, crop to mask bbox (used for sidebar thumbnails)

    def _compose_alpha_png(mask_ids: list[str], crop: bool = False) -> bytes:
        if not mask_ids:
            raise HTTPException(400, "mask_ids must not be empty")
        for mid in mask_ids:
            try:
                picker.get_mask(mid)
            except KeyError:
                raise HTTPException(404, f"mask not found: {mid}")
        assert picker.image_orig is not None
        union_inf = picker.union_masks(mask_ids)
        union_orig = picker.upscale_mask(union_inf)
        image, mask = picker.image_orig, union_orig
        if crop:
            import numpy as np
            ys, xs = np.where(mask > 0)
            if xs.size > 0:
                y0, y1 = int(ys.min()), int(ys.max()) + 1
                x0, x1 = int(xs.min()), int(xs.max()) + 1
                image = image[y0:y1, x0:x1]
                mask = mask[y0:y1, x0:x1]
        return to_alpha_png(image, mask)

    @app.post("/api/save")
    def api_save(req: SaveReq):
        png = _compose_alpha_png(req.mask_ids, crop=req.crop)
        assert picker.image_basename is not None
        path = next_filename(output_dir, picker.image_basename)
        path.write_bytes(png)
        return {"path": str(path), "filename": path.name}

    @app.post("/api/copy")
    def api_copy(req: SaveReq):
        png = _compose_alpha_png(req.mask_ids, crop=req.crop)
        return Response(content=png, media_type="image/png")

    return app

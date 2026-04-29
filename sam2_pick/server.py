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

    return app

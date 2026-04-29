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

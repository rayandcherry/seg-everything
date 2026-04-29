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

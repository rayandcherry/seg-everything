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

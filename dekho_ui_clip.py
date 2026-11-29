"""Rank UI icon crops with Dekho UI CLIP."""

import json
from pathlib import Path

import numpy as np
import open_clip
import torch
from PIL import Image, ImageOps
from safetensors.torch import load_file
from torch.nn.functional import normalize


class DekhoClip:
    """Load a released visual encoder and its precomputed catalog."""

    def __init__(self, release_dir, device="cpu"):
        release = Path(release_dir)
        weights = release / "dekho_ui_clip.safetensors"
        self.labels = json.loads((release / "labels.json").read_text(encoding="utf8"))
        if not isinstance(self.labels, list) or not self.labels or not all(isinstance(label, str) and label.strip() for label in self.labels):
            raise ValueError("labels.json must contain a non-empty list of labels")
        self.config = json.loads((release / "preprocessing.json").read_text(encoding="utf8"))
        self.device = torch.device(device)
        model = open_clip.create_model(self.config["architecture"], pretrained=None)
        self.visual = model.visual.eval().to(self.device)
        self.visual.load_state_dict(load_file(weights), strict=True)
        del model
        vectors = release / "dekho_ui_clip_text_vectors.safetensors"
        self.text_vectors = load_file(vectors)["text_vectors"].to(self.device)
        if self.text_vectors.ndim != 2 or self.text_vectors.shape[0] != len(self.labels):
            raise ValueError("Text vectors do not match the label catalog")
        if not torch.isfinite(self.text_vectors).all():
            raise ValueError("Text vectors contain non-finite values")

    @torch.inference_mode()
    def predict(self, image: Image.Image, top_k=5):
        if isinstance(top_k, bool) or not isinstance(top_k, int) or not 1 <= top_k <= len(self.labels):
            raise ValueError("top_k is outside the label catalog")
        if image.width < 1 or image.height < 1:
            raise ValueError("image must have non-zero dimensions")
        rgba = image.convert("RGBA")
        rgb = Image.alpha_composite(Image.new("RGBA", rgba.size, "white"), rgba).convert("RGB")
        pixels = np.asarray(rgb)
        corners = pixels[[0, 0, -1, -1], [0, -1, 0, -1]]
        fill = tuple(int(value) for value in np.median(corners, axis=0))
        size = self.config["input_size"]
        fitted = ImageOps.pad(rgb, (size, size), Image.Resampling.LANCZOS, color=fill)
        array = np.asarray(fitted, dtype=np.float32).transpose(2, 0, 1).copy() / 255
        features = normalize(self.visual(torch.from_numpy(array).unsqueeze(0).to(self.device)).float())
        scores, indices = (features @ self.text_vectors.T)[0].topk(top_k)
        return [(self.labels[index], score) for index, score in zip(indices.tolist(), scores.tolist(), strict=True)]

"""Rank learned UI labels with either Dekho UI classifier."""

import json
from pathlib import Path

import numpy as np
import timm
import torch
from PIL import Image, ImageOps
from safetensors.torch import load_file


class DekhoUIClassifier:
    """Load a released classifier and its ordered class labels."""

    def __init__(self, release_dir, device="cpu"):
        release = Path(release_dir)
        self.labels = json.loads((release / "labels.json").read_text(encoding="utf8"))
        if not isinstance(self.labels, list) or not self.labels or not all(isinstance(label, str) and label.strip() for label in self.labels):
            raise ValueError("labels.json must contain a non-empty list of labels")
        config = json.loads((release / "preprocessing.json").read_text(encoding="utf8"))
        self.device = torch.device(device)
        self.size = config["input_size"]
        self.mean = torch.tensor(config["mean"], device=self.device)[:, None, None]
        self.std = torch.tensor(config["std"], device=self.device)[:, None, None]
        self.model = timm.create_model(config["architecture"], pretrained=False, num_classes=len(self.labels))
        architecture = config["architecture"]
        variants = {
            "mobilenetv4_conv_small.e2400_r224_in1k": "small",
            "mobilenetv4_conv_medium.e500_r256_in1k": "medium",
        }
        weights = release / f"dekho-ui-classify-{variants[architecture]}.safetensors"
        self.model.load_state_dict(load_file(weights), strict=True)
        self.model.to(self.device).eval()

    @torch.inference_mode()
    def predict(self, image: Image.Image, top_k=5):
        if isinstance(top_k, bool) or not isinstance(top_k, int) or not 1 <= top_k <= len(self.labels):
            raise ValueError("top_k is outside the class list")
        if image.width < 1 or image.height < 1:
            raise ValueError("image must have non-zero dimensions")
        rgb = image.convert("RGB")
        pixels = np.asarray(rgb)
        corners = pixels[[0, 0, -1, -1], [0, -1, 0, -1]]
        fill = tuple(int(value) for value in np.median(corners, axis=0))
        fitted = ImageOps.pad(rgb, (self.size, self.size), Image.Resampling.LANCZOS, color=fill)
        array = np.asarray(fitted, dtype=np.float32).transpose(2, 0, 1).copy() / 255
        normalized = (torch.from_numpy(array).to(self.device) - self.mean) / self.std
        scores, indices = self.model(normalized.unsqueeze(0))[0].float().sigmoid().topk(top_k)
        return [(self.labels[index], score) for index, score in zip(indices.tolist(), scores.tolist(), strict=True)]

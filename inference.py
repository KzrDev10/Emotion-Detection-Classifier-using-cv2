import json
from collections import deque
from pathlib import Path

import cv2
import numpy as np
import torch as th
import torch.nn.functional as F
from torchvision import models, transforms


def expand_box(x: int, y: int, w: int, h: int, frame_w: int, frame_h: int, pad_ratio: float = 0.15):
    pad_x = int(w * pad_ratio)
    pad_y = int(h * pad_ratio)
    x1 = max(0, x - pad_x)
    y1 = max(0, y - pad_y)
    x2 = min(frame_w, x + w + pad_x)
    y2 = min(frame_h, y + h + pad_y)
    return x1, y1, x2, y2


class EmotionPredictor:
    def __init__(self, checkpoint_path: str = "best_mobilenetv3_fer.pt", metadata_path: str = "metadata.json"):
        meta_file = Path(metadata_path)
        ckpt_file = Path(checkpoint_path)
        if not meta_file.exists():
            raise FileNotFoundError(f"Missing metadata file: {meta_file}")
        if not ckpt_file.exists():
            raise FileNotFoundError(f"Missing checkpoint file: {ckpt_file}")

        with meta_file.open("r", encoding="utf-8") as f:
            meta = json.load(f)

        self.device = th.device("cpu")
        self.classes = meta["classes"]
        num_classes = len(self.classes)

        model = models.mobilenet_v3_small(weights=None)
        in_features = model.classifier[-1].in_features
        model.classifier[-1] = th.nn.Linear(in_features, num_classes)

        state_dict = th.load(ckpt_file, map_location=self.device, weights_only=True)
        model.load_state_dict(state_dict)
        model.to(self.device)
        model.eval()
        self.model = model

        img_h, img_w = meta["preprocessing"]["input_size"]
        mean = meta["preprocessing"]["normalize"]["mean"]
        std = meta["preprocessing"]["normalize"]["std"]

        self.preprocess = transforms.Compose([
            transforms.ToPILImage(),
            transforms.Resize((img_h, img_w)),
            transforms.ToTensor(),
            transforms.Normalize(mean=mean, std=std),
        ])

        inf_cfg = meta.get("inference", {})
        self.window_size = int(inf_cfg.get("smoothing_window", 6))
        self.conf_threshold = float(inf_cfg.get("confidence_threshold", 0.45))
        self.pad_ratio = float(inf_cfg.get("face_padding_ratio", 0.15))
        self.prob_history = deque(maxlen=self.window_size)

    def reset_smoothing(self):
        self.prob_history.clear()

    def predict_crop(self, face_bgr: np.ndarray):
        face_rgb = cv2.cvtColor(face_bgr, cv2.COLOR_BGR2RGB)
        tensor = self.preprocess(face_rgb).unsqueeze(0).to(self.device)

        with th.no_grad():
            logits = self.model(tensor)
            probs = F.softmax(logits, dim=1).squeeze(0).cpu().numpy()

        self.prob_history.append(probs)
        avg_probs = np.mean(self.prob_history, axis=0)

        order = np.argsort(avg_probs)[::-1]
        top_idx = int(order[0])
        second_idx = int(order[1])

        top_conf = float(avg_probs[top_idx])
        second_conf = float(avg_probs[second_idx])
        label = self.classes[top_idx] if top_conf >= self.conf_threshold else "uncertain"

        return {
            "label": label,
            "top_class": self.classes[top_idx],
            "top_conf": top_conf,
            "second_class": self.classes[second_idx],
            "second_conf": second_conf,
            "probs": avg_probs,
        }
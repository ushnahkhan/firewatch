"""Shared helpers for the FireWatch baseline (MobileNetV3-small, 3 classes)."""
import csv
import os
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import yaml
from PIL import Image
from torchvision import transforms
from torchvision.models import MobileNet_V3_Small_Weights, mobilenet_v3_small

CLASS_NAMES = ["fire", "smoke", "normal"]  # index order used by the classifier only
CLASS_TO_IDX = {c: i for i, c in enumerate(CLASS_NAMES)}
MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)  # ImageNet stats


# ---------- params ----------
def load_params(overrides=None):
    params = yaml.safe_load(open("params.yaml"))
    for item in overrides or []:
        key, value = item.split("=", 1)
        node = params
        parts = key.split(".")
        for p in parts[:-1]:
            node = node.setdefault(p, {})
        node[parts[-1]] = yaml.safe_load(value)  # "0.0003" -> float, "true" -> bool
    return params


def flatten(d, prefix=""):
    out = {}
    for k, v in d.items():
        key = f"{prefix}{k}"
        if isinstance(v, dict):
            out.update(flatten(v, key + "."))
        else:
            out[key] = v
    return out


# ---------- data ----------
def read_items(csv_path, root, split, fraction=1.0, seed=42):
    """Return [(image_path, class_idx)] for one split of a baseline CSV."""
    items = []
    with open(csv_path, newline="") as f:
        for row in csv.DictReader(f):
            if row["split"] != split:
                continue
            items.append((Path(root) / row["image_path"], CLASS_TO_IDX[row["label"]]))
    if fraction < 1.0:
        random.Random(seed).shuffle(items)
        items = items[: max(1, int(len(items) * fraction))]
    return items


def read_all_items(p, d, split):
    """D-Fire items for `split` (subset_fraction applied) plus every extra source in
    baseline.extra_sources (each a folder holding baseline_labels.csv), used in full."""
    root = Path(d["processed_dir"])
    items = read_items(root / "baseline_labels.csv", root, split, p["subset_fraction"], p["seed"])
    for extra in p.get("extra_sources") or []:
        items += read_items(Path(extra) / "baseline_labels.csv", extra, split)
    return items


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


class FireDataset(torch.utils.data.Dataset):
    """Module-level (not nested) so DataLoader workers can pickle it on Windows."""

    def __init__(self, items, size, train, aug):
        self.items, self.size = items, size
        if train and aug.get("random_crop"):
            tfs = [transforms.RandomResizedCrop(size, scale=(0.6, 1.0))]
        else:
            tfs = [transforms.Resize((size, size))]
        if train and aug.get("hflip"):
            tfs.append(transforms.RandomHorizontalFlip())
        cj = float(aug.get("color_jitter", 0) or 0)
        if train and cj > 0:
            tfs.append(transforms.ColorJitter(brightness=cj, contrast=cj, saturation=cj))
        tfs += [transforms.ToTensor(), transforms.Normalize(MEAN, STD)]
        self.tf = transforms.Compose(tfs)

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        path, y = self.items[i]
        with Image.open(path) as im:
            im.draft("RGB", (self.size * 2, self.size * 2))  # fast JPEG downscale on decode
            im = im.convert("RGB")
        return self.tf(im), y


def make_dataset(items, size, train, aug):
    return FireDataset(items, size, train, aug)


def make_loader(items, p, train):
    ds = make_dataset(items, p["img_size"], train, p.get("augment", {}))
    return torch.utils.data.DataLoader(
        ds, batch_size=p["batch_size"], shuffle=train,
        num_workers=p["num_workers"], pin_memory=torch.cuda.is_available(),
        persistent_workers=p["num_workers"] > 0,
    )


# ---------- model ----------
def build_model(pretrained=True, freeze_backbone=False):
    weights = MobileNet_V3_Small_Weights.DEFAULT if pretrained else None
    model = mobilenet_v3_small(weights=weights)
    model.classifier[3] = nn.Linear(model.classifier[3].in_features, len(CLASS_NAMES))
    if freeze_backbone:
        for prm in model.features.parameters():
            prm.requires_grad = False
    return model


# ---------- mlflow (optional: only active when MLFLOW_TRACKING_URI is set) ----------
def mlflow_enabled():
    return bool(os.getenv("MLFLOW_TRACKING_URI"))
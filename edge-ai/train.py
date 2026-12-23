#!/usr/bin/env python3
"""
train.py - local-cache-first trainer with probability calibration and robust
non-finite diagnostics.

Updated to support ResNet and MobileNet architectures:
- resnet18, resnet34, resnet50
- mobilenet_v2, mobilenet_v3_small, mobilenet_v3_large
"""
from __future__ import annotations
import argparse
import csv as _csv
import hashlib
import json
import math
import os
import random
import traceback
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Callable, Dict, List, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import ConcatDataset, DataLoader, Dataset
from PIL import Image, UnidentifiedImageError
import torchvision
from torchvision import transforms
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support
from training_augmentation import (
    AugmentationConfig, Effect, ExtraImages, TrainingAugmenter, TrainingItem, plan_extra_images,
)
SUPPORTED_ARCHITECTURES = (
    "resnet18",
    "resnet34",
    "resnet50",
    "mobilenet_v2",
    "mobilenet_v3_small",
    "mobilenet_v3_large",
)
CURVE_CHECKPOINT_FRACTIONS = (0.25, 0.5, 0.75, 1.0)
def utc_now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")
def safe_stamp() -> str:
    return utc_now_iso().replace(":", "-")
def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()
def seed_everything(seed: int) -> None:
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
def _safe_float(v):
    try:
        return float(v)
    except Exception:
        return None
def normalise_architecture(arch: str) -> str:
    arch = str(arch or "resnet18").strip().lower().replace("-", "_")
    aliases = {
        "resnet": "resnet18",
        "resnet18": "resnet18",
        "resnet34": "resnet34",
        "resnet50": "resnet50",
        "mobilenet": "mobilenet_v3_small",
        "mobilenetv2": "mobilenet_v2",
        "mobilenet_v2": "mobilenet_v2",
        "mobilenetv3": "mobilenet_v3_small",
        "mobilenetv3_small": "mobilenet_v3_small",
        "mobilenet_v3_small": "mobilenet_v3_small",
        "mobilenetv3_large": "mobilenet_v3_large",
        "mobilenet_v3_large": "mobilenet_v3_large",
    }
    return aliases.get(arch, arch)
def tensor_stats(x: torch.Tensor, name: str = "tensor") -> dict:
    with torch.no_grad():
        x = x.detach()
        finite = torch.isfinite(x)
        finite_count = int(finite.sum().item())
        numel = int(x.numel())
        out = {
            "name": name,
            "shape": list(x.shape),
            "dtype": str(x.dtype),
            "device": str(x.device),
            "numel": numel,
            "finite_count": finite_count,
            "nonfinite_count": numel - finite_count,
            "all_finite": bool(finite_count == numel),
            "nan_count": int(torch.isnan(x).sum().item()) if x.is_floating_point() else 0,
            "posinf_count": int(torch.isposinf(x).sum().item()) if x.is_floating_point() else 0,
            "neginf_count": int(torch.isneginf(x).sum().item()) if x.is_floating_point() else 0,
        }
        if finite_count > 0:
            xf = x[finite]
            out.update({
                "min": _safe_float(xf.min().item()),
                "max": _safe_float(xf.max().item()),
                "mean": _safe_float(xf.float().mean().item()),
                "std": _safe_float(xf.float().std(unbiased=False).item()) if finite_count > 1 else 0.0,
                "abs_max": _safe_float(xf.abs().max().item()),
            })
        else:
            out.update({"min": None, "max": None, "mean": None, "std": None, "abs_max": None})
        return out
def print_tensor_stats(x: torch.Tensor, name: str) -> None:
    s = tensor_stats(x, name)
    print(
        f"{name}: shape={s['shape']} dtype={s['dtype']} finite={s['finite_count']}/{s['numel']} "
        f"nan={s['nan_count']} +inf={s['posinf_count']} -inf={s['neginf_count']} "
        f"min={s['min']} max={s['max']} mean={s['mean']} std={s['std']} abs_max={s['abs_max']}",
        flush=True,
    )
def first_nonfinite_model_state(model: nn.Module):
    for name, p in model.named_parameters():
        if p is not None and not torch.isfinite(p).all():
            return name, p, "parameter"
    for name, b in model.named_buffers():
        if b is not None and torch.is_tensor(b) and not torch.isfinite(b).all():
            return name, b, "buffer"
    return None, None, None
def first_nonfinite_optimizer_state(optimizer):
    try:
        for param_idx, state in enumerate(optimizer.state.values()):
            for key, value in state.items():
                if torch.is_tensor(value) and value.is_floating_point() and not torch.isfinite(value).all():
                    return f"state[{param_idx}].{key}", value
    except Exception:
        return None, None
    return None, None
def save_debug_batch(debug_dir: str, reason: str, epoch: int, step: int, paths, xb: torch.Tensor | None = None, yb: torch.Tensor | None = None, logits: torch.Tensor | None = None, extra: dict | None = None) -> None:
    try:
        os.makedirs(debug_dir, exist_ok=True)
        stamp = safe_stamp()
        base = f"debug_{reason}_epoch{epoch}_step{step}_{stamp}"
        pt_path = os.path.join(debug_dir, base + ".pt")
        json_path = os.path.join(debug_dir, base + ".json")
        path_list = [str(p) for p in paths] if isinstance(paths, (list, tuple)) else ([str(paths)] if paths is not None else [])
        payload = {
            "reason": reason,
            "epoch": int(epoch),
            "step": int(step),
            "paths": path_list,
            "labels": yb.detach().cpu() if torch.is_tensor(yb) else None,
            "images": xb.detach().cpu() if torch.is_tensor(xb) else None,
            "logits": logits.detach().cpu() if torch.is_tensor(logits) else None,
            "extra": extra or {},
        }
        torch.save(payload, pt_path)
        report = {
            "reason": reason,
            "epoch": int(epoch),
            "step": int(step),
            "paths_first_20": path_list[:20],
            "n_paths": len(path_list),
            "image_stats": tensor_stats(xb, "xb") if torch.is_tensor(xb) else None,
            "logit_stats": tensor_stats(logits, "logits") if torch.is_tensor(logits) else None,
            "extra": extra or {},
            "pt_file": pt_path,
        }
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)
        print(f"Saved non-finite debug tensor bundle: {pt_path}", flush=True)
        print(f"Saved non-finite debug JSON report: {json_path}", flush=True)
        if torch.is_tensor(xb):
            try:
                from torchvision.utils import make_grid, save_image
                n = min(int(xb.shape[0]), 16)
                imgs = torch.nan_to_num(xb[:n].detach().cpu().float(), nan=0.0, posinf=0.0, neginf=0.0)
                lo = imgs.amin(dim=(1, 2, 3), keepdim=True)
                hi = imgs.amax(dim=(1, 2, 3), keepdim=True)
                imgs = (imgs - lo) / (hi - lo).clamp_min(1e-6)
                png_path = os.path.join(debug_dir, base + "_images.png")
                save_image(make_grid(imgs, nrow=4), png_path)
                print(f"Saved quick-look image grid: {png_path}", flush=True)
            except Exception as e:
                print(f"WARNING: could not save quick-look image grid: {e}", flush=True)
    except Exception as e:
        print(f"WARNING: failed to save debug batch: {e}", flush=True)
def find_tensors(obj: Any):
    if torch.is_tensor(obj):
        yield obj
    elif isinstance(obj, (list, tuple)):
        for v in obj:
            yield from find_tensors(v)
    elif isinstance(obj, dict):
        for v in obj.values():
            yield from find_tensors(v)
def register_nonfinite_activation_hooks(model: nn.Module, debug_context: dict):
    handles = []
    def make_hook(module_name: str):
        def hook(_module, _inputs, output):
            for t in find_tensors(output):
                if torch.is_tensor(t) and not torch.isfinite(t).all():
                    epoch = int(debug_context.get("epoch", -1))
                    step = int(debug_context.get("step", -1))
                    paths = debug_context.get("paths")
                    xb = debug_context.get("xb")
                    yb = debug_context.get("yb")
                    debug_dir = debug_context.get("debug_dir", ".")
                    print("\n==================== NON-FINITE ACTIVATION ====================", flush=True)
                    print(f"First detected in layer: {module_name}", flush=True)
                    if isinstance(paths, (list, tuple)):
                        print("Example paths:", paths[:5], flush=True)
                    print_tensor_stats(t, f"activation[{module_name}]")
                    save_debug_batch(debug_dir, "activation", epoch, step, paths, xb, yb, t, {"layer": module_name, "activation_stats": tensor_stats(t, f"activation[{module_name}]")})
                    raise RuntimeError(f"Non-finite activation in layer: {module_name}")
        return hook
    for name, module in model.named_modules():
        if name:
            handles.append(module.register_forward_hook(make_hook(name)))
    return handles
@dataclass
class TrainConfig:
    arch: str = "resnet18"
    pretrained: bool = True
    image_size: Tuple[int, int] = (256, 256)
    normalisation: str = "imagenet"
    batch_size: int = 64
    epochs: int = 50
    learning_rate: float = 3e-4
    optimizer: str = "adamw"
    weight_decay: float = 1e-4
    num_workers: int = 8
    val_fraction: float = 0.2
    seed: int = 1337
    freeze_batchnorm: bool = True
    early_stopping_enabled: bool = True
    early_stopping_monitor: str = "val_macro_f1"
    early_stopping_mode: str = "max"
    early_stopping_patience: int = 3
    early_stopping_min_delta: float = 0.0
    early_stopping_warmup_epochs: int = 1
    curve_csv: str = "training_curve.csv"
    curve_png: str = "training_curve.png"
    confusion_matrix_csv: str = "confusion_matrix.csv"
    confusion_matrix_png: str = "confusion_matrix.png"
    per_class_metrics_csv: str = "per_class_metrics.csv"
    per_class_metrics_png: str = "per_class_metrics.png"
    per_class_metrics_history_csv: str = "per_class_metrics_history.csv"
def _first_present(*values, default=None):
    for v in values:
        if v not in (None, ""):
            return v
    return default
def parse_train_config(settings: dict) -> TrainConfig:
    tp = settings.get("training_parameters", {}) or {}
    cfg = TrainConfig()
    top_arch = settings.get("model_architecture") or settings.get("arch")
    if isinstance(tp, dict) and ("model" in tp or "data" in tp or "training" in tp):
        model = tp.get("model", {}) or {}
        data = tp.get("data", {}) or {}
        trn = tp.get("training", {}) or {}
        cfg.arch = normalise_architecture(_first_present(model.get("architecture"), model.get("arch"), model.get("name"), tp.get("model_architecture"), tp.get("arch"), top_arch, default=cfg.arch))
        cfg.pretrained = bool(model.get("pretrained", cfg.pretrained))
        cfg.freeze_batchnorm = bool(model.get("freeze_batchnorm", trn.get("freeze_batchnorm", cfg.freeze_batchnorm)))
        size = _first_present(data.get("image_size"), tp.get("image_size"), default=cfg.image_size)
        if isinstance(size, (list, tuple)) and len(size) == 2:
            cfg.image_size = (int(size[0]), int(size[1]))
        cfg.normalisation = str(_first_present(data.get("normalisation"), tp.get("normalisation"), default=cfg.normalisation)).lower()
        cfg.batch_size = int(trn.get("batch_size", cfg.batch_size))
        cfg.epochs = int(trn.get("epochs", cfg.epochs))
        cfg.learning_rate = float(trn.get("learning_rate", cfg.learning_rate))
        cfg.optimizer = str(trn.get("optimizer", cfg.optimizer)).lower()
        cfg.weight_decay = float(trn.get("weight_decay", cfg.weight_decay))
        cfg.num_workers = int(trn.get("num_workers", cfg.num_workers))
        cfg.val_fraction = float(trn.get("val_fraction", cfg.val_fraction))
        cfg.seed = int(trn.get("seed", cfg.seed))
        es = trn.get("early_stopping", {}) or {}
        cfg.early_stopping_enabled = bool(es.get("enabled", cfg.early_stopping_enabled))
        cfg.early_stopping_monitor = str(es.get("monitor", cfg.early_stopping_monitor)).lower()
        cfg.early_stopping_mode = str(es.get("mode", cfg.early_stopping_mode)).lower()
        cfg.early_stopping_patience = int(es.get("patience", cfg.early_stopping_patience))
        cfg.early_stopping_min_delta = float(es.get("min_delta", cfg.early_stopping_min_delta))
        cfg.early_stopping_warmup_epochs = int(es.get("warmup_epochs", cfg.early_stopping_warmup_epochs))
        lg = trn.get("logging", {}) or {}
        cfg.curve_csv = str(lg.get("curve_csv", cfg.curve_csv))
        cfg.curve_png = str(lg.get("curve_png", cfg.curve_png))
        cfg.confusion_matrix_csv = str(lg.get("confusion_matrix_csv", cfg.confusion_matrix_csv))
        cfg.confusion_matrix_png = str(lg.get("confusion_matrix_png", cfg.confusion_matrix_png))
        cfg.per_class_metrics_csv = str(lg.get("per_class_metrics_csv", cfg.per_class_metrics_csv))
        cfg.per_class_metrics_png = str(lg.get("per_class_metrics_png", cfg.per_class_metrics_png))
        cfg.per_class_metrics_history_csv = str(lg.get("per_class_metrics_history_csv", cfg.per_class_metrics_history_csv))
        return cfg
    cfg.arch = normalise_architecture(_first_present(tp.get("model_architecture"), tp.get("arch"), top_arch, default=cfg.arch))
    size = tp.get("image_size", cfg.image_size)
    if isinstance(size, (list, tuple)) and len(size) == 2:
        cfg.image_size = (int(size[0]), int(size[1]))
    cfg.batch_size = int(tp.get("batch_size", cfg.batch_size))
    cfg.epochs = int(tp.get("epochs", cfg.epochs))
    cfg.learning_rate = float(tp.get("learning_rate", cfg.learning_rate))
    cfg.optimizer = str(tp.get("optimizer", cfg.optimizer)).lower()
    cfg.pretrained = bool(tp.get("pretrained", cfg.pretrained))
    cfg.freeze_batchnorm = bool(tp.get("freeze_batchnorm", cfg.freeze_batchnorm))
    cfg.normalisation = str(tp.get("normalisation", cfg.normalisation)).lower()
    cfg.weight_decay = float(tp.get("weight_decay", cfg.weight_decay))
    cfg.num_workers = int(tp.get("num_workers", cfg.num_workers))
    cfg.val_fraction = float(tp.get("val_fraction", cfg.val_fraction))
    cfg.seed = int(tp.get("seed", cfg.seed))
    return cfg
def load_image_safe(path, log_cb=None):
    try:
        with Image.open(path) as img:
            return img.convert("RGB")
    except UnidentifiedImageError:
        if log_cb:
            log_cb(f"Skipping unreadable image (PIL): {path}")
        return None
    except Exception as e:
        if log_cb:
            log_cb(f"Skipping image ({type(e).__name__}): {path}")
        return None
class ImageListDataset(Dataset):
    def __init__(
        self, items: list[TrainingItem] | ExtraImages, transform=None, return_path=False, *,
        augmenter: TrainingAugmenter | None = None,
        effect: Effect | None = None,
    ):
        self.items = items
        self.transform = transform
        self.return_path = return_path
        self.augmenter = augmenter
        self.effect = effect
    def __len__(self):
        return len(self.items)
    def __getitem__(self, idx):
        path, y = self.items[idx]
        img = load_image_safe(path)
        if img is None:
            raise RuntimeError(f"Could not load image: {path}")
        try:
            if self.augmenter is not None:
                img = self.augmenter(img, self.effect)
            if self.transform is not None:
                img = self.transform(img)
        except Exception as e:
            raise RuntimeError(f"Transform failed for image: {path} (augmentation: {self.effect})\n{type(e).__name__}: {e}") from e
        if self.return_path:
            return img, y, path
        return img, y
class ValidateTensorStats:
    def __init__(self, max_abs=10.0, min_std=1e-3, name="post_normalisation"):
        self.max_abs = max_abs
        self.min_std = min_std
        self.name = name
    def __call__(self, x: torch.Tensor):
        if not torch.isfinite(x).all():
            raise RuntimeError(f"[{self.name}] Non-finite tensor values detected")
        max_val = x.abs().max().item()
        if max_val > self.max_abs:
            raise RuntimeError(f"[{self.name}] Extreme values after normalisation (abs max = {max_val:.2f} > {self.max_abs})")
        std = x.std().item()
        if std < self.min_std:
            raise RuntimeError(f"[{self.name}] Near-constant image (std = {std:.2e} < {self.min_std})")
        return x
def build_transforms(cfg: TrainConfig):
    tfms = [transforms.Resize(cfg.image_size), transforms.ToTensor()]
    if cfg.normalisation == "imagenet":
        tfms.append(transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]))
    elif cfg.normalisation in ("none", "false", "no", "off"):
        pass
    else:
        print(f"WARNING: unknown normalisation={cfg.normalisation!r}; defaulting to imagenet", flush=True)
        tfms.append(transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]))
    tfms.append(ValidateTensorStats(max_abs=10.0, min_std=1e-3, name="after_normalisation"))
    return transforms.Compose(tfms)
def stratified_split(items: List[Tuple[str, int]], val_fraction: float, seed: int):
    rng = random.Random(seed)
    by_class: Dict[int, List[Tuple[str, int]]] = {}
    for p, y in items:
        by_class.setdefault(y, []).append((p, y))
    train_items: List[Tuple[str, int]] = []
    val_items: List[Tuple[str, int]] = []
    for _y, lst in by_class.items():
        rng.shuffle(lst)
        n = len(lst)
        n_val = int(round(n * val_fraction))
        if n >= 2:
            n_val = max(1, min(n - 1, n_val))
        else:
            n_val = 0
        val_items.extend(lst[:n_val])
        train_items.extend(lst[n_val:])
    rng.shuffle(train_items)
    rng.shuffle(val_items)
    return train_items, val_items


def split_training_validation_items(
    items: list[TrainingItem],
    items_by_root: dict[str, list[TrainingItem]],
    training_roots: list[str],
    validation_root: str | None,
    val_fraction: float,
    seed: int,
    class_labels: list[str] | None = None,
    source_filenames_by_root: dict[str, list[str]] | None = None,
) -> tuple[list[TrainingItem], list[TrainingItem]]:
    if not validation_root:
        return stratified_split(items, val_fraction, seed)

    validation_root = str(validation_root).strip().rstrip("/")
    training_roots = list(dict.fromkeys(str(root).strip().rstrip("/") for root in training_roots if root))
    if not training_roots:
        raise ValueError("Select at least one training library when using a separate validation library.")
    if validation_root in training_roots:
        raise ValueError(
            f"Validation library {validation_root!r} is also selected for training. "
            "Use it for only one role."
        )

    train_items = [item for root in training_roots for item in items_by_root.get(root, [])]
    val_items = list(items_by_root.get(validation_root, []))
    if not train_items:
        raise ValueError(f"No training images were found in the selected training libraries: {training_roots}.")
    if not val_items:
        raise ValueError(f"No validation images were found in library {validation_root!r}.")

    def filenames_for_root(root: str) -> list[str]:
        root_items = items_by_root.get(root, [])
        source_filenames = (
            source_filenames_by_root.get(root)
            if source_filenames_by_root is not None
            else None
        )
        if source_filenames is not None and len(source_filenames) != len(root_items):
            raise ValueError(
                f"Expected {len(root_items)} source filenames for library {root!r}, "
                f"found {len(source_filenames)}."
            )
        filenames = source_filenames or [path for path, _ in root_items]
        return [
            os.path.basename(str(filename or item[0]).replace("\\", "/")).casefold()
            for item, filename in zip(root_items, filenames)
        ]

    train_filename_set = {
        filename
        for root in training_roots
        for filename in filenames_for_root(root)
    }
    validation_filenames = filenames_for_root(validation_root)
    duplicate_validation_items = [
        item
        for item, filename in zip(val_items, validation_filenames)
        if filename in train_filename_set
    ]
    if duplicate_validation_items:
        duplicate_filenames = sorted({
            filename for filename in validation_filenames if filename in train_filename_set
        })
        examples = ", ".join(duplicate_filenames[:5])
        print(
            f"WARNING: filtered {len(duplicate_validation_items)} external validation image(s) "
            f"whose filename also appears in training data (examples: {examples}).",
            flush=True,
        )
    val_items = [
        item
        for item, filename in zip(val_items, validation_filenames)
        if filename not in train_filename_set
    ]
    if not val_items:
        raise ValueError(
            f"No validation images remain in library {validation_root!r} after filtering "
            "filenames that also appear in training data."
        )

    train_classes = {label for _, label in train_items}
    validation_only_classes = {label for _, label in val_items} - train_classes
    if validation_only_classes:
        validation_only_labels = [
            class_labels[label] if class_labels and 0 <= label < len(class_labels) else str(label)
            for label in sorted(validation_only_classes)
        ]
        raise ValueError(
            f"Validation library {validation_root!r} contains classes with no training examples: "
            f"{validation_only_labels}."
        )

    train_file_sizes = {os.path.getsize(path) for path, _ in train_items}
    validation_file_sizes = [os.path.getsize(path) for path, _ in val_items]
    matching_file_sizes = [
        size for size in validation_file_sizes if size in train_file_sizes
    ]
    matching_fraction = len(matching_file_sizes) / len(validation_file_sizes)
    assert matching_fraction <= 0.05, (
        f"More than 5% of external validation images have file sizes that exactly match "
        f"training images: {len(matching_file_sizes)}/{len(validation_file_sizes)} "
        f"({matching_fraction:.1%}); matching sizes include "
        f"{sorted(set(matching_file_sizes))[:5]} bytes."
    )

    return train_items, val_items


def root_for_file_entry(entry: dict) -> str:
    root = str(entry.get("root") or "").strip().strip("/")
    if root:
        return root
    blob_path = str(entry.get("blob_path") or "")
    return blob_path.split("/", 1)[0] if "/" in blob_path else ""


def build_training_dataset(
    train_items: list[TrainingItem], transform, cfg: TrainConfig,
    augmentation: AugmentationConfig, class_labels: list[str],
) -> tuple[Dataset, dict | None]:
    if not augmentation.enabled:
        return ImageListDataset(train_items, transform=transform, return_path=True), None

    plans: dict[Effect, ExtraImages] = {}
    added_by_class = {}
    original_counts = Counter(label for _, label in train_items)
    for offset, (effect, percent) in enumerate(augmentation.extra_percentages().items()):
        if not percent:
            continue
        extras = plan_extra_images(train_items, percent, cfg.seed + offset)
        if extras:
            plans[effect] = extras
        partial_counts = Counter(label for _, label in extras.remainder)
        added_by_class[effect] = {
            class_labels[label]: extras.full_passes * count + partial_counts[label]
            for label, count in sorted(original_counts.items())
        }
        print(f"Augmentation: +{len(extras)} {effect} images ({percent:g}% requested).", flush=True)

    augmenter = TrainingAugmenter(augmentation, cfg.image_size, set(plans))
    sources = [ImageListDataset(train_items, transform=transform, return_path=True, augmenter=augmenter)]
    sources.extend(
        ImageListDataset(extras, transform=transform, return_path=True, augmenter=augmenter, effect=effect)
        for effect, extras in plans.items()
    )
    dataset = ConcatDataset(sources) if plans else sources[0]
    report = {
        "original_training_images": len(train_items),
        "total_training_images": len(dataset),
        "added_by_class": added_by_class,
    }
    return dataset, report


def quarter_epoch_checkpoint_steps(total_steps: int) -> list[int]:
    if total_steps <= 0:
        return []
    return sorted({
        max(1, min(total_steps, math.ceil(total_steps * fraction)))
        for fraction in CURVE_CHECKPOINT_FRACTIONS
    })


def build_model(cfg: TrainConfig, num_classes: int) -> nn.Module:
    arch = normalise_architecture(cfg.arch)
    cfg.arch = arch
    if arch == "resnet18":
        model = torchvision.models.resnet18(weights=torchvision.models.ResNet18_Weights.DEFAULT if cfg.pretrained else None)
        model.fc = nn.Linear(model.fc.in_features, num_classes)
        return model
    if arch == "resnet34":
        model = torchvision.models.resnet34(weights=torchvision.models.ResNet34_Weights.DEFAULT if cfg.pretrained else None)
        model.fc = nn.Linear(model.fc.in_features, num_classes)
        return model
    if arch == "resnet50":
        model = torchvision.models.resnet50(weights=torchvision.models.ResNet50_Weights.DEFAULT if cfg.pretrained else None)
        model.fc = nn.Linear(model.fc.in_features, num_classes)
        return model
    if arch == "mobilenet_v2":
        model = torchvision.models.mobilenet_v2(weights=torchvision.models.MobileNet_V2_Weights.DEFAULT if cfg.pretrained else None)
        model.classifier[1] = nn.Linear(model.classifier[1].in_features, num_classes)
        return model
    if arch == "mobilenet_v3_small":
        model = torchvision.models.mobilenet_v3_small(weights=torchvision.models.MobileNet_V3_Small_Weights.DEFAULT if cfg.pretrained else None)
        model.classifier[3] = nn.Linear(model.classifier[3].in_features, num_classes)
        return model
    if arch == "mobilenet_v3_large":
        model = torchvision.models.mobilenet_v3_large(weights=torchvision.models.MobileNet_V3_Large_Weights.DEFAULT if cfg.pretrained else None)
        model.classifier[3] = nn.Linear(model.classifier[3].in_features, num_classes)
        return model
    raise ValueError(f"Unsupported architecture: {cfg.arch}. Supported: {', '.join(SUPPORTED_ARCHITECTURES)}")
def build_optimizer(cfg: TrainConfig, model: nn.Module):
    opt = cfg.optimizer.lower()
    if opt in ("adam", "adamw"):
        print("Using AdamW optimiser.", flush=True)
        return torch.optim.AdamW(model.parameters(), lr=cfg.learning_rate, weight_decay=cfg.weight_decay, eps=1e-8)
    if opt == "sgd":
        return torch.optim.SGD(model.parameters(), lr=cfg.learning_rate, weight_decay=cfg.weight_decay, momentum=0.9)
    raise ValueError(f"Unsupported optimizer: {cfg.optimizer}. Supported: adam/adamw/sgd")
def freeze_batchnorm(module):
    if isinstance(module, torch.nn.modules.batchnorm._BatchNorm):
        module.eval()
        module.track_running_stats = False
        for p in module.parameters():
            p.requires_grad = False
def apply_batchnorm_freeze(model: nn.Module, enabled: bool) -> None:
    if enabled:
        model.apply(freeze_batchnorm)
def try_download_from_azure(settings: dict, blob_path: str, dest_path: str, log=print) -> bool:
    try:
        from azure.storage.blob import BlobServiceClient
    except Exception as e:
        log(f"[azure] azure-storage-blob not available: {e}")
        return False
    conn = os.environ.get("AZURE_STORAGE_CONNECTION_STRING")
    dataset_sel = settings.get("dataset_selection", {}) or {}
    account_url = dataset_sel.get("account_url")
    container_name = dataset_sel.get("container")
    try:
        if conn:
            bsc = BlobServiceClient.from_connection_string(conn)
        else:
            try:
                from azure.identity import DefaultAzureCredential
            except Exception as e:
                log(f"[azure] azure-identity not available: {e}")
                return False
            if not (account_url and container_name):
                log("[azure] Missing account_url/container in settings['dataset_selection']; cannot download.")
                return False
            bsc = BlobServiceClient(account_url, credential=DefaultAzureCredential())
        if not container_name:
            log("[azure] Missing container name; cannot download.")
            return False
        bc = bsc.get_container_client(container_name).get_blob_client(blob_path)
        os.makedirs(os.path.dirname(dest_path), exist_ok=True)
        downloader = bc.download_blob()
        with open(dest_path, "wb") as f:
            for ch in downloader.chunks():
                f.write(ch)
        return True
    except Exception as e:
        log(f"[azure] Download failed for {blob_path}: {e}")
        return False
def calculate_classification_metrics(
    y_true: list[int], y_pred: list[int], class_labels: list[str],
) -> dict:
    class_ids = list(range(len(class_labels)))
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=class_ids, zero_division=0,
    )
    per_class = [
        {
            "class_label": str(label),
            "precision": float(precision[index]),
            "recall": float(recall[index]),
            "f1": float(f1[index]),
            "support": int(support[index]),
        }
        for index, label in enumerate(class_labels)
    ]
    return {
        "accuracy": sum(truth == prediction for truth, prediction in zip(y_true, y_pred)) / max(len(y_true), 1),
        "macro_precision": sum(float(value) for value in precision) / max(len(precision), 1),
        "macro_recall": sum(float(value) for value in recall) / max(len(recall), 1),
        "macro_f1": sum(float(value) for value in f1) / max(len(f1), 1),
        "per_class": per_class,
    }


@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    debug_dir: str | None = None,
    *,
    class_labels: list[str] | None = None,
    return_metrics: bool = False,
):
    model.eval()
    total = 0
    loss_sum = 0.0
    all_true = []
    all_pred = []
    num_classes = len(class_labels) if class_labels is not None else None
    criterion = nn.CrossEntropyLoss()
    for i, batch in enumerate(loader, start=1):
        if isinstance(batch, (list, tuple)) and len(batch) == 3:
            xb, yb, paths = batch
        else:
            xb, yb = batch
            paths = ["<no path>"] * int(xb.shape[0])
        xb = xb.to(device, non_blocking=True)
        yb = yb.to(device, non_blocking=True)
        if yb.dtype != torch.long:
            yb = yb.long()
        state_name, state_tensor, state_kind = first_nonfinite_model_state(model)
        if state_name is not None:
            print(f"Non-finite model {state_kind} before validation forward: {state_name}", flush=True)
            if debug_dir:
                save_debug_batch(debug_dir, "val_model_state", -1, i, paths, xb, yb, extra={"state_name": state_name, "state_kind": state_kind, "state_stats": tensor_stats(state_tensor, state_name)})
            raise RuntimeError(f"Non-finite model {state_kind} before validation forward: {state_name}")
        if not torch.isfinite(xb).all():
            print("Non-finite validation inputs! Examples:", paths[:5], flush=True)
            if debug_dir:
                save_debug_batch(debug_dir, "val_input", -1, i, paths, xb, yb)
            raise RuntimeError("Non-finite validation input tensor")
        logits = model(xb)
        if not torch.isfinite(logits).all():
            print("Non-finite validation logits! Examples:", paths[:5], flush=True)
            if debug_dir:
                save_debug_batch(debug_dir, "val_logits", -1, i, paths, xb, yb, logits)
            raise RuntimeError("Non-finite validation logits")
        loss = criterion(logits, yb)
        if not torch.isfinite(loss).all():
            print("Non-finite validation loss! Examples:", paths[:5], flush=True)
            if debug_dir:
                save_debug_batch(debug_dir, "val_loss", -1, i, paths, xb, yb, logits)
            raise RuntimeError("Non-finite validation loss")
        preds = logits.argmax(dim=1)
        if num_classes is None:
            num_classes = int(logits.shape[1])
        all_true.extend(yb.detach().cpu().tolist())
        all_pred.extend(preds.detach().cpu().tolist())
        total += yb.numel()
        loss_sum += loss.item() * yb.size(0)
    metric_labels = class_labels or [str(index) for index in range(num_classes or 0)]
    metrics = calculate_classification_metrics(all_true, all_pred, metric_labels)
    if return_metrics:
        return loss_sum / max(total, 1), metrics
    return loss_sum / max(total, 1), metrics["accuracy"]


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    optimizer,
    epoch: int,
    epochs: int,
    debug_dir: str,
    debug_context: dict,
    freeze_bn: bool,
    progress_callback: Callable[[int, int, float, float], None] | None = None,
) -> tuple[float, float]:
    model.train()
    apply_batchnorm_freeze(model, freeze_bn)
    criterion = nn.CrossEntropyLoss()
    running = 0.0
    n = 0
    correct = 0
    total = 0
    total_steps = len(loader)
    if total_steps == 0:
        raise RuntimeError("Training loader contains no batches.")
    checkpoint_steps = set(quarter_epoch_checkpoint_steps(total_steps))
    for i, batch in enumerate(loader, start=1):
        if isinstance(batch, (list, tuple)) and len(batch) == 3:
            xb, yb, paths = batch
        else:
            xb, yb = batch
            paths = ["<no path>"] * int(xb.shape[0])
        xb = xb.to(device, non_blocking=True)
        yb = yb.to(device, non_blocking=True)
        if yb.dtype != torch.long:
            yb = yb.long()
        debug_context.update({"epoch": epoch, "step": i, "paths": paths, "xb": xb, "yb": yb, "debug_dir": debug_dir})
        state_name, state_tensor, state_kind = first_nonfinite_model_state(model)
        if state_name is not None:
            print("\n==================== NON-FINITE MODEL STATE BEFORE FORWARD ====================", flush=True)
            print(f"{state_kind}: {state_name}", flush=True)
            print("Example paths:", paths[:5], flush=True)
            print_tensor_stats(state_tensor, state_name)
            save_debug_batch(debug_dir, "model_state_before_forward", epoch, i, paths, xb, yb, extra={"state_name": state_name, "state_kind": state_kind, "state_stats": tensor_stats(state_tensor, state_name)})
            raise RuntimeError(f"Non-finite model {state_kind} before forward: {state_name}")
        opt_name, opt_tensor = first_nonfinite_optimizer_state(optimizer)
        if opt_name is not None:
            print("\n==================== NON-FINITE OPTIMISER STATE BEFORE FORWARD ====================", flush=True)
            print("Optimiser state:", opt_name, flush=True)
            print_tensor_stats(opt_tensor, opt_name)
            save_debug_batch(debug_dir, "optimizer_before_forward", epoch, i, paths, xb, yb, extra={"optimizer_state": opt_name, "optimizer_state_stats": tensor_stats(opt_tensor, opt_name)})
            raise RuntimeError(f"Non-finite optimiser state before forward: {opt_name}")
        if not torch.isfinite(xb).all():
            print("\n==================== NON-FINITE INPUTS ====================", flush=True)
            print("Example paths:", paths[:5], flush=True)
            print_tensor_stats(xb, "train_xb")
            save_debug_batch(debug_dir, "input", epoch, i, paths, xb, yb)
            raise RuntimeError("Non-finite input tensor")
        optimizer.zero_grad(set_to_none=True)
        try:
            logits = model(xb)
        except Exception as e:
            print("\n==================== MODEL FORWARD FAILED ====================", flush=True)
            print("Example paths:", paths[:5], flush=True)
            print_tensor_stats(xb, "train_xb")
            save_debug_batch(debug_dir, "forward_exception", epoch, i, paths, xb, yb, extra={"exception": repr(e), "traceback": traceback.format_exc()})
            raise
        if not torch.isfinite(logits).all():
            print("\n==================== NON-FINITE LOGITS ====================", flush=True)
            print("Example paths:", paths[:5], flush=True)
            print_tensor_stats(xb, "train_xb")
            print_tensor_stats(logits, "logits")
            bad_rows = ~torch.isfinite(logits).all(dim=1)
            bad_idx = torch.where(bad_rows)[0].detach().cpu().tolist()
            print("Bad sample indices:", bad_idx, flush=True)
            for idx in bad_idx[:20]:
                print("\n--- BAD SAMPLE ---", flush=True)
                print("batch index:", idx, flush=True)
                if isinstance(paths, (list, tuple)):
                    print("path:", paths[idx], flush=True)
                print_tensor_stats(xb[idx], f"xb[{idx}]")
                print_tensor_stats(logits[idx], f"logits[{idx}]")
            save_debug_batch(debug_dir, "logits", epoch, i, paths, xb, yb, logits, {"bad_sample_indices": bad_idx})
            raise RuntimeError("Non-finite logits")
        loss = criterion(logits, yb)
        if not torch.isfinite(loss).all():
            print("\n==================== NON-FINITE LOSS ====================", flush=True)
            print("Example paths:", paths[:5], flush=True)
            print_tensor_stats(logits, "logits")
            save_debug_batch(debug_dir, "loss", epoch, i, paths, xb, yb, logits, {"loss": tensor_stats(loss, "loss")})
            raise RuntimeError("Non-finite loss")
        loss.backward()
        for name, p in model.named_parameters():
            if p.grad is None:
                continue
            if not torch.isfinite(p.grad).all():
                print("\n==================== NON-FINITE GRADIENT ====================", flush=True)
                print("Gradient in:", name, flush=True)
                print("Example paths:", paths[:5], flush=True)
                print_tensor_stats(p.grad, f"grad[{name}]")
                save_debug_batch(debug_dir, "gradient", epoch, i, paths, xb, yb, logits, {"gradient_parameter": name, "gradient_stats": tensor_stats(p.grad, f"grad[{name}]")})
                raise RuntimeError(f"Non-finite gradients in {name}")
        try:
            grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0, error_if_nonfinite=True)
        except TypeError:
            grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            if not torch.isfinite(torch.as_tensor(grad_norm)):
                save_debug_batch(debug_dir, "grad_norm", epoch, i, paths, xb, yb, logits, {"grad_norm": str(grad_norm)})
                raise RuntimeError(f"Non-finite gradient norm before optimiser step: {grad_norm}")
        except RuntimeError as e:
            save_debug_batch(debug_dir, "grad_norm", epoch, i, paths, xb, yb, logits, {"exception": repr(e)})
            raise
        if not torch.isfinite(torch.as_tensor(grad_norm)):
            save_debug_batch(debug_dir, "grad_norm", epoch, i, paths, xb, yb, logits, {"grad_norm": str(grad_norm)})
            raise RuntimeError(f"Non-finite gradient norm before optimiser step: {grad_norm}")
        correct += (logits.detach().argmax(dim=1) == yb).sum().item()
        total += yb.numel()
        optimizer.step()
        state_name, state_tensor, state_kind = first_nonfinite_model_state(model)
        if state_name is not None:
            print("\n==================== NON-FINITE MODEL STATE AFTER OPTIMISER STEP ====================", flush=True)
            print(f"{state_kind}: {state_name}", flush=True)
            print("Example paths:", paths[:5], flush=True)
            print_tensor_stats(state_tensor, state_name)
            save_debug_batch(debug_dir, "model_state_after_step", epoch, i, paths, xb, yb, logits, {"state_name": state_name, "state_kind": state_kind, "state_stats": tensor_stats(state_tensor, state_name), "grad_norm": _safe_float(grad_norm)})
            raise RuntimeError(f"Non-finite model {state_kind} after optimiser step: {state_name}")
        opt_name, opt_tensor = first_nonfinite_optimizer_state(optimizer)
        if opt_name is not None:
            print("\n==================== NON-FINITE OPTIMISER STATE AFTER OPTIMISER STEP ====================", flush=True)
            print("Optimiser state:", opt_name, flush=True)
            print_tensor_stats(opt_tensor, opt_name)
            save_debug_batch(debug_dir, "optimizer_after_step", epoch, i, paths, xb, yb, logits, {"optimizer_state": opt_name, "optimizer_state_stats": tensor_stats(opt_tensor, opt_name), "grad_norm": _safe_float(grad_norm)})
            raise RuntimeError(f"Non-finite optimiser state after step: {opt_name}")
        running += float(loss.item()) * yb.size(0)
        n += yb.size(0)
        if progress_callback is not None and i in checkpoint_steps:
            progress_callback(
                i, total_steps, running / max(n, 1), correct / max(total, 1),
            )
        if i % 10 == 0 or i == len(loader):
            print(f"[epoch {epoch}/{epochs}] step {i}/{len(loader)} loss={loss.item():.4f}", flush=True)
    return running / max(n, 1), correct / max(total, 1)
class TemperatureScaler(nn.Module):
    def __init__(self, init_temperature: float = 1.0):
        super().__init__()
        init_temperature = float(init_temperature)
        if init_temperature <= 0:
            init_temperature = 1.0
        self.log_temperature = nn.Parameter(torch.log(torch.tensor(init_temperature)))
    def temperature(self) -> torch.Tensor:
        return torch.exp(self.log_temperature)
    def forward(self, logits: torch.Tensor) -> torch.Tensor:
        return logits / self.temperature().clamp(min=1e-6)
@torch.no_grad()
def collect_logits_labels(model: nn.Module, loader: DataLoader, device: torch.device, debug_dir: str | None = None):
    model.eval()
    all_logits = []
    all_labels = []
    for i, batch in enumerate(loader, start=1):
        if isinstance(batch, (list, tuple)) and len(batch) == 3:
            xb, yb, paths = batch
        else:
            xb, yb = batch
            paths = ["<no path>"] * int(xb.shape[0])
        xb = xb.to(device, non_blocking=True)
        logits = model(xb)
        if not torch.isfinite(logits).all():
            print("Non-finite calibration logits! Examples:", paths[:5], flush=True)
            if debug_dir:
                save_debug_batch(debug_dir, "calibration_logits", -1, i, paths, xb, yb, logits)
            raise RuntimeError("Non-finite calibration logits")
        all_logits.append(logits.detach().cpu())
        all_labels.append(yb.detach().cpu())
    if not all_logits:
        return None, None
    return torch.cat(all_logits, dim=0), torch.cat(all_labels, dim=0)
def nll_from_logits(logits: torch.Tensor, labels: torch.Tensor) -> float:
    return float(F.cross_entropy(logits, labels).detach().cpu().item())
def ece_from_logits(logits: torch.Tensor, labels: torch.Tensor, n_bins: int = 15) -> float:
    probs = F.softmax(logits, dim=1)
    conf, preds = probs.max(dim=1)
    acc = (preds == labels).float()
    bins = torch.linspace(0.0, 1.0, n_bins + 1)
    ece = torch.zeros(1)
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        mask = (conf >= lo) & (conf <= hi) if i == n_bins - 1 else (conf >= lo) & (conf < hi)
        if mask.any():
            ece += torch.abs(acc[mask].mean() - conf[mask].mean()) * mask.float().mean()
    return float(ece.item())
def save_confusion_matrix_artifacts(confusion_matrix_values, class_labels: List[str], csv_path: str, png_path: str) -> dict:
    if not class_labels:
        return {"csv": None, "png": None}
    csv_path = str(csv_path)
    png_path = str(png_path)
    os.makedirs(os.path.dirname(csv_path) or ".", exist_ok=True)
    os.makedirs(os.path.dirname(png_path) or ".", exist_ok=True)
    csv_written = False
    try:
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            writer = _csv.writer(f)
            writer.writerow(["true_label", *[str(c) for c in class_labels]])
            for idx, label in enumerate(class_labels):
                writer.writerow([str(label), *[int(v) for v in confusion_matrix_values[idx]]])
        csv_written = True
    except Exception as e:
        print(f"WARNING: could not write confusion matrix CSV: {e}", flush=True)
    png_written = False
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        if hasattr(confusion_matrix_values, "astype"):
            matrix = confusion_matrix_values.astype(int)
        else:
            matrix = [[int(v) for v in row] for row in confusion_matrix_values]
        fig, ax = plt.subplots(figsize=(max(4, len(class_labels) * 1.2), max(4, len(class_labels) * 1.2)))
        im = ax.imshow(matrix, interpolation="nearest", cmap="Blues")
        ax.set_xticks(range(len(class_labels)))
        ax.set_xticklabels([str(c) for c in class_labels], rotation=45, ha="right")
        ax.set_yticks(range(len(class_labels)))
        ax.set_yticklabels([str(c) for c in class_labels])
        ax.set_xlabel("Predicted label")
        ax.set_ylabel("True label")
        ax.set_title("Confusion matrix")
        if matrix:
            row_count = len(matrix)
            col_count = len(matrix[0]) if matrix[0] else 0
            for i in range(row_count):
                for j in range(col_count):
                    val = int(matrix[i][j])
                    ax.text(j, i, str(val), ha="center", va="center", color="white" if val > (max(max(row) for row in matrix) / 2) else "black")
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        fig.tight_layout()
        fig.savefig(png_path, dpi=150)
        plt.close(fig)
        png_written = True
    except Exception as e:
        print(f"WARNING: could not write confusion matrix PNG: {e}", flush=True)
    return {"csv": csv_path if csv_written else None, "png": png_path if png_written else None}


def save_per_class_metrics_history_csv(history: list[dict], csv_path: str) -> str | None:
    csv_path = str(csv_path or "")
    if not history or not csv_path:
        return None
    try:
        os.makedirs(os.path.dirname(csv_path) or ".", exist_ok=True)
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            writer = _csv.DictWriter(
                f,
                fieldnames=["epoch", "class_label", "precision", "recall", "f1", "support"],
            )
            writer.writeheader()
            writer.writerows(history)
        return csv_path
    except Exception as e:
        print(f"WARNING: could not write per-class metrics history CSV: {e}", flush=True)
        return None


def save_per_class_metrics_artifacts(
    metrics: dict,
    csv_path: str,
    png_path: str,
    *,
    history: list[dict] | None = None,
    best_epoch: int | None = None,
) -> dict:
    rows = metrics.get("per_class", [])
    csv_path = str(csv_path or "")
    png_path = str(png_path or "")
    if not rows or (not csv_path and not png_path):
        return {"csv": None, "png": None, "pdf": None, "svg": None}

    csv_written = False
    if csv_path:
        try:
            os.makedirs(os.path.dirname(csv_path) or ".", exist_ok=True)
            with open(csv_path, "w", newline="", encoding="utf-8") as f:
                writer = _csv.DictWriter(f, fieldnames=["class_label", "precision", "recall", "f1", "support"])
                writer.writeheader()
                writer.writerows(rows)
            csv_written = True
        except Exception as e:
            print(f"WARNING: could not write per-class metrics CSV: {e}", flush=True)

    png_written = False
    pdf_written = False
    svg_written = False
    pdf_path = os.path.splitext(png_path)[0] + ".pdf" if png_path else ""
    svg_path = os.path.splitext(png_path)[0] + ".svg" if png_path else ""
    if png_path:
        plt = None
        fig = None
        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
            from matplotlib.ticker import FixedLocator, FuncFormatter, MaxNLocator

            os.makedirs(os.path.dirname(png_path) or ".", exist_ok=True)
            plot_rows = history or [
                {"epoch": best_epoch or 1, **row}
                for row in rows
            ]
            class_labels = [str(row["class_label"]) for row in rows]
            epochs = sorted({int(row.get("epoch", 1)) for row in plot_rows})
            metric_by_epoch_class = {
                (
                    metric_name,
                    int(row.get("epoch", 1)),
                    str(row["class_label"]),
                ): float(row[metric_name])
                for row in plot_rows
                for metric_name in ("f1", "precision", "recall")
            }
            n_classes = len(class_labels)
            macro_f1_by_epoch = {
                epoch: sum(
                    metric_by_epoch_class.get(("f1", epoch, class_label), 0.0)
                    for class_label in class_labels
                ) / max(n_classes, 1)
                for epoch in epochs
            }
            if best_epoch not in macro_f1_by_epoch:
                best_epoch = max(epochs, key=lambda epoch: macro_f1_by_epoch[epoch])

            metric_panels = (
                ("precision", "Precision"),
                ("recall", "Recall"),
                ("f1", "F1 score"),
            )
            metric_floor = 0.001
            metric_ceiling = 1.0 - metric_floor
            metric_ticks = [
                metric_floor,
                0.01,
                0.1,
                0.5,
                0.7,
                0.8,
                0.9,
                0.95,
                0.98,
                0.99,
                0.995,
                metric_ceiling,
            ]
            legend_items = n_classes + int(best_epoch in macro_f1_by_epoch)
            legend_columns = min(5, max(1, legend_items))
            legend_rows = math.ceil(legend_items / legend_columns)
            bottom_margin = min(0.5, 0.14 + 0.026 * max(0, legend_rows - 1))
            figure_height = max(7.5, 6.7 + 0.22 * legend_rows)
            fig, axes = plt.subplots(
                1,
                len(metric_panels),
                figsize=(13.2, figure_height),
                sharex=True,
                sharey=True,
            )
            palette = plt.get_cmap("tab20" if n_classes <= 20 else "turbo", n_classes)
            for panel_index, (metric_name, metric_label) in enumerate(metric_panels):
                ax = axes[panel_index]
                ax.set_axisbelow(True)
                ax.grid(axis="y", color="#d8dce2", linewidth=0.7, alpha=0.8)
                ax.grid(axis="x", color="#e8eaee", linewidth=0.5, alpha=0.6)
                ax.spines["top"].set_visible(False)
                ax.spines["right"].set_visible(False)
                ax.set_yscale("logit")
                ax.set_ylim(metric_floor, metric_ceiling)
                ax.yaxis.set_major_locator(FixedLocator(metric_ticks))
                ax.yaxis.set_major_formatter(
                    FuncFormatter(lambda value, _: f"{100 * value:g}%")
                )
                ax.minorticks_off()
                for class_index, class_label in enumerate(class_labels):
                    values = [
                        min(
                            metric_ceiling,
                            max(
                                metric_floor,
                                metric_by_epoch_class.get(
                                    (metric_name, epoch, class_label),
                                    0.0,
                                ),
                            ),
                        )
                        for epoch in epochs
                    ]
                    ax.plot(
                        epochs,
                        values,
                        marker="o",
                        markersize=4.1,
                        linewidth=1.65,
                        label=class_label.replace("_", " "),
                        color=palette(class_index),
                    )
                if best_epoch in macro_f1_by_epoch:
                    ax.axvline(
                        best_epoch,
                        color="#222222",
                        linestyle=":",
                        linewidth=1.1,
                        label="Best checkpoint" if panel_index == 0 else "_nolegend_",
                        zorder=5,
                    )
                ax.set_xlim(min(epochs) - 0.65, max(epochs) + 0.65)
                ax.set_xlabel("Epoch")
                ax.set_title(metric_label, pad=10, weight="semibold")
            if len(epochs) <= 12:
                axes[-1].set_xticks(epochs)
            else:
                axes[-1].xaxis.set_major_locator(MaxNLocator(integer=True, nbins=12))
            axes[0].set_ylabel("Per-class metric (logit scale)")
            fig.suptitle(
                "Per-class classification performance across training epochs",
                y=0.985,
                fontsize=14,
                weight="semibold",
            )
            handles, labels = axes[0].get_legend_handles_labels()
            fig.legend(
                handles,
                labels,
                loc="lower center",
                bbox_to_anchor=(0.5, 0.015),
                ncol=legend_columns,
                frameon=False,
                fontsize=8,
                columnspacing=2.0,
                handlelength=2.4,
            )
            fig.subplots_adjust(
                left=0.085,
                right=0.985,
                top=0.84,
                bottom=bottom_margin,
                wspace=0.15,
            )
            try:
                fig.savefig(png_path, dpi=300, bbox_inches="tight", facecolor="white")
                png_written = True
            except Exception as e:
                print(f"WARNING: could not write per-class metrics PNG: {e}", flush=True)
            try:
                fig.savefig(pdf_path, bbox_inches="tight", facecolor="white")
                pdf_written = True
            except Exception as e:
                print(f"WARNING: could not write per-class metrics PDF: {e}", flush=True)
            try:
                fig.savefig(svg_path, bbox_inches="tight", facecolor="white")
                svg_written = True
            except Exception as e:
                print(f"WARNING: could not write per-class metrics SVG: {e}", flush=True)
        except Exception as e:
            print(f"WARNING: could not plot per-class metrics: {e}", flush=True)
        finally:
            if plt is not None and fig is not None:
                plt.close(fig)
    return {
        "csv": csv_path if csv_written else None,
        "png": png_path if png_written else None,
        "pdf": pdf_path if pdf_written else None,
        "svg": svg_path if svg_written else None,
    }


def fit_temperature_scaling(val_logits: torch.Tensor, val_labels: torch.Tensor) -> Tuple[float, dict]:
    if val_logits is None or val_labels is None:
        return 1.0, {"method": "none", "reason": "no_validation_data"}
    if val_logits.ndim != 2:
        return 1.0, {"method": "none", "reason": "unexpected_logits_shape"}
    n, c = val_logits.shape
    if n < 2 or c < 2:
        return 1.0, {"method": "none", "reason": "insufficient_samples_or_classes", "n": int(n), "c": int(c)}
    device = torch.device("cpu")
    logits = val_logits.to(device=device, dtype=torch.float32)
    labels = val_labels.to(device=device, dtype=torch.long)
    scaler = TemperatureScaler(init_temperature=1.0).to(device)
    pre_nll = nll_from_logits(logits, labels)
    pre_ece = ece_from_logits(logits, labels)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.LBFGS(scaler.parameters(), lr=0.5, max_iter=50, line_search_fn="strong_wolfe")
    def _closure():
        optimizer.zero_grad(set_to_none=True)
        loss = criterion(scaler(logits), labels)
        loss.backward()
        return loss
    optimizer.step(_closure)
    with torch.no_grad():
        t = float(scaler.temperature().clamp(min=1e-6).item())
        calibrated_logits = logits / t
        post_nll = nll_from_logits(calibrated_logits, labels)
        post_ece = ece_from_logits(calibrated_logits, labels)
    return t, {"method": "temperature_scaling", "temperature": t, "fitted_on": "validation_split", "n_val": int(n), "pre": {"nll": pre_nll, "ece": pre_ece}, "post": {"nll": post_nll, "ece": post_ece}}
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--settings", required=True, help="Path to modeltrainsettings.json")
    ap.add_argument("--output", required=True, help="Path to write model artifact, e.g. model.pt")
    ap.add_argument("--allow-azure-download", action="store_true", help="Attempt Azure download for items missing local_path.")
    ap.add_argument("--cache-dir", default=None, help="Optional cache dir for Azure downloads if local_path missing.")
    ap.add_argument("--no-activation-hooks", action="store_true", help="Disable layer-wise NaN/Inf activation hooks if too slow/noisy.")
    ap.add_argument("--no-freeze-batchnorm", action="store_true", help="Override config and do not freeze BatchNorm layers.")
    args = ap.parse_args()
    settings_path = os.path.abspath(args.settings)
    out_path = os.path.abspath(args.output)
    out_dir = os.path.dirname(out_path)
    os.makedirs(out_dir, exist_ok=True)
    debug_dir = os.path.join(out_dir, "debug_nonfinite")
    os.makedirs(debug_dir, exist_ok=True)
    print(f"Loading settings: {settings_path}", flush=True)
    print(f"Non-finite debug output directory: {debug_dir}", flush=True)
    with open(settings_path, "r", encoding="utf-8") as f:
        settings = json.load(f)
    cfg = parse_train_config(settings)
    augmentation_settings = settings.get("augmentation", {})
    if not isinstance(augmentation_settings, dict):
        raise ValueError("settings['augmentation'] must be an object.")
    augmentation = AugmentationConfig(**augmentation_settings)
    if args.no_freeze_batchnorm:
        cfg.freeze_batchnorm = False
    seed_everything(cfg.seed)
    files = settings.get("files", []) or []
    if not files:
        raise RuntimeError("settings['files'] is empty - nothing to train on.")
    class_labels = sorted({(x.get("class_label") or "UNKNOWN") for x in files})
    class_to_idx = {c: i for i, c in enumerate(class_labels)}
    idx_to_class = {i: c for c, i in class_to_idx.items()}
    items: List[Tuple[str, int]] = []
    items_by_root: dict[str, list[TrainingItem]] = defaultdict(list)
    source_filenames_by_root: dict[str, list[str]] = defaultdict(list)
    missing_local: List[dict] = []
    cache_dir = os.path.abspath(args.cache_dir or os.path.join(out_dir, "cache_images"))
    for entry in files:
        c = entry.get("class_label") or "UNKNOWN"
        y = class_to_idx.get(c, class_to_idx["UNKNOWN"] if "UNKNOWN" in class_to_idx else 0)
        root = root_for_file_entry(entry)
        lp = entry.get("local_path")
        source_filename = os.path.basename(
            str(entry.get("blob_path") or lp or "").replace("\\", "/")
        )
        if lp and os.path.exists(lp):
            item = (lp, y)
            items.append(item)
            items_by_root[root].append(item)
            source_filenames_by_root[root].append(source_filename)
            continue
        if args.allow_azure_download:
            bp = entry.get("blob_path")
            if not bp:
                missing_local.append(entry)
                continue
            base = os.path.basename(bp)
            pathhash = hashlib.sha256(bp.encode("utf-8")).hexdigest()[:12]
            dest = os.path.join(cache_dir, f"{pathhash}_{base}")
            if not os.path.exists(dest):
                ok = try_download_from_azure(settings, bp, dest, log=lambda s: print(s, flush=True))
                if not ok:
                    missing_local.append(entry)
                    continue
            entry["local_path"] = dest
            item = (dest, y)
            items.append(item)
            items_by_root[root].append(item)
            source_filenames_by_root[root].append(source_filename)
        else:
            missing_local.append(entry)
    if missing_local:
        raise RuntimeError(f"{len(missing_local)} items have no usable local_path. Rebuild the manifest with caching enabled or re-run with --allow-azure-download.")
    print(f"Discovered {len(items)} local images across {len(class_labels)} classes.", flush=True)
    dataset_selection = settings.get("dataset_selection", {}) or {}
    validation_root = dataset_selection.get("validation_root")
    training_roots = dataset_selection.get("selected_roots") or list(items_by_root)
    train_items, val_items = split_training_validation_items(
        items, items_by_root, training_roots, validation_root, cfg.val_fraction, cfg.seed,
        class_labels=class_labels,
        source_filenames_by_root=source_filenames_by_root,
    )
    if validation_root:
        print(
            f"Split: train={len(train_items)} from {training_roots}; "
            f"validation={len(val_items)} from {validation_root}.",
            flush=True,
        )
    else:
        print(f"Split: train={len(train_items)} val={len(val_items)} (val_fraction={cfg.val_fraction})", flush=True)
    print(
        f"Training config: arch={cfg.arch} pretrained={cfg.pretrained} lr={cfg.learning_rate} "
        f"optimizer={cfg.optimizer} weight_decay={cfg.weight_decay} "
        f"full_epochs={cfg.epochs} freeze_batchnorm={cfg.freeze_batchnorm}",
        flush=True,
    )
    tfm = build_transforms(cfg)
    train_ds, augmentation_report = build_training_dataset(train_items, tfm, cfg, augmentation, class_labels)
    val_ds = ImageListDataset(val_items, transform=tfm, return_path=True) if val_items else None
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}", flush=True)
    train_loader = DataLoader(
        train_ds,
        batch_size=cfg.batch_size,
        shuffle=True,
        num_workers=cfg.num_workers,
        pin_memory=(device.type == "cuda"),
        persistent_workers=cfg.num_workers > 0,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=cfg.batch_size,
        shuffle=False,
        num_workers=cfg.num_workers,
        pin_memory=(device.type == "cuda"),
        persistent_workers=cfg.num_workers > 0,
    ) if val_ds is not None else None
    if len(class_labels) < 2:
        raise RuntimeError(f"Need at least 2 classes for multiclass training, found {len(class_labels)}: {class_labels}")
    model = build_model(cfg, num_classes=len(class_labels)).to(device)
    apply_batchnorm_freeze(model, cfg.freeze_batchnorm)
    if cfg.freeze_batchnorm:
        print("BatchNorm layers frozen/eval during training. Use --no-freeze-batchnorm to disable.", flush=True)
    optimizer = build_optimizer(cfg, model)
    debug_context = {"debug_dir": debug_dir}
    hook_handles = []
    if not args.no_activation_hooks:
        hook_handles = register_nonfinite_activation_hooks(model, debug_context)
        print(f"Registered {len(hook_handles)} non-finite activation hooks.", flush=True)

    def _norm_out_path(p: str) -> str:
        if not p or str(p).lower() in ("none", "null", "false", "off"):
            return ""
        p = str(p)
        return p if os.path.isabs(p) else os.path.join(out_dir, p)

    best_val_acc = -1.0
    best_state = None
    history = []
    curve_history = []
    per_class_history = []
    per_class_metrics_history_csv = _norm_out_path(
        getattr(cfg, "per_class_metrics_history_csv", "per_class_metrics_history.csv")
    )
    monitor = (cfg.early_stopping_monitor or "val_macro_f1").lower()
    mode = (cfg.early_stopping_mode or "").lower()
    if mode not in ("min", "max"):
        mode = "min" if "loss" in monitor else "max"
    best_checkpoint_monitor = monitor if val_loader is not None else "train_loss"
    best_checkpoint_mode = mode if val_loader is not None else "min"
    best_metric = float("inf") if best_checkpoint_mode == "min" else -float("inf")
    best_metric_epoch = None
    no_improve = 0
    stopped_epoch = None
    try:
        for epoch in range(1, cfg.epochs + 1):
            def record_curve_progress(step: int, total_steps: int, train_loss: float, train_acc: float) -> None:
                progress = step / total_steps
                curve_history.append({
                    "epoch": epoch,
                    "epoch_progress": progress,
                    "train_loss": train_loss,
                    "train_acc": train_acc,
                    "val_loss": float("nan"),
                    "val_acc": float("nan"),
                    "val_macro_precision": float("nan"),
                    "val_macro_recall": float("nan"),
                    "val_macro_f1": float("nan"),
                })

            tr_loss, tr_acc = train_one_epoch(
                model, train_loader, device, optimizer, epoch, cfg.epochs,
                debug_dir, debug_context, cfg.freeze_batchnorm,
                progress_callback=record_curve_progress,
            )
            if val_loader is not None:
                val_loss, val_metrics = evaluate(
                    model, val_loader, device, debug_dir=debug_dir,
                    class_labels=class_labels, return_metrics=True,
                )
            else:
                val_loss = float("nan")
                val_metrics = {
                    "accuracy": float("nan"),
                    "macro_precision": float("nan"),
                    "macro_recall": float("nan"),
                    "macro_f1": float("nan"),
                    "per_class": [],
                }
            if not curve_history or curve_history[-1]["epoch"] != epoch:
                raise RuntimeError(f"No training-curve checkpoints were recorded for epoch {epoch}.")
            curve_history[-1].update({
                "val_loss": val_loss,
                "val_acc": val_metrics["accuracy"],
                "val_macro_precision": val_metrics["macro_precision"],
                "val_macro_recall": val_metrics["macro_recall"],
                "val_macro_f1": val_metrics["macro_f1"],
            })
            val_acc = val_metrics["accuracy"]
            val_macro_f1 = val_metrics["macro_f1"]
            print(
                f"[epoch {epoch}/{cfg.epochs}] train_loss={tr_loss:.4f} train_acc={tr_acc:.4f} "
                f"val_loss={val_loss:.4f} val_acc={val_acc:.4f} val_macro_f1={val_macro_f1:.4f}",
                flush=True,
            )
            epoch_class_metrics = val_metrics.get("per_class", [])
            if epoch_class_metrics:
                print(f"  Validation metrics by class (epoch {epoch}):", flush=True)
                for class_metrics in epoch_class_metrics:
                    print(
                        f"    {class_metrics['class_label']}: "
                        f"precision={class_metrics['precision']:.3f} "
                        f"recall={class_metrics['recall']:.3f} "
                        f"F1={class_metrics['f1']:.3f} "
                        f"support={class_metrics['support']}",
                        flush=True,
                    )
                per_class_history.extend(
                    {"epoch": epoch, **class_metrics}
                    for class_metrics in epoch_class_metrics
                )
                saved_history_path = save_per_class_metrics_history_csv(
                    per_class_history,
                    per_class_metrics_history_csv,
                )
                if saved_history_path:
                    print(
                        f"Saved per-class metrics history through epoch {epoch}: "
                        f"{saved_history_path}",
                        flush=True,
                    )
            history.append({
                "epoch": epoch,
                "train_loss": tr_loss,
                "train_acc": tr_acc,
                "val_loss": val_loss,
                "val_acc": val_acc,
                "val_macro_precision": val_metrics["macro_precision"],
                "val_macro_recall": val_metrics["macro_recall"],
                "val_macro_f1": val_macro_f1,
            })
            if val_loader is not None and val_acc == val_acc and val_acc > best_val_acc:
                best_val_acc = val_acc
            if val_loader is None:
                metric = tr_loss
            elif monitor == "val_loss":
                metric = val_loss
            elif monitor == "val_acc":
                metric = val_acc
            elif monitor == "val_macro_f1":
                metric = val_macro_f1
            elif monitor == "train_loss":
                metric = tr_loss
            else:
                metric = val_loss if val_loader is not None else tr_loss
            if not math.isfinite(float(metric)):
                if val_loader is not None:
                    raise RuntimeError(
                        f"Cannot select the best checkpoint: {monitor} is non-finite at epoch {epoch}."
                    )
                metric = tr_loss
            improved = (
                metric < (best_metric - cfg.early_stopping_min_delta)
                if best_checkpoint_mode == "min"
                else metric > (best_metric + cfg.early_stopping_min_delta)
            )
            if improved or best_state is None:
                best_metric = float(metric)
                best_metric_epoch = epoch
                best_state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
                no_improve = 0
                print(
                    f"  -> new best by {best_checkpoint_monitor} ({best_checkpoint_mode}) "
                    f"= {best_metric:.6f} at epoch {epoch}",
                    flush=True,
                )
            else:
                no_improve += 1
            if (
                cfg.early_stopping_enabled
                and val_loader is not None
                and epoch >= cfg.early_stopping_warmup_epochs
                and no_improve >= cfg.early_stopping_patience
            ):
                stopped_epoch = epoch
                print(f"Early stopping: no improvement in {monitor} for {no_improve} epoch(s) (patience={cfg.early_stopping_patience}, min_delta={cfg.early_stopping_min_delta}). Best epoch was {best_metric_epoch} with {monitor}={best_metric:.6f}.", flush=True)
                break
    finally:
        for h in hook_handles:
            try:
                h.remove()
            except Exception:
                pass
    csv_path = _norm_out_path(getattr(cfg, "curve_csv", "training_curve.csv"))
    if csv_path:
        try:
            with open(csv_path, "w", newline="", encoding="utf-8") as f:
                w = _csv.DictWriter(
                    f,
                    fieldnames=[
                        "epoch", "epoch_progress", "train_loss", "train_acc", "val_loss", "val_acc",
                        "val_macro_precision", "val_macro_recall", "val_macro_f1",
                    ],
                )
                w.writeheader()
                for row in curve_history:
                    w.writerow(row)
            print(f"Saved training curve CSV: {csv_path}", flush=True)
        except Exception as e:
            print(f"WARNING: could not write curve CSV: {e}", flush=True)
    png_path = _norm_out_path(getattr(cfg, "curve_png", "training_curve.png"))
    curve_pdf_path = ""
    curve_pdf_written = False
    if png_path:
        plt = None
        fig = None
        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
            from matplotlib.ticker import MaxNLocator

            epochs_x = [row["epoch"] - 1 + row["epoch_progress"] for row in curve_history]
            val_rows = [row for row in curve_history if row["epoch_progress"] == 1.0]
            val_epochs_x = [row["epoch"] for row in val_rows]
            train_epochs = [row["epoch"] for row in curve_history]
            trained_epochs = max(train_epochs, default=1)
            palette = {
                "blue": "#0072B2",
                "vermillion": "#D55E00",
                "green": "#009E73",
                "orange": "#E69F00",
                "purple": "#CC79A7",
                "sky": "#56B4E9",
            }
            plot_style = {
                "font.family": "DejaVu Sans",
                "font.size": 9.5,
                "axes.titlesize": 11,
                "axes.labelsize": 9.5,
                "legend.fontsize": 8.5,
                "xtick.labelsize": 8.5,
                "ytick.labelsize": 8.5,
                "axes.spines.top": False,
                "axes.spines.right": False,
                "axes.edgecolor": "#AEB7C2",
                "axes.linewidth": 0.8,
                "savefig.facecolor": "white",
            }
            with plt.rc_context(plot_style):
                fig, (loss_ax, score_ax, pr_ax) = plt.subplots(
                    3,
                    1,
                    figsize=(10, 10),
                    sharex=True,
                    gridspec_kw={"height_ratios": [1.0, 1.15, 0.9]},
                )

                def plot_series(axis, x_values, values, label, color, linestyle="-", marker="o"):
                    points = [
                        (x_value, float(value))
                        for x_value, value in zip(x_values, values)
                        if math.isfinite(float(value))
                    ]
                    if points:
                        axis.plot(
                            [point[0] for point in points],
                            [point[1] for point in points],
                            label=label,
                            color=color,
                            linestyle=linestyle,
                            marker=marker,
                            markersize=3.5,
                            linewidth=1.8,
                        )

                plot_series(
                    loss_ax, epochs_x, [row["train_loss"] for row in curve_history],
                    "Training", palette["blue"],
                )
                plot_series(
                    loss_ax, val_epochs_x, [row["val_loss"] for row in val_rows],
                    "Validation", palette["vermillion"], linestyle="--", marker="s",
                )
                loss_ax.set_ylabel("Cross-entropy loss")
                loss_ax.legend(loc="best", frameon=False, ncol=2)

                plot_series(
                    score_ax, epochs_x, [row["train_acc"] for row in curve_history],
                    "Training accuracy", palette["blue"],
                )
                plot_series(
                    score_ax, val_epochs_x, [row["val_acc"] for row in val_rows],
                    "Validation accuracy", palette["vermillion"], linestyle="--", marker="s",
                )
                plot_series(
                    score_ax, val_epochs_x, [row["val_macro_f1"] for row in val_rows],
                    "Validation macro F1", palette["green"], linestyle="-.", marker="D",
                )
                score_ax.set_ylabel("Score")
                score_ax.set_ylim(0.0, 1.05)
                score_ax.legend(loc="best", frameon=False, ncol=3)

                plot_series(
                    pr_ax, val_epochs_x, [row["val_macro_precision"] for row in val_rows],
                    "Macro precision", palette["orange"], marker="^",
                )
                plot_series(
                    pr_ax, val_epochs_x, [row["val_macro_recall"] for row in val_rows],
                    "Macro recall", palette["purple"], linestyle="--", marker="v",
                )
                pr_ax.set_ylabel("Score")
                pr_ax.set_ylim(0.0, 1.05)
                pr_ax.legend(loc="best", frameon=False, ncol=2)

                best_label = (
                    f"best {best_checkpoint_monitor}: {best_metric:.3f} (epoch {best_metric_epoch})"
                    if best_metric_epoch else ""
                )
                fig.suptitle(
                    "Training and validation curves" + (f" - {best_label}" if best_label else ""),
                    x=0.09,
                    y=0.99,
                    ha="left",
                    fontweight="bold",
                    fontsize=13,
                )
                fig.text(
                    0.09,
                    0.955,
                    "Training metrics are cumulative checkpoints within each epoch; validation metrics are measured once per epoch.",
                    ha="left",
                    fontsize=8.5,
                    color="#555555",
                )
                for axis in (loss_ax, score_ax, pr_ax):
                    axis.set_axisbelow(True)
                    axis.grid(axis="y", color="#D9DEE7", linewidth=0.7)
                    if best_metric_epoch is not None:
                        axis.axvline(
                            best_metric_epoch,
                            color="#555555",
                            linestyle=":",
                            linewidth=1.0,
                            alpha=0.75,
                            zorder=0,
                        )
                pr_ax.set_xlabel("Epoch")
                pr_ax.set_xlim(0.0, max(1.0, float(trained_epochs)))
                pr_ax.xaxis.set_major_locator(MaxNLocator(integer=True, nbins=min(12, trained_epochs + 1)))
                fig.tight_layout(rect=(0.06, 0.02, 0.99, 0.93), h_pad=1.15)

                try:
                    fig.savefig(png_path, dpi=300, bbox_inches="tight", facecolor="white")
                    print(f"Saved training curve PNG: {png_path}", flush=True)
                except Exception as e:
                    print(f"WARNING: could not write curve PNG: {e}", flush=True)
                curve_pdf_path = os.path.splitext(png_path)[0] + ".pdf"
                try:
                    fig.savefig(curve_pdf_path, bbox_inches="tight", facecolor="white")
                    curve_pdf_written = True
                    print(f"Saved training curve PDF: {curve_pdf_path}", flush=True)
                except Exception as e:
                    print(f"WARNING: could not write curve PDF: {e}", flush=True)
        except Exception as e:
            print(f"WARNING: could not plot training curves: {e}", flush=True)
        finally:
            if plt is not None and fig is not None:
                plt.close(fig)
    calibration_info = {"method": "none", "reason": "no_validation_split"}
    confusion_matrix_info = {"csv": None, "png": None}
    per_class_metrics_info = {"csv": None, "png": None, "pdf": None, "svg": None}
    final_validation_metrics = None
    if val_loader is not None and best_state is not None and len(val_items) > 0:
        best_model = build_model(cfg, num_classes=len(class_labels)).to(device)
        best_model.load_state_dict(best_state)
        if cfg.freeze_batchnorm:
            apply_batchnorm_freeze(best_model, True)
        val_logits, val_labels = collect_logits_labels(best_model, val_loader, device, debug_dir=debug_dir)
        _temperature, calibration_info = fit_temperature_scaling(val_logits, val_labels)
        if calibration_info.get("method") == "temperature_scaling":
            print(f"Calibration: fitted temperature={calibration_info.get('temperature'):.6f} (pre_nll={calibration_info.get('pre', {}).get('nll'):.4f} -> post_nll={calibration_info.get('post', {}).get('nll'):.4f}, pre_ece={calibration_info.get('pre', {}).get('ece'):.4f} -> post_ece={calibration_info.get('post', {}).get('ece'):.4f})", flush=True)
        else:
            print(f"Calibration skipped: {calibration_info}", flush=True)
        if val_logits is not None and val_labels is not None:
            val_preds = val_logits.argmax(dim=1).detach().cpu().tolist()
            val_true = val_labels.detach().cpu().tolist()
            final_validation_metrics = calculate_classification_metrics(val_true, val_preds, class_labels)
            cm = confusion_matrix(val_true, val_preds, labels=list(range(len(class_labels))))
            cm_csv = _norm_out_path(getattr(cfg, "confusion_matrix_csv", "confusion_matrix.csv"))
            cm_png = _norm_out_path(getattr(cfg, "confusion_matrix_png", "confusion_matrix.png"))
            confusion_matrix_info = save_confusion_matrix_artifacts(cm, class_labels, cm_csv, cm_png)
            class_metrics_csv = _norm_out_path(getattr(cfg, "per_class_metrics_csv", "per_class_metrics.csv"))
            class_metrics_png = _norm_out_path(getattr(cfg, "per_class_metrics_png", "per_class_metrics.png"))
            per_class_metrics_info = save_per_class_metrics_artifacts(
                final_validation_metrics,
                class_metrics_csv,
                class_metrics_png,
                history=per_class_history,
                best_epoch=best_metric_epoch,
            )
            if per_class_metrics_info["png"]:
                print(
                    f"Saved per-class metrics chart: {per_class_metrics_info['png']}",
                    flush=True,
                )
            if per_class_metrics_info["pdf"]:
                print(
                    f"Saved per-class metrics chart PDF: {per_class_metrics_info['pdf']}",
                    flush=True,
                )
            if per_class_metrics_info["svg"]:
                print(
                    f"Saved per-class metrics chart SVG: {per_class_metrics_info['svg']}",
                    flush=True,
                )
    per_class_metrics_info["history_csv"] = (
        per_class_metrics_history_csv
        if per_class_metrics_history_csv and os.path.exists(per_class_metrics_history_csv)
        else None
    )
    if best_state is None:
        best_state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    settings_hash = sha256_file(settings_path)
    artifact = {
        "model_state_dict": best_state,
        "arch": cfg.arch,
        "pretrained": cfg.pretrained,
        "class_to_idx": class_to_idx,
        "idx_to_class": idx_to_class,
        "image_size": list(cfg.image_size),
        "normalisation": cfg.normalisation,
        "trained_utc": utc_now_iso(),
        "training_run_id": settings.get("training_run_id"),
        "dataset_fingerprints": settings.get("dataset_fingerprints"),
        "settings_sha256": settings_hash,
        "history": history,
        "curve_history": curve_history,
        "per_class_metrics_history": per_class_history,
        "early_stopping": {"enabled": cfg.early_stopping_enabled, "monitor": monitor, "mode": mode, "patience": cfg.early_stopping_patience, "min_delta": cfg.early_stopping_min_delta, "warmup_epochs": cfg.early_stopping_warmup_epochs, "best_epoch": best_metric_epoch, "best_metric": best_metric, "stopped_epoch": stopped_epoch, "best_checkpoint_monitor": best_checkpoint_monitor, "best_checkpoint_mode": best_checkpoint_mode},
        "training_curve": {
            "csv": csv_path or None,
            "png": png_path or None,
            "pdf": curve_pdf_path if curve_pdf_written else None,
            "checkpoint_fractions": list(CURVE_CHECKPOINT_FRACTIONS),
        },
        "confusion_matrix": confusion_matrix_info,
        "per_class_metrics": per_class_metrics_info,
        "validation_metrics": final_validation_metrics,
        "dataset_split": {
            "mode": "external_library" if validation_root else "stratified_split",
            "training_libraries": training_roots,
            "validation_library": validation_root,
            "training_images": len(train_items),
            "validation_images": len(val_items),
        },
        "debugging": {"debug_nonfinite_dir": debug_dir, "freeze_batchnorm": cfg.freeze_batchnorm, "activation_hooks_enabled": not args.no_activation_hooks},
        "calibration": calibration_info,
    }
    torch.save(artifact, out_path)
    print(f"Saved model artifact: {out_path}", flush=True)
    report_path = os.path.join(out_dir, "training_report.json")
    report = {
        "trained_utc": artifact["trained_utc"],
        "training_run_id": artifact["training_run_id"],
        "arch": artifact["arch"],
        "pretrained": artifact["pretrained"],
        "num_classes": len(class_labels),
        "classes": class_labels,
        "image_size": artifact["image_size"],
        "normalisation": artifact["normalisation"],
        "epochs": cfg.epochs,
        "epochs_completed": len(history),
        "batch_size": cfg.batch_size,
        "curve_checkpoint_fractions": list(CURVE_CHECKPOINT_FRACTIONS),
        "training_images": len(train_items),
        "validation_images": len(val_items),
        "learning_rate": cfg.learning_rate,
        "optimizer": "adamw" if cfg.optimizer in ("adam", "adamw") else cfg.optimizer,
        "weight_decay": cfg.weight_decay,
        "num_workers": cfg.num_workers,
        "val_fraction": cfg.val_fraction,
        "validation_mode": artifact["dataset_split"]["mode"],
        "training_libraries": training_roots,
        "validation_library": validation_root,
        "seed": cfg.seed,
        "freeze_batchnorm": cfg.freeze_batchnorm,
        "best_val_acc": best_val_acc,
        "settings_path": settings_path,
        "settings_sha256": settings_hash,
        "model_path": out_path,
        "debug_nonfinite_dir": debug_dir,
        "calibration": calibration_info,
        "early_stopping": artifact["early_stopping"],
        "training_curve": artifact["training_curve"],
        "confusion_matrix": confusion_matrix_info,
        "per_class_metrics": per_class_metrics_info,
        "per_class_metrics_history_csv": per_class_metrics_info["history_csv"],
        "validation_metrics": final_validation_metrics,
        "inference_note": {"multiclass_probabilities": "probs = softmax(logits / temperature)", "temperature": calibration_info.get("temperature", 1.0)},
    }
    if augmentation_report is not None:
        report["augmentation"] = augmentation_report
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    settings["training_report"] = report
    with open(settings_path, "w", encoding="utf-8") as f:
        json.dump(settings, f, indent=2)
    print("Updated modeltrainsettings.json with training_report", flush=True)
if __name__ == "__main__":
    main()

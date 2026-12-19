"""Shared training, evaluation, hardware-logging, and LR scheduling utilities."""

from __future__ import annotations

import math
import os
import platform
import random
import sys
from contextlib import nullcontext
from typing import Dict, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def get_amp_context(device: torch.device, use_amp: bool):
    if use_amp and device.type == "cuda":
        return torch.amp.autocast(device_type="cuda", dtype=torch.float16)
    return nullcontext()


def make_grad_scaler(device: torch.device, use_amp: bool):
    enabled = bool(use_amp and device.type == "cuda")
    if hasattr(torch, "amp") and hasattr(torch.amp, "GradScaler"):
        return torch.amp.GradScaler("cuda", enabled=enabled)
    return torch.cuda.amp.GradScaler(enabled=enabled)


def cosine_lr_with_warmup(
    step: int,
    total_steps: int,
    warmup_steps: int,
    max_lr: float,
    min_lr: float,
) -> float:
    if total_steps <= 0:
        return max_lr
    if warmup_steps > 0 and step < warmup_steps:
        return max_lr * float(step + 1) / float(warmup_steps)
    if step >= total_steps:
        return min_lr
    progress = float(step - warmup_steps) / float(max(total_steps - warmup_steps, 1))
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return min_lr + (max_lr - min_lr) * cosine


def collect_hardware_info() -> Dict:
    info = {
        "python_version": sys.version.split()[0],
        "platform": platform.platform(),
        "processor": platform.processor(),
        "cpu_count": os.cpu_count(),
        "torch_version": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
    }
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        info["gpu_name"] = props.name
        info["gpu_vram_gb"] = round(props.total_memory / (1024**3), 2)
        info["cuda_version"] = torch.version.cuda
    else:
        info["gpu_name"] = "CPU only"
        info["gpu_vram_gb"] = 0.0
        info["cuda_version"] = None

    for pkg in ("transformers", "datasets"):
        try:
            mod = __import__(pkg)
            info[f"{pkg}_version"] = getattr(mod, "__version__", "unknown")
        except ImportError:
            info[f"{pkg}_version"] = None
    return info


@torch.no_grad()
def evaluate_causal_lm(
    model: torch.nn.Module,
    val_loader: DataLoader,
    device: torch.device,
    use_amp: bool = True,
) -> Tuple[float, float, int]:
    """Evaluate exact token-averaged cross-entropy loss and perplexity on val_loader."""
    was_training = model.training
    model.eval()
    total_nll = 0.0
    total_tokens = 0

    for x, y in val_loader:
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        with get_amp_context(device, use_amp):
            out = model(x)
            logits = out.logits if hasattr(out, "logits") else out[0]
            loss_sum = F.cross_entropy(
                logits.reshape(-1, logits.size(-1)).float(),
                y.reshape(-1),
                reduction="sum",
            )
        total_nll += float(loss_sum.item())
        total_tokens += int(y.numel())

    if was_training:
        model.train()

    avg_loss = total_nll / max(total_tokens, 1)
    ppl = math.exp(min(avg_loss, 50.0))
    return avg_loss, ppl, total_tokens

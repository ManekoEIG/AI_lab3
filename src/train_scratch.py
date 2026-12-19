"""Training script for from-scratch MiniGPT + high-LR instability diagnostic."""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Dict, List

import torch
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from .config import (
    DataConfig,
    EvalConfig,
    ModelConfig,
    TrainScratchConfig,
    config_to_dict,
    get_project_paths,
)
from .data import load_bpe_tokenizer, prepare_data
from .generate import generate_text
from .model import MiniGPT
from .utils import (
    collect_hardware_info,
    cosine_lr_with_warmup,
    evaluate_causal_lm,
    get_amp_context,
    get_device,
    make_grad_scaler,
    set_seed,
)


def run_lr_instability_diagnostic(
    model_cfg: ModelConfig,
    train_loader: DataLoader,
    device: torch.device,
    unstable_lr: float = 1e-2,
    stable_lr: float = 6e-4,
    num_steps: int = 200,
    use_amp: bool = True,
    seed: int = 42,
) -> Dict:
    """Short diagnostic experiment illustrating training instability at too-high LR."""
    results: Dict[str, List[Dict]] = {}
    for label, lr, grad_clip, warmup in [
        ("unstable_high_lr", unstable_lr, None, 0),
        ("stable_baseline", stable_lr, 1.0, max(num_steps // 10, 1)),
    ]:
        set_seed(seed)
        model = MiniGPT(model_cfg).to(device)
        optimizer = model.configure_optimizer(lr=lr, weight_decay=0.05)
        scaler = make_grad_scaler(device, use_amp)
        model.train()

        trace: List[Dict] = []
        loader_iter = iter(train_loader)
        for step in range(num_steps):
            try:
                x, y = next(loader_iter)
            except StopIteration:
                loader_iter = iter(train_loader)
                x, y = next(loader_iter)

            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)

            cur_lr = (
                cosine_lr_with_warmup(step, num_steps, warmup, lr, lr * 0.1)
                if warmup > 0
                else lr
            )
            for pg in optimizer.param_groups:
                pg["lr"] = cur_lr

            optimizer.zero_grad(set_to_none=True)
            with get_amp_context(device, use_amp):
                _, loss = model(x, y)

            loss_val = float(loss.item())
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)

            if grad_clip is not None:
                grad_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip).item())
            else:
                total_norm_sq = 0.0
                for p in model.parameters():
                    if p.grad is not None:
                        param_norm = p.grad.data.float().norm(2).item()
                        total_norm_sq += param_norm * param_norm
                grad_norm = math.sqrt(total_norm_sq)

            scaler.step(optimizer)
            scaler.update()

            if (step + 1) % 5 == 0 or step == 0:
                trace.append(
                    {
                        "step": step + 1,
                        "loss": round(loss_val, 4) if math.isfinite(loss_val) else None,
                        "grad_norm": round(grad_norm, 4) if math.isfinite(grad_norm) else None,
                        "lr": cur_lr,
                    }
                )
            if not math.isfinite(loss_val):
                break

        results[label] = trace
        del model, optimizer
        if device.type == "cuda":
            torch.cuda.empty_cache()

    return {
        "unstable_lr": unstable_lr,
        "stable_lr": stable_lr,
        "num_steps": num_steps,
        "traces": results,
    }


def train_scratch_model(
    data_cfg: DataConfig,
    model_cfg: ModelConfig,
    train_cfg: TrainScratchConfig,
    eval_cfg: EvalConfig,
    base_dir: str = "results",
    resume: bool = False,
) -> Dict:
    paths = get_project_paths(base_dir)
    set_seed(train_cfg.seed)
    device = get_device()
    hw_info = collect_hardware_info()

    train_ds, val_ds, data_stats, _ = prepare_data(data_cfg, paths["cache"])
    tokenizer = load_bpe_tokenizer(data_cfg.tokenizer_name)
    model_cfg.vocab_size = int(tokenizer.vocab_size)
    model_cfg.context_len = data_cfg.context_len

    train_loader = DataLoader(
        train_ds,
        batch_size=train_cfg.batch_size,
        shuffle=True,
        drop_last=False,
        pin_memory=(device.type == "cuda"),
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=train_cfg.eval_batch_size,
        shuffle=False,
        drop_last=False,
        pin_memory=(device.type == "cuda"),
    )

    model = MiniGPT(model_cfg).to(device)
    param_summary = model.parameter_summary()
    print(
        f"[scratch] Device: {device} ({hw_info['gpu_name']}) | "
        f"Params: {param_summary['total_trainable']:,} | "
        f"Train blocks: {len(train_ds):,} | Val blocks: {len(val_ds):,}"
    )

    optimizer = model.configure_optimizer(
        lr=train_cfg.lr,
        weight_decay=train_cfg.weight_decay,
        betas=train_cfg.betas,
    )
    scaler = make_grad_scaler(device, train_cfg.use_amp)

    steps_per_epoch = len(train_loader)
    total_steps = steps_per_epoch * train_cfg.epochs
    warmup_steps = int(total_steps * train_cfg.warmup_ratio)

    best_ckpt = paths["checkpoints"] / "scratch_best.pt"
    last_ckpt = paths["checkpoints"] / "scratch_last.pt"

    start_epoch = 1
    global_step = 0
    best_val_loss = float("inf")
    history: List[Dict] = []
    epoch_samples: Dict[str, List[Dict]] = {}
    total_train_time = 0.0

    if resume and last_ckpt.exists():
        ckpt = torch.load(last_ckpt, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model_state_dict"])
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        start_epoch = ckpt["epoch"] + 1
        global_step = ckpt["global_step"]
        best_val_loss = ckpt["best_val_loss"]
        history = ckpt["history"]
        epoch_samples = ckpt.get("epoch_samples", {})
        total_train_time = ckpt.get("total_train_time", 0.0)
        print(f"[scratch] Resumed from epoch {ckpt['epoch']} (best val_loss={best_val_loss:.4f})")

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    # Evaluate untrained baseline (epoch 0) for completeness
    if not history:
        init_val_loss, init_val_ppl, _ = evaluate_causal_lm(
            model, val_loader, device, use_amp=train_cfg.use_amp
        )
        print(f"[scratch] Epoch 0 (untrained) | val_loss={init_val_loss:.4f} | val_ppl={init_val_ppl:.2f}")
    else:
        init_val_loss = None
        init_val_ppl = None

    sample_epochs_set = set(train_cfg.sample_epochs)
    sample_epochs_set.add(1)
    sample_epochs_set.add(max(1, train_cfg.epochs // 2))
    sample_epochs_set.add(train_cfg.epochs)

    for epoch in range(start_epoch, train_cfg.epochs + 1):
        model.train()
        epoch_start = time.perf_counter()
        running_loss = 0.0
        running_tokens = 0
        grad_norms: List[float] = []

        pbar = tqdm(train_loader, desc=f"Scratch Epoch {epoch}/{train_cfg.epochs}", leave=False)
        for x, y in pbar:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)

            cur_lr = cosine_lr_with_warmup(
                global_step, total_steps, warmup_steps, train_cfg.lr, train_cfg.min_lr
            )
            for pg in optimizer.param_groups:
                pg["lr"] = cur_lr

            optimizer.zero_grad(set_to_none=True)
            with get_amp_context(device, train_cfg.use_amp):
                _, loss = model(x, y)

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            grad_norm = float(
                torch.nn.utils.clip_grad_norm_(model.parameters(), train_cfg.grad_clip).item()
            )
            grad_norms.append(grad_norm)
            scaler.step(optimizer)
            scaler.update()

            batch_tokens = int(y.numel())
            running_loss += float(loss.item()) * batch_tokens
            running_tokens += batch_tokens
            global_step += 1
            pbar.set_postfix(loss=f"{loss.item():.3f}", lr=f"{cur_lr:.2e}")

        epoch_time = time.perf_counter() - epoch_start
        total_train_time += epoch_time
        train_loss = running_loss / max(running_tokens, 1)
        train_ppl = math.exp(min(train_loss, 50.0))

        val_loss, val_ppl, val_tokens = evaluate_causal_lm(
            model, val_loader, device, use_amp=train_cfg.use_amp
        )

        record = {
            "epoch": epoch,
            "train_loss": round(train_loss, 4),
            "train_ppl": round(train_ppl, 2),
            "val_loss": round(val_loss, 4),
            "val_ppl": round(val_ppl, 2),
            "lr_end": cur_lr,
            "avg_grad_norm": round(sum(grad_norms) / max(len(grad_norms), 1), 4),
            "epoch_time_sec": round(epoch_time, 2),
            "tokens_per_sec": round(running_tokens / max(epoch_time, 1e-6), 1),
            "val_tokens": val_tokens,
        }
        history.append(record)
        print(
            f"[scratch] Epoch {epoch:02d}/{train_cfg.epochs} | "
            f"train_loss={train_loss:.4f} (ppl={train_ppl:.2f}) | "
            f"val_loss={val_loss:.4f} (ppl={val_ppl:.2f}) | "
            f"time={epoch_time:.1f}s"
        )

        if epoch in sample_epochs_set:
            samples_for_epoch = []
            for prompt in eval_cfg.prompts[:3]:
                out = generate_text(
                    model=model,
                    tokenizer=tokenizer,
                    prompt=prompt,
                    context_len=model_cfg.context_len,
                    max_new_tokens=eval_cfg.max_new_tokens,
                    mode="sample",
                    temperature=0.8,
                    top_p=0.9,
                    seed=42,
                    device=device,
                )
                samples_for_epoch.append(out)
            epoch_samples[str(epoch)] = samples_for_epoch

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(
                {
                    "epoch": epoch,
                    "model_cfg": config_to_dict(model_cfg),
                    "model_state_dict": model.state_dict(),
                    "val_loss": val_loss,
                    "val_ppl": val_ppl,
                },
                best_ckpt,
            )

        torch.save(
            {
                "epoch": epoch,
                "global_step": global_step,
                "best_val_loss": best_val_loss,
                "model_cfg": config_to_dict(model_cfg),
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "history": history,
                "epoch_samples": epoch_samples,
                "total_train_time": total_train_time,
            },
            last_ckpt,
        )

    peak_vram_mb = (
        round(torch.cuda.max_memory_allocated(device) / (1024**2), 1)
        if device.type == "cuda"
        else 0.0
    )

    lr_diag = None
    if train_cfg.run_lr_instability_check:
        print(
            f"[scratch] Running LR instability diagnostic "
            f"(lr={train_cfg.unstable_lr} vs lr={train_cfg.lr}, {train_cfg.unstable_steps} steps)..."
        )
        lr_diag = run_lr_instability_diagnostic(
            model_cfg=model_cfg,
            train_loader=train_loader,
            device=device,
            unstable_lr=train_cfg.unstable_lr,
            stable_lr=train_cfg.lr,
            num_steps=min(train_cfg.unstable_steps, max(len(train_loader), 20)),
            use_amp=train_cfg.use_amp,
            seed=train_cfg.seed,
        )

    best_entry = min(history, key=lambda r: r["val_loss"])
    summary = {
        "hardware": hw_info,
        "data_stats": data_stats,
        "model_config": config_to_dict(model_cfg),
        "train_config": config_to_dict(train_cfg),
        "parameter_summary": param_summary,
        "initial_untrained": {
            "val_loss": round(init_val_loss, 4) if init_val_loss is not None else None,
            "val_ppl": round(init_val_ppl, 2) if init_val_ppl is not None else None,
        },
        "best_epoch": best_entry["epoch"],
        "best_val_loss": best_entry["val_loss"],
        "best_val_ppl": best_entry["val_ppl"],
        "total_train_time_sec": round(total_train_time, 2),
        "peak_vram_mb": peak_vram_mb,
        "history": history,
        "epoch_samples": epoch_samples,
        "lr_instability_diagnostic": lr_diag,
        "best_checkpoint": str(best_ckpt),
    }

    out_path = paths["logs"] / "scratch_results.json"
    out_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[scratch] Saved results to {out_path}")
    return summary

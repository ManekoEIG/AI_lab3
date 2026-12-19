"""Transfer Learning script: fine-tune distilgpt2 on the exact same train/val splits."""

from __future__ import annotations

import json
import math
import time
from typing import Dict, List

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from .config import DataConfig, EvalConfig, TransferConfig, config_to_dict, get_project_paths
from .data import load_bpe_tokenizer, prepare_data
from .generate import generate_text
from .utils import (
    collect_hardware_info,
    cosine_lr_with_warmup,
    evaluate_causal_lm,
    get_amp_context,
    get_device,
    make_grad_scaler,
    set_seed,
)


def train_transfer_model(
    data_cfg: DataConfig,
    transfer_cfg: TransferConfig,
    eval_cfg: EvalConfig,
    base_dir: str = "results",
) -> Dict:
    from transformers import AutoModelForCausalLM

    paths = get_project_paths(base_dir)
    set_seed(transfer_cfg.seed)
    device = get_device()
    hw_info = collect_hardware_info()

    train_ds, val_ds, data_stats, _ = prepare_data(data_cfg, paths["cache"])
    tokenizer = load_bpe_tokenizer(data_cfg.tokenizer_name)

    train_loader = DataLoader(
        train_ds,
        batch_size=transfer_cfg.batch_size,
        shuffle=True,
        drop_last=False,
        pin_memory=(device.type == "cuda"),
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=transfer_cfg.eval_batch_size,
        shuffle=False,
        drop_last=False,
        pin_memory=(device.type == "cuda"),
    )

    print(f"[transfer] Loading pretrained {transfer_cfg.model_name}...")
    model = AutoModelForCausalLM.from_pretrained(transfer_cfg.model_name).to(device)
    total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    # Zero-shot evaluation on the exact same validation blocks BEFORE fine-tuning
    zs_loss, zs_ppl, val_tokens = evaluate_causal_lm(
        model, val_loader, device, use_amp=transfer_cfg.use_amp
    )
    print(
        f"[transfer] Zero-shot {transfer_cfg.model_name} | "
        f"val_loss={zs_loss:.4f} | val_ppl={zs_ppl:.2f} | params={total_params:,}"
    )

    zero_shot_samples = [
        generate_text(
            model=model,
            tokenizer=tokenizer,
            prompt=p,
            context_len=data_cfg.context_len,
            max_new_tokens=eval_cfg.max_new_tokens,
            mode="sample",
            temperature=0.8,
            top_p=0.9,
            seed=42,
            device=device,
        )
        for p in eval_cfg.prompts[:3]
    ]

    # Separate decay / no-decay parameters cleanly
    decay_params, nodecay_params = [], []
    seen = set()
    for name, p in model.named_parameters():
        if not p.requires_grad or id(p) in seen:
            continue
        seen.add(id(p))
        if p.ndim >= 2:
            decay_params.append(p)
        else:
            nodecay_params.append(p)

    optimizer = torch.optim.AdamW(
        [
            {"params": decay_params, "weight_decay": transfer_cfg.weight_decay},
            {"params": nodecay_params, "weight_decay": 0.0},
        ],
        lr=transfer_cfg.lr,
        betas=transfer_cfg.betas,
        eps=1e-8,
    )
    scaler = make_grad_scaler(device, transfer_cfg.use_amp)

    accum = max(1, transfer_cfg.grad_accum_steps)
    opt_steps_per_epoch = math.ceil(len(train_loader) / accum)
    total_opt_steps = opt_steps_per_epoch * transfer_cfg.epochs
    warmup_steps = int(total_opt_steps * transfer_cfg.warmup_ratio)

    best_dir = paths["checkpoints"] / "transfer_best"
    best_val_loss = float("inf")
    history: List[Dict] = []
    global_opt_step = 0
    total_train_time = 0.0

    for epoch in range(1, transfer_cfg.epochs + 1):
        model.train()
        epoch_start = time.perf_counter()
        running_loss = 0.0
        running_tokens = 0
        optimizer.zero_grad(set_to_none=True)

        pbar = tqdm(train_loader, desc=f"Transfer Epoch {epoch}/{transfer_cfg.epochs}", leave=False)
        for step_idx, (x, y) in enumerate(pbar):
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)

            with get_amp_context(device, transfer_cfg.use_amp):
                logits = model(x).logits
                raw_loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1))
                loss = raw_loss / accum

            scaler.scale(loss).backward()

            batch_tokens = int(y.numel())
            running_loss += float(raw_loss.item()) * batch_tokens
            running_tokens += batch_tokens

            is_update_step = ((step_idx + 1) % accum == 0) or ((step_idx + 1) == len(train_loader))
            if is_update_step:
                cur_lr = cosine_lr_with_warmup(
                    global_opt_step,
                    total_opt_steps,
                    warmup_steps,
                    transfer_cfg.lr,
                    transfer_cfg.min_lr,
                )
                for pg in optimizer.param_groups:
                    pg["lr"] = cur_lr

                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), transfer_cfg.grad_clip)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                global_opt_step += 1
                pbar.set_postfix(loss=f"{raw_loss.item():.3f}", lr=f"{cur_lr:.2e}")

        epoch_time = time.perf_counter() - epoch_start
        total_train_time += epoch_time
        train_loss = running_loss / max(running_tokens, 1)
        train_ppl = math.exp(min(train_loss, 50.0))

        val_loss, val_ppl, _ = evaluate_causal_lm(
            model, val_loader, device, use_amp=transfer_cfg.use_amp
        )
        history.append(
            {
                "epoch": epoch,
                "train_loss": round(train_loss, 4),
                "train_ppl": round(train_ppl, 2),
                "val_loss": round(val_loss, 4),
                "val_ppl": round(val_ppl, 2),
                "epoch_time_sec": round(epoch_time, 2),
                "tokens_per_sec": round(running_tokens / max(epoch_time, 1e-6), 1),
            }
        )
        print(
            f"[transfer] Epoch {epoch:02d}/{transfer_cfg.epochs} | "
            f"train_loss={train_loss:.4f} (ppl={train_ppl:.2f}) | "
            f"val_loss={val_loss:.4f} (ppl={val_ppl:.2f}) | "
            f"time={epoch_time:.1f}s"
        )

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_dir.mkdir(parents=True, exist_ok=True)
            model.save_pretrained(best_dir)

    peak_vram_mb = (
        round(torch.cuda.max_memory_allocated(device) / (1024**2), 1)
        if device.type == "cuda"
        else 0.0
    )

    best_entry = min(history, key=lambda r: r["val_loss"])
    summary = {
        "hardware": hw_info,
        "model_name": transfer_cfg.model_name,
        "total_trainable_params": total_params,
        "transfer_config": config_to_dict(transfer_cfg),
        "zero_shot": {
            "val_loss": round(zs_loss, 4),
            "val_ppl": round(zs_ppl, 2),
            "val_tokens": val_tokens,
            "samples": zero_shot_samples,
        },
        "best_epoch": best_entry["epoch"],
        "best_val_loss": best_entry["val_loss"],
        "best_val_ppl": best_entry["val_ppl"],
        "total_train_time_sec": round(total_train_time, 2),
        "peak_vram_mb": peak_vram_mb,
        "history": history,
        "best_checkpoint_dir": str(best_dir),
    }

    out_path = paths["logs"] / "transfer_results.json"
    out_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[transfer] Saved results to {out_path}")
    return summary

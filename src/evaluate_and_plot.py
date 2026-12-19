"""Evaluate decoding strategies on both models, generate publication-quality plots, and export report summary."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np
import torch

from .config import DataConfig, EvalConfig, ModelConfig, get_project_paths
from .data import load_bpe_tokenizer, prepare_data
from .generate import (
    build_train_ngram_index,
    compute_generation_metrics,
    generate_text,
    measure_train_copy_rate,
)
from .model import MiniGPT
from .utils import get_device


def evaluate_decoding_strategies(
    model: torch.nn.Module,
    tokenizer,
    eval_cfg: EvalConfig,
    context_len: int,
    train_ngrams,
    device: torch.device,
) -> Dict:
    """Compare greedy, temperature, top-k, and top-p decoding on the same prompts."""
    strategy_results = {}
    for strat in eval_cfg.strategies:
        name = strat["name"]
        mode = strat["mode"]
        runs = 1 if mode == "greedy" else eval_cfg.num_stochastic_runs
        seeds = eval_cfg.seeds[:runs]

        all_continuations: List[str] = []
        examples: List[Dict] = []

        for prompt_idx, prompt in enumerate(eval_cfg.prompts):
            for run_idx, seed in enumerate(seeds):
                out = generate_text(
                    model=model,
                    tokenizer=tokenizer,
                    prompt=prompt,
                    context_len=context_len,
                    max_new_tokens=eval_cfg.max_new_tokens,
                    mode=mode,
                    temperature=strat["temperature"],
                    top_k=strat["top_k"],
                    top_p=strat["top_p"],
                    seed=seed + prompt_idx * 17,
                    device=device,
                )
                all_continuations.append(out["continuation"])
                if run_idx == 0:
                    examples.append(out)

        gen_metrics = compute_generation_metrics(all_continuations)
        copy_metrics = measure_train_copy_rate(all_continuations, train_ngrams, n=6)

        strategy_results[name] = {
            "params": strat,
            "num_samples": len(all_continuations),
            "metrics": gen_metrics,
            "train_6gram_copy": copy_metrics,
            "examples": examples,
        }
        print(
            f"  [{name:10s}] distinct-1={gen_metrics['distinct_1']:.3f} | "
            f"distinct-2={gen_metrics['distinct_2']:.3f} | "
            f"distinct-3={gen_metrics['distinct_3']:.3f} | "
            f"6-gram copy={copy_metrics['copy_rate']:.3f}"
        )
    return strategy_results


def _setup_plot_style() -> None:
    plt.rcParams.update(
        {
            "font.size": 11,
            "axes.titlesize": 12,
            "axes.labelsize": 11,
            "legend.fontsize": 10,
            "figure.dpi": 160,
            "axes.grid": True,
            "grid.alpha": 0.3,
        }
    )


def plot_training_curves(scratch_res: Dict, plots_dir: Path) -> None:
    _setup_plot_style()
    hist = scratch_res["history"]
    epochs = [h["epoch"] for h in hist]
    train_loss = [h["train_loss"] for h in hist]
    val_loss = [h["val_loss"] for h in hist]
    val_ppl = [h["val_ppl"] for h in hist]
    best_ep = scratch_res["best_epoch"]
    best_val_loss = scratch_res["best_val_loss"]
    best_val_ppl = scratch_res["best_val_ppl"]

    # 1. Loss curves
    fig, ax = plt.subplots(figsize=(7.5, 4.6))
    ax.plot(epochs, train_loss, marker="o", linewidth=2, label="Обучающая выборка (Train Loss)")
    ax.plot(epochs, val_loss, marker="s", linewidth=2, label="Валидационная выборка (Val Loss)")
    ax.axvline(best_ep, color="gray", linestyle="--", linewidth=1.2, label=f"Лучшая эпоха ({best_ep})")
    ax.scatter([best_ep], [best_val_loss], color="crimson", zorder=5, s=60)
    ax.annotate(
        f"{best_val_loss:.3f}",
        xy=(best_ep, best_val_loss),
        xytext=(0, 10),
        textcoords="offset points",
        ha="center",
        fontsize=9,
        color="crimson",
    )
    ax.set_title("Динамика функции потерь (MiniGPT, обучение с нуля)")
    ax.set_xlabel("Эпоха")
    ax.set_ylabel("Cross-Entropy Loss")
    ax.set_xticks(epochs)
    ax.legend()
    fig.tight_layout()
    fig.savefig(plots_dir / "loss_curves.png", dpi=200)
    plt.close(fig)

    # 2. Validation Perplexity curve
    fig, ax = plt.subplots(figsize=(7.5, 4.6))
    ax.plot(epochs, val_ppl, marker="D", color="#2a7f62", linewidth=2, label="Валидационная перплексия")
    ax.axvline(best_ep, color="gray", linestyle="--", linewidth=1.2, label=f"Лучшая эпоха ({best_ep})")
    ax.scatter([best_ep], [best_val_ppl], color="crimson", zorder=5, s=60)
    ax.annotate(
        f"PPL = {best_val_ppl:.2f}",
        xy=(best_ep, best_val_ppl),
        xytext=(0, 10),
        textcoords="offset points",
        ha="center",
        fontsize=9,
        color="crimson",
    )
    ax.set_title("Перплексия на валидационной выборке по эпохам")
    ax.set_xlabel("Эпоха")
    ax.set_ylabel("Perplexity = exp(Val Loss)")
    ax.set_xticks(epochs)
    ax.legend()
    fig.tight_layout()
    fig.savefig(plots_dir / "ppl_curves.png", dpi=200)
    plt.close(fig)


def plot_lr_instability(scratch_res: Dict, plots_dir: Path) -> None:
    diag = scratch_res.get("lr_instability_diagnostic")
    if not diag:
        return
    _setup_plot_style()
    traces = diag["traces"]
    stable = traces.get("stable_baseline", [])
    unstable = traces.get("unstable_high_lr", [])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.3))
    ax1.plot(
        [p["step"] for p in stable if p["loss"] is not None],
        [p["loss"] for p in stable if p["loss"] is not None],
        label=f"Стабильный (lr={diag['stable_lr']}, warmup + clip)",
        linewidth=2,
    )
    ax1.plot(
        [p["step"] for p in unstable if p["loss"] is not None],
        [p["loss"] for p in unstable if p["loss"] is not None],
        label=f"Завышенный LR (lr={diag['unstable_lr']}, без clip)",
        linewidth=2,
        color="crimson",
    )
    ax1.set_title("Потери на первых шагах обучения")
    ax1.set_xlabel("Шаг оптимизации")
    ax1.set_ylabel("Train Loss")
    ax1.legend(fontsize=9)

    ax2.plot(
        [p["step"] for p in stable if p["grad_norm"] is not None],
        [p["grad_norm"] for p in stable if p["grad_norm"] is not None],
        label="Стабильный режим",
        linewidth=2,
    )
    ax2.plot(
        [p["step"] for p in unstable if p["grad_norm"] is not None],
        [p["grad_norm"] for p in unstable if p["grad_norm"] is not None],
        label="Завышенный LR",
        linewidth=2,
        color="crimson",
    )
    ax2.set_title("Норма градиента (L2)")
    ax2.set_xlabel("Шаг оптимизации")
    ax2.set_ylabel("Gradient Norm")
    if any((p.get("grad_norm") or 0) > 0 for p in stable + unstable):
        ax2.set_yscale("log")
    ax2.legend(fontsize=9)

    fig.tight_layout()
    fig.savefig(plots_dir / "lr_instability.png", dpi=200)
    plt.close(fig)


def plot_decoding_comparison(scratch_dec: Dict, transfer_dec: Dict | None, plots_dir: Path) -> None:
    _setup_plot_style()
    names = list(scratch_dec.keys())
    x = np.arange(len(names))
    w = 0.25

    d1 = [scratch_dec[n]["metrics"]["distinct_1"] for n in names]
    d2 = [scratch_dec[n]["metrics"]["distinct_2"] for n in names]
    d3 = [scratch_dec[n]["metrics"]["distinct_3"] for n in names]

    fig, ax = plt.subplots(figsize=(8.8, 4.6))
    ax.bar(x - w, d1, width=w, label="distinct-1")
    ax.bar(x, d2, width=w, label="distinct-2")
    ax.bar(x + w, d3, width=w, label="distinct-3")
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=15)
    ax.set_ylim(0, 1.08)
    ax.set_ylabel("Доля уникальных n-грамм")
    ax.set_title("Сравнение стратегий декодирования (MiniGPT с нуля)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(plots_dir / "decoding_comparison.png", dpi=200)
    plt.close(fig)

    if transfer_dec:
        fig, ax = plt.subplots(figsize=(8.8, 4.6))
        s_d2 = [scratch_dec[n]["metrics"]["distinct_2"] for n in names]
        t_d2 = [transfer_dec[n]["metrics"]["distinct_2"] for n in names]
        ax.bar(x - 0.18, s_d2, width=0.36, label="MiniGPT (с нуля) — distinct-2")
        ax.bar(x + 0.18, t_d2, width=0.36, label="DistilGPT-2 (fine-tuned) — distinct-2")
        ax.set_xticks(x)
        ax.set_xticklabels(names, rotation=15)
        ax.set_ylim(0, 1.08)
        ax.set_ylabel("distinct-2")
        ax.set_title("Разнообразие генерации (distinct-2): модель с нуля vs DistilGPT-2")
        ax.legend()
        fig.tight_layout()
        fig.savefig(plots_dir / "decoding_scratch_vs_transfer.png", dpi=200)
        plt.close(fig)


def plot_model_comparison(scratch_res: Dict, transfer_res: Dict | None, plots_dir: Path) -> None:
    if not transfer_res:
        return
    _setup_plot_style()
    labels = [
        "MiniGPT\n(с нуля)",
        "DistilGPT-2\n(zero-shot)",
        "DistilGPT-2\n(fine-tuned)",
    ]
    ppls = [
        scratch_res["best_val_ppl"],
        transfer_res["zero_shot"]["val_ppl"],
        transfer_res["best_val_ppl"],
    ]
    colors = ["#3b7ddd", "#9aa5b1", "#2a9d8f"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.4))
    bars = ax1.bar(labels, ppls, color=colors, width=0.55)
    for bar, val in zip(bars, ppls):
        ax1.text(
            bar.get_x() + bar.get_width() / 2,
            val + max(ppls) * 0.02,
            f"{val:.2f}",
            ha="center",
            va="bottom",
            fontsize=10,
            fontweight="bold",
        )
    ax1.set_title("Валидационная перплексия (меньше — лучше)")
    ax1.set_ylabel("Perplexity")
    ax1.set_ylim(0, max(ppls) * 1.18)

    comp_labels = ["MiniGPT (с нуля)", "DistilGPT-2 (fine-tuned)"]
    times_min = [
        scratch_res["total_train_time_sec"] / 60.0,
        transfer_res["total_train_time_sec"] / 60.0,
    ]
    bars2 = ax2.bar(comp_labels, times_min, color=["#3b7ddd", "#2a9d8f"], width=0.45)
    for bar, val in zip(bars2, times_min):
        ax2.text(
            bar.get_x() + bar.get_width() / 2,
            val + max(times_min) * 0.02,
            f"{val:.2f} мин",
            ha="center",
            va="bottom",
            fontsize=10,
            fontweight="bold",
        )
    ax2.set_title("Суммарное время обучения")
    ax2.set_ylabel("Минуты")
    ax2.set_ylim(0, max(times_min) * 1.2)

    fig.tight_layout()
    fig.savefig(plots_dir / "model_comparison.png", dpi=200)
    plt.close(fig)


def plot_architecture_diagram(model_cfg: Dict, param_summary: Dict, plots_dir: Path) -> None:
    """Render a clean block diagram of the custom Decoder-only Transformer architecture."""
    _setup_plot_style()
    fig, ax = plt.subplots(figsize=(6.8, 8.2))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 12.2)
    ax.axis("off")

    def draw_box(x, y, w, h, text, fc="#eef4ff", ec="#2b579a", lw=1.5, fontsize=9.5):
        box = patches.FancyBboxPatch(
            (x, y),
            w,
            h,
            boxstyle="round,pad=0.12,rounding_size=0.18",
            facecolor=fc,
            edgecolor=ec,
            linewidth=lw,
        )
        ax.add_patch(box)
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fontsize)

    def arrow(x1, y1, x2, y2):
        ax.annotate(
            "",
            xy=(x2, y2),
            xytext=(x1, y1),
            arrowprops=dict(arrowstyle="->", lw=1.4, color="#333333"),
        )

    total_m = param_summary["total_trainable"] / 1e6
    ax.text(
        5,
        11.85,
        f"Архитектура MiniGPT (Decoder-only Transformer, {total_m:.2f} млн параметров)",
        ha="center",
        va="center",
        fontsize=11,
        fontweight="bold",
    )

    draw_box(2.0, 0.4, 6.0, 0.75, f"Входные токены x  (B × T, T ≤ {model_cfg['context_len']})", fc="#f5f5f5", ec="#555555")
    arrow(5.0, 1.25, 5.0, 1.75)

    draw_box(
        1.5,
        1.8,
        7.0,
        0.95,
        f"Token Embedding ({model_cfg['vocab_size']} × {model_cfg['d_model']}) + Positional Embedding ({model_cfg['context_len']} × {model_cfg['d_model']})\n+ Dropout ({model_cfg['dropout']})",
        fc="#e8f4f8",
        ec="#1f77b4",
    )
    arrow(5.0, 2.85, 5.0, 3.35)

    # Transformer block container
    outer = patches.FancyBboxPatch(
        (0.9, 3.4),
        8.2,
        4.95,
        boxstyle="round,pad=0.12,rounding_size=0.22",
        facecolor="#fafcff",
        edgecolor="#4a6fa5",
        linestyle="--",
        linewidth=1.6,
    )
    ax.add_patch(outer)
    ax.text(
        9.0,
        8.1,
        f"× {model_cfg['n_layers']} блоков",
        ha="right",
        va="center",
        fontsize=10,
        fontweight="bold",
        color="#2b579a",
    )

    draw_box(2.0, 3.65, 6.0, 0.65, f"LayerNorm (Pre-LN, d={model_cfg['d_model']})", fc="#fff7e6", ec="#c27c0e")
    arrow(5.0, 4.38, 5.0, 4.72)
    draw_box(
        1.5,
        4.78,
        7.0,
        0.95,
        f"Multi-Head Causal Self-Attention\n({model_cfg['n_heads']} голов, d_head={model_cfg['d_model'] // model_cfg['n_heads']}, маска причинности M) + Residual",
        fc="#e6f2ff",
        ec="#2b579a",
    )
    arrow(5.0, 5.8, 5.0, 6.15)
    draw_box(2.0, 6.2, 6.0, 0.65, f"LayerNorm (Pre-LN, d={model_cfg['d_model']})", fc="#fff7e6", ec="#c27c0e")
    arrow(5.0, 6.92, 5.0, 7.22)
    draw_box(
        1.7,
        7.28,
        6.6,
        0.82,
        f"FFN: Linear({model_cfg['d_model']}→{model_cfg['d_ff']}) → GELU → Linear({model_cfg['d_ff']}→{model_cfg['d_model']})\n+ Dropout + Residual",
        fc="#eafaf1",
        ec="#2a9d8f",
    )

    arrow(5.0, 8.45, 5.0, 8.95)
    draw_box(2.2, 9.0, 5.6, 0.65, f"Финальный LayerNorm (d={model_cfg['d_model']})", fc="#fff7e6", ec="#c27c0e")
    arrow(5.0, 9.72, 5.0, 10.12)
    tie_note = " (weight tying с Token Emb)" if model_cfg.get("tie_weights") else ""
    draw_box(
        1.4,
        10.18,
        7.2,
        0.85,
        f"Линейная проекция LM Head ({model_cfg['d_model']} → {model_cfg['vocab_size']}){tie_note}\n→ Логиты следующего токена",
        fc="#fdeef4",
        ec="#b8326a",
    )

    fig.tight_layout()
    fig.savefig(plots_dir / "architecture_diagram.png", dpi=220)
    plt.close(fig)


def run_evaluation_and_plots(
    data_cfg: DataConfig,
    eval_cfg: EvalConfig,
    base_dir: str = "results",
) -> Dict:
    from transformers import AutoModelForCausalLM

    paths = get_project_paths(base_dir)
    device = get_device()
    tokenizer = load_bpe_tokenizer(data_cfg.tokenizer_name)
    _, _, data_stats, train_texts = prepare_data(data_cfg, paths["cache"])
    print("[eval] Building 6-gram index on training stories for memorization check...")
    train_ngrams = build_train_ngram_index(train_texts, n=6)

    scratch_path = paths["logs"] / "scratch_results.json"
    transfer_path = paths["logs"] / "transfer_results.json"

    scratch_res = json.loads(scratch_path.read_text(encoding="utf-8"))
    transfer_res = (
        json.loads(transfer_path.read_text(encoding="utf-8")) if transfer_path.exists() else None
    )

    # Load best MiniGPT checkpoint
    ckpt = torch.load(scratch_res["best_checkpoint"], map_location=device, weights_only=False)
    m_cfg = ModelConfig(**ckpt["model_cfg"])
    scratch_model = MiniGPT(m_cfg).to(device)
    scratch_model.load_state_dict(ckpt["model_state_dict"])
    scratch_model.eval()

    print("[eval] Evaluating decoding strategies on MiniGPT (from scratch)...")
    scratch_decoding = evaluate_decoding_strategies(
        model=scratch_model,
        tokenizer=tokenizer,
        eval_cfg=eval_cfg,
        context_len=m_cfg.context_len,
        train_ngrams=train_ngrams,
        device=device,
    )
    del scratch_model
    if device.type == "cuda":
        torch.cuda.empty_cache()

    transfer_decoding = None
    if transfer_res and Path(transfer_res["best_checkpoint_dir"]).exists():
        print("[eval] Evaluating decoding strategies on fine-tuned DistilGPT-2...")
        tf_model = AutoModelForCausalLM.from_pretrained(transfer_res["best_checkpoint_dir"]).to(device)
        tf_model.eval()
        transfer_decoding = evaluate_decoding_strategies(
            model=tf_model,
            tokenizer=tokenizer,
            eval_cfg=eval_cfg,
            context_len=data_cfg.context_len,
            train_ngrams=train_ngrams,
            device=device,
        )
        del tf_model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    # Render all plots
    print("[eval] Rendering plots...")
    plot_architecture_diagram(scratch_res["model_config"], scratch_res["parameter_summary"], paths["plots"])
    plot_training_curves(scratch_res, paths["plots"])
    plot_lr_instability(scratch_res, paths["plots"])
    plot_decoding_comparison(scratch_decoding, transfer_decoding, paths["plots"])
    plot_model_comparison(scratch_res, transfer_res, paths["plots"])

    report_bundle = {
        "data_stats": data_stats,
        "scratch": scratch_res,
        "transfer": transfer_res,
        "decoding_scratch": scratch_decoding,
        "decoding_transfer": transfer_decoding,
    }
    bundle_path = paths["root"] / "report_summary.json"
    bundle_path.write_text(json.dumps(report_bundle, ensure_ascii=False, indent=2), encoding="utf-8")

    # Also write a human-readable Markdown summary for quick review
    md_lines = [
        "# Результаты экспериментов ЛР №3",
        "",
        "## 1. Оборудование и данные",
        f"- Устройство: `{scratch_res['hardware']['gpu_name']}` (VRAM: {scratch_res['hardware']['gpu_vram_gb']} ГБ)",
        f"- Датасет: `{data_stats['dataset_name']}` (train: {data_stats['train']['num_stories']} историй, val: {data_stats['validation']['num_stories']} историй)",
        f"- Токенизатор: `{data_stats['tokenizer_name']}` BPE, словарь = {data_stats['vocab_size']}",
        f"- Окно контекста: {data_stats['context_len']} токенов; train блоков = {data_stats['train']['num_blocks']}, val блоков = {data_stats['validation']['num_blocks']}",
        "",
        "## 2. Сравнение моделей",
        "| Модель | Параметры | Лучшая Val Loss | Лучшая Val PPL | Время обучения | Пик VRAM |",
        "|---|---:|---:|---:|---:|---:|",
        f"| MiniGPT (с нуля) | {scratch_res['parameter_summary']['total_trainable']:,} | {scratch_res['best_val_loss']:.4f} | {scratch_res['best_val_ppl']:.2f} | {scratch_res['total_train_time_sec']:.1f} с | {scratch_res['peak_vram_mb']:.1f} МБ |",
    ]
    if transfer_res:
        md_lines.append(
            f"| DistilGPT-2 (zero-shot) | {transfer_res['total_trainable_params']:,} | {transfer_res['zero_shot']['val_loss']:.4f} | {transfer_res['zero_shot']['val_ppl']:.2f} | — | — |"
        )
        md_lines.append(
            f"| DistilGPT-2 (fine-tuned) | {transfer_res['total_trainable_params']:,} | {transfer_res['best_val_loss']:.4f} | {transfer_res['best_val_ppl']:.2f} | {transfer_res['total_train_time_sec']:.1f} с | {transfer_res['peak_vram_mb']:.1f} МБ |"
        )

    md_lines.extend(
        [
            "",
            "## 3. Стратегии декодирования (MiniGPT с нуля)",
            "| Стратегия | distinct-1 | distinct-2 | distinct-3 | 6-gram copy |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    for name, item in scratch_decoding.items():
        m = item["metrics"]
        c = item["train_6gram_copy"]["copy_rate"]
        md_lines.append(
            f"| {name} | {m['distinct_1']:.4f} | {m['distinct_2']:.4f} | {m['distinct_3']:.4f} | {c:.4f} |"
        )

    md_path = paths["root"] / "report_summary.md"
    md_path.write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    print(f"[eval] Exported {bundle_path} and {md_path}")
    return report_bundle

"""CLI entry point to run all stages of Lab 3 (or individual stages)."""

from __future__ import annotations

import argparse

from src.config import (
    DataConfig,
    EvalConfig,
    ModelConfig,
    TrainScratchConfig,
    TransferConfig,
)
from src.evaluate_and_plot import run_evaluation_and_plots
from src.train_scratch import train_scratch_model
from src.train_transfer import train_transfer_model


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="AI Lab 3: Generative Transformer LM & Transfer Learning")
    parser.add_argument(
        "--stage",
        choices=["all", "scratch", "transfer", "eval"],
        default="all",
        help="Pipeline stage to execute.",
    )
    parser.add_argument("--out-dir", default="results", help="Directory for logs, checkpoints, and plots.")
    parser.add_argument("--train-stories", type=int, default=20_000, help="Number of TinyStories train docs.")
    parser.add_argument("--val-stories", type=int, default=2_000, help="Number of TinyStories val docs.")
    parser.add_argument("--epochs", type=int, default=10, help="Epochs for from-scratch MiniGPT.")
    parser.add_argument("--transfer-epochs", type=int, default=3, help="Epochs for DistilGPT-2 fine-tuning.")
    parser.add_argument("--batch-size", type=int, default=32, help="Batch size for MiniGPT.")
    parser.add_argument("--resume", action="store_true", help="Resume scratch training from last checkpoint.")
    parser.add_argument("--smoke-test", action="store_true", help="Fast tiny run to verify pipeline end-to-end.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    data_cfg = DataConfig(
        num_train_stories=args.train_stories,
        num_val_stories=args.val_stories,
    )
    model_cfg = ModelConfig(context_len=data_cfg.context_len)
    scratch_cfg = TrainScratchConfig(epochs=args.epochs, batch_size=args.batch_size)
    transfer_cfg = TransferConfig(epochs=args.transfer_epochs)
    eval_cfg = EvalConfig()

    if args.smoke_test:
        data_cfg.num_train_stories = 200
        data_cfg.num_val_stories = 50
        data_cfg.context_len = 64
        model_cfg.context_len = 64
        model_cfg.n_layers = 2
        model_cfg.d_model = 128
        model_cfg.d_ff = 512
        scratch_cfg.epochs = 2
        scratch_cfg.batch_size = 16
        scratch_cfg.sample_epochs = (1, 2)
        scratch_cfg.unstable_steps = 20
        transfer_cfg.epochs = 1
        transfer_cfg.batch_size = 8
        eval_cfg.max_new_tokens = 40
        eval_cfg.num_stochastic_runs = 1

    if args.stage in ("all", "scratch"):
        train_scratch_model(
            data_cfg=data_cfg,
            model_cfg=model_cfg,
            train_cfg=scratch_cfg,
            eval_cfg=eval_cfg,
            base_dir=args.out_dir,
            resume=args.resume,
        )

    if args.stage in ("all", "transfer"):
        train_transfer_model(
            data_cfg=data_cfg,
            transfer_cfg=transfer_cfg,
            eval_cfg=eval_cfg,
            base_dir=args.out_dir,
        )

    if args.stage in ("all", "eval"):
        run_evaluation_and_plots(
            data_cfg=data_cfg,
            eval_cfg=eval_cfg,
            base_dir=args.out_dir,
        )


if __name__ == "__main__":
    main()

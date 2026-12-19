"""Configuration dataclasses and shared constants for Lab 3."""

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Dict, List


@dataclass
class DataConfig:
    dataset_name: str = "roneneldan/TinyStories"
    tokenizer_name: str = "distilgpt2"
    num_train_stories: int = 20_000
    num_val_stories: int = 2_000
    context_len: int = 256
    streaming: bool = True
    seed: int = 42


@dataclass
class ModelConfig:
    vocab_size: int = 50_257
    context_len: int = 256
    d_model: int = 256
    n_layers: int = 6
    n_heads: int = 4
    d_ff: int = 1024
    dropout: float = 0.1
    tie_weights: bool = True


@dataclass
class TrainScratchConfig:
    epochs: int = 10
    batch_size: int = 32
    eval_batch_size: int = 32
    lr: float = 6e-4
    min_lr: float = 6e-5
    weight_decay: float = 0.05
    betas: tuple = (0.9, 0.95)
    warmup_ratio: float = 0.05
    grad_clip: float = 1.0
    use_amp: bool = True
    seed: int = 42
    sample_epochs: tuple = (1, 5, 10)
    run_lr_instability_check: bool = True
    unstable_lr: float = 1e-2
    unstable_steps: int = 200


@dataclass
class TransferConfig:
    model_name: str = "distilgpt2"
    epochs: int = 3
    batch_size: int = 16
    grad_accum_steps: int = 2  # effective batch_size = 32 (same as scratch)
    eval_batch_size: int = 32
    lr: float = 5e-5
    min_lr: float = 5e-6
    weight_decay: float = 0.01
    betas: tuple = (0.9, 0.999)
    warmup_ratio: float = 0.05
    grad_clip: float = 1.0
    use_amp: bool = True
    seed: int = 42


@dataclass
class EvalConfig:
    prompts: List[str] = field(
        default_factory=lambda: [
            "Once upon a time, there was a little",
            "One day, Lily found a shiny",
            "Tom was very sad because",
            "The big dog ran into the park and",
        ]
    )
    max_new_tokens: int = 120
    num_stochastic_runs: int = 3
    seeds: List[int] = field(default_factory=lambda: [42, 123, 777])
    strategies: List[Dict] = field(
        default_factory=lambda: [
            {"name": "greedy", "mode": "greedy", "temperature": 1.0, "top_k": None, "top_p": None},
            {"name": "temp_0.7", "mode": "sample", "temperature": 0.7, "top_k": None, "top_p": None},
            {"name": "temp_1.0", "mode": "sample", "temperature": 1.0, "top_k": None, "top_p": None},
            {"name": "temp_1.3", "mode": "sample", "temperature": 1.3, "top_k": None, "top_p": None},
            {"name": "top_k_40", "mode": "sample", "temperature": 0.9, "top_k": 40, "top_p": None},
            {"name": "top_p_0.9", "mode": "sample", "temperature": 0.9, "top_k": None, "top_p": 0.9},
        ]
    )


def get_project_paths(base_dir: str = "results") -> Dict[str, Path]:
    root = Path(base_dir)
    paths = {
        "root": root,
        "cache": root / "data_cache",
        "checkpoints": root / "checkpoints",
        "plots": root / "plots",
        "logs": root / "logs",
    }
    for path in paths.values():
        path.mkdir(parents=True, exist_ok=True)
    return paths


def config_to_dict(cfg) -> Dict:
    return asdict(cfg)

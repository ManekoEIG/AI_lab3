"""Dataset loading, BPE tokenization, and fixed-context block creation."""

from __future__ import annotations

import itertools
import json
from pathlib import Path
from typing import Dict, List, Tuple

import torch
from torch.utils.data import Dataset

from .config import DataConfig


class TokenBlockDataset(Dataset):
    """Fixed-length (x, y) token blocks shifted by 1 token for causal LM."""

    def __init__(self, token_ids: torch.Tensor, context_len: int):
        if token_ids.ndim != 1:
            raise ValueError(f"Expected 1D token tensor, got shape {tuple(token_ids.shape)}")
        self.context_len = context_len
        block_size = context_len + 1
        num_blocks = len(token_ids) // block_size
        if num_blocks == 0:
            raise ValueError(
                f"Not enough tokens ({len(token_ids)}) for even 1 block of size {block_size}."
            )
        trimmed = token_ids[: num_blocks * block_size]
        self.blocks = trimmed.view(num_blocks, block_size).contiguous()

    def __len__(self) -> int:
        return self.blocks.size(0)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        block = self.blocks[idx]
        return block[:-1], block[1:]


def load_bpe_tokenizer(tokenizer_name: str = "distilgpt2"):
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    # Silence length warnings when tokenizing full documents before chunking to context_len
    tokenizer.model_max_length = 1_000_000
    return tokenizer


def _fetch_split_texts(dataset_name: str, split: str, limit: int, streaming: bool) -> List[str]:
    from datasets import load_dataset

    if streaming:
        ds = load_dataset(dataset_name, split=split, streaming=True)
        raw_items = itertools.islice(ds, limit)
    else:
        ds = load_dataset(dataset_name, split=f"{split}[:{limit}]")
        raw_items = ds

    texts: List[str] = []
    for item in raw_items:
        text = (item.get("text") or "").strip()
        if text:
            texts.append(text)
    return texts


def _tokenize_documents(texts: List[str], tokenizer, batch_size: int = 512) -> torch.Tensor:
    eos_id = tokenizer.eos_token_id
    all_ids: List[int] = []
    for start in range(0, len(texts), batch_size):
        batch = texts[start : start + batch_size]
        encoded = tokenizer(
            batch,
            add_special_tokens=False,
            return_attention_mask=False,
            truncation=False,
        )["input_ids"]
        for seq in encoded:
            if seq:
                all_ids.extend(seq)
                all_ids.append(eos_id)
    return torch.tensor(all_ids, dtype=torch.long)


def _compute_split_stats(texts: List[str], tokens: torch.Tensor, context_len: int) -> Dict:
    total_chars = sum(len(t) for t in texts)
    total_words = sum(len(t.split()) for t in texts)
    total_tokens = int(tokens.numel())
    num_blocks = total_tokens // (context_len + 1)
    return {
        "num_stories": len(texts),
        "total_chars": total_chars,
        "total_words": total_words,
        "total_tokens": total_tokens,
        "avg_words_per_story": round(total_words / max(len(texts), 1), 2),
        "avg_tokens_per_story": round(total_tokens / max(len(texts), 1), 2),
        "tokens_per_word": round(total_tokens / max(total_words, 1), 3),
        "chars_per_token": round(total_chars / max(total_tokens, 1), 3),
        "num_blocks": num_blocks,
        "evaluated_tokens": num_blocks * context_len,
    }


def prepare_data(
    cfg: DataConfig,
    cache_dir: Path,
    force_rebuild: bool = False,
) -> Tuple[TokenBlockDataset, TokenBlockDataset, Dict, List[str]]:
    """Load, tokenize, cache, and return train/val datasets, stats, and train texts."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    tag = f"tinystories_tr{cfg.num_train_stories}_va{cfg.num_val_stories}_ctx{cfg.context_len}"
    train_pt = cache_dir / f"{tag}_train.pt"
    val_pt = cache_dir / f"{tag}_val.pt"
    stats_json = cache_dir / f"{tag}_stats.json"
    train_texts_json = cache_dir / f"{tag}_train_texts.json"

    if (
        not force_rebuild
        and train_pt.exists()
        and val_pt.exists()
        and stats_json.exists()
        and train_texts_json.exists()
    ):
        train_tokens = torch.load(train_pt, map_location="cpu", weights_only=True)
        val_tokens = torch.load(val_pt, map_location="cpu", weights_only=True)
        stats = json.loads(stats_json.read_text(encoding="utf-8"))
        train_texts = json.loads(train_texts_json.read_text(encoding="utf-8"))
    else:
        tokenizer = load_bpe_tokenizer(cfg.tokenizer_name)
        print(
            f"[data] Loading {cfg.dataset_name}: "
            f"train={cfg.num_train_stories}, val={cfg.num_val_stories} (streaming={cfg.streaming})..."
        )
        train_texts = _fetch_split_texts(
            cfg.dataset_name, "train", cfg.num_train_stories, cfg.streaming
        )
        val_texts = _fetch_split_texts(
            cfg.dataset_name, "validation", cfg.num_val_stories, cfg.streaming
        )

        # Verify strict document-level separation
        exact_overlap = len(set(train_texts) & set(val_texts))
        if exact_overlap > 0:
            train_set = set(train_texts)
            val_texts = [t for t in val_texts if t not in train_set]

        print("[data] Tokenizing train and validation documents with BPE...")
        train_tokens = _tokenize_documents(train_texts, tokenizer)
        val_tokens = _tokenize_documents(val_texts, tokenizer)

        sample_str = "Once upon a time, there was a little girl named Lily."
        sample_ids = tokenizer.encode(sample_str)
        sample_pieces = tokenizer.convert_ids_to_tokens(sample_ids)

        stats = {
            "dataset_name": cfg.dataset_name,
            "tokenizer_name": cfg.tokenizer_name,
            "vocab_size": int(tokenizer.vocab_size),
            "eos_token": tokenizer.eos_token,
            "eos_token_id": int(tokenizer.eos_token_id),
            "context_len": cfg.context_len,
            "exact_duplicate_stories_removed": exact_overlap,
            "train": _compute_split_stats(train_texts, train_tokens, cfg.context_len),
            "validation": _compute_split_stats(val_texts, val_tokens, cfg.context_len),
            "tokenization_example": {
                "text": sample_str,
                "token_ids": sample_ids,
                "tokens": sample_pieces,
                "num_tokens": len(sample_ids),
            },
        }

        torch.save(train_tokens, train_pt)
        torch.save(val_tokens, val_pt)
        stats_json.write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
        # Save a subset (or all) train texts for memorization / copying checks
        train_texts_json.write_text(
            json.dumps(train_texts, ensure_ascii=False), encoding="utf-8"
        )

    train_ds = TokenBlockDataset(train_tokens, cfg.context_len)
    val_ds = TokenBlockDataset(val_tokens, cfg.context_len)
    return train_ds, val_ds, stats, train_texts

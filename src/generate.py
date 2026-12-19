"""Decoding strategies (greedy, temperature, top-k, top-p) and generation metrics."""

from __future__ import annotations

import re
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple

import torch
import torch.nn.functional as F


def _extract_logits(model_output) -> torch.Tensor:
    """Support both MiniGPT (returns (logits, loss)) and HuggingFace CausalLM models."""
    if hasattr(model_output, "logits"):
        return model_output.logits
    if isinstance(model_output, tuple):
        return model_output[0]
    return model_output


def sample_next_token(
    logits: torch.Tensor,
    mode: str = "sample",
    temperature: float = 1.0,
    top_k: Optional[int] = None,
    top_p: Optional[float] = None,
    generator: Optional[torch.Generator] = None,
) -> torch.Tensor:
    """Select next token ID from 1D or 2D logits tensor (B, V)."""
    if logits.ndim == 1:
        logits = logits.unsqueeze(0)

    if mode == "greedy":
        return torch.argmax(logits, dim=-1, keepdim=True)

    if temperature <= 0:
        raise ValueError(f"temperature must be > 0, got {temperature}")

    scaled = logits.float() / temperature

    if top_k is not None and top_k > 0:
        k = min(top_k, scaled.size(-1))
        kth_vals = torch.topk(scaled, k, dim=-1).values[:, -1:].contiguous()
        scaled = scaled.masked_fill(scaled < kth_vals, float("-inf"))

    if top_p is not None and 0.0 < top_p < 1.0:
        sorted_logits, sorted_indices = torch.sort(scaled, descending=True, dim=-1)
        sorted_probs = F.softmax(sorted_logits, dim=-1)
        cumulative_probs = torch.cumsum(sorted_probs, dim=-1)

        # Shift right so we include the first token that crosses threshold p
        sorted_remove = cumulative_probs > top_p
        sorted_remove[..., 1:] = sorted_remove[..., :-1].clone()
        sorted_remove[..., 0] = False

        remove_mask = torch.zeros_like(sorted_remove, dtype=torch.bool)
        remove_mask.scatter_(dim=-1, index=sorted_indices, src=sorted_remove)
        scaled = scaled.masked_fill(remove_mask, float("-inf"))

    probs = F.softmax(scaled, dim=-1)
    return torch.multinomial(probs, num_samples=1, generator=generator)


@torch.no_grad()
def generate_ids(
    model: torch.nn.Module,
    prompt_ids: Sequence[int],
    context_len: int,
    max_new_tokens: int = 120,
    mode: str = "sample",
    temperature: float = 1.0,
    top_k: Optional[int] = None,
    top_p: Optional[float] = None,
    eos_token_id: Optional[int] = None,
    min_new_tokens: int = 16,
    seed: Optional[int] = None,
    device: Optional[torch.device] = None,
) -> Tuple[List[int], List[int]]:
    """Autoregressively generate token IDs from prompt_ids.

    Returns:
        (full_ids, generated_only_ids)
    """
    was_training = model.training
    model.eval()

    if device is None:
        device = next(model.parameters()).device

    gen = None
    if seed is not None:
        gen = torch.Generator(device=device)
        gen.manual_seed(seed)

    ids = torch.tensor([list(prompt_ids)], dtype=torch.long, device=device)
    prompt_len = ids.size(1)

    for step in range(max_new_tokens):
        idx_cond = ids[:, -context_len:]
        out = model(idx_cond)
        logits = _extract_logits(out)[:, -1, :]

        if eos_token_id is not None and step < min_new_tokens:
            logits = logits.clone()
            logits[:, eos_token_id] = float("-inf")

        next_token = sample_next_token(
            logits,
            mode=mode,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
            generator=gen,
        )
        ids = torch.cat([ids, next_token], dim=1)

        if eos_token_id is not None and int(next_token.item()) == eos_token_id:
            break

    if was_training:
        model.train()

    full_list = ids[0].tolist()
    return full_list, full_list[prompt_len:]


def generate_text(
    model: torch.nn.Module,
    tokenizer,
    prompt: str,
    context_len: int,
    max_new_tokens: int = 120,
    mode: str = "sample",
    temperature: float = 1.0,
    top_k: Optional[int] = None,
    top_p: Optional[float] = None,
    min_new_tokens: int = 16,
    seed: Optional[int] = None,
    device: Optional[torch.device] = None,
) -> Dict[str, str]:
    """Generate continuation text for a string prompt."""
    prompt_ids = tokenizer.encode(prompt, add_special_tokens=False)
    full_ids, gen_ids = generate_ids(
        model=model,
        prompt_ids=prompt_ids,
        context_len=context_len,
        max_new_tokens=max_new_tokens,
        mode=mode,
        temperature=temperature,
        top_k=top_k,
        top_p=top_p,
        eos_token_id=tokenizer.eos_token_id,
        min_new_tokens=min_new_tokens,
        seed=seed,
        device=device,
    )
    continuation = tokenizer.decode(gen_ids, skip_special_tokens=True)
    full_text = tokenizer.decode(full_ids, skip_special_tokens=True)
    return {
        "prompt": prompt,
        "continuation": continuation,
        "full_text": full_text,
        "num_generated_tokens": len(gen_ids),
    }


_WORD_RE = re.compile(r"[A-Za-z0-9']+|[.,!?;:\-]")


def tokenize_words(text: str) -> List[str]:
    return _WORD_RE.findall(text.lower())


def distinct_n(texts: Sequence[str], n: int) -> float:
    """Compute distinct-n = unique n-grams / total n-grams across texts."""
    total_ngrams = 0
    unique_ngrams: Set[Tuple[str, ...]] = set()
    for text in texts:
        words = tokenize_words(text)
        if len(words) < n:
            continue
        for i in range(len(words) - n + 1):
            gram = tuple(words[i : i + n])
            unique_ngrams.add(gram)
            total_ngrams += 1
    if total_ngrams == 0:
        return 0.0
    return len(unique_ngrams) / total_ngrams


def compute_generation_metrics(texts: Sequence[str]) -> Dict[str, float]:
    """Compute distinct-1/2/3 and corresponding repetition ratios."""
    d1 = distinct_n(texts, 1)
    d2 = distinct_n(texts, 2)
    d3 = distinct_n(texts, 3)
    avg_words = sum(len(tokenize_words(t)) for t in texts) / max(len(texts), 1)
    return {
        "distinct_1": round(d1, 4),
        "distinct_2": round(d2, 4),
        "distinct_3": round(d3, 4),
        "rep_2": round(1.0 - d2, 4),
        "rep_3": round(1.0 - d3, 4),
        "avg_word_count": round(avg_words, 2),
    }


def build_train_ngram_index(train_texts: Iterable[str], n: int = 6) -> Set[Tuple[str, ...]]:
    """Build a set of word n-grams from the training corpus to detect verbatim copying."""
    ngrams: Set[Tuple[str, ...]] = set()
    for text in train_texts:
        words = tokenize_words(text)
        for i in range(len(words) - n + 1):
            ngrams.add(tuple(words[i : i + n]))
    return ngrams


def measure_train_copy_rate(
    generated_texts: Sequence[str], train_ngrams: Set[Tuple[str, ...]], n: int = 6
) -> Dict[str, float]:
    """Measure fraction of generated n-grams appearing verbatim in training corpus."""
    total = 0
    matched = 0
    for text in generated_texts:
        words = tokenize_words(text)
        if len(words) < n:
            continue
        for i in range(len(words) - n + 1):
            total += 1
            if tuple(words[i : i + n]) in train_ngrams:
                matched += 1
    return {
        "n": n,
        "total_ngrams": total,
        "copied_ngrams": matched,
        "copy_rate": round(matched / max(total, 1), 4),
    }

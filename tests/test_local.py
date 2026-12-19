"""Local CPU unit tests for MiniGPT architecture, causality, decoding, and metrics."""

import json
import math
import py_compile
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch
from torch.utils.data import DataLoader

from src.config import ModelConfig
from src.data import TokenBlockDataset
from src.generate import (
    build_train_ngram_index,
    compute_generation_metrics,
    generate_ids,
    measure_train_copy_rate,
)
from src.model import MiniGPT
from src.utils import cosine_lr_with_warmup, evaluate_causal_lm


def main() -> None:
    # 1. Syntax check all Python files
    py_files = sorted(ROOT.rglob("*.py"))
    for f in py_files:
        py_compile.compile(str(f), doraise=True)
    print(f"[OK] Compiled {len(py_files)} Python files cleanly")

    # 2. Validate Colab notebook JSON
    nb = json.loads((ROOT / "AI_lab3_colab.ipynb").read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4 and len(nb["cells"]) >= 10
    print(f"[OK] Notebook JSON valid ({len(nb['cells'])} cells)")

    # 3. MiniGPT parameter count and weight tying
    cfg = ModelConfig()
    model = MiniGPT(cfg)
    ps = model.parameter_summary()
    print("[OK] MiniGPT parameter summary:", ps)
    assert 10_000_000 < ps["total_trainable"] < 20_000_000
    assert model.lm_head.weight is model.token_emb.weight
    assert ps["lm_head_unique"] == 0

    # 4. Strict causality check (future token changes must not alter earlier logits)
    small_cfg = ModelConfig(
        vocab_size=128, context_len=16, d_model=64, n_layers=2, n_heads=4, d_ff=256
    )
    small_model = MiniGPT(small_cfg).eval()
    x1 = torch.randint(0, 128, (2, 12))
    x2 = x1.clone()
    x2[:, 6:] = (x2[:, 6:] + 1) % 128
    with torch.no_grad():
        logits1, _ = small_model(x1)
        logits2, _ = small_model(x2)
    max_diff_prefix = (logits1[:, :6, :] - logits2[:, :6, :]).abs().max().item()
    max_diff_suffix = (logits1[:, 6:, :] - logits2[:, 6:, :]).abs().max().item()
    assert max_diff_prefix < 1e-6, f"Causal leak detected! diff={max_diff_prefix}"
    assert max_diff_suffix > 1e-3, "Suffix logits should differ!"
    print(
        f"[OK] Strict causality verified "
        f"(prefix diff={max_diff_prefix:.2e}, suffix diff={max_diff_suffix:.3f})"
    )

    # 5. Forward + backward + optimizer step + LR schedule
    small_model.train()
    ds = TokenBlockDataset(torch.randint(0, 128, (400,)), context_len=16)
    bx, by = ds[0]
    assert torch.equal(bx[1:], by[:-1])
    opt = small_model.configure_optimizer(lr=6e-4, weight_decay=0.05)
    loader = DataLoader(ds, batch_size=4)
    x, y = next(iter(loader))
    _, loss = small_model(x, y)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(small_model.parameters(), 1.0)
    opt.step()

    lr_start = cosine_lr_with_warmup(0, 100, 10, 6e-4, 6e-5)
    lr_peak = cosine_lr_with_warmup(9, 100, 10, 6e-4, 6e-5)
    lr_end = cosine_lr_with_warmup(100, 100, 10, 6e-4, 6e-5)
    assert abs(lr_peak - 6e-4) < 1e-9 and abs(lr_end - 6e-5) < 1e-9 and lr_start < lr_peak
    print(f"[OK] Training step & LR schedule verified (loss={loss.item():.3f})")

    # 6. Evaluation protocol check
    val_loss, val_ppl, n_tok = evaluate_causal_lm(
        small_model, loader, torch.device("cpu"), use_amp=False
    )
    assert abs(val_ppl - math.exp(val_loss)) < 1e-6 and n_tok == len(ds) * 16
    print(f"[OK] Evaluation verified (val_loss={val_loss:.3f}, val_ppl={val_ppl:.2f}, tokens={n_tok})")

    # 7. Decoding strategies + reproducibility (including context sliding window > 16)
    for mode, kw in [
        ("greedy", {}),
        ("sample", {"temperature": 0.8}),
        ("sample", {"temperature": 1.0, "top_k": 20}),
        ("sample", {"temperature": 0.9, "top_p": 0.85}),
    ]:
        _, gen_a = generate_ids(
            small_model, [1, 2, 3], context_len=16, max_new_tokens=20, mode=mode, seed=42, **kw
        )
        _, gen_b = generate_ids(
            small_model, [1, 2, 3], context_len=16, max_new_tokens=20, mode=mode, seed=42, **kw
        )
        assert gen_a == gen_b and len(gen_a) == 20
    print("[OK] All decoding strategies (greedy, temp, top-k, top-p) verified and reproducible")

    # 8. Metrics check
    m = compute_generation_metrics(["the cat sat on the mat", "the cat sat on the cat"])
    assert 0 < m["distinct_1"] < 1 and 0 < m["distinct_2"] < 1
    idx = build_train_ngram_index(["once upon a time there was a little cat"], n=6)
    c = measure_train_copy_rate(["once upon a time there was a little dog"], idx, n=6)
    assert c["copied_ngrams"] == 3 and c["total_ngrams"] == 4
    print("[OK] Distinct-n and 6-gram copy metrics verified:", m, c)
    print("\nALL LOCAL VERIFICATION TESTS PASSED!")


if __name__ == "__main__":
    main()

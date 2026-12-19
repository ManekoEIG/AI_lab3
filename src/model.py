"""From-scratch Decoder-only Transformer (MiniGPT) implemented in pure PyTorch."""

from __future__ import annotations

import math
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import ModelConfig


class MultiHeadCausalSelfAttention(nn.Module):
    """Multi-head causal self-attention with explicit Q, K, V projections and causal mask."""

    def __init__(self, d_model: int, n_heads: int, context_len: int, dropout: float):
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError(f"d_model ({d_model}) must be divisible by n_heads ({n_heads})")

        self.d_model = d_model
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.scale = 1.0 / math.sqrt(self.d_head)

        # Explicit linear projections for queries, keys, values, and output
        self.w_q = nn.Linear(d_model, d_model)
        self.w_k = nn.Linear(d_model, d_model)
        self.w_v = nn.Linear(d_model, d_model)
        self.w_o = nn.Linear(d_model, d_model)

        self.attn_dropout = nn.Dropout(dropout)
        self.resid_dropout = nn.Dropout(dropout)

        # Causal mask M: 0.0 for allowed (j <= i), -inf for forbidden future positions (j > i)
        causal_mask = torch.full((context_len, context_len), float("-inf"))
        causal_mask = torch.triu(causal_mask, diagonal=1)
        self.register_buffer("causal_mask", causal_mask.view(1, 1, context_len, context_len))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        bsz, seq_len, d_model = x.shape

        q = self.w_q(x).view(bsz, seq_len, self.n_heads, self.d_head).transpose(1, 2)
        k = self.w_k(x).view(bsz, seq_len, self.n_heads, self.d_head).transpose(1, 2)
        v = self.w_v(x).view(bsz, seq_len, self.n_heads, self.d_head).transpose(1, 2)

        # Scaled dot-product attention with additive causal mask M
        scores = torch.matmul(q, k.transpose(-2, -1)) * self.scale
        scores = scores + self.causal_mask[:, :, :seq_len, :seq_len]

        attn_weights = F.softmax(scores, dim=-1)
        attn_weights = self.attn_dropout(attn_weights)

        out = torch.matmul(attn_weights, v)  # (B, n_heads, T, d_head)
        out = out.transpose(1, 2).contiguous().view(bsz, seq_len, d_model)
        return self.resid_dropout(self.w_o(out))


class FeedForward(nn.Module):
    """Position-wise two-layer feed-forward network with GELU activation."""

    def __init__(self, d_model: int, d_ff: int, dropout: float):
        super().__init__()
        self.fc1 = nn.Linear(d_model, d_ff)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(d_ff, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.dropout(self.fc2(self.act(self.fc1(x))))


class TransformerBlock(nn.Module):
    """Pre-LN Decoder-only Transformer block:
    U  = H + MultiHeadCausalSelfAttention(LayerNorm(H))
    H' = U + FFN(LayerNorm(U))
    """

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.ln1 = nn.LayerNorm(cfg.d_model)
        self.attn = MultiHeadCausalSelfAttention(
            d_model=cfg.d_model,
            n_heads=cfg.n_heads,
            context_len=cfg.context_len,
            dropout=cfg.dropout,
        )
        self.ln2 = nn.LayerNorm(cfg.d_model)
        self.ffn = FeedForward(cfg.d_model, cfg.d_ff, cfg.dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.ln1(x))
        x = x + self.ffn(self.ln2(x))
        return x


class MiniGPT(nn.Module):
    """Autoregressive decoder-only Transformer language model built from scratch."""

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg

        self.token_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.pos_emb = nn.Embedding(cfg.context_len, cfg.d_model)
        self.emb_dropout = nn.Dropout(cfg.dropout)

        self.blocks = nn.ModuleList([TransformerBlock(cfg) for _ in range(cfg.n_layers)])
        self.ln_f = nn.LayerNorm(cfg.d_model)
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)

        self.apply(self._init_weights)
        # Scale residual output projections by 1 / sqrt(2 * n_layers) (GPT-2 init)
        resid_std = 0.02 / math.sqrt(2 * cfg.n_layers)
        for block in self.blocks:
            nn.init.normal_(block.attn.w_o.weight, mean=0.0, std=resid_std)
            nn.init.normal_(block.ffn.fc2.weight, mean=0.0, std=resid_std)

        if cfg.tie_weights:
            self.lm_head.weight = self.token_emb.weight

    @staticmethod
    def _init_weights(module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
        elif isinstance(module, nn.LayerNorm):
            nn.init.ones_(module.weight)
            nn.init.zeros_(module.bias)

    def forward(
        self,
        input_ids: torch.Tensor,
        targets: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        bsz, seq_len = input_ids.shape
        if seq_len > self.cfg.context_len:
            raise ValueError(
                f"Input length {seq_len} exceeds model context_len {self.cfg.context_len}"
            )

        positions = torch.arange(0, seq_len, device=input_ids.device).unsqueeze(0)
        h = self.emb_dropout(self.token_emb(input_ids) + self.pos_emb(positions))

        for block in self.blocks:
            h = block(h)

        h = self.ln_f(h)
        logits = self.lm_head(h)

        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), targets.reshape(-1))
        return logits, loss

    def parameter_summary(self) -> Dict[str, int]:
        """Return exact breakdown of unique trainable parameters."""
        seen = set()

        def count_module(mod: nn.Module) -> int:
            total = 0
            for p in mod.parameters():
                if p.requires_grad and id(p) not in seen:
                    seen.add(id(p))
                    total += p.numel()
            return total

        tok_emb_params = count_module(self.token_emb)
        pos_emb_params = count_module(self.pos_emb)
        attn_params = sum(count_module(b.attn) for b in self.blocks)
        ffn_params = sum(count_module(b.ffn) for b in self.blocks)
        ln_params = sum(count_module(b.ln1) + count_module(b.ln2) for b in self.blocks) + count_module(
            self.ln_f
        )
        lm_head_unique = count_module(self.lm_head)
        total = tok_emb_params + pos_emb_params + attn_params + ffn_params + ln_params + lm_head_unique

        return {
            "token_embedding": tok_emb_params,
            "positional_embedding": pos_emb_params,
            "attention_blocks": attn_params,
            "ffn_blocks": ffn_params,
            "layer_norms": ln_params,
            "lm_head_unique": lm_head_unique,
            "total_trainable": total,
            "tie_weights": self.cfg.tie_weights,
        }

    def configure_optimizer(
        self, lr: float, weight_decay: float, betas: Tuple[float, float] = (0.9, 0.95)
    ) -> torch.optim.AdamW:
        """Apply weight decay only to 2D+ weight tensors (exclude biases and LayerNorm)."""
        decay_params = []
        nodecay_params = []
        seen = set()
        for name, param in self.named_parameters():
            if not param.requires_grad or id(param) in seen:
                continue
            seen.add(id(param))
            if param.ndim >= 2:
                decay_params.append(param)
            else:
                nodecay_params.append(param)

        return torch.optim.AdamW(
            [
                {"params": decay_params, "weight_decay": weight_decay},
                {"params": nodecay_params, "weight_decay": 0.0},
            ],
            lr=lr,
            betas=betas,
            eps=1e-8,
        )

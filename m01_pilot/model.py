"""NLA-M0.1-flash-preview 20M pilot decoder (RoPE, RMSNorm, QK-Norm, GQA, SwiGLU, tied embeddings)."""
import math
from dataclasses import dataclass, asdict
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class PilotConfig:
    vocab_size: int = 16384
    d_model: int = 384
    n_layers: int = 9
    n_heads: int = 8
    n_kv_heads: int = 2
    ff_dim: int = 1024
    max_seq_len: int = 512
    rms_eps: float = 1e-5
    rope_theta: float = 10000.0

    def to_dict(self):
        return asdict(self)

    @classmethod
    def from_dict(cls, d):
        keys = {f.name for f in cls.__dataclass_fields__.values()}
        return cls(**{k: v for k, v in d.items() if k in keys})


def rms_norm(x: torch.Tensor, eps: float) -> torch.Tensor:
    dtype = x.dtype
    xf = x.float()
    xf = xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
    return xf.to(dtype)


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-5):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return rms_norm(x, self.eps) * self.weight


def build_rope(head_dim: int, max_seq: int, theta: float):
    inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2).float() / head_dim))
    t = torch.arange(max_seq + 2048).float()
    freqs = torch.outer(t, inv_freq)
    return freqs.cos(), freqs.sin()


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, positions: torch.Tensor):
    # x: [B, H, T, D]; cos/sin: [T, D/2]; positions: [T]
    hd = x.shape[-1]
    x1 = x[..., : hd // 2]
    x2 = x[..., hd // 2:]
    c = cos[positions].view(1, 1, -1, hd // 2)
    s = sin[positions].view(1, 1, -1, hd // 2)
    return torch.cat([x1 * c - x2 * s, x1 * s + x2 * c], dim=-1)


class Block(nn.Module):
    def __init__(self, cfg: PilotConfig):
        super().__init__()
        assert cfg.d_model % cfg.n_heads == 0 and cfg.n_heads % cfg.n_kv_heads == 0
        self.n_heads = cfg.n_heads
        self.n_kv_heads = cfg.n_kv_heads
        self.head_dim = cfg.d_model // cfg.n_heads
        self.n_rep = self.n_heads // self.n_kv_heads
        self.eps = cfg.rms_eps
        self.n1 = RMSNorm(cfg.d_model, cfg.rms_eps)
        self.qkv = nn.Linear(cfg.d_model, (self.n_heads + 2 * self.n_kv_heads) * self.head_dim, bias=False)
        self.o = nn.Linear(self.n_heads * self.head_dim, cfg.d_model, bias=False)
        self.n2 = RMSNorm(cfg.d_model, cfg.rms_eps)
        self.w1 = nn.Linear(cfg.d_model, cfg.ff_dim, bias=False)
        self.w3 = nn.Linear(cfg.d_model, cfg.ff_dim, bias=False)
        self.w2 = nn.Linear(cfg.ff_dim, cfg.d_model, bias=False)

    def forward(self, x, cos, sin, positions, attn_mask=None, past_kv=None, use_cache=False):
        B, T, _ = x.shape
        h = self.n1(x)
        q, k, v = self.qkv(h).split(
            [self.n_heads * self.head_dim, self.n_kv_heads * self.head_dim, self.n_kv_heads * self.head_dim],
            dim=-1,
        )
        q = q.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        k = k.view(B, T, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.n_kv_heads, self.head_dim).transpose(1, 2)
        # QK-Norm (parameterless) stabilizes higher CPU learning rates
        q = rms_norm(q, self.eps)
        k = rms_norm(k, self.eps)
        q = apply_rope(q, cos, sin, positions)
        k = apply_rope(k, cos, sin, positions)
        if past_kv is not None:
            k = torch.cat([past_kv[0], k], dim=2)
            v = torch.cat([past_kv[1], v], dim=2)
        new_kv = (k, v) if use_cache else None
        k = k.repeat_interleave(self.n_rep, dim=1)
        v = v.repeat_interleave(self.n_rep, dim=1)
        a = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask, is_causal=(attn_mask is None))
        x = x + self.o(a.transpose(1, 2).reshape(B, T, -1))
        h = self.n2(x)
        x = x + self.w2(F.silu(self.w1(h)) * self.w3(h))
        return x, new_kv


class M01PilotLM(nn.Module):
    def __init__(self, cfg: PilotConfig):
        super().__init__()
        self.cfg = cfg
        self.pad_id = 0
        self.emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.blocks = nn.ModuleList([Block(cfg) for _ in range(cfg.n_layers)])
        self.nf = RMSNorm(cfg.d_model, cfg.rms_eps)
        hd = cfg.d_model // cfg.n_heads
        cos, sin = build_rope(hd, cfg.max_seq_len, cfg.rope_theta)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)
        self.apply(self._init_weights)
        for name, p in self.named_parameters():
            if name.endswith("w2.weight") or name.endswith("o.weight"):
                nn.init.normal_(p, mean=0.0, std=0.02 / math.sqrt(2 * cfg.n_layers))

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, input_ids, attention_mask=None, past_kv=None, use_cache=False, labels=None):
        past_len = past_kv[0][0].shape[2] if past_kv is not None else 0
        T = input_ids.shape[1]
        positions = torch.arange(past_len, past_len + T, device=input_ids.device)
        x = self.emb(input_ids)
        full_mask = None
        if attention_mask is not None or past_kv is not None:
            S_total = positions[-1].item() + 1
            if attention_mask is not None:
                key_valid = attention_mask[:, None, None, :].bool()
            else:
                key_valid = torch.ones(input_ids.shape[0], 1, 1, S_total, dtype=torch.bool, device=input_ids.device)
            qpos = positions.view(1, 1, T, 1)
            kpos_all = torch.arange(0, S_total, device=input_ids.device).view(1, 1, 1, -1)
            full_mask = key_valid & (qpos >= kpos_all)
        new_past = []
        for i, blk in enumerate(self.blocks):
            x, kv = blk(
                x, self.rope_cos, self.rope_sin, positions,
                attn_mask=full_mask, past_kv=past_kv[i] if past_kv is not None else None, use_cache=use_cache,
            )
            if use_cache:
                new_past.append(kv)
        logits = F.linear(self.nf(x), self.emb.weight)
        loss = None
        if labels is not None:
            shift_logits = logits[:, :-1, :].reshape(-1, logits.size(-1))
            shift_labels = labels[:, 1:].reshape(-1)
            loss = F.cross_entropy(shift_logits.float(), shift_labels, ignore_index=-100)
        return {"logits": logits, "loss": loss, "past_kv": new_past if use_cache else None}


if __name__ == "__main__":
    m = M01PilotLM(PilotConfig())
    n = sum(p.numel() for p in m.parameters())
    print(f"M01PilotLM params: {n:,} ({n/1e6:.3f}M)")

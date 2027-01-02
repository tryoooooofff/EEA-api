"""L-series v1 language model (L0.2B): a decoder-only transformer for pure
language/dialogue pretraining (no math-specialised heads, no tool use).

Design (step-1 pretrain, ~200M params):
- Pre-norm decoder, RoPE, RMSNorm, QK-norm, GQA attention, SwiGLU MLP,
  tied input/output embeddings -- same family as ``m01_pilot/model.py``.
- Attention is interleaved 3:1 by default: layers whose 1-based index is a
  multiple of ``global_every`` (every 4th layer) use global causal attention,
  all other layers use sliding-window causal attention (window = 512).
  For the default 26-layer config that is 20 sliding + 6 global layers.
- Tokenizer for v1 is GPT-2 BPE (vocab 50257), because the English corpus is
  mounted on Kaggle as pre-tokenized GPT-2 token shards (~9.95B tokens); the
  Chinese and code text is tokenized with the same GPT-2 tokenizer in
  ``prepare_data.py`` so all streams share one token id space.

Default preset (``LConfig()``):
    vocab 50257, d_model 768, 26 layers, 12 Q heads / 4 KV heads,
    ff_dim 2048  ->  202,215,936 params (~0.202B, embedding tied).
"""

import math
from dataclasses import dataclass, asdict

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as _grad_checkpoint


@dataclass
class LConfig:
    vocab_size: int = 50257          # GPT-2 BPE
    d_model: int = 768
    n_layers: int = 26
    n_heads: int = 12
    n_kv_heads: int = 4
    ff_dim: int = 2048
    max_seq_len: int = 2048          # training sequence length for step-1
    sliding_window: int = 512
    global_every: int = 4            # every 4th layer (1-based) is global
    rope_theta: float = 10000.0
    rms_eps: float = 1e-5

    def __post_init__(self):
        assert self.d_model % self.n_heads == 0, "d_model must be divisible by n_heads"
        assert self.n_heads % self.n_kv_heads == 0, "n_heads must be divisible by n_kv_heads"
        hd = self.d_model // self.n_heads
        assert hd % 2 == 0, "head_dim must be even for RoPE"
        assert self.sliding_window > 0
        assert self.global_every >= 0

    @property
    def head_dim(self) -> int:
        return self.d_model // self.n_heads

    def layer_window(self, layer_idx: int):
        """Attention window for a 0-based layer index; None means global."""
        if self.global_every > 0 and (layer_idx + 1) % self.global_every == 0:
            return None
        return self.sliding_window

    def to_dict(self):
        return asdict(self)

    @classmethod
    def from_dict(cls, d):
        keys = {f.name for f in cls.__dataclass_fields__.values()}
        return cls(**{k: v for k, v in (d or {}).items() if k in keys})


def rms_norm(x: torch.Tensor, eps: float, weight: torch.Tensor = None) -> torch.Tensor:
    """RMSNorm.  Uses the fused kernel ``F.rms_norm`` (PyTorch >= 2.4) when
    available -- the hand-written fp32 version launches ~7 elementwise kernels
    and round-trips fp16<->fp32, which dominates HBM traffic on T4."""
    if hasattr(F, "rms_norm"):
        w = None
        if weight is not None:
            w = weight.to(x.dtype) if weight.dtype != x.dtype else weight
        return F.rms_norm(x, (x.shape[-1],), w, eps)
    dtype = x.dtype
    xf = x.float()
    xf = xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
    out = xf.to(dtype)
    return out if weight is None else out * weight


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-5):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return rms_norm(x, self.eps, self.weight)


def build_rope(head_dim: int, max_seq_len: int, theta: float):
    inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2).float() / head_dim))
    t = torch.arange(max_seq_len).float()
    freqs = torch.outer(t, inv_freq)
    return freqs.cos(), freqs.sin()


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor):
    """x: [B, H, T, D]; cos/sin: [T, D/2] (already sliced to x's positions).

    The rotation itself is computed in float32 (inputs are fp16 under AMP on
    T4) and cast back, avoiding fp16 rounding drift in the rotary products.
    """
    hd = x.shape[-1]
    dtype = x.dtype
    xf = x.float()
    x1 = xf[..., : hd // 2]
    x2 = xf[..., hd // 2:]
    c = cos.view(1, 1, -1, hd // 2).float()
    s = sin.view(1, 1, -1, hd // 2).float()
    return torch.cat([x1 * c - x2 * s, x1 * s + x2 * c], dim=-1).to(dtype)


_SLIDING_MASK_CACHE = {}


def _sliding_add_mask(q_len, k_len, offset, window, dtype, device):
    """Cached additive mask [1, 1, q_len, k_len] for a query chunk whose first
    query sits ``offset`` positions after the first key: query i (absolute
    t = i + offset) attends key j iff i + offset - window < j <= i + offset.
    Float additive masks with k_len a multiple of 8 (q_len = window = 512 ->
    k_len = 1024) are accepted by PyTorch's EFFICIENT_ATTENTION (Cutlass
    FMHA); bool masks / odd k_len force a fallback to MATH."""
    key = (q_len, k_len, offset, window, dtype, device)
    mask = _SLIDING_MASK_CACHE.get(key)
    if mask is None:
        i = torch.arange(q_len, device=device).view(-1, 1)
        j = torch.arange(k_len, device=device).view(1, -1)
        valid = (j <= i + offset) & (j > i + offset - window)
        mask = torch.full((1, 1, q_len, k_len), float("-inf"), dtype=dtype, device=device)
        mask.masked_fill_(valid.view(1, 1, q_len, k_len), 0.0)
        _SLIDING_MASK_CACHE[key] = mask
    return mask


class Attention(nn.Module):
    """Causal GQA attention, either global or sliding-window (chunked SDPA)."""

    def __init__(self, cfg: LConfig, window):
        super().__init__()
        self.window = window  # None = global, int = sliding window size
        self.n_heads = cfg.n_heads
        self.n_kv_heads = cfg.n_kv_heads
        self.head_dim = cfg.head_dim
        self.n_rep = cfg.n_heads // cfg.n_kv_heads
        self.eps = cfg.rms_eps
        q_dim = self.n_heads * self.head_dim
        kv_dim = self.n_kv_heads * self.head_dim
        self.qkv = nn.Linear(cfg.d_model, q_dim + 2 * kv_dim, bias=False)
        self.o = nn.Linear(q_dim, cfg.d_model, bias=False)

    def _global_attention(self, q, k, v):
        return F.scaled_dot_product_attention(q, k, v, is_causal=True)

    def _sliding_attention(self, q, k, v, window):
        """Sliding-window causal attention computed query-chunk by query-chunk.

        A query at absolute position t attends keys in (t-window, t].  Chunking
        the queries (<=512 per chunk) keeps each SDPA call's key span at most
        window+chunk_len, avoiding a full [T, T] attention matrix.

        Chunk 0 (all keys within the window) uses plain is_causal=True.  Later
        chunks start their key span at ``start - window`` (one extra, always
        masked, key) so k_len = q_len + window = 1024 (a multiple of 8) and
        pass a cached float additive mask -- both required for the T4
        EFFICIENT_ATTENTION kernel (Cutlass FMHA) instead of the MATH fallback.
        """
        T = q.shape[2]
        if T <= window:
            # Every reachable key is within the window: plain causal is exact.
            return self._global_attention(q, k, v)
        chunk = min(window, 512)
        outs = []
        for start in range(0, T, chunk):
            end = min(T, start + chunk)
            q_len = end - start
            if start == 0 and end <= window:
                outs.append(self._global_attention(q[:, :, :end], k[:, :, :end], v[:, :, :end]))
                continue
            k_start = max(0, start - window)
            k_len = end - k_start
            mask = _sliding_add_mask(q_len, k_len, start - k_start, window, q.dtype, q.device)
            outs.append(F.scaled_dot_product_attention(
                q[:, :, start:end], k[:, :, k_start:end], v[:, :, k_start:end],
                attn_mask=mask, is_causal=False))
        return torch.cat(outs, dim=2)

    def forward(self, x, cos, sin):
        B, T, _ = x.shape
        q_dim = self.n_heads * self.head_dim
        kv_dim = self.n_kv_heads * self.head_dim
        q, k, v = self.qkv(x).split([q_dim, kv_dim, kv_dim], dim=-1)
        q = q.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        k = k.view(B, T, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.n_kv_heads, self.head_dim).transpose(1, 2)
        # QK-norm (parameterless) before RoPE, as in m01_pilot.
        q = rms_norm(q, self.eps)
        k = rms_norm(k, self.eps)
        q = apply_rope(q, cos, sin)
        k = apply_rope(k, cos, sin)
        if self.n_rep > 1:
            k = k.repeat_interleave(self.n_rep, dim=1)
            v = v.repeat_interleave(self.n_rep, dim=1)
        if self.window is None:
            a = self._global_attention(q, k, v)
        else:
            a = self._sliding_attention(q, k, v, self.window)
        return self.o(a.transpose(1, 2).reshape(B, T, self.n_heads * self.head_dim))


class Block(nn.Module):
    def __init__(self, cfg: LConfig):
        super().__init__()
        # window size is assigned by LSeriesLM after construction (per-layer).
        self.attn = Attention(cfg, window=cfg.sliding_window)
        self.n1 = RMSNorm(cfg.d_model, cfg.rms_eps)
        self.n2 = RMSNorm(cfg.d_model, cfg.rms_eps)
        self.w1 = nn.Linear(cfg.d_model, cfg.ff_dim, bias=False)
        self.w3 = nn.Linear(cfg.d_model, cfg.ff_dim, bias=False)
        self.w2 = nn.Linear(cfg.ff_dim, cfg.d_model, bias=False)

    def forward(self, x, cos, sin):
        x = x + self.attn(self.n1(x), cos, sin)
        h = self.n2(x)
        x = x + self.w2(F.silu(self.w1(h)) * self.w3(h))
        return x


class LSeriesLM(nn.Module):
    def __init__(self, cfg: LConfig = None):
        super().__init__()
        self.cfg = cfg or LConfig()
        cfg = self.cfg
        self.gradient_checkpointing = False
        self._cast_dtype = None  # optional: cast embedding output to the AMP dtype (see set_cast_dtype)
        self.emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.blocks = nn.ModuleList([Block(cfg) for _ in range(cfg.n_layers)])
        for i, blk in enumerate(self.blocks):
            blk.attn.window = cfg.layer_window(i)
        self.nf = RMSNorm(cfg.d_model, cfg.rms_eps)
        # Cache extra RoPE positions so slightly-overlength eval/generate calls work.
        cache_len = max(8192, cfg.max_seq_len)
        cos, sin = build_rope(cfg.head_dim, cache_len, cfg.rope_theta)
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

    def set_gradient_checkpointing(self, enable: bool):
        self.gradient_checkpointing = bool(enable)

    def set_cast_dtype(self, dtype):
        """Cast the embedding output (and therefore the whole residual stream)
        to the AMP dtype.  nn.Embedding is in autocast's fp32 list, so without
        this the residual stream stays fp32 and every block/Linear casts it
        back and forth; the LM head CE then runs as fp32 SGEMM instead of fp16
        tensor cores.  train.py sets this to amp_dtype (fp16 on T4)."""
        self._cast_dtype = dtype

    def _rope_for(self, T: int, device):
        if T <= self.rope_cos.shape[0]:
            return self.rope_cos[:T], self.rope_sin[:T]
        cos, sin = build_rope(self.cfg.head_dim, T, self.cfg.rope_theta)
        return cos.to(device), sin.to(device)

    def backbone(self, input_ids: torch.Tensor) -> torch.Tensor:
        """Token ids [B, T] -> final-normed hidden states [B, T, d_model]."""
        T = input_ids.shape[1]
        cos, sin = self._rope_for(T, input_ids.device)
        x = self.emb(input_ids)
        if self._cast_dtype is not None and x.dtype != self._cast_dtype:
            x = x.to(self._cast_dtype)
        for blk in self.blocks:
            if self.gradient_checkpointing and self.training and torch.is_grad_enabled():
                x = _grad_checkpoint(blk, x, cos, sin, use_reentrant=False)
            else:
                x = blk(x, cos, sin)
        return self.nf(x)

    def lm_head(self, hidden: torch.Tensor) -> torch.Tensor:
        return F.linear(hidden, self.emb.weight)  # tied embeddings

    def loss_from_hidden(self, hidden, targets, chunk_tokens: int = 2048) -> torch.Tensor:
        """Mean cross-entropy over targets aligned 1:1 with hidden positions.

        ``targets`` must have the same shape as the input ids (already shifted
        by the caller).  Logits are produced in chunks over flattened token
        positions to bound the [tokens, vocab] activation on small GPUs (T4);
        autograd still retains each chunk's logits until backward, so keep the
        micro-batch token count modest.
        """
        if hidden.shape != targets.shape and hidden.shape[:2] != targets.shape:
            raise ValueError(f"hidden {tuple(hidden.shape)} vs targets {tuple(targets.shape)}")
        d = hidden.shape[-1]
        h = hidden.reshape(-1, d)
        t = targets.reshape(-1)
        total = None
        for s in range(0, t.numel(), chunk_tokens):
            logits = self.lm_head(h[s:s + chunk_tokens])
            # CE in float32 (logits are fp16 under AMP): stable log-softmax.
            part = F.cross_entropy(logits.float(), t[s:s + chunk_tokens], reduction="sum")
            total = part if total is None else total + part
        return total / t.numel()

    def forward(self, input_ids, targets=None, return_hidden=False):
        hidden = self.backbone(input_ids)
        if return_hidden:
            return {"hidden": hidden, "logits": None, "loss": None}
        if targets is not None:
            loss = self.loss_from_hidden(hidden, targets)
            return {"hidden": hidden, "logits": None, "loss": loss}
        return {"hidden": hidden, "logits": self.lm_head(hidden), "loss": None}

    @torch.no_grad()
    def generate(self, input_ids, max_new_tokens: int = 32, eos_token_id=None):
        """Greedy full-forward generation for batch size 1 (sanity checks only).

        No KV cache in v1 -- each step recomputes the full context, which is
        fine for short smoke-test continuations of a 0.2B model.
        """
        assert input_ids.dim() == 2 and input_ids.shape[0] == 1
        ids = input_ids.clone()
        was_training = self.training
        self.eval()
        try:
            for _ in range(max_new_tokens):
                logits = self.lm_head(self.backbone(ids))
                nxt = logits[0, -1].argmax().view(1, 1)
                ids = torch.cat([ids, nxt.to(ids.dtype)], dim=1)
                if eos_token_id is not None and int(nxt.item()) == int(eos_token_id):
                    break
        finally:
            if was_training:
                self.train()
        return ids


def parameter_breakdown(cfg: LConfig = None):
    """Analytic parameter count (no model instantiation / no large allocation)."""
    cfg = cfg or LConfig()
    hd = cfg.head_dim
    emb = cfg.vocab_size * cfg.d_model
    per_block = (
        cfg.d_model * (cfg.n_heads + 2 * cfg.n_kv_heads) * hd   # qkv
        + cfg.n_heads * hd * cfg.d_model                        # o
        + 3 * cfg.d_model * cfg.ff_dim                          # SwiGLU w1/w3/w2
        + 2 * cfg.d_model                                       # two RMSNorms
    )
    blocks = per_block * cfg.n_layers
    final_norm = cfg.d_model
    total = emb + blocks + final_norm
    n_global = sum(1 for i in range(cfg.n_layers) if cfg.layer_window(i) is None)
    return {
        "embedding_tied": emb,
        "per_block": per_block,
        "blocks": blocks,
        "final_norm": final_norm,
        "total": total,
        "total_params_M": total / 1e6,
        "n_global_layers": n_global,
        "n_sliding_layers": cfg.n_layers - n_global,
    }


def count_parameters(cfg: LConfig = None) -> int:
    return parameter_breakdown(cfg)["total"]


if __name__ == "__main__":
    bd = parameter_breakdown()
    for k, v in bd.items():
        print(f"{k}: {v:,}" if isinstance(v, int) else f"{k}: {v}")
    m = LSeriesLM()
    n = sum(p.numel() for p in m.parameters())
    assert n == bd["total"], (n, bd["total"])
    print(f"LSeriesLM instantiated params: {n:,} ({n / 1e6:.3f}M)")

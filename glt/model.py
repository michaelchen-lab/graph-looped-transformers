"""Llama-style GPT: pre-norm RMSNorm (affine), RoPE, SwiGLU, optional GQA, no biases.

Conventional 2025/2026 decoder (Llama 3 / Marin / Kim et al. 2025 Appendix A):
  - full causal attention (no sliding window, no QK-norm, no value embeddings)
  - no residual-lambda / x0 mix, no logit softcap
  - untied embeddings
  - init std = 1/sqrt(d)
"""
from __future__ import annotations

import math
import os
from dataclasses import dataclass
from types import SimpleNamespace

import torch
import torch.nn as nn
import torch.nn.functional as F


def print0(s="", **kwargs):
    if int(os.environ.get("RANK", 0)) == 0:
        print(s, **kwargs)


def _load_fa3():
    if not torch.cuda.is_available():
        return None
    try:
        major, _ = torch.cuda.get_device_capability()
        if major != 9:
            return None
        os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"
        from kernels import get_kernel

        # Current Hub API. Published runs used varunneal/flash-attention-3
        # through an older `kernels` that did not require version=.
        for kwargs in (
            dict(repo_id="kernels-community/flash-attn3", version=2),
            dict(repo_id="kernels-community/flash-attn3", version=1),
            dict(repo_id="varunneal/flash-attention-3", trust_remote_code=True),
            dict(repo_id="varunneal/flash-attention-3"),
        ):
            try:
                mod = get_kernel(**kwargs)
            except TypeError:
                continue
            except Exception:
                continue
            iface = getattr(mod, "flash_attn_interface", mod)
            if hasattr(iface, "flash_attn_func"):
                return iface
        return None
    except Exception:
        return None


_fa3 = None
_attn = "sdpa"


def set_attn(kind="sdpa"):
    """Select the attention kernel. Returns the backend actually used.

    sdpa  — PyTorch SDPA. This is what every published graph log and
            certified 00_baseline printed (`Using SDPA fallback`).
    fa3   — FlashAttention-3; error if it does not load.
    auto  — FA3 on Hopper if `kernels` provides it, else SDPA.
    """
    global _fa3, _attn
    kind = str(kind).lower().strip()
    if kind == "sdpa":
        _fa3 = None
        _attn = "sdpa"
        return _attn
    if kind not in ("fa3", "auto"):
        raise ValueError(f"unknown attn {kind!r}; use sdpa, fa3, or auto")
    _fa3 = _load_fa3()
    if kind == "fa3" and _fa3 is None:
        raise RuntimeError(
            "FA3 requested but did not load (need Hopper + `kernels`). "
            "Use --attn sdpa to match the published 3.9338 / 3.8438 logs."
        )
    _attn = "fa3" if _fa3 is not None else "sdpa"
    return _attn


def _sdpa_attention(q, k, v):
    q, k, v = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
    enable_gqa = q.size(1) != k.size(1)
    y = F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=enable_gqa)
    return y.transpose(1, 2)


def flash_attn_func(q, k, v):
    """q,k,v: (B, T, H, D)."""
    if _fa3 is not None:
        return _fa3.flash_attn_func(q, k, v, causal=True)
    return _sdpa_attention(q, k, v)


flash_attn = SimpleNamespace(flash_attn_func=flash_attn_func)


@dataclass
class GPTConfig:
    sequence_len: int = 2048
    vocab_size: int = 50257
    n_layer: int = 12
    n_head: int = 12
    n_kv_head: int = 12
    n_embd: int = 768
    intermediate_size: int = 2688
    rms_eps: float = 1e-5
    rope_theta: float = 10000.0
    # 0 = n_embd // n_head (XL). Set explicitly so a mini-block can use
    # fewer heads at the parent stream's head_dim (skinny Q/O).
    head_dim: int = 0


class RMSNorm(nn.Module):
    def __init__(self, dim, eps=1e-5):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        return F.rms_norm(x, (x.size(-1),), self.weight, self.eps)


def apply_rotary_emb(x, cos, sin):
    # cos/sin are fp32 buffers. Under autocast, q/k are bf16; a mixed multiply
    # promotes back to fp32, which FlashAttention-3 rejects.
    cos = cos.to(dtype=x.dtype)
    sin = sin.to(dtype=x.dtype)
    d = x.shape[3] // 2
    x1, x2 = x[..., :d], x[..., d:]
    return torch.cat([x1 * cos + x2 * sin, x1 * (-sin) + x2 * cos], 3)


class CausalSelfAttention(nn.Module):
    def __init__(self, config: GPTConfig):
        super().__init__()
        self.n_head = config.n_head
        self.n_kv_head = config.n_kv_head
        self.head_dim = int(config.head_dim) if config.head_dim else config.n_embd // config.n_head
        q_dim = self.n_head * self.head_dim
        kv_dim = self.n_kv_head * self.head_dim
        assert self.head_dim > 0
        assert self.n_head % self.n_kv_head == 0
        self.q_proj = nn.Linear(config.n_embd, q_dim, bias=False)
        self.k_proj = nn.Linear(config.n_embd, kv_dim, bias=False)
        self.v_proj = nn.Linear(config.n_embd, kv_dim, bias=False)
        self.o_proj = nn.Linear(q_dim, config.n_embd, bias=False)

    def _masked_causal_attn(self, q, k, v, tok_mask):
        """SDPA among tokens where tok_mask is True (original positions / RoPE)."""
        B, T = tok_mask.shape
        q_t = q.transpose(1, 2)
        k_t = k.transpose(1, 2)
        v_t = v.transpose(1, 2)
        causal = torch.ones(T, T, dtype=torch.bool, device=tok_mask.device).tril()
        pair = tok_mask[:, None, :] & tok_mask[:, :, None]
        allow = pair & causal
        eye = torch.eye(T, dtype=torch.bool, device=tok_mask.device)
        allow = allow | (~tok_mask[:, :, None] & eye)
        add = torch.zeros(B, 1, T, T, dtype=q.dtype, device=q.device)
        add = add.masked_fill(~allow[:, None], float("-inf"))
        enable_gqa = q_t.size(1) != k_t.size(1)
        y = F.scaled_dot_product_attention(
            q_t, k_t, v_t, attn_mask=add, is_causal=False,
            enable_gqa=enable_gqa,
        )
        return y.transpose(1, 2)

    def forward(self, x, cos_sin, kv=None, tok_mask=None, compact_attn=False):
        B, T, _ = x.size()
        src = x if kv is None else kv
        q = self.q_proj(x).view(B, T, self.n_head, self.head_dim)
        k = self.k_proj(src).view(B, T, self.n_kv_head, self.head_dim)
        v = self.v_proj(src).view(B, T, self.n_kv_head, self.head_dim)
        cos, sin = cos_sin
        q, k = apply_rotary_emb(q, cos, sin), apply_rotary_emb(k, cos, sin)
        if compact_attn and tok_mask is not None and kv is None:
            y = self._masked_causal_attn(q, k, v, tok_mask)
        else:
            y = flash_attn.flash_attn_func(q, k, v)
        y = self.o_proj(y.contiguous().view(B, T, -1))
        if compact_attn and tok_mask is not None and kv is None:
            y = y * tok_mask.to(dtype=y.dtype).unsqueeze(-1)
        return y


class LoRALinear(nn.Module):
    """Shared base linear plus a zero-init B adapter (logits match at wrap)."""

    def __init__(self, base: nn.Linear, rank: int):
        super().__init__()
        self.base = base
        r = max(1, int(rank))
        device, dtype = base.weight.device, base.weight.dtype
        self.A = nn.Parameter(torch.empty(r, base.in_features, device=device, dtype=dtype))
        self.B = nn.Parameter(torch.zeros(base.out_features, r, device=device, dtype=dtype))
        nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))

    def forward(self, x):
        return self.base(x) + F.linear(F.linear(x, self.A), self.B)


class SwiGLUMLP(nn.Module):
    def __init__(self, config: GPTConfig):
        super().__init__()
        h = config.intermediate_size
        self.gate_proj = nn.Linear(config.n_embd, h, bias=False)
        self.up_proj = nn.Linear(config.n_embd, h, bias=False)
        self.down_proj = nn.Linear(h, config.n_embd, bias=False)

    def forward(self, x, tok_mask=None):
        y = self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))
        if tok_mask is None:
            return y
        return y * tok_mask.to(dtype=y.dtype).unsqueeze(-1)


class Block(nn.Module):
    def __init__(self, config: GPTConfig):
        super().__init__()
        self.input_layernorm = RMSNorm(config.n_embd, config.rms_eps)
        self.self_attn = CausalSelfAttention(config)
        self.post_attention_layernorm = RMSNorm(config.n_embd, config.rms_eps)
        self.mlp = SwiGLUMLP(config)

    def forward(self, x, cos_sin, kv=None, tok_mask=None, compact_attn=False):
        q_in = self.input_layernorm(x)
        if kv is None:
            attn = self.self_attn(
                q_in, cos_sin, tok_mask=tok_mask, compact_attn=compact_attn,
            )
        else:
            attn = self.self_attn(q_in, cos_sin, kv=self.input_layernorm(kv))
        x = x + attn
        x = x + self.mlp(self.post_attention_layernorm(x), tok_mask=tok_mask)
        return x


class LinearEdge(nn.Module):
    """d→d message on a graph edge. Zero-init so the write is dead at t=0."""

    def __init__(self, dim):
        super().__init__()
        self.proj = nn.Linear(dim, dim, bias=False)

    def forward(self, x, cos_sin=None, kv=None, tok_mask=None, compact_attn=False):
        return self.proj(x)


class MlpEdge(nn.Module):
    """SwiGLU only (no attention). Inverse of AttnEdge. Zero down_proj at init."""

    def __init__(self, config: GPTConfig):
        super().__init__()
        self.input_layernorm = RMSNorm(config.n_embd, config.rms_eps)
        self.mlp = SwiGLUMLP(config)

    def forward(self, x, cos_sin=None, kv=None, tok_mask=None, compact_attn=False):
        return x + self.mlp(self.input_layernorm(x), tok_mask=tok_mask)


class AttnEdge(nn.Module):
    """Skinny causal attention only (no MLP). Zero o_proj at init."""

    def __init__(self, config: GPTConfig):
        super().__init__()
        self.input_layernorm = RMSNorm(config.n_embd, config.rms_eps)
        self.self_attn = CausalSelfAttention(config)

    def forward(self, x, cos_sin, kv=None, tok_mask=None, compact_attn=False):
        return x + self.self_attn(
            self.input_layernorm(x), cos_sin, kv=kv,
            tok_mask=tok_mask, compact_attn=compact_attn,
        )


class GraphAttnResMix(nn.Module):
    """AttnRes mixer: per-node learned query, RMSNorm keys, softmax over messages.

    Query is zero at init so scores are 0 and softmax is uniform (mean of
    available messages). Scores are scaled by 1/√d. Values stay
    unnormalized. Identity skip stays outside unless `--graph-mix-in-skip`.
    Unlike GAT, the query is not a function of the current hidden state.
    """

    def __init__(self, n_nodes, dim, n_cycles=1, eps=1e-5):
        super().__init__()
        n_c = int(n_cycles)
        self.n_cycles = n_c
        if n_c > 1:
            self.query = nn.Parameter(torch.zeros(n_c, n_nodes, dim))
        else:
            self.query = nn.Parameter(torch.zeros(n_nodes, dim))
        self.key_norm = RMSNorm(dim, eps=eps)

    def forward(self, node_i, streams, cycle=0):
        stacked = torch.stack(streams, dim=0)
        keys = self.key_norm(stacked)
        if self.query.dim() == 2:
            q = self.query[node_i]
        else:
            c = int(min(max(int(cycle), 0), self.query.size(0) - 1))
            q = self.query[c, node_i]
        q = q.to(dtype=keys.dtype)
        scale = keys.size(-1) ** -0.5
        scores = torch.einsum("mbtd,d->mbt", keys, q) * scale
        w = torch.softmax(scores.float(), dim=0).to(dtype=stacked.dtype)
        return (w.unsqueeze(-1) * stacked).sum(0)


class GraphCycleFiLM(nn.Module):
    """Zero-init cycle FiLM: x ← x ⊙ (1+γ_s) + β_s. Identity at t=0."""

    def __init__(self, n_slots, dim):
        super().__init__()
        self.gamma = nn.Parameter(torch.zeros(int(n_slots), int(dim)))
        self.beta = nn.Parameter(torch.zeros(int(n_slots), int(dim)))

    def forward(self, x, slot):
        s = int(slot)
        return x * (1.0 + self.gamma[s].to(dtype=x.dtype)) + self.beta[s].to(
            dtype=x.dtype
        )


class GraphCycleLora(nn.Module):
    """Residual cycle LoRA outside the compiled node: Δ = B_s A_s x.

    B=0 at init so the forward matches the shared node. ``n_adapters`` is 1
    for mlp/attn and 2 for both (two independent residuals summed).
    ``share_a`` keeps one A across slots (RRT-style); B stays per-slot.
    """

    def __init__(self, n_slots, dim, rank, share_a=False, n_adapters=1):
        super().__init__()
        self.share_a = bool(share_a)
        self.n_adapters = max(1, int(n_adapters))
        n_s = max(1, int(n_slots))
        r = max(1, int(rank))
        d = int(dim)
        # 1/r keeps BA updates small; gate=0 keeps exact identity until the
        # gate opens (unscaled residual LoRA otherwise stalls ~7.7 val).
        self.scale = 1.0 / float(r)
        self.gate = nn.Parameter(torch.zeros(()))
        if self.share_a:
            self.A = nn.Parameter(torch.empty(self.n_adapters, r, d))
            self.B = nn.Parameter(torch.zeros(self.n_adapters, n_s, d, r))
        else:
            self.A = nn.Parameter(torch.empty(self.n_adapters, n_s, r, d))
            self.B = nn.Parameter(torch.zeros(self.n_adapters, n_s, d, r))
        nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))

    def forward(self, x, slot):
        s = int(slot)
        acc = None
        for a in range(self.n_adapters):
            if self.share_a:
                h = F.linear(x, self.A[a])
                delta = F.linear(h, self.B[a, s])
            else:
                h = F.linear(x, self.A[a, s])
                delta = F.linear(h, self.B[a, s])
            acc = delta if acc is None else acc + delta
        return acc * self.scale * self.gate


class GraphAttnMix(nn.Module):
    """Content-dependent mix over incoming graph messages.

    Query is the destination node's previous state (E[t] on the first visit).
    Zero W_q/W_k so scores are 0 and softmax is uniform at t=0 (mean of
    available messages). Identity skip stays outside this mixer.
    """

    RANK = 32

    def __init__(self, dim, rank=None):
        super().__init__()
        r = int(self.RANK if rank is None else rank)
        self.rank = r
        self.q_proj = nn.Linear(dim, r, bias=False)
        self.k_proj = nn.Linear(dim, r, bias=False)
        nn.init.zeros_(self.q_proj.weight)
        nn.init.zeros_(self.k_proj.weight)

    def forward(self, query, streams):
        q = self.q_proj(query)
        keys = torch.stack([self.k_proj(s) for s in streams], dim=-2)
        scale = self.rank ** -0.5
        scores = (keys * q.unsqueeze(-2)).sum(-1) * scale
        w = torch.softmax(scores.float(), dim=-1).to(dtype=query.dtype)
        stacked = torch.stack(streams, dim=-2)
        return (w.unsqueeze(-1) * stacked).sum(-2)


class GPT(nn.Module):
    def __init__(self, config: GPTConfig, pad_vocab_size_to=64):
        super().__init__()
        self.config = config
        padded = ((config.vocab_size + pad_vocab_size_to - 1) // pad_vocab_size_to) * pad_vocab_size_to
        if padded != config.vocab_size:
            print0(f"Padding vocab_size from {config.vocab_size} to {padded}")
        self.padded_vocab = padded
        self.embed_tokens = nn.Embedding(padded, config.n_embd)
        self.layers = nn.ModuleList([Block(config) for _ in range(config.n_layer)])
        self.loop_slots = list(range(config.n_layer))
        self.loop_drop_p = 0.0
        self.loop_alias = {}
        self.graph_nodes = 0
        self.graph_cycles = 1
        self.graph_edge_kind = ""
        self.graph_checkpoint = True
        self.graph_edges = None
        self.graph_edge_index = None
        self.graph_lam_self = None
        self.graph_lam_0 = None
        self.graph_lam_edge = None
        self.graph_lam_ema = None
        self.graph_mix = "scalar"
        self.graph_mix_in_skip = False
        self.graph_cycle_emb = None
        self.graph_cycle_film = None
        self.graph_cycle_lora = None
        self.graph_cycle_index = "cway"
        self.graph_share = "none"
        self.graph_lam_edge_init = 0.0
        self.graph_lam_ema_init = 0.0
        self.graph_lam_0_init = 0.1
        self.graph_edge_ema = False
        self.graph_ema_decay = 0.8
        self.graph_node_ff = 0
        self.graph_edge_width = "skinny"
        self.graph_node_width = "xl"
        self.graph_topo = "complete"
        self.graph_self_loops = True
        self.graph_sched = "async"
        self.graph_order = "fixed"
        self.graph_ste_gumbel = True
        self.graph_walk_attn = "packed"
        self.graph_path_prefix = 2
        self.graph_path_suffix = 2
        self.graph_npaths = 2
        self.graph_path_bias = 4.0
        self.graph_path_catalog = "rev"
        self.graph_path_force = None
        self.graph_ensemble_reverse = False
        self.graph_readout = "last"
        self.graph_read_block = None
        self.huginn_prelude_n = 0
        self.huginn_core_n = 0
        self.huginn_coda_n = 0
        self.huginn_r = 0
        self.huginn_core_ff = 0
        self.huginn_inject = "concat"
        self.huginn_s0 = "random"
        self.huginn_train_r = "fixed"
        self.huginn_bptt_k = 0
        self.huginn_checkpoint = True
        self.huginn_adapter = None
        self.huginn_isoflop_cycles = 0
        self.huginn_last_r = 0
        self.norm = RMSNorm(config.n_embd, config.rms_eps)
        self.lm_head = nn.Linear(config.n_embd, padded, bias=False)
        head_dim = config.n_embd // config.n_head
        cos, sin = self._precompute_rotary(config.sequence_len, head_dim, config.rope_theta)
        self.register_buffer("cos", cos, persistent=False)
        self.register_buffer("sin", sin, persistent=False)

    def _precompute_rotary(self, seq_len, head_dim, base):
        device = self.embed_tokens.weight.device
        inv_freq = 1.0 / (base ** (torch.arange(0, head_dim, 2, dtype=torch.float32, device=device) / head_dim))
        t = torch.arange(seq_len, dtype=torch.float32, device=device)
        freqs = torch.outer(t, inv_freq)
        cos, sin = freqs.cos(), freqs.sin()
        return cos[None, :, None, :], sin[None, :, None, :]

    @torch.no_grad()
    def init_weights(self):
        d = self.config.n_embd
        std = d ** -0.5
        for module in self.modules():
            if isinstance(module, nn.Linear):
                torch.nn.init.normal_(module.weight, mean=0.0, std=std)
            elif isinstance(module, nn.Embedding):
                torch.nn.init.normal_(module.weight, mean=0.0, std=std)
            elif isinstance(module, RMSNorm):
                module.weight.fill_(1.0)
        adapter = getattr(self, "huginn_adapter", None)
        if adapter is not None:
            torch.nn.init.normal_(
                adapter.weight, mean=0.0, std=(2 * d) ** -0.5,
            )
        if self.graph_lam_self is not None:
            self.graph_lam_self.fill_(1.0)
            self.graph_lam_0.fill_(self.graph_lam_0_init)
            self.graph_lam_edge.fill_(self.graph_lam_edge_init)
            cyc_emb = getattr(self, "graph_cycle_emb", None)
            if cyc_emb is not None:
                cyc_emb.fill_(0.0)
            film = getattr(self, "graph_cycle_film", None)
            if film is not None:
                film.gamma.fill_(0.0)
                film.beta.fill_(0.0)
            lora = getattr(self, "graph_cycle_lora", None)
            if lora is not None:
                nn.init.kaiming_uniform_(lora.A, a=math.sqrt(5))
                lora.B.fill_(0.0)
            lam_ema = getattr(self, "graph_lam_ema", None)
            if lam_ema is not None:
                lam_ema.fill_(self.graph_lam_ema_init)
            mix_mod = getattr(self, "graph_attn_mix", None)
            if mix_mod is not None:
                mods = (
                    mix_mod if isinstance(mix_mod, nn.ModuleList) else [mix_mod]
                )
                for m in mods:
                    nn.init.zeros_(m.q_proj.weight)
                    nn.init.zeros_(m.k_proj.weight)
            attnres = getattr(self, "graph_attnres_mix", None)
            if attnres is not None:
                attnres.query.zero_()
                attnres.key_norm.weight.fill_(1.0)
            read = getattr(self, "graph_read_logits", None)
            if read is not None:
                read.zero_()
                read[-1] = 4.0
            order_logits = getattr(self, "graph_order_logits", None)
            if order_logits is not None:
                order_logits.zero_()
                order_logits.fill_diagonal_(4.0)
            fire = getattr(self, "graph_fire_logits", None)
            if fire is not None:
                fire.zero_()
                fire.fill_diagonal_(8.0)
            router = getattr(self, "graph_order_router", None)
            if router is not None:
                nn.init.zeros_(router.weight)
                with torch.no_grad():
                    router.bias.zero_()
                    n = self.graph_nodes
                    eye = torch.eye(n, device=router.bias.device, dtype=router.bias.dtype)
                    router.bias.copy_(eye.reshape(-1) * 4.0)
            walk_heads = getattr(self, "graph_walk_heads", None)
            if walk_heads is not None:
                n = self.graph_nodes
                for i, lin in enumerate(walk_heads):
                    nn.init.zeros_(lin.weight)
                    nn.init.zeros_(lin.bias)
                    with torch.no_grad():
                        lin.bias[(i + 1) % n] = 4.0
            path_router = getattr(self, "graph_path_router", None)
            if path_router is not None:
                nn.init.zeros_(path_router.weight)
                nn.init.zeros_(path_router.bias)
                with torch.no_grad():
                    path_router.bias[0] = float(
                        getattr(self, "graph_path_bias", 4.0)
                    )
            if self.graph_edges is not None:
                for e in self.graph_edges:
                    if isinstance(e, Block):
                        e.self_attn.o_proj.weight.zero_()
                        e.mlp.down_proj.weight.zero_()
                    elif isinstance(e, AttnEdge):
                        e.self_attn.o_proj.weight.zero_()
                    elif isinstance(e, MlpEdge):
                        e.mlp.down_proj.weight.zero_()
                    elif isinstance(e, LinearEdge):
                        e.proj.weight.zero_()
            rb = getattr(self, "graph_read_block", None)
            if isinstance(rb, Block):
                rb.self_attn.o_proj.weight.zero_()
                rb.mlp.down_proj.weight.zero_()
        head_dim = self.config.n_embd // self.config.n_head
        cos, sin = self._precompute_rotary(self.config.sequence_len, head_dim, self.config.rope_theta)
        self.cos, self.sin = cos, sin

    def get_device(self):
        return self.embed_tokens.weight.device

    def num_params(self):
        total = sum(p.numel() for p in self.parameters())
        embed = self.embed_tokens.weight.numel() + self.lm_head.weight.numel()
        return total, total - embed

    def _run_graph_mod(self, mod, x, cos_sin, kv=None, tok_mask=None,
                       compact_attn=False):
        if kv is None and tok_mask is None and not compact_attn:
            if self.training and self.graph_checkpoint:
                from torch.utils.checkpoint import checkpoint
                return checkpoint(mod, x, cos_sin, use_reentrant=False)
            return mod(x, cos_sin)

        def _fn(inp, cs):
            return mod(
                inp, cs, kv=kv, tok_mask=tok_mask, compact_attn=compact_attn,
            )

        if self.training and self.graph_checkpoint:
            from torch.utils.checkpoint import checkpoint
            return checkpoint(_fn, x, cos_sin, use_reentrant=False)
        return _fn(x, cos_sin)

    def _incoming_msgs(self, i, msgs, emas):
        n = self.graph_nodes
        use_ema = bool(getattr(self, "graph_edge_ema", False))
        out = []
        for j in range(n):
            m = msgs[j][i]
            if m is not None:
                out.append((j, m, "latest"))
            if use_ema and emas is not None:
                e = emas[j][i]
                if e is not None:
                    out.append((j, e, "ema"))
        return out

    def _visit_order(self):
        n = self.graph_nodes
        if getattr(self, "graph_sched", "async") == "reverse":
            return list(range(n - 1, -1, -1))
        return list(range(n))

    def _causal_order_pool(self, hidden, grain="batch"):
        """Content for visit-order logits. Never reduce over future tokens.

        Causal attention makes h_t depend on tokens 0..t only. A shared order
        (batch walk, walkbfs, walkfree, router) is applied at every position,
        so the pool can only use t=0. Seq grain is one path per sequence: each
        row's t=0. Token grain does not pool (callers score h_t).
        """
        h0 = hidden.float()[:, 0]
        if grain == "seq":
            return h0
        return h0.mean(dim=0)

    def _order_matrix(self, x0):
        """(n, n) slot×node logits. Identity diagonal at init."""
        kind = getattr(self, "graph_order", "fixed")
        if kind == "router":
            logits = self.graph_order_router(self._causal_order_pool(x0))
            return logits.view(self.graph_nodes, self.graph_nodes)
        return self.graph_order_logits.float()

    def _ste_pick_n(self, scores, used):
        """Hard unique index + identity STE scale. `scores`/`used` (..., N)."""
        scores = scores.float()
        if self.training and getattr(self, "graph_ste_gumbel", True):
            u = torch.rand_like(scores).clamp(1e-6, 1.0 - 1e-6)
            scores = scores - torch.log(-torch.log(u))
        scores = scores.masked_fill(used, -1e9)
        idx = scores.argmax(dim=-1)
        soft = torch.softmax(scores, dim=-1)
        p = soft.gather(-1, idx.unsqueeze(-1)).squeeze(-1)
        scale = p / p.detach().clamp_min(1e-8)
        return idx, scale

    def _ste_pick(self, row, used):
        """Hard unique index + identity STE scale so logits get a gradient."""
        idx, scale = self._ste_pick_n(row, used)
        return int(idx.item()), scale

    def _learned_perm(self, x0):
        n = self.graph_nodes
        logits = self._order_matrix(x0)
        used = torch.zeros(n, dtype=torch.bool, device=logits.device)
        order = []
        scales = []
        for s in range(n):
            idx, scale = self._ste_pick(logits[s], used)
            used = used.clone()
            used[idx] = True
            order.append(idx)
            scales.append(scale)
        return order, scales

    def _as_feature_mask(self, alive, x):
        m = alive
        while m.dim() < x.dim() - 1:
            m = m.unsqueeze(-1)
        return m.unsqueeze(-1)

    def _cycle_ix(self, cycle):
        if not getattr(self, "graph_mix_per_cycle", False):
            return None
        n_c = int(getattr(self, "graph_cycles", 1) or 1)
        return int(min(max(int(cycle), 0), max(n_c - 1, 0)))

    def _lam_node(self, param, i, cycle=0):
        c = self._cycle_ix(cycle)
        if c is None:
            return param[i]
        return param[c, i]

    def _lam_pair(self, param, i, j, cycle=0):
        c = self._cycle_ix(cycle)
        if c is None:
            return param[i, j]
        return param[c, i, j]

    def _mixed_input(self, i, x0, states, msgs, emas, alive=None, cycle=0):
        incoming = self._incoming_msgs(i, msgs, emas)
        mix = self.graph_mix
        if (
            bool(getattr(self, "graph_mix_in_skip", False))
            and mix in ("softmax", "softmax_knorm", "attnres")
        ):
            return self._mix_residual(
                i, x0, states, incoming, alive, cycle=cycle,
            )
        if states[i] is None:
            x = x0
            query = x0
        else:
            mixed = (
                self._lam_node(self.graph_lam_self, i, cycle) * states[i]
                + self._lam_node(self.graph_lam_0, i, cycle) * x0
            )
            if alive is None:
                x = mixed
                query = states[i]
            else:
                m = self._as_feature_mask(alive, x0)
                x = torch.where(m, mixed, x0)
                query = torch.where(m, states[i], x0)
        foreign = self._mix_messages(i, incoming, query, cycle=cycle)
        if foreign is not None:
            x = x + foreign
        return x

    def _mix_residual(self, i, x0, states, incoming, alive=None, cycle=0):
        """One softmax over skip, embed, and mailbox messages (paper AttnRes)."""
        latest = [(j, m) for j, m, kind in incoming if kind != "ema"]
        streams = []
        tags = []
        if states[i] is not None:
            skip = states[i]
            if alive is not None:
                m = self._as_feature_mask(alive, x0)
                skip = torch.where(m, skip, x0)
            streams.append(skip)
            tags.append("skip")
        streams.append(x0)
        tags.append("embed")
        for j, msg in latest:
            streams.append(msg)
            tags.append(j)
        mixed = self._combine_residual_streams(i, streams, tags, cycle=cycle)
        if alive is not None:
            m = self._as_feature_mask(alive, x0)
            mixed = torch.where(m, mixed, x0)
        return mixed

    def _combine_residual_streams(self, i, streams, tags, cycle=0):
        mix = self.graph_mix
        if len(streams) == 1:
            return streams[0]
        if mix == "attnres":
            return self.graph_attnres_mix(i, streams, cycle=cycle)
        if mix in ("softmax", "softmax_knorm"):
            use = streams
            if mix == "softmax_knorm":
                kn = self.graph_mix_key_norm
                use = [kn(s) for s in streams]
            logits = []
            for tag in tags:
                if tag == "skip":
                    logits.append(self._lam_node(self.graph_lam_self, i, cycle))
                elif tag == "embed":
                    logits.append(self._lam_node(self.graph_lam_0, i, cycle))
                else:
                    logits.append(self._lam_pair(self.graph_lam_edge, i, tag, cycle))
            w = torch.softmax(torch.stack(logits, dim=0).float(), dim=0)
            w = w.to(dtype=use[0].dtype)
            acc = w[0] * use[0]
            for k in range(1, len(use)):
                acc = acc + w[k] * use[k]
            return acc
        raise RuntimeError(f"mix-in-skip does not support mix={mix!r}")

    def _cycle_adapter_slot(self, cycle):
        """Map Gauss–Seidel cycle → adapter table index, or None (identity)."""
        mode = str(getattr(self, "graph_cycle_index", "cway") or "cway")
        c = int(cycle)
        if mode == "rest":
            if c <= 0:
                return None
            n_s = 1
            emb = getattr(self, "graph_cycle_emb", None)
            if emb is not None:
                n_s = max(n_s, int(emb.shape[0]))
            film = getattr(self, "graph_cycle_film", None)
            if film is not None:
                n_s = max(n_s, int(film.gamma.shape[0]))
            lora = getattr(self, "graph_cycle_lora", None)
            if lora is not None:
                n_s = max(n_s, int(lora.B.shape[1]))
            return int(min(c - 1, max(n_s - 1, 0)))
        if mode == "binary":
            return 0 if c <= 0 else 1
        n_s = int(getattr(self, "graph_cycles", 1) or 1)
        emb = getattr(self, "graph_cycle_emb", None)
        if emb is not None:
            n_s = int(emb.shape[0])
        film = getattr(self, "graph_cycle_film", None)
        if film is not None:
            n_s = int(film.gamma.shape[0])
        lora = getattr(self, "graph_cycle_lora", None)
        if lora is not None:
            n_s = int(lora.B.shape[1])
        return int(min(max(c, 0), max(n_s - 1, 0)))

    def _apply_cycle_emb(self, x, cycle, node_i=None):
        """Zero-init cycle emb added after mix, outside the compiled node."""
        emb = getattr(self, "graph_cycle_emb", None)
        if emb is None:
            return x
        slot = self._cycle_adapter_slot(cycle)
        if slot is None:
            return x
        if emb.dim() == 3:
            # (slots, N, d)
            i = int(node_i if node_i is not None else 0)
            i = min(max(i, 0), emb.shape[1] - 1)
            return x + emb[slot, i]
        return x + emb[slot]

    def _apply_cycle_film(self, x, cycle):
        film = getattr(self, "graph_cycle_film", None)
        if film is None:
            return x
        slot = self._cycle_adapter_slot(cycle)
        if slot is None:
            return x
        return film(x, slot)

    def _apply_cycle_lora(self, x, cycle):
        lora = getattr(self, "graph_cycle_lora", None)
        if lora is None:
            return None
        slot = self._cycle_adapter_slot(cycle)
        if slot is None:
            return None
        return lora(x, slot)

    def _node_step(self, i, x0, states, msgs, emas, cos_sin, alive=None,
                   cycle=0):
        x = self._mixed_input(
            i, x0, states, msgs, emas, alive=alive, cycle=cycle,
        )
        x = self._apply_cycle_emb(x, cycle, node_i=i)
        x = self._apply_cycle_film(x, cycle)
        y = self._run_graph_mod(self._graph_node(i), x, cos_sin)
        delta = self._apply_cycle_lora(x, cycle)
        if delta is not None:
            y = y + delta
        return y

    def _node_step_compact(self, i, x0, states, msgs, emas, cos_sin,
                           tok_mask, alive=None, cycle=0):
        """Token-routed node: attend only among tokens at this node this step."""
        x = self._mixed_input(
            i, x0, states, msgs, emas, alive=alive, cycle=cycle,
        )
        x = self._apply_cycle_emb(x, cycle, node_i=i)
        x = self._apply_cycle_film(x, cycle)
        y = self._run_graph_mod(
            self._graph_node(i), x, cos_sin,
            tok_mask=tok_mask, compact_attn=True,
        )
        delta = self._apply_cycle_lora(x, cycle)
        if delta is not None:
            y = y + delta
        return y

    def _node_step_packed(self, i, x0, states, msgs, emas, cos_sin,
                          tok_mask, kv=None, alive=None, cycle=0):
        """Token-routed node: Q from mix at tok_mask, K/V from kv (shared H)."""
        x = self._mixed_input(
            i, x0, states, msgs, emas, alive=alive, cycle=cycle,
        )
        x = self._apply_cycle_emb(x, cycle, node_i=i)
        x = self._apply_cycle_film(x, cycle)
        if kv is not None:
            m = tok_mask.unsqueeze(-1)
            x = torch.where(m, x, kv)
        y = self._run_graph_mod(
            self._graph_node(i), x, cos_sin, kv=kv, tok_mask=tok_mask,
        )
        delta = self._apply_cycle_lora(x, cycle)
        if delta is not None:
            if tok_mask is not None:
                delta = delta * tok_mask.to(dtype=delta.dtype).unsqueeze(-1)
            y = y + delta
        return y

    def _graph_node(self, i):
        slots = self.loop_slots
        return self.layers[slots[i]]

    def _write_edges(self, i, states, msgs, emas, cos_sin, tok_mask=None,
                     compact_attn=False):
        n = self.graph_nodes
        use_ema = bool(getattr(self, "graph_edge_ema", False)) and emas is not None
        m = None if tok_mask is None else tok_mask.unsqueeze(-1)
        for dst in range(n):
            idx = self.graph_edge_index[i * n + dst]
            if idx < 0:
                continue
            if self.graph_edge_kind == "none" or not self.graph_edges:
                new_msg = states[i]
            else:
                new_msg = self._run_graph_mod(
                    self.graph_edges[idx], states[i], cos_sin,
                    tok_mask=tok_mask, compact_attn=compact_attn,
                )
            if use_ema:
                old = msgs[i][dst]
                if old is not None:
                    prev = emas[i][dst]
                    if prev is None:
                        new_ema = old
                    else:
                        # β·EMA + (1-β)·discarded latest. Default β=0.8 so
                        # early-cycle writes stay in the history stream.
                        decay = float(self.graph_ema_decay)
                        new_ema = decay * prev + (1.0 - decay) * old
                    if m is None:
                        emas[i][dst] = new_ema
                    else:
                        if emas[i][dst] is None:
                            emas[i][dst] = torch.zeros_like(new_ema)
                        emas[i][dst] = torch.where(m, new_ema, emas[i][dst])
            if m is None:
                msgs[i][dst] = new_msg
            else:
                if msgs[i][dst] is None:
                    msgs[i][dst] = torch.zeros_like(new_msg)
                msgs[i][dst] = torch.where(m, new_msg, msgs[i][dst])

    def _unembed(self, hidden):
        x = self.norm(hidden)
        return self.lm_head(x)[..., : self.config.vocab_size].float()

    def _readout(self, states, cos_sin=None, visits=None):
        kind = getattr(self, "graph_readout", "last")
        if kind == "cycmean":
            seq = visits if visits else states
            acc = seq[0]
            for s in seq[1:]:
                acc = acc + s
            return acc / len(seq)
        if kind in ("mean", "meanblock"):
            live = [s for s in states if s is not None]
            if not live:
                raise RuntimeError("graph mean readout: no node visited")
            acc = live[0]
            for s in live[1:]:
                acc = acc + s
            acc = acc / len(live)
            if kind == "meanblock":
                rb = getattr(self, "graph_read_block", None)
                if rb is not None:
                    acc = self._run_graph_mod(rb, acc, cos_sin)
            return acc
        if kind == "mix":
            w = torch.softmax(self.graph_read_logits.float(), dim=0)
            w = w.to(dtype=states[0].dtype)
            acc = w[0] * states[0]
            for i in range(1, len(states)):
                acc = acc + w[i] * states[i]
            return acc
        if kind == "logitmean":
            acc = self._unembed(states[0])
            for s in states[1:]:
                acc = acc + self._unembed(s)
            return acc / len(states)
        return states[-1]

    def _mix_messages(self, i, incoming, query, cycle=0):
        """Combine incoming messages. Identity skip / λ_0 stay outside."""
        if not incoming:
            return None
        mix = self.graph_mix
        # Mean/softmax/attn ignore the EMA stream so λ_ema=0 stays a no-op
        # there. Scalar/channel mix with λ_ema=0 is dead at t=0.
        latest = [(j, m) for j, m, kind in incoming if kind != "ema"]
        if mix in ("mean", "softmax", "softmax_knorm", "attn", "attnres"):
            if not latest:
                return None
        if mix == "mean":
            streams = [m for _, m in latest]
            acc = streams[0]
            for s in streams[1:]:
                acc = acc + s
            return acc / len(streams)
        if mix in ("softmax", "softmax_knorm"):
            streams = [m for _, m in latest]
            if mix == "softmax_knorm":
                kn = self.graph_mix_key_norm
                streams = [kn(s) for s in streams]
            logits = torch.stack(
                [self._lam_pair(self.graph_lam_edge, i, j, cycle) for j, _ in latest],
                dim=0,
            )
            w = torch.softmax(logits.float(), dim=0).to(dtype=streams[0].dtype)
            acc = w[0] * streams[0]
            for k in range(1, len(streams)):
                acc = acc + w[k] * streams[k]
            return acc
        if mix == "attn":
            streams = [m for _, m in latest]
            mix_mod = self.graph_attn_mix
            if isinstance(mix_mod, nn.ModuleList):
                c = self._cycle_ix(cycle)
                mix_mod = mix_mod[0 if c is None else c]
            return mix_mod(query, streams)
        if mix == "attnres":
            streams = [m for _, m in latest]
            return self.graph_attnres_mix(i, streams, cycle=cycle)
        lam_e = self.graph_lam_edge
        lam_ema = getattr(self, "graph_lam_ema", None)
        acc = None
        for j, m, kind in incoming:
            if kind == "ema":
                if lam_ema is None:
                    continue
                term = self._lam_pair(lam_ema, i, j, cycle) * m
            else:
                term = self._lam_pair(lam_e, i, j, cycle) * m
            acc = term if acc is None else acc + term
        return acc

    def _graph_sweep(self, x0, cos_sin, order, scales, sched):
        """One Gauss–Seidel (or Jacobi) pass. Fresh mailbox; does not unembed.

        If readout is cycmean, also returns every cycle's N node states
        (C×N tensors). Otherwise visits is empty.
        """
        n = self.graph_nodes
        cyc = self.graph_cycles
        states = [None] * n
        msgs = [[None] * n for _ in range(n)]
        emas = [[None] * n for _ in range(n)]
        last_i = order[-1]
        order_kind = getattr(self, "graph_order", "fixed")
        collect = getattr(self, "graph_readout", "last") == "cycmean"
        visits = []
        for c in range(cyc):
            last_cyc = c == cyc - 1
            if sched == "sync" and order_kind in ("fixed", "twopath"):
                new_states = [None] * n
                for i in order:
                    new_states[i] = self._node_step(
                        i, x0, states, msgs, emas, cos_sin, cycle=c,
                    )
                for i in order:
                    states[i] = new_states[i]
                if not last_cyc:
                    for i in order:
                        self._write_edges(i, states, msgs, emas, cos_sin)
            else:
                for k, i in enumerate(order):
                    y = self._node_step(
                        i, x0, states, msgs, emas, cos_sin, cycle=c,
                    )
                    if scales[k] is not None:
                        y = y * scales[k].to(dtype=y.dtype)
                    states[i] = y
                    if last_cyc and i == last_i:
                        continue
                    self._write_edges(i, states, msgs, emas, cos_sin)
            if collect:
                visits.extend(states[i] for i in range(n))
        return states, visits

    def _graph_forward(self, x0, cos_sin):
        n = self.graph_nodes
        states = [None] * n
        msgs = [[None] * n for _ in range(n)]
        emas = [[None] * n for _ in range(n)]
        order_kind = getattr(self, "graph_order", "fixed")
        if order_kind == "soft":
            return self._graph_forward_soft(x0, cos_sin, states, msgs, emas)
        if order_kind == "walk":
            return self._graph_forward_walk(x0, cos_sin, states, msgs, emas)
        if order_kind == "walkbfs":
            return self._graph_forward_walkbfs(x0, cos_sin, states, msgs, emas)
        if order_kind == "walkfree":
            return self._graph_forward_walkfree(x0, cos_sin, states, msgs, emas)
        if order_kind == "twopath":
            sched = getattr(self, "graph_sched", "async")
            if sched == "async":
                return self._graph_forward_twopath(
                    x0, cos_sin, states, msgs, emas,
                )
            # consist alt: Jacobi (sync) or reverse visit of unique nodes.
            # Catalog pick is CE-only; this matches rdmean consist_sync.
            order = self._visit_order()
            scales = [None] * n
            states, visits = self._graph_sweep(
                x0, cos_sin, order, scales, sched,
            )
            return self._readout(states, cos_sin, visits=visits)
        sched = getattr(self, "graph_sched", "async")
        if order_kind in ("perm", "router"):
            order, scales = self._learned_perm(x0)
        elif order_kind == "random":
            order = torch.randperm(n, device=x0.device).tolist()
            scales = [None] * n
        else:
            order = self._visit_order()
            scales = [None] * n
        states, visits = self._graph_sweep(x0, cos_sin, order, scales, sched)
        hidden = self._readout(states, cos_sin, visits=visits)
        if getattr(self, "graph_ensemble_reverse", False):
            fwd = list(range(n))
            rev = list(range(n - 1, -1, -1))
            other = rev if order != rev else fwd
            if other != order:
                other_states, other_visits = self._graph_sweep(
                    x0, cos_sin, other, [None] * n, sched,
                )
                hidden = (
                    hidden + self._readout(
                        other_states, cos_sin, visits=other_visits,
                    )
                ) * 0.5
        return hidden

    def _walk_pick(self, i, hidden, used):
        """Next node from node i's t=0 output. Hard unique STE pick."""
        row = self.graph_walk_heads[i](self._causal_order_pool(hidden))
        return self._ste_pick(row, used)

    def _scatter_bt(self, dst, mask, src, like):
        out = torch.zeros_like(like) if dst is None else dst.clone()
        out[mask] = src
        return out

    def _gather_current_hidden(self, states, current):
        ref = next(s for s in states if s is not None)
        h = ref.new_zeros(ref.shape)
        n = self.graph_nodes
        if current.dim() == 1:
            for i in range(n):
                mask = current == i
                if mask.any() and states[i] is not None:
                    h[mask] = states[i][mask]
            return h
        for i in range(n):
            mask = current == i
            if mask.any() and states[i] is not None:
                h = torch.where(mask.unsqueeze(-1), states[i], h)
        return h

    def _walk_rows(self, pooled, current):
        n = self.graph_nodes
        rows = pooled.new_zeros(*current.shape, n)
        for i in range(n):
            m = current == i
            if not m.any():
                continue
            rows[m] = self.graph_walk_heads[i](pooled[m]).to(dtype=rows.dtype)
        return rows

    def _graph_forward_walk(self, x0, cos_sin, states, msgs, emas):
        """Each cycle: start at A, then STE-pick next from that node's output."""
        grain = getattr(self, "graph_walk_grain", "batch")
        if grain == "seq":
            return self._graph_forward_walk_seq(x0, cos_sin, states, msgs, emas)
        if grain == "token":
            return self._graph_forward_walk_token(x0, cos_sin, states, msgs, emas)
        n = self.graph_nodes
        cyc = self.graph_cycles
        collect = getattr(self, "graph_readout", "last") == "cycmean"
        visits = []
        for c in range(cyc):
            last_cyc = c == cyc - 1
            used = torch.zeros(n, dtype=torch.bool, device=x0.device)
            used[0] = True
            i = 0
            scale = None
            for t in range(n):
                y = self._node_step(i, x0, states, msgs, emas, cos_sin)
                if scale is not None:
                    y = y * scale.to(dtype=y.dtype)
                states[i] = y
                last_slot = t == n - 1
                if not (last_cyc and last_slot):
                    self._write_edges(i, states, msgs, emas, cos_sin)
                if last_slot:
                    continue
                nxt, scale = self._walk_pick(i, states[i], used)
                used = used.clone()
                used[nxt] = True
                i = nxt
            if collect:
                visits.extend(states[j] for j in range(n))
        return self._readout(states, cos_sin, visits=visits)

    def _graph_forward_walk_seq(self, x0, cos_sin, states, msgs, emas):
        """Unique walk with a path per sequence. Split the batch by current node."""
        n = self.graph_nodes
        cyc = self.graph_cycles
        B = x0.shape[0]
        collect = getattr(self, "graph_readout", "last") == "cycmean"
        visits = []
        visited = [
            torch.zeros(B, dtype=torch.bool, device=x0.device) for _ in range(n)
        ]
        for c in range(cyc):
            last_cyc = c == cyc - 1
            used = torch.zeros(B, n, dtype=torch.bool, device=x0.device)
            used[:, 0] = True
            current = torch.zeros(B, dtype=torch.long, device=x0.device)
            scale = None
            for t in range(n):
                last_slot = t == n - 1
                for i in range(n):
                    mask = current == i
                    if not mask.any():
                        continue
                    x0_s = x0[mask]
                    states_s = [None if s is None else s[mask] for s in states]
                    msgs_s = [
                        [None if m is None else m[mask] for m in row]
                        for row in msgs
                    ]
                    emas_s = [
                        [None if e is None else e[mask] for e in row]
                        for row in emas
                    ]
                    y = self._node_step(
                        i, x0_s, states_s, msgs_s, emas_s, cos_sin,
                        alive=visited[i][mask],
                    )
                    if scale is not None:
                        y = y * scale[mask].to(dtype=y.dtype).view(-1, 1, 1)
                    states_s[i] = y
                    visited[i] = visited[i] | mask
                    if not (last_cyc and last_slot):
                        self._write_edges(i, states_s, msgs_s, emas_s, cos_sin)
                    states[i] = self._scatter_bt(states[i], mask, y, x0)
                    if last_cyc and last_slot:
                        continue
                    for dst in range(n):
                        if msgs_s[i][dst] is not None:
                            msgs[i][dst] = self._scatter_bt(
                                msgs[i][dst], mask, msgs_s[i][dst], x0,
                            )
                        if emas_s[i][dst] is not None:
                            emas[i][dst] = self._scatter_bt(
                                emas[i][dst], mask, emas_s[i][dst], x0,
                            )
                if last_slot:
                    continue
                hidden = self._gather_current_hidden(states, current)
                pooled = self._causal_order_pool(hidden, grain="seq")
                rows = self._walk_rows(pooled, current)
                nxt, scale = self._ste_pick_n(rows, used)
                used = used.clone()
                used.scatter_(1, nxt.unsqueeze(1), True)
                current = nxt
            if collect:
                visits.extend(states[j] for j in range(n))
        return self._readout(states, cos_sin, visits=visits)

    def _graph_forward_walk_token(self, x0, cos_sin, states, msgs, emas):
        """Unique walk per token. Packed MLP; K/V from the shared residual."""
        n = self.graph_nodes
        cyc = self.graph_cycles
        B, T = x0.shape[:2]
        collect = getattr(self, "graph_readout", "last") == "cycmean"
        visits = []
        visited = [
            torch.zeros(B, T, dtype=torch.bool, device=x0.device)
            for _ in range(n)
        ]
        for c in range(cyc):
            last_cyc = c == cyc - 1
            used = torch.zeros(B, T, n, dtype=torch.bool, device=x0.device)
            used[..., 0] = True
            current = torch.zeros(B, T, dtype=torch.long, device=x0.device)
            scale = None
            for t in range(n):
                last_slot = t == n - 1
                shared = (
                    self._gather_current_hidden(states, current)
                    if any(s is not None for s in states) else None
                )
                for i in range(n):
                    mask = current == i
                    if not mask.any():
                        continue
                    kv = None if (shared is None or bool(mask.all())) else shared
                    y = self._node_step_packed(
                        i, x0, states, msgs, emas, cos_sin,
                        tok_mask=mask, kv=kv, alive=visited[i],
                    )
                    if scale is not None:
                        y = y * scale.to(dtype=y.dtype).unsqueeze(-1)
                    if states[i] is None:
                        states[i] = torch.zeros_like(x0)
                    states[i] = torch.where(mask.unsqueeze(-1), y, states[i])
                    visited[i] = visited[i] | mask
                    if not (last_cyc and last_slot):
                        self._write_edges(
                            i, states, msgs, emas, cos_sin, tok_mask=mask,
                        )
                if last_slot:
                    continue
                hidden = self._gather_current_hidden(states, current)
                rows = self._walk_rows(hidden, current)
                nxt, scale = self._ste_pick_n(rows, used)
                used = used.clone()
                used.scatter_(-1, nxt.unsqueeze(-1), True)
                current = nxt
            if collect:
                visits.extend(states[j] for j in range(n))
        return self._readout(states, cos_sin, visits=visits)

    def _walk_commit_perm(self, i, hidden, used):
        """STE permutation of remaining nodes from node i's t=0 output."""
        row = self.graph_walk_heads[i](self._causal_order_pool(hidden))
        rest = []
        scales = []
        used = used.clone()
        n_left = int((~used).sum().item())
        for _ in range(n_left):
            idx, scale = self._ste_pick(row, used)
            used = used.clone()
            used[idx] = True
            rest.append(idx)
            scales.append(scale)
        return rest, scales

    def _graph_forward_walkbfs(self, x0, cos_sin, states, msgs, emas):
        """Start node commits the rest of the cycle; next cycle starts at first child.

        Complete-graph BFS: A's children are all remaining nodes. Cycle 2 is
        ordered by C (A's first child), not by A again.
        """
        n = self.graph_nodes
        cyc = self.graph_cycles
        collect = getattr(self, "graph_readout", "last") == "cycmean"
        visits = []
        start = 0
        for c in range(cyc):
            last_cyc = c == cyc - 1
            used = torch.zeros(n, dtype=torch.bool, device=x0.device)
            used[start] = True
            y = self._node_step(start, x0, states, msgs, emas, cos_sin)
            states[start] = y
            rest, scales = self._walk_commit_perm(start, states[start], used)
            last_alone = last_cyc and not rest
            if not last_alone:
                self._write_edges(start, states, msgs, emas, cos_sin)
            for k, nxt in enumerate(rest):
                y = self._node_step(nxt, x0, states, msgs, emas, cos_sin)
                y = y * scales[k].to(dtype=y.dtype)
                states[nxt] = y
                last_slot = k == len(rest) - 1
                if not (last_cyc and last_slot):
                    self._write_edges(nxt, states, msgs, emas, cos_sin)
            if rest:
                start = rest[0]
            if collect:
                visits.extend(states[j] for j in range(n) if states[j] is not None)
        return self._readout(states, cos_sin, visits=visits)

    def _graph_forward_walkfree(self, x0, cos_sin, states, msgs, emas):
        """Greedy STE next node; repeats allowed. C cycles = N*C visits."""
        grain = getattr(self, "graph_walk_grain", "batch")
        if grain == "token":
            return self._graph_forward_walkfree_token(
                x0, cos_sin, states, msgs, emas,
            )
        n = self.graph_nodes
        cyc = self.graph_cycles
        n_visits = n * cyc
        collect = getattr(self, "graph_readout", "last") == "cycmean"
        visits = []
        unused = torch.zeros(n, dtype=torch.bool, device=x0.device)
        i = 0
        scale = None
        for t in range(n_visits):
            y = self._node_step(i, x0, states, msgs, emas, cos_sin)
            if scale is not None:
                y = y * scale.to(dtype=y.dtype)
            states[i] = y
            last_slot = t == n_visits - 1
            if not last_slot:
                self._write_edges(i, states, msgs, emas, cos_sin)
                nxt, scale = self._walk_pick(i, states[i], unused)
                i = nxt
            if collect:
                visits.append(y)
        return self._readout(states, cos_sin, visits=visits)

    def _graph_forward_walkfree_token(self, x0, cos_sin, states, msgs, emas):
        """Per-token next node, repeats allowed. Packed MLP; K/V from shared H."""
        n = self.graph_nodes
        cyc = self.graph_cycles
        B, T = x0.shape[:2]
        n_visits = n * cyc
        collect = getattr(self, "graph_readout", "last") == "cycmean"
        visits = []
        unused = torch.zeros(B, T, n, dtype=torch.bool, device=x0.device)
        current = torch.zeros(B, T, dtype=torch.long, device=x0.device)
        scale = None
        visited = [
            torch.zeros(B, T, dtype=torch.bool, device=x0.device)
            for _ in range(n)
        ]
        for t in range(n_visits):
            last_slot = t == n_visits - 1
            shared = (
                self._gather_current_hidden(states, current)
                if any(s is not None for s in states) else None
            )
            for i in range(n):
                mask = current == i
                if not mask.any():
                    continue
                kv = None if (shared is None or bool(mask.all())) else shared
                y = self._node_step_packed(
                    i, x0, states, msgs, emas, cos_sin,
                    tok_mask=mask, kv=kv, alive=visited[i],
                )
                if scale is not None:
                    y = y * scale.to(dtype=y.dtype).unsqueeze(-1)
                if states[i] is None:
                    states[i] = torch.zeros_like(x0)
                states[i] = torch.where(mask.unsqueeze(-1), y, states[i])
                visited[i] = visited[i] | mask
                if not last_slot:
                    self._write_edges(
                        i, states, msgs, emas, cos_sin, tok_mask=mask,
                    )
            if collect:
                visits.append(self._gather_current_hidden(states, current))
            if last_slot:
                continue
            hidden = self._gather_current_hidden(states, current)
            rows = self._walk_rows(hidden, current)
            nxt, scale = self._ste_pick_n(rows, unused)
            current = nxt
        return self._readout(states, cos_sin, visits=visits)

    def _two_paths(self):
        """First two catalog Hamiltonians (tests / default K=2)."""
        cat = self._npath_catalog()
        return cat[0], cat[1]

    def _npath_catalog(self):
        """K Hamiltonians over the middle, with a shared prefix/suffix.

        rev (default): identity, reverse-middle, then rotations of middle.
        rotate: cyclic rotations of middle (path 0 = identity).
        swap: identity, then adjacent transpositions of middle.
        """
        n = self.graph_nodes
        pre = int(getattr(self, "graph_path_prefix", 2))
        suf = int(getattr(self, "graph_path_suffix", 2))
        k = int(getattr(self, "graph_npaths", 2))
        kind = getattr(self, "graph_path_catalog", "rev")
        mid = list(range(pre, n - suf))
        prefix = list(range(pre))
        suffix = list(range(n - suf, n))
        if kind == "rotate":
            paths = []
            nmid = max(len(mid), 1)
            for i in range(k):
                r = i % nmid
                m = mid[r:] + mid[:r]
                paths.append(prefix + m + suffix)
            return paths
        if kind == "swap":
            paths = []
            nmid = len(mid)
            npairs = max(nmid - 1, 1)
            for i in range(k):
                m = list(mid)
                if i > 0 and nmid >= 2:
                    j = (i - 1) % npairs
                    m[j], m[j + 1] = m[j + 1], m[j]
                paths.append(prefix + m + suffix)
            return paths
        paths = []
        for i in range(k):
            if i == 0:
                m = list(mid)
            elif i == 1:
                m = list(reversed(mid))
            else:
                r = (i - 1) % max(len(mid), 1)
                m = mid[r:] + mid[:r]
            paths.append(prefix + m + suffix)
        return paths

    def _reset_path_counts(self, attr):
        k = int(getattr(self, "graph_npaths", 0) or 0)
        if k < 2:
            setattr(self, attr, None)
            return
        setattr(self, attr, torch.zeros(k))

    def reset_path_eval_counts(self):
        self._reset_path_counts("_path_eval_counts")

    def reset_path_train_counts(self):
        self._reset_path_counts("_path_train_counts")

    def _path_frac(self, attr):
        c = getattr(self, attr, None)
        if c is None:
            return None
        s = float(c.sum().item())
        if s <= 0:
            return None
        return [float(x) / s for x in c.tolist()]

    def path_eval_frac(self):
        return self._path_frac("_path_eval_counts")

    def path_train_frac(self):
        return self._path_frac("_path_train_counts")

    def _record_path_pick(self, pick):
        attr = "_path_train_counts" if self.training else "_path_eval_counts"
        c = getattr(self, attr, None)
        if c is None:
            k = int(getattr(self, "graph_npaths", 0) or 0)
            if k < 2:
                return
            c = torch.zeros(k)
            setattr(self, attr, c)
        pick = pick.reshape(-1).long()
        if c.device != pick.device:
            c = c.to(device=pick.device)
            setattr(self, attr, c)
        ones = torch.ones(pick.shape[0], device=pick.device, dtype=c.dtype)
        c.scatter_add_(0, pick, ones)

    def _stash_path_balance(self, logits, idx):
        """Switch-style aux: K · Σ f_i P_i. f is hard assignment (stop-grad)."""
        if not self.training:
            self._path_balance_loss = None
            return
        p = torch.softmax(logits.float(), dim=-1)
        k = p.shape[-1]
        hard = F.one_hot(idx.reshape(-1), k).to(dtype=p.dtype)
        f = hard.mean(dim=0)
        P = p.reshape(-1, k).mean(dim=0)
        self._path_balance_loss = k * (f.detach() * P).sum()

    def _graph_forward_twopath(self, x0, cos_sin, states, msgs, emas):
        """Seq/token pick among K Hamiltonians with a shared prefix/suffix.

        Default prefix=2 suffix=2 K=2 is ABCD EF vs ABDC EF. Seq grain: one
        path per sequence from that row's token 0 after the prefix (in-sequence
        attention stays full). Token grain: each token scores h_t. dense attn:
        split slots take K/V from a Jacobi snapshot of each token's last
        residual; unsplit slots stay node self-attn.
        """
        attn = getattr(self, "graph_walk_attn", "packed")
        compact = attn == "compact"
        dense = attn == "dense"
        grain = getattr(self, "graph_walk_grain", "batch")
        n = self.graph_nodes
        cyc = self.graph_cycles
        B, T = x0.shape[:2]
        prefix = int(getattr(self, "graph_path_prefix", 2))
        paths = self._npath_catalog()
        catalog = torch.tensor(paths, device=x0.device, dtype=torch.long)
        collect = getattr(self, "graph_readout", "last") == "cycmean"
        visits = []
        visited = [
            torch.zeros(B, T, dtype=torch.bool, device=x0.device)
            for _ in range(n)
        ]
        recorded = False
        latest = x0
        for c in range(cyc):
            last_cyc = c == cyc - 1
            path = None
            scale = None
            for s in range(n):
                last_slot = s == n - 1
                if s == prefix:
                    if prefix == 0:
                        hidden = x0
                    else:
                        hidden = self._gather_current_hidden(
                            states, torch.full(
                                (B, T), paths[0][prefix - 1],
                                dtype=torch.long, device=x0.device,
                            ),
                        )
                    force = getattr(self, "graph_path_force", None)
                    if force is not None:
                        idx = int(force) % max(len(paths), 1)
                        if grain == "seq":
                            path = torch.full(
                                (B,), idx, device=x0.device, dtype=torch.long,
                            )
                        else:
                            path = torch.full(
                                (B, T), idx, device=x0.device, dtype=torch.long,
                            )
                        scale = torch.ones(
                            path.shape, device=x0.device, dtype=x0.dtype,
                        )
                    else:
                        if grain == "seq":
                            pooled = self._causal_order_pool(hidden, grain="seq")
                            logits = self.graph_path_router(pooled.float())
                        else:
                            logits = self.graph_path_router(hidden.float())
                        used = torch.zeros(
                            *logits.shape, dtype=torch.bool, device=logits.device,
                        )
                        path, scale = self._ste_pick_n(logits, used)
                        if not recorded:
                            self._stash_path_balance(logits, path)
                    if path.dim() == 1:
                        path = path.unsqueeze(1).expand(B, T)
                        scale = scale.unsqueeze(1).expand(B, T)
                    if not recorded:
                        picks = path[:, 0] if grain == "seq" else path.reshape(-1)
                        if force is None:
                            self._record_path_pick(picks)
                        recorded = True
                if s >= prefix:
                    current = catalog[path, s]
                else:
                    current = torch.full(
                        (B, T), paths[0][s], dtype=torch.long, device=x0.device,
                    )
                shared = None
                if dense:
                    shared = latest
                elif (not compact) and any(st is not None for st in states):
                    shared = self._gather_current_hidden(states, current)
                for i in range(n):
                    mask = current == i
                    if not mask.any():
                        continue
                    if compact:
                        y = self._node_step_compact(
                            i, x0, states, msgs, emas, cos_sin,
                            tok_mask=mask, alive=visited[i],
                        )
                    else:
                        kv = None if (shared is None or bool(mask.all())) else shared
                        y = self._node_step_packed(
                            i, x0, states, msgs, emas, cos_sin,
                            tok_mask=mask, kv=kv, alive=visited[i],
                        )
                    if scale is not None and s >= prefix:
                        y = y * scale.to(dtype=y.dtype).unsqueeze(-1)
                    if states[i] is None:
                        states[i] = torch.zeros_like(x0)
                    states[i] = torch.where(mask.unsqueeze(-1), y, states[i])
                    visited[i] = visited[i] | mask
                    if dense:
                        latest = torch.where(mask.unsqueeze(-1), y, latest)
                    if not (last_cyc and last_slot):
                        self._write_edges(
                            i, states, msgs, emas, cos_sin, tok_mask=mask,
                            compact_attn=compact,
                        )
            if collect:
                visits.extend(states[j] for j in range(n))
        return self._readout(states, cos_sin, visits=visits)

    def _graph_forward_soft(self, x0, cos_sin, states, msgs, emas):
        """Every slot: run all N nodes, blend by softmax, write from the blend."""
        n = self.graph_nodes
        cyc = self.graph_cycles
        collect = getattr(self, "graph_readout", "last") == "cycmean"
        visits = []
        fire = self.graph_fire_logits.float()
        for c in range(cyc):
            last_cyc = c == cyc - 1
            for t in range(n):
                p = torch.softmax(fire[t], dim=0).to(dtype=x0.dtype)
                cands = [
                    self._node_step(i, x0, states, msgs, emas, cos_sin)
                    for i in range(n)
                ]
                new_states = [None] * n
                for i in range(n):
                    old = states[i] if states[i] is not None else x0
                    new_states[i] = (1.0 - p[i]) * old + p[i] * cands[i]
                states = new_states
                if last_cyc and t == n - 1:
                    continue
                for i in range(n):
                    self._write_edges(i, states, msgs, emas, cos_sin)
            if collect:
                visits.extend(states[j] for j in range(n))
        return self._readout(states, cos_sin, visits=visits)

    def sequential_decode(self, idx, prefix_after=None, pos_start=0):
        """Logits, final hidden (pre-unembed), prefix hidden after k slots.

        Prefix is the residual after `prefix_after` applications (default
        `max(1, n_slots//2)`), same order as `loop_slots`. `pos_start` indexes
        RoPE so a token crop keeps its original positions. Eval still unembeds
        the last hidden.
        """
        B, T = idx.size()
        start = int(pos_start)
        cos_sin = self.cos[:, start:start + T], self.sin[:, start:start + T]
        x = self.embed_tokens(idx)
        drop_p = self.loop_drop_p if self.training else 0.0
        alias = self.loop_alias
        n_slots = len(self.loop_slots)
        depth = 0 if prefix_after is None else int(prefix_after)
        if depth > 0:
            mid_after = max(1, min(depth, n_slots - 1 if n_slots > 1 else 1))
        else:
            mid_after = max(1, n_slots // 2)
        prefix = None
        for t, i in enumerate(self.loop_slots):
            if drop_p > 0.0 and alias and i in alias:
                if torch.rand((), device=x.device) < drop_p:
                    i = alias[i]
            x = self.layers[i](x, cos_sin)
            if t + 1 == mid_after:
                prefix = x
        logits = self._unembed(x)
        return logits, x, prefix

    def forward(self, idx, targets=None, loss_reduction="mean"):
        if getattr(self, "huginn_core_n", 0) > 0:
            from .huginn import huginn_decode

            logits = huginn_decode(self, idx)
        elif self.graph_nodes > 0:
            B, T = idx.size()
            cos_sin = self.cos[:, :T], self.sin[:, :T]
            x = self.embed_tokens(idx)
            x = self._graph_forward(x, cos_sin)
            if getattr(self, "graph_readout", "last") == "logitmean":
                logits = x
            else:
                logits = self._unembed(x)
        else:
            logits, _, _ = self.sequential_decode(idx)
        if targets is not None:
            return F.cross_entropy(
                logits.view(-1, logits.size(-1)),
                targets.view(-1),
                ignore_index=-1,
                reduction=loss_reduction,
            )
        return logits

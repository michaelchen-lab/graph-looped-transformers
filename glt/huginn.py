"""Huginn / recurrent-depth baseline (Geiping et al. 2025, arXiv:2502.05171).

Prelude → shared core × r (concat adapter injects prelude state every step)
→ coda. Unique blocks fill the size-matched cap; r only unrolls.

Drop one unique block from the sequential ladder rung so the concat
adapter fits, then widen core SwiGLU to the same unique-param cap as
the graph CD cell at that width.

S: (1, 1, 1) at d=512 — 4-layer rung minus one. Core FF 9388 fills 74.3M.
M: (1, 3, 1) at d=768 — 6-layer rung minus one. Core FF 11606 fills 180M.
L: (2, 5, 2) at d=1280 — 10-layer rung minus one. Core FF 10295 fills 443M.
XL: (4, 8, 3) at d=2048 — paper (2, 4, 2) at 16 unique minus one.
Core SwiGLU h=8149 spends the leftover under the 1.112B cap.
"""
from __future__ import annotations

import copy
import math

import torch
import torch.nn as nn

from .graph_loop import (
    XL_PARAM_CAP, _init_like_gpt, graph_forward_flops_per_token,
    linear_flops_per_token,
)
from .model import Block, GPTConfig


# Paper (2, 4, 2) ratio at this cell: 4 + 8 + 3 = 15 unique XL blocks.
HUGINN_PRELUDE = 4
HUGINN_CORE = 8
HUGINN_CODA = 3
# 8 core MLPs × 3 × 2048 × 981 + adapter = fill; unique 1,112,061,952.
XL_HUGINN_CORE_FF = 8149
XL_HUGINN_PARAMS = 1_112_061_952
# L ladder rung is 10 unique; drop one for the adapter → 9 = (2, 5, 2).
L_HUGINN_PRELUDE = 2
L_HUGINN_CORE = 5
L_HUGINN_CODA = 2
# 5 core MLPs × 3 × 1280 × 5815 + adapter = fill; unique 442,792,960.
L_HUGINN_CORE_FF = 10295
L_HUGINN_PARAMS = 442_792_960
L_PARAM_CAP = 442_811_392
# M ladder rung is 6 unique; drop one → 5 = (1, 3, 1).
M_HUGINN_PRELUDE = 1
M_HUGINN_CORE = 3
M_HUGINN_CODA = 1
M_HUGINN_CORE_FF = 11606
M_HUGINN_PARAMS = 179_909_376
M_PARAM_CAP = 179_915_520
# S ladder rung is 4 unique; drop one → 3 = (1, 1, 1).
S_HUGINN_PRELUDE = 1
S_HUGINN_CORE = 1
S_HUGINN_CODA = 1
S_HUGINN_CORE_FF = 9388
S_HUGINN_PARAMS = 74_323_456
S_PARAM_CAP = 74_324_480
S0_STD = math.sqrt(2.0 / 5.0)
POISSON_SIGMA = 0.5


def is_huginn(model) -> bool:
    return int(getattr(model, "huginn_core_n", 0) or 0) > 0


def split_for_width(n_embd: int) -> tuple[int, int, int]:
    """Default (prelude, core, coda) at this residual width."""
    d = int(n_embd)
    if d >= 2048:
        return HUGINN_PRELUDE, HUGINN_CORE, HUGINN_CODA
    if d == 1280:
        return L_HUGINN_PRELUDE, L_HUGINN_CORE, L_HUGINN_CODA
    if d == 768:
        return M_HUGINN_PRELUDE, M_HUGINN_CORE, M_HUGINN_CODA
    if d == 512:
        return S_HUGINN_PRELUDE, S_HUGINN_CORE, S_HUGINN_CODA
    raise ValueError(
        f"no locked Huginn split at d={d}; use S (512), M (768), L (1280), or XL (2048)"
    )


def default_core_ff(cfg, inject: str = "concat") -> int:
    """Widen core SwiGLU on the locked concat cells. Else keep the spec."""
    if str(inject) != "concat":
        return int(cfg.intermediate_size)
    d = int(cfg.n_embd)
    if d >= 2048:
        return XL_HUGINN_CORE_FF
    if d == 1280:
        return L_HUGINN_CORE_FF
    if d == 768:
        return M_HUGINN_CORE_FF
    if d == 512:
        return S_HUGINN_CORE_FF
    return int(cfg.intermediate_size)


def sample_recurrence(mean_r, bptt_k, training, scheme="fixed", device=None):
    """Return (n_no_grad, n_with_grad). Sum is the unroll used this step.

    `bptt_k <= 0` is full BPTT. `scheme=poisson` is the paper's log-normal
    Poisson with σ=1/2. Eval is always a fixed `mean_r` with no truncation.
    Under torchrun the pair is broadcast from rank 0 (locked-step sampling).
    """
    mean_r = max(1, int(mean_r))
    if not training:
        return 0, mean_r
    k_cap = mean_r if int(bptt_k) <= 0 else min(int(bptt_k), mean_r)
    if str(scheme) == "fixed":
        n, k = mean_r - k_cap, k_cap
    elif str(scheme) == "poisson":
        t = max(mean_r - k_cap, 0)
        s = k_cap
        mu = math.log(max(t + s, 1)) - (POISSON_SIGMA ** 2 / 2)
        rate = float(torch.empty((), device="cpu").log_normal_(mu, POISSON_SIGMA))
        p = int(torch.poisson(torch.tensor(rate, dtype=torch.float)).item()) + 1
        n = max(p - s, 0)
        k = min(s, p)
    else:
        raise ValueError(f"huginn train-r must be fixed|poisson, got {scheme!r}")
    if n + k < 1:
        n, k = 0, 1
    if device is not None:
        try:
            import torch.distributed as dist
            if dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1:
                pair = torch.tensor([n, k], device=device, dtype=torch.long)
                dist.broadcast(pair, 0)
                n, k = int(pair[0]), int(pair[1])
        except Exception:
            pass
    return n, k


def initialize_state(embeds, kind="random"):
    kind = str(kind)
    if kind == "embed":
        return embeds.clone()
    if kind == "zero":
        return torch.zeros_like(embeds)
    if kind != "random":
        raise ValueError(f"huginn s0 must be random|embed|zero, got {kind!r}")
    s = torch.empty_like(embeds)
    nn.init.trunc_normal_(s, mean=0.0, std=S0_STD, a=-3 * S0_STD, b=3 * S0_STD)
    return s


def _core_step(model, state, embeds, cos_sin):
    inject = getattr(model, "huginn_inject", "concat")
    if inject == "concat":
        adapter = model.huginn_adapter
        state = adapter(torch.cat([state, embeds], dim=-1))
    elif inject == "add":
        state = state + embeds
    else:
        raise ValueError(f"huginn inject must be concat|add, got {inject!r}")
    n_p = int(model.huginn_prelude_n)
    n_r = int(model.huginn_core_n)
    for i in range(n_p, n_p + n_r):
        state = model.layers[i](state, cos_sin)
    return state


def huginn_decode(model, idx):
    """Logits. Train samples r; eval uses fixed `huginn_r`."""
    B, T = idx.size()
    cos_sin = model.cos[:, :T], model.sin[:, :T]
    embeds = model.embed_tokens(idx)
    n_p = int(model.huginn_prelude_n)
    n_r = int(model.huginn_core_n)
    n_c = int(model.huginn_coda_n)
    for i in range(n_p):
        embeds = model.layers[i](embeds, cos_sin)

    state = initialize_state(embeds, getattr(model, "huginn_s0", "random"))
    n_no_grad, n_grad = sample_recurrence(
        model.huginn_r,
        getattr(model, "huginn_bptt_k", 0),
        model.training,
        getattr(model, "huginn_train_r", "fixed"),
        device=idx.device,
    )
    model.huginn_last_r = int(n_no_grad + n_grad)

    if n_no_grad:
        with torch.no_grad():
            for _ in range(n_no_grad):
                state = _core_step(model, state, embeds, cos_sin)

    def _step(s, e):
        return _core_step(model, s, e, cos_sin)

    use_ckpt = bool(model.training and getattr(model, "huginn_checkpoint", True))
    for _ in range(n_grad):
        if use_ckpt:
            from torch.utils.checkpoint import checkpoint

            state = checkpoint(_step, state, embeds, use_reentrant=False)
        else:
            state = _step(state, embeds)

    # Same RMSNorm as the unembed, matching Huginn ln_f used twice.
    state = model.norm(state)
    for i in range(n_p + n_r, n_p + n_r + n_c):
        state = model.layers[i](state, cos_sin)
    return model._unembed(state)


def huginn_forward_flops(model, r=None):
    """Linear matmul FLOP / token. Embed / unembed omitted (same as graph)."""
    if not is_huginn(model):
        raise ValueError("huginn_forward_flops needs apply_huginn")
    r = int(model.huginn_r if r is None else r)
    n_p = int(model.huginn_prelude_n)
    n_r = int(model.huginn_core_n)
    n_c = int(model.huginn_coda_n)
    flop = 0
    for i in range(n_p):
        flop += linear_flops_per_token(model.layers[i])
    core = 0
    adapter = getattr(model, "huginn_adapter", None)
    if adapter is not None:
        core += linear_flops_per_token(adapter)
    for i in range(n_p, n_p + n_r):
        core += linear_flops_per_token(model.layers[i])
    flop += r * core
    for i in range(n_p + n_r, n_p + n_r + n_c):
        flop += linear_flops_per_token(model.layers[i])
    return flop


def headline_graph_flops(cycles=8):
    """N=7 C=`cycles` skinny FFN edges. Same accounting as graph_forward."""
    return graph_cell_flops("XL", cycles)


def graph_cell_flops(size="XL", cycles=8):
    """Linear FLOP / token of the locked graph CD cell at this size."""
    from .configs import shape_for
    from .graph_loop import apply_graph_loop
    from .model import GPT

    size = str(size).upper()
    if size == "XL":
        n_layer, n_nodes, node_ff, edge_ff = 16, 7, 0, 0
    elif size == "L":
        n_layer, n_nodes, node_ff, edge_ff = 10, 6, 5530, 1136
    else:
        raise ValueError(f"graph_cell_flops size must be L or XL, got {size!r}")
    spec = shape_for(n_layer)
    cfg = GPTConfig(
        n_layer=n_layer,
        n_embd=spec["n_embd"],
        n_head=spec["n_head"],
        n_kv_head=spec["n_kv_head"],
        intermediate_size=spec["intermediate_size"],
        head_dim=spec["head_dim"],
    )
    with torch.device("meta"):
        m = GPT(cfg)
        apply_graph_loop(
            m, n_nodes, int(cycles), "ffn", checkpoint=False,
            node_ff=node_ff, edge_ff=edge_ff,
        )
        return graph_forward_flops_per_token(m)


def matching_graph_flops(model, cycles=8):
    """Iso-FLOP target: graph CD cell at the same residual width."""
    d = int(model.config.n_embd)
    if d >= 2048:
        return graph_cell_flops("XL", cycles)
    if d == 1280:
        return graph_cell_flops("L", cycles)
    raise ValueError(f"no graph iso-FLOP target at d={d}")


def r_for_isoflop(model, target_flops, r_max=64):
    """Integer r minimizing |huginn FLOP − target|."""
    target = float(target_flops)
    best_r, best_err = 1, float("inf")
    for r in range(1, int(r_max) + 1):
        err = abs(huginn_forward_flops(model, r) - target)
        if err < best_err:
            best_r, best_err = r, err
    return best_r


def apply_huginn(
    model,
    prelude=HUGINN_PRELUDE,
    core=HUGINN_CORE,
    coda=HUGINN_CODA,
    r=8,
    core_ff=0,
    inject="concat",
    s0="random",
    train_r="fixed",
    bptt_k=0,
    checkpoint=True,
    isoflop_cycles=0,
):
    """Split `model.layers` into prelude / core / coda and attach the adapter.

    `core_ff=0` uses `default_core_ff`. `isoflop_cycles>0` sets `r` so linear
    FLOPs match the same-width graph CD cell at that C (N=7 XL / N=6 L).
    """
    prelude = int(prelude)
    core = int(core)
    coda = int(coda)
    r = int(r)
    inject = str(inject)
    s0 = str(s0)
    train_r = str(train_r)
    bptt_k = int(bptt_k)
    isoflop_cycles = int(isoflop_cycles)
    if prelude < 1 or core < 1 or coda < 1:
        raise ValueError(
            f"huginn prelude/core/coda must be ≥1, got {prelude}/{core}/{coda}"
        )
    if inject not in ("concat", "add"):
        raise ValueError(f"huginn inject must be concat|add, got {inject!r}")
    if s0 not in ("random", "embed", "zero"):
        raise ValueError(f"huginn s0 must be random|embed|zero, got {s0!r}")
    if train_r not in ("fixed", "poisson"):
        raise ValueError(f"huginn train-r must be fixed|poisson, got {train_r!r}")
    if r < 1 and isoflop_cycles < 1:
        raise ValueError("huginn needs --huginn-r ≥ 1 or --huginn-isoflop-cycles ≥ 1")
    n_need = prelude + core + coda
    if (
        len(model.layers) < n_need
        and (prelude, core, coda) == (HUGINN_PRELUDE, HUGINN_CORE, HUGINN_CODA)
    ):
        prelude, core, coda = split_for_width(model.config.n_embd)
        n_need = prelude + core + coda
    if len(model.layers) < n_need:
        raise ValueError(
            f"huginn needs {n_need} unique blocks "
            f"({prelude}+{core}+{coda}), have {len(model.layers)}"
        )

    cfg = model.config
    ff = int(core_ff) if int(core_ff) > 0 else default_core_ff(cfg, inject)
    device = model.get_device()
    dtype = model.embed_tokens.weight.dtype
    std = cfg.n_embd ** -0.5
    on_meta = device.type == "meta"

    kept = list(model.layers)[:n_need]
    prelude_mods = kept[:prelude]
    core_src = kept[prelude:prelude + core]
    coda_mods = kept[prelude + core:]

    if ff != int(cfg.intermediate_size):
        core_cfg = copy.copy(cfg)
        core_cfg.n_layer = 1
        core_cfg.intermediate_size = ff
        core_mods = []
        for _ in range(core):
            b = Block(core_cfg).to(device=device, dtype=dtype)
            if not on_meta:
                _init_like_gpt(b, std)
            core_mods.append(b)
    else:
        core_mods = list(core_src)

    adapter = None
    if inject == "concat":
        adapter = nn.Linear(cfg.n_embd * 2, cfg.n_embd, bias=False)
        adapter = adapter.to(device=device, dtype=dtype)
        if not on_meta:
            nn.init.normal_(adapter.weight, mean=0.0, std=(2 * cfg.n_embd) ** -0.5)

    model.layers = nn.ModuleList(prelude_mods + core_mods + coda_mods)
    model.loop_slots = list(range(n_need))
    model.config.n_layer = n_need
    model.huginn_prelude_n = prelude
    model.huginn_core_n = core
    model.huginn_coda_n = coda
    model.huginn_core_ff = ff
    model.huginn_inject = inject
    model.huginn_s0 = s0
    model.huginn_train_r = train_r
    model.huginn_bptt_k = bptt_k
    model.huginn_checkpoint = bool(checkpoint)
    if adapter is None and "huginn_adapter" in model._modules:
        del model._modules["huginn_adapter"]
    model.huginn_adapter = adapter

    if isoflop_cycles > 0:
        target = matching_graph_flops(model, isoflop_cycles)
        r = r_for_isoflop(model, target)
        flop = huginn_forward_flops(model, r)
        print(
            f"huginn isoflop C={isoflop_cycles} → r={r} "
            f"({flop:,} vs graph {int(target):,})",
            flush=True,
        )
    if r < 1:
        raise ValueError(f"huginn r must be ≥ 1, got {r}")
    model.huginn_r = r
    model.huginn_isoflop_cycles = isoflop_cycles
    model.huginn_last_r = r

    n_total, _ = model.num_params()
    d = int(cfg.n_embd)
    caps = (
        (2048, XL_PARAM_CAP, "XL"),
        (1280, L_PARAM_CAP, "L"),
        (768, M_PARAM_CAP, "M"),
        (512, S_PARAM_CAP, "S"),
    )
    for width, cap, tag in caps:
        if d >= width if width == 2048 else d == width:
            if n_total > cap:
                raise ValueError(
                    f"huginn unique params {n_total:,} exceed {tag} cap {cap:,}"
                )
            break
    return r

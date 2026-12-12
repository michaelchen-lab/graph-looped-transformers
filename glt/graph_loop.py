"""All-to-all looped residual graph (GRAPH_LOOP.md).

N unique XL-width nodes, N² directed edges (self-loops on), C round-robin
cycles. Mix is 55-style unbounded scalars, per-channel λ ∈ R^d, softmax
over incoming messages, mean of incoming messages, GAT-style attn mix,
softmax with RMSNorm'd messages, or AttnRes (learned per-node query).
Edge writes start at 0. Edges may share one mini-block (or self/fwd/bwd).
share=half ties node i with i+N/2 and edge (s,d) with (s+N/2, d+N/2).
"""
from __future__ import annotations

import copy

import torch
import torch.nn as nn

from .model import (
    AttnEdge, Block, GPTConfig, GraphAttnMix, GraphAttnResMix,
    GraphCycleFiLM, GraphCycleLora, LinearEdge, MlpEdge, RMSNorm,
)


# Skinny attn+MLP on the XL stream: 8q/4kv hd=128, SwiGLU h=1472 (~15.34M).
XL_EDGE_HEADS = 8
XL_EDGE_KV = 4
XL_EDGE_HD = 128
XL_EDGE_FF = 1472
# Skinny nodes + restuff 36 edges: same 8q/4kv, h=2592 (~22.22M).
XL_EDGE_FAT_FF = 2592
# N=6, no self-loops: 30 unique edges, spend the ~92M save on FFN.
# 8q/4kv h=1984 (~18.48M); 1,100,367,920 unique params.
XL_EDGE_RESTUFF_FF = 1984
# 36 unique FFN edges: spend the attn-edge save through the XL cap.
# MlpEdge = RMSNorm + SwiGLU; +1087 hidden vs skinny 1472.
XL_EDGE_FFN_CAP_FF = 2559
# N=7 FFN, no self-loops: 42 unique edges. Fill the XL cap
# (winner leftover + 7 skinny FFN self-loops). Do not use
# --graph-edge-width restuff (h=1984 overshoots).
# 7 XL + 42 × h=1974 + embed+mix = 1,111,910,463.
XL_EDGE_N7_NOSELF_FF = 1974
# 6 XL nodes: same save into node SwiGLU. Default node h=7168.
XL_NODE_FFN_CAP_FF = 13695
# Mean-pool readout block: skinny 8q/4kv attn + SwiGLU. Stock h=1472 is
# 15.34M and overshoots the XL cap by 1.29M; h=1261 fills the 14.05M gap.
XL_READOUT_FF = 1261
# N=6, one shared skinny edge: spend the ~537M save on node SwiGLU.
# 6 × (attn+rms) + 1 edge + embed+mix + 6×3×2048×22016 = 1,108,506,672.
XL_SHARE_NODE_FF = 22016
XL_PARAM_CAP = 1_112_082_432


def edge_mlp_config(src: GPTConfig, width: str = "skinny") -> GPTConfig:
    cfg = copy.copy(src)
    cfg.n_layer = 1
    if str(width) == "xl":
        return cfg
    d = src.n_embd
    if d >= 2048:
        cfg.n_head = XL_EDGE_HEADS
        cfg.n_kv_head = XL_EDGE_KV
        cfg.head_dim = XL_EDGE_HD
        if str(width) == "fat":
            cfg.intermediate_size = XL_EDGE_FAT_FF
        elif str(width) == "restuff":
            cfg.intermediate_size = XL_EDGE_RESTUFF_FF
        else:
            cfg.intermediate_size = XL_EDGE_FF
        return cfg
    hd = max(2, d // 2)
    n_head = max(1, d // hd)
    n_kv = max(1, n_head // 2)
    while n_head % n_kv != 0:
        n_kv -= 1
    cfg.n_head = n_head
    cfg.n_kv_head = max(1, n_kv)
    cfg.head_dim = hd
    cfg.intermediate_size = max(4, d)
    if str(width) == "fat":
        cfg.intermediate_size = max(cfg.intermediate_size, d * 2)
    elif str(width) == "restuff":
        cfg.intermediate_size = max(cfg.intermediate_size, d + d // 4)
    return cfg


@torch.no_grad()
def _init_like_gpt(module, std):
    for m in module.modules():
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, mean=0.0, std=std)
        elif isinstance(m, RMSNorm):
            m.weight.fill_(1.0)


def _edge_allowed(src, dst, self_loops: bool, topo: str) -> bool:
    if src == dst:
        return bool(self_loops)
    if topo == "forward":
        return src < dst
    return True


def _n_unique_nodes(n, share):
    if share == "half":
        if n % 2 != 0:
            raise ValueError(f"graph share=half requires even n, got {n}")
        return n // 2
    return n


def _half_partner(s, d, n):
    h = n // 2
    return ((s + h) % n, (d + h) % n)


def _n_unique_edges(n, share, self_loops=True, topo="complete"):
    allowed = [
        (s, d) for s in range(n) for d in range(n)
        if _edge_allowed(s, d, self_loops, topo)
    ]
    if not allowed:
        return 0
    if share == "half":
        idx = _edge_index_list(n, share, self_loops, topo)
        found = [i for i in idx if i >= 0]
        return 0 if not found else max(found) + 1
    if share == "all":
        return 1
    if share == "dir":
        kinds = set()
        for s, d in allowed:
            if s == d:
                kinds.add("self")
            elif s < d:
                kinds.add("fwd")
            else:
                kinds.add("bwd")
        return len(kinds)
    return len(allowed)


def _edge_index_list(n, share, self_loops=True, topo="complete"):
    allowed = [
        (s, d) for s in range(n) for d in range(n)
        if _edge_allowed(s, d, self_loops, topo)
    ]
    idx = [-1] * (n * n)
    if not allowed:
        return idx
    if share == "all":
        for s, d in allowed:
            idx[s * n + d] = 0
        return idx
    if share == "half":
        if n % 2 != 0:
            raise ValueError(f"graph share=half requires even n, got {n}")
        allowed_set = set(allowed)
        canon_id = {}
        for s, d in allowed:
            partner = _half_partner(s, d, n)
            if partner in allowed_set:
                canon = (s, d) if (s, d) <= partner else partner
            else:
                canon = (s, d)
            if canon not in canon_id:
                canon_id[canon] = len(canon_id)
            idx[s * n + d] = canon_id[canon]
        return idx
    if share == "dir":
        kind_id = {}
        for s, d in allowed:
            if s == d:
                k = "self"
            elif s < d:
                k = "fwd"
            else:
                k = "bwd"
            if k not in kind_id:
                kind_id[k] = len(kind_id)
            idx[s * n + d] = kind_id[k]
        return idx
    for i, (s, d) in enumerate(allowed):
        idx[s * n + d] = i
    return idx


def _make_edge(kind, edge_cfg, d, device, dtype, std, on_meta):
    if kind == "mlp":
        e = Block(edge_cfg).to(device=device, dtype=dtype)
        if not on_meta:
            _init_like_gpt(e, std)
            e.self_attn.o_proj.weight.zero_()
            e.mlp.down_proj.weight.zero_()
        return e
    if kind == "ffn":
        e = MlpEdge(edge_cfg).to(device=device, dtype=dtype)
        if not on_meta:
            _init_like_gpt(e, std)
            e.mlp.down_proj.weight.zero_()
        return e
    if kind == "attn":
        e = AttnEdge(edge_cfg).to(device=device, dtype=dtype)
        if not on_meta:
            _init_like_gpt(e, std)
            e.self_attn.o_proj.weight.zero_()
        return e
    e = LinearEdge(d).to(device=device, dtype=dtype)
    if not on_meta:
        e.proj.weight.zero_()
    return e


@torch.no_grad()
def apply_graph_loop(model, n_nodes: int, cycles: int, edge: str = "mlp",
                     checkpoint: bool = True, mix: str = "scalar",
                     share: str = "none", lam_edge: float = 0.0,
                     node_ff: int = 0, edge_width: str = "skinny",
                     lam_0: float = 0.1, self_loops: bool = True,
                     topo: str = "complete", sched: str = "async",
                     readout: str = "last", node_width: str = "xl",
                     order: str = "fixed", edge_ff: int = 0,
                     node_heads: int = 0, node_kv: int = 0,
                     node_head_dim: int = 0,
                     edge_ema: bool = False, lam_ema: float = 0.0,
                     ema_decay: float = 0.8, ste_gumbel: bool = True,
                     ensemble_reverse: bool = False, walk_grain: str = "batch",
                     walk_attn: str = "packed", path_prefix: int = 2,
                     path_suffix: int = 2, npaths: int = 2,
                     path_bias: float = 4.0, path_catalog: str = "rev",
                     mix_in_skip: bool = False, mix_per_cycle: bool = False,
                     cycle_emb: bool = False, cycle_emb_nodes: bool = False,
                     cycle_index: str = "cway", cycle_film: bool = False,
                     cycle_lora: str = "none", cycle_lora_rank: int = 16,
                     cycle_lora_share_a: bool = False):
    """Replace the sequential stack with N nodes + N² edges, C cycles."""
    n = int(n_nodes)
    cyc = int(cycles)
    kind = str(edge)
    mix = str(mix)
    share = str(share)
    width = str(edge_width)
    lam_e_init = float(lam_edge)
    lam_0_init = float(lam_0)
    node_ff = int(node_ff)
    edge_ff = int(edge_ff)
    node_heads = int(node_heads)
    node_kv = int(node_kv)
    node_head_dim = int(node_head_dim)
    self_loops = bool(self_loops)
    topo = str(topo)
    sched = str(sched)
    readout = str(readout)
    node_width = str(node_width)
    order = str(order)
    edge_ema = bool(edge_ema)
    lam_ema_init = float(lam_ema)
    ema_decay = float(ema_decay)
    ste_gumbel = bool(ste_gumbel)
    ensemble_reverse = bool(ensemble_reverse)
    cycle_index = str(cycle_index or "cway")
    if cycle_index not in ("cway", "binary", "rest"):
        raise ValueError(
            f"graph cycle-index must be cway|binary|rest, got {cycle_index!r}"
        )
    cycle_lora = str(cycle_lora or "none")
    if cycle_lora not in ("none", "mlp", "attn", "both"):
        raise ValueError(
            f"graph cycle-lora must be none|mlp|attn|both, got {cycle_lora!r}"
        )
    cycle_lora_rank = max(1, int(cycle_lora_rank))
    cycle_lora_share_a = bool(cycle_lora_share_a)
    cycle_emb = bool(cycle_emb)
    cycle_emb_nodes = bool(cycle_emb_nodes)
    cycle_film = bool(cycle_film)
    if cycle_emb_nodes and not cycle_emb:
        raise ValueError("graph cycle-emb-nodes requires --graph-cycle-emb")
    if n < 1:
        raise ValueError(f"graph nodes must be >= 1, got {n}")
    if cyc < 1:
        raise ValueError(f"graph cycles must be >= 1, got {cyc}")
    if kind not in ("mlp", "linear", "attn", "none", "ffn"):
        raise ValueError(
            f"graph edge must be mlp|linear|attn|none|ffn, got {kind!r}"
        )
    if mix not in (
        "scalar", "channel", "softmax", "softmax_knorm", "mean", "attn",
        "attnres",
    ):
        raise ValueError(
            f"graph mix must be scalar|channel|softmax|softmax_knorm|"
            f"mean|attn|attnres, got {mix!r}"
        )
    mix_in_skip = bool(mix_in_skip)
    if mix_in_skip and mix not in ("softmax", "softmax_knorm", "attnres"):
        raise ValueError(
            f"graph mix-in-skip requires softmax|softmax_knorm|attnres, "
            f"got {mix!r}"
        )
    mix_per_cycle = bool(mix_per_cycle) and cyc > 1
    if mix_per_cycle and mix == "mean":
        raise ValueError("graph mix-per-cycle does not apply to mix=mean")
    if share not in ("none", "all", "dir", "half"):
        raise ValueError(
            f"graph share must be none|all|dir|half, got {share!r}"
        )
    if share == "half" and n % 2 != 0:
        raise ValueError(f"graph share=half requires even n, got {n}")
    if width not in ("skinny", "xl", "fat", "restuff"):
        raise ValueError(
            f"graph edge width must be skinny|xl|fat|restuff, got {width!r}"
        )
    if node_width not in ("xl", "skinny"):
        raise ValueError(f"graph node width must be xl|skinny, got {node_width!r}")
    if topo not in ("complete", "forward"):
        raise ValueError(f"graph topo must be complete|forward, got {topo!r}")
    if sched not in ("async", "reverse", "sync"):
        raise ValueError(f"graph sched must be async|reverse|sync, got {sched!r}")
    if readout not in (
        "last", "mean", "mix", "logitmean", "meanblock", "cycmean",
    ):
        raise ValueError(
            f"graph readout must be last|mean|mix|logitmean|meanblock|"
            f"cycmean, got {readout!r}"
        )
    if order not in (
        "fixed", "perm", "router", "soft", "walk", "walkbfs", "walkfree",
        "random", "twopath",
    ):
        raise ValueError(
            f"graph order must be fixed|perm|router|soft|walk|walkbfs|"
            f"walkfree|random|twopath, got {order!r}"
        )
    walk_grain = str(walk_grain)
    if walk_grain not in ("batch", "seq", "token"):
        raise ValueError(
            f"graph walk grain must be batch|seq|token, got {walk_grain!r}"
        )
    if walk_grain != "batch" and order not in ("walk", "walkfree", "twopath"):
        raise ValueError(
            f"graph walk grain {walk_grain!r} requires "
            f"order=walk|walkfree|twopath, got {order!r}"
        )
    walk_attn = str(walk_attn)
    if walk_attn not in ("packed", "compact", "dense"):
        raise ValueError(
            f"graph walk attn must be packed|compact|dense, got {walk_attn!r}"
        )
    if walk_attn != "packed" and order != "twopath":
        raise ValueError(
            f"graph walk attn {walk_attn!r} requires order=twopath, "
            f"got {order!r}"
        )
    path_prefix = int(path_prefix)
    path_suffix = int(path_suffix)
    npaths = int(npaths)
    path_bias = float(path_bias)
    path_catalog = str(path_catalog)
    if path_catalog not in ("rev", "rotate", "swap"):
        raise ValueError(
            f"graph path catalog must be rev|rotate|swap, got {path_catalog!r}"
        )
    if order == "twopath":
        mid = n - path_prefix - path_suffix
        if path_prefix < 0 or path_suffix < 0:
            raise ValueError(
                f"graph twopath prefix/suffix must be >=0, got "
                f"{path_prefix}/{path_suffix}"
            )
        if npaths < 2:
            raise ValueError(f"graph twopath npaths must be >=2, got {npaths}")
        if mid < 2:
            raise ValueError(
                f"graph order twopath needs middle>=2 "
                f"(n - prefix - suffix), got n={n} prefix={path_prefix} "
                f"suffix={path_suffix}"
            )

    cfg = model.config
    device = model.get_device()
    dtype = model.embed_tokens.weight.dtype
    std = cfg.n_embd ** -0.5
    d = cfg.n_embd
    edge_cfg = (
        edge_mlp_config(cfg, width) if kind in ("mlp", "attn", "ffn") else None
    )
    if edge_cfg is not None and edge_ff > 0:
        edge_cfg = copy.copy(edge_cfg)
        edge_cfg.intermediate_size = edge_ff
    if node_width == "skinny":
        node_cfg = edge_mlp_config(cfg, "skinny")
    else:
        node_cfg = copy.copy(cfg)
    if node_heads > 0:
        if node_heads < 1:
            raise ValueError(f"graph node heads must be >= 1, got {node_heads}")
        node_cfg.n_head = node_heads
        if node_kv > 0:
            node_cfg.n_kv_head = node_kv
        if node_cfg.n_head % node_cfg.n_kv_head != 0:
            raise ValueError(
                f"graph node heads {node_cfg.n_head} not divisible by "
                f"kv {node_cfg.n_kv_head}"
            )
        # Keep XL head_dim (128), not d/n_head. 32q at d=2048 would
        # otherwise silently become hd=64.
        hd = node_head_dim or int(cfg.head_dim) or (cfg.n_embd // cfg.n_head)
        node_cfg.head_dim = hd
    elif node_kv > 0 or node_head_dim > 0:
        raise ValueError(
            "graph node kv/head-dim require --graph-node-heads"
        )
    if node_ff > 0:
        node_cfg.intermediate_size = node_ff

    n_unique_nodes = _n_unique_nodes(n, share)
    nodes = []
    on_meta = device.type == "meta"
    for _ in range(n_unique_nodes):
        b = Block(node_cfg).to(device=device, dtype=dtype)
        if not on_meta:
            _init_like_gpt(b, std)
        nodes.append(b)

    edge_index = _edge_index_list(n, share, self_loops, topo)
    n_unique = 0 if kind == "none" else _n_unique_edges(n, share, self_loops, topo)
    edges = [
        _make_edge(kind, edge_cfg, d, device, dtype, std, on_meta)
        for _ in range(n_unique)
    ]

    if mix == "channel":
        if mix_per_cycle:
            lam_self = torch.ones(cyc, n, d, device=device, dtype=dtype)
            lam_0_t = torch.full(
                (cyc, n, d), lam_0_init, device=device, dtype=dtype,
            )
            lam_e = torch.full(
                (cyc, n, n, d), lam_e_init, device=device, dtype=dtype,
            )
        else:
            lam_self = torch.ones(n, d, device=device, dtype=dtype)
            lam_0_t = torch.full((n, d), lam_0_init, device=device, dtype=dtype)
            lam_e = torch.full((n, n, d), lam_e_init, device=device, dtype=dtype)
    else:
        if mix_per_cycle:
            lam_self = torch.ones(cyc, n, device=device, dtype=dtype)
            lam_0_t = torch.full(
                (cyc, n), lam_0_init, device=device, dtype=dtype,
            )
            lam_e = torch.full(
                (cyc, n, n), lam_e_init, device=device, dtype=dtype,
            )
        else:
            lam_self = torch.ones(n, device=device, dtype=dtype)
            lam_0_t = torch.full((n,), lam_0_init, device=device, dtype=dtype)
            lam_e = torch.full((n, n), lam_e_init, device=device, dtype=dtype)

    model.layers = nn.ModuleList(nodes)
    if share == "half":
        model.loop_slots = [i % n_unique_nodes for i in range(n)]
    else:
        model.loop_slots = list(range(n))
    model.graph_edges = nn.ModuleList(edges)
    model.graph_edge_index = edge_index
    model.graph_nodes = n
    model.graph_cycles = cyc
    model.graph_edge_kind = kind
    model.graph_mix = mix
    model.graph_mix_in_skip = mix_in_skip
    model.graph_mix_per_cycle = mix_per_cycle
    model.graph_cycle_index = cycle_index
    if cycle_index == "binary":
        n_slots = 2
    elif cycle_index == "rest":
        n_slots = max(cyc - 1, 1)
    else:
        n_slots = cyc
    if cycle_emb:
        if cycle_emb_nodes:
            model.graph_cycle_emb = nn.Parameter(
                torch.zeros(n_slots, n, d, device=device, dtype=dtype)
            )
        else:
            model.graph_cycle_emb = nn.Parameter(
                torch.zeros(n_slots, d, device=device, dtype=dtype)
            )
    elif getattr(model, "graph_cycle_emb", None) is not None:
        del model.graph_cycle_emb
    if cycle_film:
        film = GraphCycleFiLM(n_slots, d)
        if not on_meta:
            film = film.to(device=device, dtype=dtype)
        model.graph_cycle_film = film
    elif getattr(model, "graph_cycle_film", None) is not None:
        del model.graph_cycle_film
    if cycle_lora != "none":
        n_adapters = 2 if cycle_lora == "both" else 1
        lora = GraphCycleLora(
            n_slots, d, cycle_lora_rank,
            share_a=cycle_lora_share_a, n_adapters=n_adapters,
        )
        if not on_meta:
            lora = lora.to(device=device, dtype=dtype)
        model.graph_cycle_lora = lora
        model.graph_cycle_lora_kind = cycle_lora
        model.graph_cycle_lora_rank = cycle_lora_rank
        model.graph_cycle_lora_share_a = cycle_lora_share_a
    elif getattr(model, "graph_cycle_lora", None) is not None:
        del model.graph_cycle_lora
        for _name in (
            "graph_cycle_lora_kind", "graph_cycle_lora_rank",
            "graph_cycle_lora_share_a",
        ):
            if getattr(model, _name, None) is not None:
                delattr(model, _name)
    model.graph_share = share
    model.graph_edge_width = width
    model.graph_node_width = node_width
    model.graph_topo = topo
    model.graph_self_loops = self_loops
    model.graph_sched = sched
    model.graph_order = order
    model.graph_walk_grain = walk_grain
    model.graph_walk_attn = walk_attn
    model.graph_path_prefix = path_prefix
    model.graph_path_suffix = path_suffix
    model.graph_npaths = npaths
    model.graph_path_bias = path_bias
    model.graph_path_catalog = path_catalog
    model.graph_ste_gumbel = ste_gumbel
    model.graph_ensemble_reverse = ensemble_reverse
    model.graph_readout = readout
    model.graph_lam_edge_init = lam_e_init
    model.graph_lam_ema_init = lam_ema_init
    model.graph_lam_0_init = lam_0_init
    model.graph_edge_ema = edge_ema
    model.graph_ema_decay = ema_decay
    model.graph_node_heads = int(node_cfg.n_head)
    model.graph_node_kv = int(node_cfg.n_kv_head)
    model.graph_node_head_dim = int(
        node_cfg.head_dim or (node_cfg.n_embd // node_cfg.n_head)
    )
    model.graph_node_ff = int(node_cfg.intermediate_size)
    model.graph_edge_ff = (
        int(edge_cfg.intermediate_size) if edge_cfg is not None else 0
    )
    model.graph_checkpoint = bool(checkpoint)
    model.graph_lam_self = nn.Parameter(lam_self)
    model.graph_lam_0 = nn.Parameter(lam_0_t)
    model.graph_lam_edge = nn.Parameter(lam_e)
    if getattr(model, "graph_lam_ema", None) is not None:
        del model.graph_lam_ema
    if edge_ema:
        if mix == "channel":
            ema_shape = (cyc, n, n, d) if mix_per_cycle else (n, n, d)
        else:
            ema_shape = (cyc, n, n) if mix_per_cycle else (n, n)
        lam_ema_t = torch.full(
            ema_shape, lam_ema_init, device=device, dtype=dtype,
        )
        model.graph_lam_ema = nn.Parameter(lam_ema_t)
    if mix == "attn":
        n_mix = cyc if mix_per_cycle else 1
        if n_mix == 1:
            attn = GraphAttnMix(d)
            if not on_meta:
                attn = attn.to(device=device, dtype=dtype)
            model.graph_attn_mix = attn
        else:
            mods = nn.ModuleList([GraphAttnMix(d) for _ in range(n_mix)])
            if not on_meta:
                mods = mods.to(device=device, dtype=dtype)
            model.graph_attn_mix = mods
    elif getattr(model, "graph_attn_mix", None) is not None:
        del model.graph_attn_mix
    if mix == "softmax_knorm":
        kn = RMSNorm(d, eps=getattr(model.config, "rms_eps", 1e-5))
        if not on_meta:
            kn = kn.to(device=device, dtype=dtype)
            kn.weight.fill_(1.0)
        model.graph_mix_key_norm = kn
    elif getattr(model, "graph_mix_key_norm", None) is not None:
        del model.graph_mix_key_norm
    if mix == "attnres":
        n_c = cyc if mix_per_cycle else 1
        attnres = GraphAttnResMix(
            n, d, n_cycles=n_c, eps=getattr(model.config, "rms_eps", 1e-5),
        )
        if not on_meta:
            attnres = attnres.to(device=device, dtype=dtype)
            attnres.query.zero_()
            attnres.key_norm.weight.fill_(1.0)
        model.graph_attnres_mix = attnres
    elif getattr(model, "graph_attnres_mix", None) is not None:
        del model.graph_attnres_mix
    if readout == "mix":
        read = torch.zeros(n, device=device, dtype=dtype)
        read[-1] = 4.0
        model.graph_read_logits = nn.Parameter(read)
    elif getattr(model, "graph_read_logits", None) is not None:
        del model.graph_read_logits
    if getattr(model, "graph_read_block", None) is not None:
        del model.graph_read_block
    if readout == "meanblock":
        rb_cfg = edge_mlp_config(cfg, "skinny")
        rb_cfg = copy.copy(rb_cfg)
        rb_cfg.intermediate_size = XL_READOUT_FF
        rb = Block(rb_cfg).to(device=device, dtype=dtype)
        if not on_meta:
            _init_like_gpt(rb, std)
            rb.self_attn.o_proj.weight.zero_()
            rb.mlp.down_proj.weight.zero_()
        model.graph_read_block = rb
        model.graph_read_block_ff = XL_READOUT_FF
    for _name in ("graph_order_logits", "graph_fire_logits"):
        if getattr(model, _name, None) is not None:
            delattr(model, _name)
    if getattr(model, "graph_order_router", None) is not None:
        del model.graph_order_router
    if getattr(model, "graph_walk_heads", None) is not None:
        del model.graph_walk_heads
    if getattr(model, "graph_path_router", None) is not None:
        del model.graph_path_router
    if order == "perm":
        logits = torch.zeros(n, n, device=device, dtype=dtype)
        logits.fill_diagonal_(4.0)
        model.graph_order_logits = nn.Parameter(logits)
    elif order == "router":
        router = nn.Linear(d, n * n, bias=True).to(device=device, dtype=dtype)
        if not on_meta:
            nn.init.zeros_(router.weight)
            with torch.no_grad():
                eye = torch.eye(n, device=device, dtype=dtype)
                router.bias.copy_(eye.reshape(-1) * 4.0)
        model.graph_order_router = router
    elif order in ("walk", "walkbfs", "walkfree"):
        heads = nn.ModuleList(
            [nn.Linear(d, n, bias=True).to(device=device, dtype=dtype)
             for _ in range(n)]
        )
        if not on_meta:
            for i, lin in enumerate(heads):
                nn.init.zeros_(lin.weight)
                nn.init.zeros_(lin.bias)
                with torch.no_grad():
                    lin.bias[(i + 1) % n] = 4.0
        model.graph_walk_heads = heads
    elif order == "twopath":
        router = nn.Linear(d, npaths, bias=True).to(
            device=device, dtype=dtype,
        )
        if not on_meta:
            nn.init.zeros_(router.weight)
            nn.init.zeros_(router.bias)
            with torch.no_grad():
                router.bias[0] = path_bias
        model.graph_path_router = router
    elif order == "soft":
        fire = torch.zeros(n, n, device=device, dtype=dtype)
        fire.fill_diagonal_(8.0)
        model.graph_fire_logits = nn.Parameter(fire)
    return model


def graph_module_counts(cycles: int, n_nodes: int, self_loops: bool = True,
                        topo: str = "complete", sched: str = "async",
                        ensemble_reverse: bool = False):
    """(node_calls, edge_calls) in one forward. Last visit of last cycle writes 0.

    sync skips all last-cycle writes (readout does not read messages).
    reverse's last visit is node 0.
    ensemble_reverse runs a second independent sweep (A…F + F…A).
    """
    cyc = int(cycles)
    n = int(n_nodes)
    nodes = cyc * n
    writes = 0
    order = list(range(n - 1, -1, -1)) if sched == "reverse" else list(range(n))
    last_i = order[-1]
    for c in range(cyc):
        last_cyc = c == cyc - 1
        for i in order:
            if last_cyc and (sched == "sync" or i == last_i):
                continue
            for d in range(n):
                if _edge_allowed(i, d, self_loops, topo):
                    writes += 1
    if ensemble_reverse:
        return nodes * 2, writes * 2
    return nodes, writes


def _unwrap_mod(mod):
    return getattr(mod, "_orig_mod", mod)


def freeze_graph_edges(model):
    n = 0
    for e in model.graph_edges or []:
        for p in _unwrap_mod(e).parameters():
            p.requires_grad_(False)
            n += p.numel()
    return n


def thaw_graph_edges(model):
    n = 0
    for e in model.graph_edges or []:
        for p in _unwrap_mod(e).parameters():
            p.requires_grad_(True)
            n += p.numel()
    return n


@torch.no_grad()
def identity_init_graph_nodes_from(model, start=2):
    """Zero o_proj / down_proj on nodes [start:] so they are residual no-ops."""
    n = 0
    start = int(start)
    for i, layer in enumerate(model.layers):
        if i < start:
            continue
        inner = _unwrap_mod(layer)
        if hasattr(inner, "self_attn"):
            inner.self_attn.o_proj.weight.zero_()
            n += inner.self_attn.o_proj.weight.numel()
        if hasattr(inner, "mlp"):
            inner.mlp.down_proj.weight.zero_()
            n += inner.mlp.down_proj.weight.numel()
    return n


def freeze_graph_nodes_from(model, start=2):
    """Freeze unique nodes [start:] (identity-init skips while frozen)."""
    n = 0
    start = int(start)
    for i, layer in enumerate(model.layers):
        if i < start:
            continue
        for p in _unwrap_mod(layer).parameters():
            p.requires_grad_(False)
            n += p.numel()
    return n


def thaw_graph_nodes_from(model, start=2):
    n = 0
    start = int(start)
    for i, layer in enumerate(model.layers):
        if i < start:
            continue
        for p in _unwrap_mod(layer).parameters():
            p.requires_grad_(True)
            n += p.numel()
    return n


@torch.no_grad()
def untie_shared_graph_nodes(model):
    """Clone share=half nodes so each graph slot has its own block. Logits match."""
    if getattr(model, "graph_share", "none") != "half":
        return 0
    n = int(model.graph_nodes)
    slots = list(model.loop_slots)
    device = model.get_device()
    dtype = model.embed_tokens.weight.dtype
    new_layers = []
    new_slots = []
    kept = {}
    for i in range(n):
        src_i = slots[i]
        if src_i not in kept:
            kept[src_i] = len(new_layers)
            new_layers.append(model.layers[src_i])
            new_slots.append(kept[src_i])
            continue
        src = _unwrap_mod(model.layers[src_i])
        clone = copy.deepcopy(src).to(device=device, dtype=dtype)
        new_slots.append(len(new_layers))
        new_layers.append(clone)
    model.layers = nn.ModuleList(new_layers)
    model.loop_slots = new_slots
    return len(new_layers)


@torch.no_grad()
def untie_shared_graph_edges(model):
    """Clone shared edges (and half-tied nodes) to unique per arc. Logits match."""
    share = getattr(model, "graph_share", "none")
    if share == "half":
        untie_shared_graph_nodes(model)
    if share not in ("all", "half"):
        return 0
    if not model.graph_edges:
        model.graph_share = "none"
        return 0
    n = model.graph_nodes
    old_index = list(model.graph_edge_index)
    old_edges = model.graph_edges
    allowed = [
        (s, d) for s in range(n) for d in range(n)
        if _edge_allowed(s, d, model.graph_self_loops, model.graph_topo)
    ]
    device = model.get_device()
    dtype = model.embed_tokens.weight.dtype
    clones = []
    for s, d in allowed:
        src = _unwrap_mod(old_edges[old_index[s * n + d]])
        clones.append(copy.deepcopy(src).to(device=device, dtype=dtype))
    model.graph_edges = nn.ModuleList(clones)
    model.graph_edge_index = _edge_index_list(
        n, "none", model.graph_self_loops, model.graph_topo,
    )
    model.graph_share = "none"
    return len(clones)


def linear_flops_per_token(mod):
    """2 * in * out for every Linear, once per token."""
    n = 0
    for m in mod.modules():
        if isinstance(m, nn.Linear):
            n += 2 * m.in_features * m.out_features
    return n


def sequential_flops_per_token(n_layer, cfg):
    blk = Block(cfg)
    return n_layer * linear_flops_per_token(blk)


def graph_forward_flops_per_token(model):
    """Forward matmul FLOP / token. Mix-only edges are 0.

    Unique-walk / fixed: N×C node visits; last visit skips edge writes.
    walkfree: same visit count.
    """
    n = int(model.graph_nodes)
    cyc = int(model.graph_cycles)
    visits = n * cyc
    flop = 0
    for v in range(visits):
        i = v % n
        flop += linear_flops_per_token(model._graph_node(i))
    kind = getattr(model, "graph_edge_kind", "mlp")
    if kind == "none" or not getattr(model, "graph_edges", None):
        return flop
    writes = max(0, visits - 1)
    # Average outgoing unique edge module FLOP from a source.
    n_edges = len(model.graph_edges)
    if n_edges == 0:
        return flop
    edge_f = sum(linear_flops_per_token(e) for e in model.graph_edges) / n_edges
    # complete+self: n destinations per source.
    idx = getattr(model, "graph_edge_index", [])
    n_out = 0
    if idx:
        n_out = sum(1 for j in range(n) if idx[0 * n + j] >= 0)
    else:
        n_out = n
    flop += writes * n_out * edge_f
    return flop


def isoflop_ratio(model, n_layer, cfg):
    seq = sequential_flops_per_token(n_layer, cfg)
    g = graph_forward_flops_per_token(model)
    return g / max(seq, 1), g, seq


def ff_for_isoflop(visits, cfg, extra_flops=0, n_seq=7):
    """Node SwiGLU hidden size so visits × node + extra_flops = n_seq sequential."""
    target = sequential_flops_per_token(n_seq, cfg)
    h0 = int(cfg.intermediate_size)
    tiny = copy.copy(cfg)
    tiny.intermediate_size = 8
    fat = copy.copy(cfg)
    fat.intermediate_size = h0
    f_tiny = linear_flops_per_token(Block(tiny))
    f_fat = linear_flops_per_token(Block(fat))
    mlp_per_h = (f_fat - f_tiny) / (h0 - 8)
    attn = f_tiny - 8 * mlp_per_h
    h = ((target - extra_flops) / float(visits) - attn) / mlp_per_h
    return max(8, int(round(h)))

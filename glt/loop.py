"""Layer looping, then function-preserving untying (weight clone).

Start from a unique XL stack (16 residual slots). Fewer unique blocks are
applied more than once so the forward still has 16 applications. Untie clones
a shared block so later visits can diverge. Logits match at the clone
(unless `--loop-clone-noise` > 0).

    adjacent 8 unique ×2  →  AA BB CC ... HH
    stack    8 unique ×2  →  ABCDEFGH ABCDEFGH
    palindrome 8 unique   →  0..7, 7..0
    edge=4                →  unique first/last 4; middle 4 unique ×2
    attn_then_mlp         →  clone attn at cosine; clone MLP one epoch later
"""
from __future__ import annotations

import math
from collections import Counter, defaultdict

import torch
import torch.nn as nn

from .expand import _copy_linear_pad, _copy_rms, copy_block
from .model import Block, LoRALinear, RMSNorm, SwiGLUMLP
from .thaw import outside_in_layers


def n_unique_blocks(model) -> int:
    return len(model.layers)


def loop_slots_of(model) -> list[int]:
    slots = getattr(model, "loop_slots", None)
    if slots is None:
        return list(range(len(model.layers)))
    return list(slots)


def tied_layer_indices(model) -> set[int]:
    """Unique-block indices that are applied more than once."""
    counts = Counter(loop_slots_of(model))
    return {i for i, c in counts.items() if c > 1}


def tied_runs(slots: list[int]) -> list[tuple[int, int, int]]:
    """Half-open (start, end, unique_idx) runs of equal slot ids."""
    runs = []
    i = 0
    n = len(slots)
    while i < n:
        j = i + 1
        while j < n and slots[j] == slots[i]:
            j += 1
        runs.append((i, j, slots[i]))
        i = j
    return runs


def edge_n_unique(n_slots: int, edge: int, repeats: int) -> int:
    mid = int(n_slots) - 2 * int(edge)
    if edge < 0 or mid < 0 or repeats < 1 or mid % repeats != 0:
        raise ValueError(
            f"edge={edge} repeats={repeats} does not tile n_layer={n_slots}"
        )
    return 2 * int(edge) + mid // int(repeats)


def _perturb_params(module, noise: float) -> None:
    n = float(noise)
    if n <= 0:
        return
    for p in module.parameters():
        p.add_(n * torch.randn_like(p))


@torch.no_grad()
def clone_block_from(src, config, noise: float = 0.0) -> Block:
    device = src.input_layernorm.weight.device
    dtype = src.input_layernorm.weight.dtype
    dst = Block(config)
    dst.to(device=device, dtype=dtype)
    copy_block(src, dst)
    _perturb_params(dst, noise)
    return dst


def share_mlp(dst, src) -> None:
    """Point dst's MLP + post-attn LN at src (attn stays unique)."""
    dst.mlp = src.mlp
    dst.post_attention_layernorm = src.post_attention_layernorm


@torch.no_grad()
def clone_mlp_into(dst, src, config, noise: float = 0.0) -> None:
    """Give dst its own copy of src's MLP + post-attn LN."""
    device = src.mlp.gate_proj.weight.device
    dtype = src.mlp.gate_proj.weight.dtype
    new_mlp = SwiGLUMLP(config).to(device=device, dtype=dtype)
    new_post = RMSNorm(config.n_embd, config.rms_eps).to(device=device, dtype=dtype)
    _copy_linear_pad(src.mlp.gate_proj, new_mlp.gate_proj)
    _copy_linear_pad(src.mlp.up_proj, new_mlp.up_proj)
    _copy_linear_pad(src.mlp.down_proj, new_mlp.down_proj)
    _copy_rms(src.post_attention_layernorm, new_post)
    _perturb_params(new_mlp, noise)
    _perturb_params(new_post, noise)
    dst.mlp = new_mlp
    dst.post_attention_layernorm = new_post


def _install_slots(model, kept, slots: list[int]) -> None:
    n_unique = max(slots) + 1 if slots else 0
    if len(kept) != n_unique:
        raise ValueError(f"kept {len(kept)} blocks for slots max {n_unique}")
    model.layers = nn.ModuleList(kept)
    model.loop_slots = list(slots)


def apply_adjacent_loop(model, n_unique: int, repeats: int) -> None:
    """Drop to `n_unique` blocks; each is applied `repeats` times in a row.

    `n_unique × repeats` may exceed `config.n_layer` (extra applications,
    same unique weights). `n_unique` must fit in the initialized stack.
    """
    n_unique = int(n_unique)
    repeats = int(repeats)
    if n_unique < 1 or repeats < 1:
        raise ValueError(f"need n_unique≥1 and repeats≥1, got {n_unique}×{repeats}")
    if n_unique > len(model.layers):
        raise ValueError(
            f"n_unique {n_unique} > initialized blocks {len(model.layers)}"
        )
    kept = [model.layers[i] for i in range(n_unique)]
    slots = [i for i in range(n_unique) for _ in range(repeats)]
    _install_slots(model, kept, slots)


def apply_stack_loop(model, n_unique: int, repeats: int) -> None:
    """Apply the unique stack `repeats` times (ABC… then ABC… again)."""
    n_unique = int(n_unique)
    repeats = int(repeats)
    if n_unique > len(model.layers):
        raise ValueError(
            f"n_unique {n_unique} > initialized blocks {len(model.layers)}"
        )
    kept = [model.layers[i] for i in range(n_unique)]
    slots = list(range(n_unique)) * repeats
    _install_slots(model, kept, slots)


def apply_palindrome_loop(model, n_unique: int) -> None:
    """Slots 0..n-1 then n-1..0. Needs 2 × n_unique == n_layer."""
    n_slots = int(model.config.n_layer)
    n_unique = int(n_unique)
    if n_unique < 1 or 2 * n_unique != n_slots:
        raise ValueError(
            f"palindrome needs 2 × n_unique == n_layer, got {n_unique} vs {n_slots}"
        )
    if len(model.layers) != n_slots:
        raise ValueError(
            f"apply loop from a unique stack of {n_slots} blocks, "
            f"got {len(model.layers)}"
        )
    kept = [model.layers[i] for i in range(n_unique)]
    slots = list(range(n_unique)) + list(range(n_unique - 1, -1, -1))
    _install_slots(model, kept, slots)


def apply_edge_loop(model, edge: int, repeats: int = 2) -> None:
    """First/last `edge` slots unique ×1; middle tiled by adjacent `repeats`."""
    n_slots = int(model.config.n_layer)
    edge = int(edge)
    repeats = int(repeats)
    n_unique = edge_n_unique(n_slots, edge, repeats)
    mid_slots = n_slots - 2 * edge
    n_mid = mid_slots // repeats
    if len(model.layers) != n_slots:
        raise ValueError(
            f"apply loop from a unique stack of {n_slots} blocks, "
            f"got {len(model.layers)}"
        )
    start = [model.layers[i] for i in range(edge)]
    mid = [model.layers[edge + i] for i in range(n_mid)]
    end = [model.layers[n_slots - edge + i] for i in range(edge)]
    kept = start + mid + end
    slots = []
    u = 0
    for _ in range(edge):
        slots.append(u)
        u += 1
    for _ in range(n_mid):
        slots.extend([u] * repeats)
        u += 1
    for _ in range(edge):
        slots.append(u)
        u += 1
    _install_slots(model, kept, slots)


def apply_loop(model, *, n_unique: int, repeats: int, edge: int = 0,
               topo: str = "adjacent") -> None:
    topo = str(topo)
    edge = int(edge)
    if edge > 0:
        if topo != "adjacent":
            raise ValueError("loop-edge requires adjacent topology")
        apply_edge_loop(model, edge, repeats)
        return
    if topo == "stack":
        apply_stack_loop(model, n_unique, repeats)
        return
    if topo == "adjacent":
        apply_adjacent_loop(model, n_unique, repeats)
        return
    if topo == "palindrome":
        apply_palindrome_loop(model, n_unique)
        return
    raise ValueError(f"unknown loop topo {topo!r}")


@torch.no_grad()
def untie_run(model, start: int, end: int, noise: float = 0.0) -> dict | None:
    """Split loop_slots[start:end] in half. No-op if already unique or odd."""
    slots = loop_slots_of(model)
    start, end = int(start), int(end)
    if start < 0 or end > len(slots) or end - start < 2:
        return None
    u = slots[start]
    if any(slots[k] != u for k in range(start, end)):
        return None
    length = end - start
    if length % 2 != 0:
        raise ValueError(f"cannot split odd run [{start}, {end})")
    mid = start + length // 2
    src = model.layers[u]
    dst = clone_block_from(src, model.config, noise=noise)
    new_i = len(model.layers)
    model.layers.append(dst)
    for k in range(mid, end):
        slots[k] = new_i
    model.loop_slots = slots
    return {
        "src": u,
        "dst": new_i,
        "start": start,
        "mid": mid,
        "end": end,
        "n_unique": len(model.layers),
    }


def _outside_in_pairs(n_unique: int, repeats: int) -> list[tuple[int, int]]:
    pair_ranges = [(i * repeats, (i + 1) * repeats) for i in range(n_unique)]
    order = outside_in_layers(list(range(len(pair_ranges))))
    return [pair_ranges[i] for i in order]


@torch.no_grad()
def untie_halve_all(model, noise: float = 0.0) -> list[dict]:
    """Halve every still-shared unique block (adjacent run or stack repeats)."""
    events = []
    slots = loop_slots_of(model)
    pos: dict[int, list[int]] = defaultdict(list)
    for i, u in enumerate(slots):
        pos[u].append(i)
    for u, idxs in list(pos.items()):
        if len(idxs) < 2:
            continue
        mid = len(idxs) // 2
        src = model.layers[u]
        dst = clone_block_from(src, model.config, noise=noise)
        new_i = len(model.layers)
        model.layers.append(dst)
        for k in idxs[mid:]:
            slots[k] = new_i
        events.append({
            "src": u,
            "dst": new_i,
            "start": idxs[0],
            "mid": idxs[mid],
            "end": idxs[-1] + 1,
            "n_unique": len(model.layers),
        })
    model.loop_slots = slots
    return events


@torch.no_grad()
def untie_halve_attn(model, noise: float = 0.0) -> list[dict]:
    """Full clone, then re-share MLP + post-attn LN so only attention unties."""
    events = untie_halve_all(model, noise=noise)
    for ev in events:
        src = model.layers[ev["src"]]
        dst = model.layers[ev["dst"]]
        share_mlp(dst, src)
        ev["share"] = "mlp"
    return events


@torch.no_grad()
def untie_shared_mlps(model, noise: float = 0.0) -> list[dict]:
    """Clone MLP + post-attn LN wherever two unique blocks still share them."""
    events = []
    owner: dict[int, int] = {}
    for i, layer in enumerate(model.layers):
        key = id(layer.mlp)
        if key not in owner:
            owner[key] = i
            continue
        src_i = owner[key]
        src = model.layers[src_i]
        clone_mlp_into(layer, src, model.config, noise=noise)
        events.append({
            "src": src_i,
            "dst": i,
            "kind": "mlp",
            "n_unique": len(model.layers),
        })
    return events


def apply_tied_lr_grads(model, scale: float) -> int:
    """Scale grads of unique blocks that are applied more than once."""
    s = float(scale)
    if s >= 1.0:
        return 0
    tied = tied_layer_indices(model)
    n = 0
    for i in tied:
        for p in model.layers[i].parameters():
            if p.grad is not None:
                p.grad.mul_(s)
                n += 1
    return n


def plan_loop_untie(
    kind: str,
    *,
    grow_steps: int,
    steps_per_epoch: int,
    n_unique: int,
    repeats: int,
    cosine_start: int | None = None,
    cosine_steps: int = 0,
) -> list[tuple[int, object]]:
    """(step, op) schedule. op is 'halve' or ('pair', lo, hi).

    Pairs before 'halve' at the same step so a scheduled pair is not skipped.
    `cosine_start` is the first cosine step (thaw_wsd: grow_steps; cosine_full:
    half of total). Defaults to grow_steps.
    """
    kind = str(kind)
    grow_steps = int(grow_steps)
    spe = max(1, int(steps_per_epoch))
    n_unique = int(n_unique)
    repeats = int(repeats)
    cosine_start = grow_steps if cosine_start is None else int(cosine_start)
    cosine_steps = max(0, int(cosine_steps))
    if kind in ("none", "", "off"):
        return []
    events: list[tuple[int, object]] = []
    if kind == "cosine":
        events.append((cosine_start, "halve"))
    elif kind == "midflat":
        events.append((max(1, grow_steps // 2), "halve"))
    elif kind == "midcos":
        events.append((cosine_start + max(1, cosine_steps // 2), "halve"))
    elif kind == "latecos":
        events.append((
            cosine_start + max(1, round(0.8 * max(1, cosine_steps))),
            "halve",
        ))
    elif kind == "gradual":
        ordered = _outside_in_pairs(n_unique, repeats)
        n_flat = max(1, int(round(grow_steps / spe)))
        for i in range(min(n_flat, len(ordered))):
            step = min(grow_steps, (i + 1) * spe)
            lo, hi = ordered[i]
            events.append((step, ("pair", lo, hi)))
        events.append((cosine_start, "halve"))
    elif kind == "even":
        ordered = _outside_in_pairs(n_unique, repeats)
        n = len(ordered)
        prev = 0
        for i, (lo, hi) in enumerate(ordered):
            step = min(cosine_start, round((i + 1) * cosine_start / n))
            step = max(prev + 1, step) if i < n - 1 else cosine_start
            events.append((step, ("pair", lo, hi)))
            prev = step
    elif kind == "halve_mid_then_cos":
        events.append((max(1, grow_steps // 2), "halve"))
        events.append((cosine_start, "halve"))
    elif kind == "ladder":
        n_halves = max(1, int(round(math.log2(max(repeats, 2)))))
        prev = 0
        for i in range(n_halves):
            step = min(cosine_start, round((i + 1) * cosine_start / n_halves))
            if i < n_halves - 1:
                step = max(prev + 1, step)
            else:
                step = cosine_start
            events.append((step, "halve"))
            prev = step
    elif kind == "attn_then_mlp":
        events.append((cosine_start, "halve_attn"))
        events.append((cosine_start + spe, "untie_mlp"))
    elif kind == "lora":
        events.append((cosine_start, "halve_lora"))
    elif kind == "retie_cycle":
        events.append((cosine_start, "halve"))
        events.append((cosine_start + spe, "retie"))
        events.append((cosine_start + 2 * spe, "halve"))
    else:
        raise ValueError(f"unknown loop-untie {kind!r}")
    events.sort(key=lambda x: (x[0], 0 if not isinstance(x[1], str) else 1))
    return events


def clone_lora_block_from(src, config, rank: int):
    """New block: shared linears + LoRA. B=0 so logits match."""
    rank = max(1, int(rank))
    dst = Block(config)
    dst.to(device=src.input_layernorm.weight.device, dtype=src.input_layernorm.weight.dtype)
    dst.input_layernorm = src.input_layernorm
    dst.post_attention_layernorm = src.post_attention_layernorm
    dst.self_attn.q_proj = LoRALinear(src.self_attn.q_proj, rank)
    dst.self_attn.k_proj = LoRALinear(src.self_attn.k_proj, rank)
    dst.self_attn.v_proj = LoRALinear(src.self_attn.v_proj, rank)
    dst.self_attn.o_proj = LoRALinear(src.self_attn.o_proj, rank)
    dst.mlp.gate_proj = LoRALinear(src.mlp.gate_proj, rank)
    dst.mlp.up_proj = LoRALinear(src.mlp.up_proj, rank)
    dst.mlp.down_proj = LoRALinear(src.mlp.down_proj, rank)
    return dst


@torch.no_grad()
def untie_halve_lora(model, rank: int = 32) -> list[dict]:
    """Halve tied runs by wrapping the second visit in LoRA, not a full clone."""
    events = []
    slots = loop_slots_of(model)
    pos: dict[int, list[int]] = defaultdict(list)
    for i, u in enumerate(slots):
        pos[u].append(i)
    for u, idxs in list(pos.items()):
        if len(idxs) < 2:
            continue
        mid = len(idxs) // 2
        src = model.layers[u]
        dst = clone_lora_block_from(src, model.config, rank)
        new_i = len(model.layers)
        model.layers.append(dst)
        for k in idxs[mid:]:
            slots[k] = new_i
        events.append({
            "src": u,
            "dst": new_i,
            "kind": "lora",
            "rank": int(rank),
            "start": idxs[0],
            "mid": idxs[mid],
            "end": idxs[-1] + 1,
            "n_unique": len(model.layers),
        })
    model.loop_slots = slots
    return events


def compact_unused_layers(model) -> dict[int, int]:
    used = []
    for s in loop_slots_of(model):
        if s not in used:
            used.append(s)
    remap = {old: i for i, old in enumerate(used)}
    model.layers = nn.ModuleList([model.layers[i] for i in used])
    model.loop_slots = [remap[s] for s in model.loop_slots]
    return remap


@torch.no_grad()
def retie_pairs(model, events: list[dict]) -> list[dict]:
    """Average each clone pair and merge dst slots back onto src."""
    if not events:
        return []
    slots = loop_slots_of(model)
    done = []
    for ev in events:
        src_i, dst_i = ev.get("src"), ev.get("dst")
        if src_i is None or dst_i is None or src_i == dst_i:
            continue
        if src_i >= len(model.layers) or dst_i >= len(model.layers):
            continue
        src, dst = model.layers[src_i], model.layers[dst_i]
        src_ps = list(src.parameters())
        dst_ps = list(dst.parameters())
        if len(src_ps) != len(dst_ps):
            continue
        for ps, pd in zip(src_ps, dst_ps):
            if id(ps) == id(pd):
                continue
            mean = 0.5 * (ps.detach() + pd.detach())
            ps.copy_(mean)
            pd.copy_(mean)
        for k, s in enumerate(slots):
            if s == dst_i:
                slots[k] = src_i
        done.append({"src": src_i, "dst": dst_i, "kind": "retie"})
    model.loop_slots = slots
    compact_unused_layers(model)
    for ev in done:
        ev["n_unique"] = len(model.layers)
    return done


def couple_loss(model, pairs: list[tuple[int, int]]):
    """Mean L2 between clone-pair parameters (soft tying)."""
    tot = None
    n = 0
    for src_i, dst_i in pairs:
        if src_i >= len(model.layers) or dst_i >= len(model.layers):
            continue
        src, dst = model.layers[src_i], model.layers[dst_i]
        sp, dp = list(src.parameters()), list(dst.parameters())
        if len(sp) != len(dp):
            continue
        for ps, pd in zip(sp, dp):
            if id(ps) == id(pd):
                continue
            term = (ps - pd).pow(2).mean()
            tot = term if tot is None else tot + term
            n += 1
    if tot is None or n == 0:
        w = model.embed_tokens.weight
        return w.sum() * 0.0
    return tot / n


def alternate_slots(slots: list[int]) -> list[int]:
    """Stack of first-appearance uniques if still tied; else reverse depth."""
    slots = list(slots)
    seen = []
    for s in slots:
        if s not in seen:
            seen.append(s)
    n_u, n = len(seen), len(slots)
    if 1 < n_u < n and n % n_u == 0:
        return seen * (n // n_u)
    return slots[::-1]


def apply_ops(model, ops: list, noise: float = 0.0, lora_rank: int = 32) -> list[dict]:
    """Run a batch of plan ops. Returns the clone events that actually fired."""
    done = []
    noise = float(noise)
    for op in ops:
        if op == "halve":
            evs = untie_halve_all(model, noise=noise)
            done.extend(evs)
            model._clone_lineage = list(evs)
        elif op == "halve_attn":
            done.extend(untie_halve_attn(model, noise=noise))
        elif op == "untie_mlp":
            done.extend(untie_shared_mlps(model, noise=noise))
        elif op == "halve_lora":
            evs = untie_halve_lora(model, rank=lora_rank)
            done.extend(evs)
            model._clone_lineage = list(evs)
        elif op == "retie":
            lineage = getattr(model, "_clone_lineage", [])
            done.extend(retie_pairs(model, lineage))
            model._clone_lineage = []
        elif isinstance(op, tuple) and op and op[0] == "pair":
            ev = untie_run(model, op[1], op[2], noise=noise)
            if ev is not None:
                done.append(ev)
        else:
            raise ValueError(f"unknown untie op {op!r}")
    return done

"""Progressive unfreeze of an XL model: identity-init middle blocks, thaw later.

Live from step 0: embed, lm_head, final RMSNorm, first/last `edge` layers.
Middle layers start as residual identity (o_proj and down_proj = 0) and frozen.
Units (one tensor, or one whole block) thaw on a fixed grid so everything is
live by `until_frac` of training.
"""
from __future__ import annotations

import random

import torch

from .expand import copy_block


def middle_layer_indices(n_layer: int, edge: int = 2) -> list[int]:
    edge = max(0, int(edge))
    if 2 * edge >= n_layer:
        return []
    return list(range(edge, n_layer - edge))


def layer_modules(layer, li: int) -> list[tuple[str, torch.nn.Parameter]]:
    """Named trainable tensors in a block, Muon/AdamW grain."""
    return [
        (f"L{li}.input_layernorm", layer.input_layernorm.weight),
        (f"L{li}.self_attn.q_proj", layer.self_attn.q_proj.weight),
        (f"L{li}.self_attn.k_proj", layer.self_attn.k_proj.weight),
        (f"L{li}.self_attn.v_proj", layer.self_attn.v_proj.weight),
        (f"L{li}.self_attn.o_proj", layer.self_attn.o_proj.weight),
        (f"L{li}.post_attention_layernorm", layer.post_attention_layernorm.weight),
        (f"L{li}.mlp.gate_proj", layer.mlp.gate_proj.weight),
        (f"L{li}.mlp.up_proj", layer.mlp.up_proj.weight),
        (f"L{li}.mlp.down_proj", layer.mlp.down_proj.weight),
    ]


def _resid_first(name: str) -> bool:
    return name.endswith("o_proj") or name.endswith("down_proj")


@torch.no_grad()
def identity_init_middle(model, edge: int = 2) -> None:
    """Zero o_proj / down_proj on middle blocks so they are residual no-ops."""
    for i in middle_layer_indices(model.config.n_layer, edge):
        layer = model.layers[i]
        layer.self_attn.o_proj.weight.zero_()
        layer.mlp.down_proj.weight.zero_()


def freeze_middle(model, edge: int = 2) -> int:
    """Freeze every tensor in middle layers. Returns number of frozen params."""
    n = 0
    for i in middle_layer_indices(model.config.n_layer, edge):
        for _, p in layer_modules(model.layers[i], i):
            p.requires_grad_(False)
            n += p.numel()
    return n


def freeze_writes_only(model, edge: int = 2) -> int:
    """Freeze only o_proj / down_proj in middle layers. Rest stay live."""
    n = 0
    for i in middle_layer_indices(model.config.n_layer, edge):
        layer = model.layers[i]
        for p in (layer.self_attn.o_proj.weight, layer.mlp.down_proj.weight):
            p.requires_grad_(False)
            n += p.numel()
    return n


def _write_modules(mods: list[tuple[str, torch.nn.Parameter]]):
    return [(n, p) for n, p in mods if _resid_first(n)]


def thaw_units(model, kind: str, edge: int = 2, writes_only: bool = False,
               ) -> list[tuple[str, list[torch.nn.Parameter]]]:
    """Units to thaw. `module` = one tensor; `block` = one middle layer;
    `attn_mlp` = attn tensors then mlp tensors per middle layer.
    `writes_only` limits units to o_proj / down_proj (other middle tensors
    are already live)."""
    kind = str(kind)
    units = []
    for i in middle_layer_indices(model.config.n_layer, edge):
        mods = layer_modules(model.layers[i], i)
        if writes_only:
            mods = _write_modules(mods)
        if kind == "block":
            name = f"L{i}.writes" if writes_only else f"L{i}"
            units.append((name, [p for _, p in mods]))
        elif kind == "module":
            for name, p in mods:
                units.append((name, [p]))
        elif kind == "attn_mlp":
            if writes_only:
                for name, p in mods:
                    units.append((name, [p]))
            else:
                attn = [(n, p) for n, p in mods if ".self_attn." in n or n.endswith("input_layernorm")]
                mlp = [(n, p) for n, p in mods if n not in {x[0] for x in attn}]
                units.append((f"L{i}.attn", [p for _, p in attn]))
                units.append((f"L{i}.mlp", [p for _, p in mlp]))
        else:
            raise ValueError(f"unknown thaw kind {kind!r}")
    return units


def unit_layer(name: str) -> int:
    return int(name.split(".", 1)[0][1:])


def inside_out_layers(layers: list[int]) -> list[int]:
    n = len(layers)
    if n == 0:
        return []
    mid = n // 2
    order = [layers[mid]]
    for d in range(1, n):
        if mid - d >= 0:
            order.append(layers[mid - d])
        if mid + d < n:
            order.append(layers[mid + d])
    return order


def outside_in_layers(layers: list[int]) -> list[int]:
    order = []
    lo, hi = 0, len(layers) - 1
    while lo <= hi:
        order.append(layers[lo])
        lo += 1
        if lo <= hi:
            order.append(layers[hi])
            hi -= 1
    return order


def order_units(units, order: str, seed: int):
    order = str(order)
    if order == "random":
        return shuffle_units(units, seed)
    layers = sorted({unit_layer(n) for n, _ in units})
    rng = random.Random(int(seed))
    if order == "seq":
        layer_order = layers
    elif order == "inside_out":
        layer_order = inside_out_layers(layers)
    elif order == "outside_in":
        layer_order = outside_in_layers(layers)
    elif order == "resid_safe":
        layer_order = list(layers)
        rng.shuffle(layer_order)
    else:
        raise ValueError(f"unknown thaw order {order!r}")
    out = []
    for li in layer_order:
        chunk = [u for u in units if unit_layer(u[0]) == li]
        if order == "resid_safe":
            first = [u for u in chunk if _resid_first(u[0])]
            rest = [u for u in chunk if not _resid_first(u[0])]
            rng.shuffle(rest)
            chunk = first + rest
        out.extend(chunk)
    return out


def shuffle_units(units, seed: int):
    rng = random.Random(int(seed))
    out = list(units)
    rng.shuffle(out)
    return out


def thaw_steps(n_units: int, total_steps: int, until_frac: float,
               burst: bool = False) -> tuple[list[int], int]:
    """Step indices (0-based) at which to thaw the i-th unit; last is `until`.
    `burst` schedules every unit at `until` (cosine start when until_frac=1)."""
    until = max(1, min(int(total_steps), round(float(until_frac) * total_steps)))
    if n_units <= 0:
        return [], until
    if burst:
        return [until] * n_units, until
    steps = [min(until, round((i + 1) * until / n_units)) for i in range(n_units)]
    return steps, until


def thaw_warmup_scale(step: int, born_step: int, warmup_steps: int) -> float:
    """LR multiplier for a tensor thawed at `born_step`. 1.0 if warmup is off."""
    w = int(warmup_steps)
    if w <= 0:
        return 1.0
    age = int(step) - int(born_step) + 1
    if age >= w:
        return 1.0
    return max(0.0, age / w)


def apply_thaw_warmup_grads(params, thaw_born: dict, step: int,
                            warmup_steps: int) -> int:
    """Scale grads of recently thawed tensors in-place. Returns how many."""
    if int(warmup_steps) <= 0 or not thaw_born:
        return 0
    n = 0
    for p in params:
        if p.grad is None:
            continue
        t0 = thaw_born.get(id(p))
        if t0 is None:
            continue
        s = thaw_warmup_scale(step, t0, warmup_steps)
        if s < 1.0:
            p.grad.mul_(s)
            n += 1
    return n


def live_nparams(model) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def thaw_unit(unit: tuple[str, list[torch.nn.Parameter]]) -> int:
    n = 0
    for p in unit[1]:
        if not p.requires_grad:
            p.requires_grad_(True)
            n += p.numel()
    return n


def layer_is_live(layer) -> bool:
    return any(p.requires_grad for p in layer.parameters())


def nearest_live_layer_index(model, li: int) -> int:
    live = [j for j in range(model.config.n_layer)
            if j != li and layer_is_live(model.layers[j])]
    if not live:
        raise RuntimeError(f"no live neighbor for L{li}")
    return min(live, key=lambda j: (abs(j - li), j))


@torch.no_grad()
def copy_identity_from_neighbor(model, unit) -> int | None:
    """Copy nearest live layer into this unit's layer, then zero writes.

    No-op if that layer is already live (partial module thaw, or
    `--thaw-writes-only` where q/k/v/norms are live from t=0). Logits stay
    equal because writes are 0 before and after. Returns donor layer index.
    """
    li = unit_layer(unit[0])
    if layer_is_live(model.layers[li]):
        return None
    src_i = nearest_live_layer_index(model, li)
    copy_block(model.layers[src_i], model.layers[li])
    model.layers[li].self_attn.o_proj.weight.zero_()
    model.layers[li].mlp.down_proj.weight.zero_()
    return src_i


def plan_thaw(model, kind: str, seed: int, total_steps: int,
              until_frac: float, edge: int = 2, order: str = "random",
              burst: bool = False, writes_only: bool = False):
    """Ordered (step, unit) list and the last-thaw step (`until`)."""
    units = order_units(thaw_units(model, kind, edge, writes_only=writes_only),
                        order, seed)
    steps, until = thaw_steps(len(units), total_steps, until_frac, burst=burst)
    return list(zip(steps, units)), until

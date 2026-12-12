"""Sequential consist: a second view of the same unique stack.

CE/eval stay on 0→L−1. Training may add λ · D(primary, alt). Reverse / swap /
roll / perm / interleave are a second stack (≈2× train FLOP with grads). Prefix
reuses a residual of the same forward (block FLOP stays 1×). last reapplies
the last unique slot once (≈1+1/L). --consist-frac crops the alt stack.
"""
from __future__ import annotations

from contextlib import nullcontext

import torch
import torch.nn.functional as F

ALTS = (
    "reverse", "prefix", "swap", "roll", "perm", "interleave", "rev_prefix",
    "last",
)
KINDS = ("mse", "kl", "cosine")
SPACES = ("logit", "hidden")
SECOND_STACK = ("reverse", "swap", "roll", "perm", "interleave")


def prefix_depth(n_slots: int, depth: int = 0) -> int:
    """How many slots (from the start) count as the prefix. 16→8, 7→3.

    `depth>0` overrides the midpoint, clamped to [1, n−1] so prefix ≠ full.
    """
    n = int(n_slots)
    if n <= 0:
        raise ValueError(f"n_slots={n}")
    if int(depth) > 0:
        return max(1, min(int(depth), n - 1 if n > 1 else 1))
    return max(1, n // 2)


def alt_slots(slots, alt: str) -> list:
    saved = list(slots)
    n = len(saved)
    if alt == "reverse":
        return saved[::-1]
    if alt == "swap":
        out = saved[:]
        for i in range(0, n - 1, 2):
            out[i], out[i + 1] = out[i + 1], out[i]
        return out
    if alt == "roll":
        return saved[1:] + saved[:1] if n else saved
    if alt == "perm":
        if n <= 1:
            return saved
        idx = torch.randperm(n).tolist()
        return [saved[i] for i in idx]
    if alt == "interleave":
        out = []
        for i in range((n + 1) // 2):
            out.append(saved[i])
            j = n - 1 - i
            if j != i:
                out.append(saved[j])
        return out
    raise ValueError(f"unknown consist alt slots {alt!r}")


def _crop(xb, logits, hidden, prefix, frac: float):
    """Random contiguous token crop. Returns tensors plus RoPE start index."""
    frac = float(frac)
    if frac <= 0:
        raise ValueError(f"consist frac={frac}")
    if frac >= 1.0 - 1e-9:
        return xb, logits, hidden, prefix, 0
    T = int(xb.size(1))
    n = max(1, min(T, int(round(T * frac))))
    start = 0 if n >= T else int(torch.randint(0, T - n + 1, (1,)).item())
    sl = slice(start, start + n)

    def take(t):
        return None if t is None else t[:, sl]

    return xb[:, sl], take(logits), take(hidden), take(prefix), start


def _decode_alt(model, xb, slots, stograd: bool, pos_start: int = 0):
    saved = list(model.loop_slots)
    model.loop_slots = list(slots)
    try:
        ctx = torch.no_grad() if stograd else nullcontext()
        with ctx:
            alt_logits, alt_hidden, _ = model.sequential_decode(
                xb, pos_start=pos_start,
            )
    finally:
        model.loop_slots = saved
    if stograd:
        alt_hidden = alt_hidden.detach()
        alt_logits = alt_logits.detach()
    return alt_logits, alt_hidden


def _repeat_last(model, hidden, stograd: bool, pos_start: int = 0):
    if hidden is None:
        raise RuntimeError("last consist needs hidden states")
    last = int(model.loop_slots[-1])
    T = int(hidden.size(1))
    start = int(pos_start)
    cos_sin = model.cos[:, start:start + T], model.sin[:, start:start + T]
    ctx = torch.no_grad() if stograd else nullcontext()
    with ctx:
        alt_hidden = model.layers[last](hidden, cos_sin)
    if stograd:
        alt_hidden = alt_hidden.detach()
    return alt_hidden


def _kl(logits, alt_logits, temp: float):
    t = max(float(temp), 1e-6)
    p = F.log_softmax(logits.float().reshape(-1, logits.size(-1)) / t, dim=-1)
    q = F.log_softmax(alt_logits.float().reshape(-1, alt_logits.size(-1)) / t, dim=-1)
    return 0.5 * (
        F.kl_div(q, p, reduction="batchmean", log_target=True)
        + F.kl_div(p, q, reduction="batchmean", log_target=True)
    )


def pair_loss(model, logits, hidden, alt_logits, alt_hidden, *, space, kind, weight, temp):
    weight = float(weight)
    if weight <= 0:
        return logits.sum() * 0.0
    if kind == "kl":
        if alt_logits is None:
            alt_logits = model._unembed(alt_hidden)
        return weight * _kl(logits, alt_logits, temp)
    if kind == "cosine":
        if hidden is None or alt_hidden is None:
            raise RuntimeError("cosine consist needs hidden states")
        a = F.normalize(model.norm(hidden).float(), dim=-1)
        b = F.normalize(model.norm(alt_hidden).float(), dim=-1)
        return weight * (1.0 - (a * b).sum(dim=-1)).mean()
    if space == "logit":
        if alt_logits is None:
            alt_logits = model._unembed(alt_hidden)
        if float(temp) != 1.0:
            t = max(float(temp), 1e-6)
            return weight * F.mse_loss(logits / t, alt_logits / t)
        return weight * F.mse_loss(logits, alt_logits)
    if hidden is None or alt_hidden is None:
        raise RuntimeError("hidden consist needs sequential_decode hiddens")
    return weight * F.mse_loss(model.norm(hidden), model.norm(alt_hidden))


def consist_extra(
    model,
    xb,
    logits,
    hidden,
    prefix,
    *,
    alt: str,
    space: str,
    stograd: bool,
    weight: float,
    kind: str = "mse",
    temp: float = 1.0,
    frac: float = 1.0,
):
    """λ · D(primary, alt). `hidden`/`prefix` are pre-unembed residual states."""
    weight = float(weight)
    if weight <= 0:
        return logits.sum() * 0.0
    if kind not in KINDS:
        raise ValueError(f"unknown consist kind {kind!r}")
    if alt not in ALTS:
        raise ValueError(f"unknown consist alt {alt!r}")

    crop_alt = alt in SECOND_STACK or alt in ("last", "rev_prefix")
    if crop_alt:
        xb, logits, hidden, prefix, pos0 = _crop(
            xb, logits, hidden, prefix, frac,
        )
    else:
        pos0 = 0

    extra = logits.sum() * 0.0
    views = ("prefix", "reverse") if alt == "rev_prefix" else (alt,)
    for view in views:
        if view == "prefix":
            if prefix is None:
                raise RuntimeError("prefix consist needs sequential_decode hiddens")
            alt_hidden = prefix
            ctx = torch.no_grad() if stograd else nullcontext()
            with ctx:
                alt_logits = model._unembed(alt_hidden) if (
                    space == "logit" or kind == "kl"
                ) else None
            if stograd:
                alt_hidden = alt_hidden.detach()
                if alt_logits is not None:
                    alt_logits = alt_logits.detach()
        elif view == "last":
            alt_hidden = _repeat_last(model, hidden, stograd, pos_start=pos0)
            alt_logits = None
            if space == "logit" or kind == "kl":
                ctx = torch.no_grad() if stograd else nullcontext()
                with ctx:
                    alt_logits = model._unembed(alt_hidden)
                if stograd and alt_logits is not None:
                    alt_logits = alt_logits.detach()
        else:
            alt_logits, alt_hidden = _decode_alt(
                model, xb, alt_slots(model.loop_slots, view), stograd,
                pos_start=pos0,
            )
        extra = extra + pair_loss(
            model, logits, hidden, alt_logits, alt_hidden,
            space=space, kind=kind, weight=weight, temp=temp,
        )
    return extra

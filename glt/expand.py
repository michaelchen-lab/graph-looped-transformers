"""Function-preserving width+depth expand along the XL-aspect ladder.

Width: zero-pad the residual stream. RMSNorm γ on the old channels is scaled
by sqrt(d_old/d_new) so extra zeros do not inflate the RMS. New output rows
of every linear are 0.

Depth: insert residual blocks with o_proj and down_proj at 0 (LLaMA Pro).
Old blocks keep their (padded) weights. New blocks copy a neighboring old
block so the zero projections still see real activations.

RoPE / head_dim are unchanged. Nothing is frozen after the expand.
"""
from __future__ import annotations

import math
from dataclasses import replace

import torch
import torch.nn as nn

from .configs import next_layer, shape_for
from .model import GPT, GPTConfig


def _copy_linear_pad(src: nn.Linear, dst: nn.Linear) -> None:
    sw, dw = src.weight, dst.weight
    dst.weight.zero_()
    dst.weight[: sw.shape[0], : sw.shape[1]] = sw.detach()
    if src.bias is not None:
        dst.bias.zero_()
        dst.bias[: src.bias.shape[0]] = src.bias.detach()


def _copy_rms(src, dst) -> None:
    s, d = src.weight, dst.weight
    d0, d1 = s.shape[0], d.shape[0]
    d.zero_()
    d[:d0] = s.detach() * math.sqrt(d0 / d1)


def _copy_embed(src: nn.Embedding, dst: nn.Embedding) -> None:
    dst.weight.zero_()
    dst.weight[:, : src.weight.shape[1]] = src.weight.detach()


def copy_block(src, dst) -> None:
    _copy_rms(src.input_layernorm, dst.input_layernorm)
    _copy_rms(src.post_attention_layernorm, dst.post_attention_layernorm)
    _copy_linear_pad(src.self_attn.q_proj, dst.self_attn.q_proj)
    _copy_linear_pad(src.self_attn.k_proj, dst.self_attn.k_proj)
    _copy_linear_pad(src.self_attn.v_proj, dst.self_attn.v_proj)
    _copy_linear_pad(src.self_attn.o_proj, dst.self_attn.o_proj)
    _copy_linear_pad(src.mlp.gate_proj, dst.mlp.gate_proj)
    _copy_linear_pad(src.mlp.up_proj, dst.mlp.up_proj)
    _copy_linear_pad(src.mlp.down_proj, dst.mlp.down_proj)


def make_identity_block(src, dst) -> None:
    copy_block(src, dst)
    dst.self_attn.o_proj.weight.zero_()
    dst.mlp.down_proj.weight.zero_()


def layer_placement(l_old: int, l_new: int) -> list[tuple[str, int]]:
    """Map new layer index → ('old'|'id', source old index)."""
    if l_new < l_old:
        raise ValueError(f"cannot shrink depth {l_old} → {l_new}")
    if l_new == l_old:
        return [("old", i) for i in range(l_old)]
    if l_new == 2 * l_old:
        out = []
        for i in range(l_old):
            out.append(("old", i))
            out.append(("id", i))
        return out
    n_insert = l_new - l_old
    insert_at: set[int] = set()
    for k in range(n_insert):
        pos = int(round((k + 1) * l_new / (n_insert + 1)))
        pos = min(max(pos, 0), l_new - 1)
        while pos in insert_at:
            pos = (pos + 1) % l_new
        insert_at.add(pos)
    mapping = []
    old_i = 0
    for i in range(l_new):
        if i in insert_at:
            src = old_i - 1 if old_i > 0 else 0
            mapping.append(("id", src))
        else:
            mapping.append(("old", old_i))
            old_i += 1
    if old_i != l_old:
        raise RuntimeError(f"placement used {old_i} old layers, expected {l_old}")
    return mapping


def target_config(src: GPTConfig, n_layer: int) -> GPTConfig:
    spec = shape_for(n_layer)
    return replace(
        src,
        n_layer=spec["n_layer"],
        n_embd=spec["n_embd"],
        n_head=spec["n_head"],
        n_kv_head=spec["n_kv_head"],
        intermediate_size=spec["intermediate_size"],
    )


@torch.no_grad()
def expand_gpt_to_config(model: GPT, dst_cfg: GPTConfig) -> GPT:
    """Pad/insert so `dst` matches `model` on the old residual channels."""
    src_cfg = model.config
    if dst_cfg.n_embd < src_cfg.n_embd or dst_cfg.n_layer < src_cfg.n_layer:
        raise ValueError("expand is one-way")
    if (
        dst_cfg.n_embd == src_cfg.n_embd
        and dst_cfg.n_layer == src_cfg.n_layer
    ):
        return model
    if dst_cfg.n_embd % dst_cfg.n_head != 0:
        raise ValueError("n_embd must divide n_head")
    if src_cfg.n_embd // src_cfg.n_head != dst_cfg.n_embd // dst_cfg.n_head:
        raise ValueError("head_dim must stay fixed")

    device = model.get_device()
    dst = GPT(dst_cfg)
    dst.to(device)

    _copy_embed(model.embed_tokens, dst.embed_tokens)
    _copy_rms(model.norm, dst.norm)
    _copy_linear_pad(model.lm_head, dst.lm_head)

    place = layer_placement(src_cfg.n_layer, dst_cfg.n_layer)
    for new_i, (kind, src_i) in enumerate(place):
        src_block = model.layers[src_i]
        if kind == "old":
            copy_block(src_block, dst.layers[new_i])
        else:
            make_identity_block(src_block, dst.layers[new_i])

    head_dim = dst_cfg.n_embd // dst_cfg.n_head
    cos, sin = dst._precompute_rotary(dst_cfg.sequence_len, head_dim, dst_cfg.rope_theta)
    dst.cos, dst.sin = cos, sin
    dst.config = dst_cfg
    return dst


@torch.no_grad()
def expand_gpt(model: GPT, n_layer: int) -> GPT:
    """Walk to a ladder rung. `n_layer` must be on the XL-aspect ladder."""
    return expand_gpt_to_config(model, target_config(model.config, n_layer))


def copied_param_ids(model: GPT, place: list[tuple[str, int]]) -> set[int]:
    """Parameter ids that came from a copied old block (plus embed/head/norm).

    Identity-inserted blocks are excluded so they can take a fresh cosine.
    """
    if len(place) != len(model.layers):
        raise ValueError(
            f"placement has {len(place)} entries, model has {len(model.layers)} layers"
        )
    ids = {id(model.embed_tokens.weight), id(model.lm_head.weight), id(model.norm.weight)}
    for i, (kind, _) in enumerate(place):
        if kind != "old":
            continue
        for p in model.layers[i].parameters():
            ids.add(id(p))
    return ids


def next_rung_layer(n_layer: int, ladder=None) -> int | None:
    return next_layer(n_layer, ladder)


@torch.no_grad()
def logit_max_diff(old: GPT, new: GPT, idx: torch.Tensor) -> float:
    old_was = old.training
    new_was = new.training
    old.eval()
    new.eval()
    a = old(idx).float()
    b = new(idx).float()
    old.train(old_was)
    new.train(new_was)
    return (a - b).abs().max().item()

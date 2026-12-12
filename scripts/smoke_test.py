"""CPU checks: ladder shapes, function-preserving expand, triggers."""
from __future__ import annotations

import os
import sys

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import math

import torch
import torch.nn.functional as F

from glt.configs import LADDER, parse_ladder, shape_for
from glt.expand import expand_gpt, expand_gpt_to_config, layer_placement
from glt.model import GPT, GPTConfig
from glt.triggers import build_trigger


def test_ladder_aspect():
    for L in LADDER:
        s = shape_for(L)
        assert s["n_embd"] == 128 * L
        assert s["n_head"] == L
        assert s["n_kv_head"] == L // 2
        assert s["n_embd"] % s["n_head"] == 0
        assert s["n_head"] % s["n_kv_head"] == 0
        assert s["n_embd"] // s["n_head"] == 128
        assert s["intermediate_size"] == int(3.5 * s["n_embd"])
        print(f"  L{L} d{s['n_embd']} h{s['n_head']}/{s['n_kv_head']} ff{s['intermediate_size']} OK")


def test_placement_double():
    m = layer_placement(2, 4)
    assert m == [("old", 0), ("id", 0), ("old", 1), ("id", 1)], m
    m = layer_placement(8, 16)
    assert len(m) == 16
    assert [k for k, _ in m] == ["old", "id"] * 8
    print(f"  double placement OK")


def test_placement_plus2():
    m = layer_placement(4, 6)
    kinds = [k for k, _ in m]
    assert kinds.count("old") == 4 and kinds.count("id") == 2
    old_ids = [i for k, i in m if k == "old"]
    assert old_ids == [0, 1, 2, 3]
    print(f"  L4→L6 placement {m} OK")


def test_parse_ladder():
    assert parse_ladder("") == LADDER
    assert parse_ladder("2,6,10,14,16") == (2, 6, 10, 14, 16)
    from glt.configs import next_layer
    assert next_layer(2, (2, 6, 10, 14, 16)) == 6
    assert next_layer(14, (2, 6, 10, 14, 16)) == 16
    assert next_layer(16, (2, 6, 10, 14, 16)) is None
    try:
        parse_ladder("2,5,16")
        raise AssertionError("expected ValueError")
    except ValueError:
        pass
    print("  parse_ladder OK")


def _tiny_cfg(n_layer, n_embd, n_head, n_kv, ff, T=16, V=64):
    return GPTConfig(
        sequence_len=T, vocab_size=V, n_layer=n_layer, n_embd=n_embd,
        n_head=n_head, n_kv_head=n_kv, intermediate_size=ff, rms_eps=1e-12,
    )


@torch.no_grad()
def test_expand_logits():
    """Width+depth expand should leave logits ~unchanged in fp32."""
    src = _tiny_cfg(2, 16, 2, 1, 32)
    dst = _tiny_cfg(4, 32, 4, 2, 64)
    torch.manual_seed(0)
    m = GPT(src, pad_vocab_size_to=64)
    m.init_weights()
    x = torch.randint(0, 64, (2, 8))
    old = m(x).float()
    n = expand_gpt_to_config(m, dst)
    new = n(x).float()
    diff = (old - new).abs().max().item()
    # rms eps + pad is not bitwise; this size should still be tight in fp32
    assert diff < 1e-4, diff
    print(f"  tiny L2→L4 max |Δlogit|={diff:.3e} OK")


@torch.no_grad()
def test_expand_ladder_rung():
    src = _tiny_cfg(2, 16, 2, 1, 56)
    # 3.5× ff, L2→L4 analog: d 16→32, ff 56→112
    dst = _tiny_cfg(4, 32, 4, 2, 112)
    torch.manual_seed(1)
    m = GPT(src, pad_vocab_size_to=64)
    m.init_weights()
    x = torch.randint(0, 64, (1, 8))
    old = m(x).float()
    n = expand_gpt_to_config(m, dst)
    new = n(x).float()
    diff = (old - new).abs().max().item()
    assert n.config.n_layer == 4 and n.config.n_embd == 32
    assert diff < 1e-4, diff
    print(f"  3.5× ff L2→L4 max |Δlogit|={diff:.3e} OK")


@torch.no_grad()
def test_expand_skip_rung():
    """L2→L6 analog: +4 layers, 3× width. Used by the 5-rung fixed testbed."""
    src = _tiny_cfg(2, 16, 2, 1, 56)
    dst = _tiny_cfg(6, 48, 6, 3, 168)
    torch.manual_seed(2)
    m = GPT(src, pad_vocab_size_to=64)
    m.init_weights()
    x = torch.randint(0, 64, (1, 8))
    old = m(x).float()
    n = expand_gpt_to_config(m, dst)
    new = n(x).float()
    diff = (old - new).abs().max().item()
    assert n.config.n_layer == 6 and n.config.n_embd == 48
    assert diff < 1e-4, diff
    print(f"  skip-rung L2→L6 max |Δlogit|={diff:.3e} OK")


def test_triggers():
    p = build_trigger("val_plateau", patience=3, delta=0.01)
    assert p.observe({"val": 4.0, "train": 3.0, "gap": 1.0, "step": 25})[0] is False
    assert p.observe({"val": 4.0, "train": 3.0, "gap": 1.0, "step": 50})[0] is False
    assert p.observe({"val": 4.0, "train": 3.0, "gap": 1.0, "step": 75})[0] is False
    fire, why = p.observe({"val": 4.0, "train": 3.0, "gap": 1.0, "step": 100})
    assert fire and "plateau" in why, (fire, why)
    # post-expand bounce vs previous size's val must re-arm, not stall
    p.reset({"val": 3.9, "train": 3.0, "gap": 0.9, "step": 75})
    assert p.best is None
    assert p.observe({"val": 4.03, "train": 3.0, "gap": 1.0, "step": 100})[0] is False
    assert p.observe({"val": 4.04, "train": 3.0, "gap": 1.0, "step": 125})[0] is False
    assert p.observe({"val": 4.04, "train": 3.0, "gap": 1.0, "step": 150})[0] is False
    fire, _ = p.observe({"val": 4.04, "train": 3.0, "gap": 1.0, "step": 175})
    assert fire
    p.reset({"val": 3.9, "train": 3.0, "gap": 0.9, "step": 75})
    # still improving at this size — do not fire
    p.observe({"val": 4.03, "train": 3.0, "gap": 1.0, "step": 100})
    assert p.observe({"val": 4.00, "train": 3.0, "gap": 1.0, "step": 125})[0] is False
    assert p.observe({"val": 3.96, "train": 3.0, "gap": 1.0, "step": 150})[0] is False
    assert p.observe({"val": 3.92, "train": 3.0, "gap": 1.0, "step": 175})[0] is False

    u = build_trigger("val_up", patience=4, delta=0.01)
    u.observe({"val": 3.00, "train": 2.0, "gap": 1.0, "step": 25})
    assert u.observe({"val": 3.05, "train": 2.0, "gap": 1.05, "step": 50})[0] is False
    assert u.observe({"val": 3.12, "train": 2.0, "gap": 1.12, "step": 75})[0] is False
    assert u.observe({"val": 3.20, "train": 2.0, "gap": 1.20, "step": 100})[0] is False
    fire, _ = u.observe({"val": 3.28, "train": 2.0, "gap": 1.28, "step": 125})
    assert fire
    u.reset({"val": 3.00, "train": 2.0, "gap": 1.0, "step": 125})
    u.observe({"val": 3.00, "train": 2.0, "gap": 1.0, "step": 150})
    u.observe({"val": 3.05, "train": 2.0, "gap": 1.05, "step": 175})
    fire, _ = u.observe({"val": 3.00, "train": 2.0, "gap": 1.00, "step": 200})
    assert fire is False

    g = build_trigger("gap_widen", patience=3, min_open=0.05, gap_floor=0.15)
    # falling val, widening gap past floor and vs reset — must fire
    g.observe({"val": 5.0, "train": 5.0, "gap": 0.00, "step": 25})
    assert g.observe({"val": 4.8, "train": 4.64, "gap": 0.16, "step": 50})[0] is False
    assert g.observe({"val": 4.6, "train": 4.42, "gap": 0.18, "step": 75})[0] is False
    fire, why = g.observe({"val": 4.4, "train": 4.20, "gap": 0.20, "step": 100})
    assert fire and "gap0" in why, (fire, why)
    g.reset()
    # opened vs reset but below the 0.15 floor
    g.observe({"val": 5.0, "train": 5.0, "gap": 0.00, "step": 25})
    for s in (50, 75, 100, 125):
        assert g.observe({"val": 4.5, "train": 4.40, "gap": 0.10, "step": s})[0] is False
    g.reset()
    # already at floor but never opened +0.05 vs reset
    g.observe({"val": 4.0, "train": 3.86, "gap": 0.14, "step": 25})
    for s in (50, 75, 100, 125):
        assert g.observe({"val": 4.0, "train": 3.84, "gap": 0.16, "step": s})[0] is False
    g.reset()
    # no floor: opened vs reset at gap 0.10 (would miss a 0.15 floor)
    g = build_trigger("gap_widen", patience=3, min_open=0.05, gap_floor=0)
    g.observe({"val": 5.0, "train": 5.0, "gap": 0.00, "step": 25})
    assert g.observe({"val": 4.8, "train": 4.74, "gap": 0.06, "step": 50})[0] is False
    assert g.observe({"val": 4.6, "train": 4.52, "gap": 0.08, "step": 75})[0] is False
    fire, why = g.observe({"val": 4.4, "train": 4.30, "gap": 0.10, "step": 100})
    assert fire and "gap0" in why and "floor" not in why, (fire, why)
    g.reset()
    # 1e-4 gap jitter around a small gap — do not fire
    g.observe({"val": 5.8, "train": 5.8025, "gap": -0.0025, "step": 25})
    g.observe({"val": 5.7, "train": 5.7024, "gap": -0.0024, "step": 50})
    g.observe({"val": 5.6, "train": 5.6023, "gap": -0.0023, "step": 75})
    fire, _ = g.observe({"val": 5.5, "train": 5.5022, "gap": -0.0022, "step": 100})
    assert fire is False

    f = build_trigger("fixed", every_steps=100)
    f.reset({"step": 0, "val": 4.0, "train": 3.0, "gap": 1.0})
    assert f.observe({"step": 50, "val": 4.0, "train": 3.0, "gap": 1.0})[0] is False
    assert f.observe({"step": 100, "val": 4.0, "train": 3.0, "gap": 1.0})[0] is True

    t = build_trigger("train_floor", patience=3, delta=0.01)
    t.observe({"val": 4.0, "train": 3.0, "gap": 1.0, "step": 25})
    t.observe({"val": 4.0, "train": 3.0, "gap": 1.0, "step": 50})
    t.observe({"val": 4.0, "train": 3.0, "gap": 1.0, "step": 75})
    fire, _ = t.observe({"val": 4.0, "train": 3.0, "gap": 1.0, "step": 100})
    assert fire
    print("  triggers OK")


def test_lr_schedule():
    from train import cosine_decay, schedule_lrm, warmup_then_constant

    assert abs(warmup_then_constant(0, 18) - 1 / 18) < 1e-12
    assert warmup_then_constant(17, 18) == 1.0
    assert warmup_then_constant(100, 18) == 1.0

    assert abs(cosine_decay(0, 1832, 18) - 1 / 18) < 1e-12
    assert cosine_decay(17, 1832, 18) == 1.0
    assert cosine_decay(1831, 1832, 18) < 0.01
    assert cosine_decay(0, 1832, 0) == 1.0
    assert cosine_decay(1831, 1832, 0) < 0.01
    assert abs(cosine_decay(1831, 1832, 18, eta_min=0.1) - 0.1) < 1e-3
    assert abs(cosine_decay(18, 1832, 18, eta_min=0.1) - 1.0) < 1e-12

    kw = dict(warmup_steps=18, cosine_steps=1832, global_step=50)
    assert schedule_lrm("wsd_xl", 50, is_xl_now=False, cosine_active=False, **kw) == 1.0
    assert schedule_lrm("wsd_xl", 0, is_xl_now=True, cosine_active=False, **kw) == 1 / 18
    assert schedule_lrm("wsd_xl_nowarm", 0, is_xl_now=False, cosine_active=False, **kw) == 1.0
    assert abs(
        schedule_lrm(
            "wsd_xl_nowarm", 0, is_xl_now=False, cosine_active=False,
            warmup_steps=18, cosine_steps=1832, global_step=0,
        )
        - 1 / 18
    ) < 1e-12
    assert schedule_lrm(
        "wsd_xl_nowarm", 0, is_xl_now=True, cosine_active=False, **kw,
    ) == 1.0
    assert schedule_lrm(
        "wsd_xl_plateau", 0, is_xl_now=True, cosine_active=True, **kw,
    ) == 1.0
    assert schedule_lrm("cosine_each", 17, is_xl_now=False, cosine_active=False, **kw) == 1.0
    assert abs(
        schedule_lrm(
            "cosine_each", 1831, is_xl_now=False, cosine_active=False,
            eta_min=0.1, **kw,
        )
        - 0.1
    ) < 1e-3
    assert schedule_lrm(
        "cosine_each", 1831, is_xl_now=True, cosine_active=False,
        eta_min=0.1, **kw,
    ) < 0.01
    full_kw = dict(warmup_steps=91, cosine_steps=9160, is_xl_now=False,
                   cosine_active=False)
    # Expand must not restart the 20-ep cosine: lrm follows global_step.
    assert abs(
        schedule_lrm("cosine_full", 0, global_step=0, **full_kw) - 1 / 91
    ) < 1e-12
    lrm_exp = schedule_lrm("cosine_full", 0, global_step=1825, **full_kw)
    assert 0.90 < lrm_exp < 0.92, lrm_exp
    lrm_xl = schedule_lrm("cosine_full", 0, global_step=7300, **full_kw)
    assert 0.09 < lrm_xl < 0.11, lrm_xl
    assert schedule_lrm("cosine_full", 0, global_step=9159, **full_kw) < 0.01
    from train import terminal_cosine
    assert terminal_cosine("cosine_full", is_xl_now=False, cosine_active=False)
    # thaw_wsd: flat after warmup, cosine after stable_steps.
    wsd_kw = dict(warmup_steps=18, cosine_steps=916, is_xl_now=True,
                  cosine_active=False, stable_steps=3664)
    assert abs(schedule_lrm("thaw_wsd", 0, global_step=0, **wsd_kw) - 1 / 18) < 1e-12
    assert schedule_lrm("thaw_wsd", 0, global_step=100, **wsd_kw) == 1.0
    assert schedule_lrm("thaw_wsd", 0, global_step=3663, **wsd_kw) == 1.0
    assert schedule_lrm("thaw_wsd", 0, global_step=3664, **wsd_kw) == 1.0
    assert schedule_lrm("thaw_wsd", 0, global_step=3664 + 915, **wsd_kw) < 0.01
    assert terminal_cosine("thaw_wsd", is_xl_now=True, cosine_active=False)
    print("  lr schedule OK")


def test_optimizer_after_tiny_expand():
    from glt.muon import setup_optimizer
    src = _tiny_cfg(2, 16, 2, 1, 32)
    dst = _tiny_cfg(4, 32, 4, 2, 64)
    torch.manual_seed(0)
    m = GPT(src, pad_vocab_size_to=64)
    m.init_weights()
    n = expand_gpt_to_config(m, dst)
    opt, lrs = setup_optimizer(n, lr_multiplier=0.15, weight_decay=1.0)
    n_opt = sum(p.numel() for g in opt.param_groups for p in g["params"])
    n_mod = sum(p.numel() for p in n.parameters())
    assert n_opt == n_mod, (n_opt, n_mod)
    print(f"  optimizer after expand {n_opt:,} params  matrix_lr={lrs['matrix_lr']:g} OK")


def test_split_old_lrm():
    from glt.expand import copied_param_ids
    from glt.muon import setup_optimizer

    src = _tiny_cfg(2, 16, 2, 1, 32)
    dst = _tiny_cfg(4, 32, 4, 2, 64)
    torch.manual_seed(0)
    m = GPT(src, pad_vocab_size_to=64)
    m.init_weights()
    n = expand_gpt_to_config(m, dst)
    place = layer_placement(2, 4)
    old_ids = copied_param_ids(n, place)
    assert place[0][0] == "old" and place[1][0] == "id"
    for p in n.layers[0].parameters():
        assert id(p) in old_ids
    for p in n.layers[1].parameters():
        assert id(p) not in old_ids
    assert id(n.embed_tokens.weight) in old_ids
    opt, _ = setup_optimizer(n, lr_multiplier=0.15, weight_decay=1.0,
                             old_param_ids=old_ids)
    n_opt = sum(p.numel() for g in opt.param_groups for p in g["params"])
    n_mod = sum(p.numel() for p in n.parameters())
    assert n_opt == n_mod, (n_opt, n_mod)
    roles = {g["lrm_role"] for g in opt.param_groups}
    assert roles == {"old", "new"}, roles
    old_n = sum(p.numel() for g in opt.param_groups if g["lrm_role"] == "old"
                for p in g["params"])
    new_n = sum(p.numel() for g in opt.param_groups if g["lrm_role"] == "new"
                for p in g["params"])
    assert old_n > 0 and new_n > 0
    print(f"  split-old optimizer old={old_n:,} new={new_n:,} OK")


def test_split_old_at_flags():
    from argparse import Namespace
    from train import split_old_at

    off = Namespace(split_old_lrm=None, split_old_include_xl=False)
    assert split_old_at(off, 6) is False
    hold = Namespace(split_old_lrm=0.1, split_old_include_xl=False)
    assert split_old_at(hold, 6) is True
    assert split_old_at(hold, 16) is False
    freeze = Namespace(split_old_lrm=0.0, split_old_include_xl=True)
    assert split_old_at(freeze, 6) is True
    assert split_old_at(freeze, 16) is True
    print("  split_old_at flags OK")


def test_thaw_schedule_and_freeze():
    from glt.muon import setup_optimizer
    from glt.thaw import (
        freeze_middle, identity_init_middle, live_nparams, middle_layer_indices,
        plan_thaw, thaw_steps, thaw_unit, thaw_units,
    )

    assert middle_layer_indices(16, 2) == list(range(2, 14))
    steps, until = thaw_steps(108, 4580, 0.8)
    assert until == 3664, until
    assert len(steps) == 108
    assert steps[-1] == until
    assert steps[0] == round(until / 108)
    assert all(1 <= s <= until for s in steps)
    bsteps, buntil = thaw_steps(12, 4580, 0.8)
    assert buntil == 3664
    assert len(bsteps) == 12
    assert bsteps[-1] == buntil
    assert bsteps[0] == round(until / 12)
    burst, b_until = thaw_steps(12, 1832, 1.0, burst=True)
    assert b_until == 1832
    assert burst == [1832] * 12

    cfg = _tiny_cfg(6, 16, 2, 1, 32)
    torch.manual_seed(0)
    m = GPT(cfg, pad_vocab_size_to=64)
    m.init_weights()
    edge_o = m.layers[0].self_attn.o_proj.weight.detach().clone()
    identity_init_middle(m, edge=2)
    assert middle_layer_indices(6, 2) == [2, 3]
    for i in (2, 3):
        assert m.layers[i].self_attn.o_proj.weight.abs().max().item() == 0
        assert m.layers[i].mlp.down_proj.weight.abs().max().item() == 0
        assert m.layers[i].self_attn.q_proj.weight.abs().max().item() > 0
    assert torch.equal(m.layers[0].self_attn.o_proj.weight, edge_o)
    x = torch.randint(0, 64, (2, 8))
    y1 = m(x).float()
    with torch.no_grad():
        m.layers[2].self_attn.q_proj.weight.add_(1.0)
    y2 = m(x).float()
    assert (y1 - y2).abs().max().item() < 1e-5
    n_frozen = freeze_middle(m, edge=2)
    assert n_frozen > 0
    live0 = live_nparams(m)
    total = sum(p.numel() for p in m.parameters())
    assert live0 == total - n_frozen
    for i in (0, 1, 4, 5):
        assert all(p.requires_grad for p in m.layers[i].parameters())
    mods = thaw_units(m, "module", edge=2)
    blocks = thaw_units(m, "block", edge=2)
    assert len(mods) == 18 and len(blocks) == 2
    opt, _ = setup_optimizer(m, lr_multiplier=0.15, weight_decay=1.0)
    n_opt = sum(p.numel() for g in opt.param_groups for p in g["params"])
    assert n_opt == live0, (n_opt, live0)
    leftover_live = [
        n for n, p in m.named_parameters()
        if p.requires_grad and id(p) not in {
            id(q) for g in opt.param_groups for q in g["params"]
        }
    ]
    assert leftover_live == []

    plan, until = plan_thaw(m, "module", seed=0, total_steps=100,
                            until_frac=0.8, edge=2)
    assert until == 80
    assert len(plan) == 18
    assert plan[-1][0] == 80
    plan2, _ = plan_thaw(m, "module", seed=0, total_steps=100,
                         until_frac=0.8, edge=2)
    assert [u[0] for _, u in plan] == [u[0] for _, u in plan2]
    n = thaw_unit(plan[0][1])
    assert n > 0
    opt2, _ = setup_optimizer(m, lr_multiplier=0.15, weight_decay=1.0)
    n_opt2 = sum(p.numel() for g in opt2.param_groups for p in g["params"])
    assert n_opt2 == live_nparams(m)
    assert n_opt2 == live0 + n
    print(
        f"  thaw schedule until={until} modules={len(mods)} blocks={len(blocks)} "
        f"live0={live0:,}/{total:,} OK"
    )


def test_thaw_keep_opt_state():
    from glt.muon import collect_optimizer_state, restore_optimizer_state, setup_optimizer
    from glt.thaw import freeze_middle, identity_init_middle, plan_thaw, thaw_unit

    cfg = _tiny_cfg(6, 16, 2, 1, 32)
    torch.manual_seed(0)
    m = GPT(cfg, pad_vocab_size_to=64)
    m.init_weights()
    identity_init_middle(m, edge=2)
    freeze_middle(m, edge=2)
    opt, _ = setup_optimizer(m, lr_multiplier=0.15, weight_decay=1.0)
    live_p = m.layers[0].self_attn.q_proj.weight
    live_adam = m.embed_tokens.weight
    for group in opt.param_groups:
        if group["kind"] == "adamw":
            for p in group["params"]:
                st = opt.state[p]
                st["step"] = 4
                st["exp_avg"] = torch.randn_like(p)
                st["exp_avg_sq"] = torch.rand_like(p)
        elif group["kind"] == "muon" and group["params"]:
            params = group["params"]
            p0 = params[0]
            st = opt.state[p0]
            st["momentum_buffer"] = torch.randn(len(params), *p0.shape)
            if p0.shape[-2] >= p0.shape[-1]:
                st["second_momentum_buffer"] = torch.rand(
                    len(params), p0.shape[-2], 1)
            else:
                st["second_momentum_buffer"] = torch.rand(
                    len(params), 1, p0.shape[-1])
    adamw, muon = collect_optimizer_state(opt)
    assert id(live_p) in muon
    old_mom = muon[id(live_p)]["momentum_buffer"].clone()
    assert old_mom.abs().sum().item() > 0
    assert id(live_adam) in adamw
    old_avg = adamw[id(live_adam)]["exp_avg"].clone()
    assert old_avg.abs().sum().item() > 0

    plan, _ = plan_thaw(m, "block", seed=0, total_steps=100,
                        until_frac=0.8, edge=2)
    new_params = plan[0][1][1]
    thaw_unit(plan[0][1])
    opt2, _ = setup_optimizer(m, lr_multiplier=0.15, weight_decay=1.0)
    n_kept = restore_optimizer_state(opt2, adamw, muon)
    assert n_kept > 0
    _, muon2 = collect_optimizer_state(opt2)
    assert torch.equal(muon2[id(live_p)]["momentum_buffer"], old_mom)
    adamw2, _ = collect_optimizer_state(opt2)
    assert torch.equal(adamw2[id(live_adam)]["exp_avg"], old_avg)
    for p in new_params:
        if id(p) in muon2:
            assert muon2[id(p)]["momentum_buffer"].abs().sum().item() == 0
    print(f"  thaw keep-opt kept {n_kept} tensors OK")


def test_copy_identity_from_neighbor():
    from glt.thaw import (
        copy_identity_from_neighbor, freeze_middle, identity_init_middle,
        nearest_live_layer_index, thaw_units,
    )

    cfg = _tiny_cfg(6, 16, 2, 1, 32)
    torch.manual_seed(0)
    m = GPT(cfg, pad_vocab_size_to=64)
    m.init_weights()
    identity_init_middle(m, edge=2)
    freeze_middle(m, edge=2)
    assert nearest_live_layer_index(m, 2) == 1
    with torch.no_grad():
        m.layers[1].self_attn.q_proj.weight.add_(0.5)
    x = torch.randint(0, 64, (2, 8))
    y1 = m(x).float()
    units = thaw_units(m, "block", edge=2)
    src = copy_identity_from_neighbor(m, units[0])
    assert src == 1
    assert torch.equal(
        m.layers[2].self_attn.q_proj.weight,
        m.layers[1].self_attn.q_proj.weight,
    )
    assert m.layers[2].self_attn.o_proj.weight.abs().max().item() == 0
    assert m.layers[2].mlp.down_proj.weight.abs().max().item() == 0
    y2 = m(x).float()
    assert (y1 - y2).abs().max().item() < 1e-5
    from glt.thaw import thaw_unit
    thaw_unit(units[0])
    assert copy_identity_from_neighbor(m, units[0]) is None
    print("  copy-neighbor identity logits OK")


def test_thaw_burst_writes_warmup():
    from glt.thaw import (
        apply_thaw_warmup_grads, copy_identity_from_neighbor, freeze_middle,
        freeze_writes_only, identity_init_middle, nearest_live_layer_index,
        plan_thaw, thaw_unit, thaw_units, thaw_warmup_scale, unit_layer,
    )

    cfg = _tiny_cfg(6, 16, 2, 1, 32)
    torch.manual_seed(0)
    m = GPT(cfg, pad_vocab_size_to=64)
    m.init_weights()
    identity_init_middle(m, edge=2)
    freeze_middle(m, edge=2)
    plan, until = plan_thaw(m, "block", seed=0, total_steps=100,
                            until_frac=1.0, edge=2, burst=True, order="seq")
    assert until == 100
    assert [s for s, _ in plan] == [100, 100]
    assert [n for _, (n, _) in plan] == ["L2", "L3"]
    stag, _ = plan_thaw(m, "block", seed=0, total_steps=100,
                        until_frac=1.0, edge=2, burst=False, order="seq")
    assert [s for s, _ in stag] == [50, 100]

    units = [u for _, u in plan]
    donors_all_frozen = [nearest_live_layer_index(m, unit_layer(u[0]))
                         for u in units]
    assert donors_all_frozen == [1, 4]
    copies = []
    for u in units:
        copies.append(copy_identity_from_neighbor(m, u))
    assert copies == [1, 4]
    for u in units:
        thaw_unit(u)
    # Sequential copy+thaw would have copied L3 from just-thawed L2.
    m2 = GPT(cfg, pad_vocab_size_to=64)
    m2.init_weights()
    identity_init_middle(m2, edge=2)
    freeze_middle(m2, edge=2)
    seq_donors = []
    for u in thaw_units(m2, "block", edge=2):
        seq_donors.append(copy_identity_from_neighbor(m2, u))
        thaw_unit(u)
    assert seq_donors == [1, 2]

    torch.manual_seed(1)
    mw = GPT(cfg, pad_vocab_size_to=64)
    mw.init_weights()
    identity_init_middle(mw, edge=2)
    n_fr = freeze_writes_only(mw, edge=2)
    assert n_fr == (
        mw.layers[2].self_attn.o_proj.weight.numel()
        + mw.layers[2].mlp.down_proj.weight.numel()
    ) * 2
    for i in (2, 3):
        assert not mw.layers[i].self_attn.o_proj.weight.requires_grad
        assert not mw.layers[i].mlp.down_proj.weight.requires_grad
        assert mw.layers[i].self_attn.q_proj.weight.requires_grad
        assert mw.layers[i].mlp.gate_proj.weight.requires_grad
    wu = thaw_units(mw, "block", edge=2, writes_only=True)
    assert [n for n, _ in wu] == ["L2.writes", "L3.writes"]
    assert all(len(ps) == 2 for _, ps in wu)
    x = torch.randint(0, 64, (2, 8))
    y1 = mw(x).float()
    with torch.no_grad():
        mw.layers[2].self_attn.q_proj.weight.add_(1.0)
    y2 = mw(x).float()
    assert (y1 - y2).abs().max().item() < 1e-5
    assert copy_identity_from_neighbor(mw, wu[0]) is None
    wplan, _ = plan_thaw(mw, "block", seed=0, total_steps=80,
                         until_frac=1.0, edge=2, writes_only=True)
    assert [n for _, (n, _) in wplan] == ["L2.writes", "L3.writes"]

    W = 18
    assert thaw_warmup_scale(10, 10, W) == 1 / W
    assert abs(thaw_warmup_scale(10 + 16, 10, W) - 17 / W) < 1e-12
    assert thaw_warmup_scale(10 + 17, 10, W) == 1.0
    assert thaw_warmup_scale(10, 10, 0) == 1.0
    p = torch.nn.Parameter(torch.ones(2, 2))
    p.grad = torch.ones_like(p)
    n_scaled = apply_thaw_warmup_grads([p], {id(p): 5}, 5, W)
    assert n_scaled == 1
    assert torch.allclose(p.grad, torch.ones(2, 2) / W)
    p.grad = torch.ones_like(p)
    assert apply_thaw_warmup_grads([p], {id(p): 5}, 5 + W - 1, W) == 0
    print("  thaw burst / writes-only / warmup OK")


def test_thaw_orders():
    from glt.thaw import (
        inside_out_layers, order_units, outside_in_layers, thaw_units,
    )

    assert inside_out_layers(list(range(2, 14)))[0] == 8
    assert outside_in_layers(list(range(2, 14)))[:2] == [2, 13]
    cfg = _tiny_cfg(6, 16, 2, 1, 32)
    m = GPT(cfg, pad_vocab_size_to=64)
    m.init_weights()
    blocks = thaw_units(m, "block", edge=2)
    seq = order_units(blocks, "seq", 0)
    assert [n for n, _ in seq] == ["L2", "L3"]
    io = order_units(blocks, "inside_out", 0)
    assert [n for n, _ in io] == ["L3", "L2"]
    oi = order_units(blocks, "outside_in", 0)
    assert [n for n, _ in oi] == ["L2", "L3"]
    mods = thaw_units(m, "module", edge=2)
    safe = order_units(mods, "resid_safe", 0)
    names = [n for n, _ in safe]
    # First two of a layer must be o_proj / down_proj (in layer order).
    first_layer = names[0].split(".")[0]
    chunk = [n for n in names if n.startswith(first_layer + ".") or n == first_layer]
    assert any("o_proj" in n for n in chunk[:2])
    assert any("down_proj" in n for n in chunk[:2])
    att = thaw_units(m, "attn_mlp", edge=2)
    assert len(att) == 4
    assert att[0][0].endswith(".attn") and att[1][0].endswith(".mlp")
    print("  thaw orders OK")


def test_campaign_skip_rules():
    from campaign import CERT, MATCH, WIN, wave2_todo, wave3_todo

    empty2 = wave2_todo({})
    assert empty2 == []
    # WSD matched 00 → no cosine_after.
    assert "thaw_block_cosine_after" not in wave2_todo(
        {"thaw_block_wsd_10ep": CERT + 0.005}
    )
    assert "thaw_block_cosine_after" in wave2_todo(
        {"thaw_block_wsd_10ep": CERT + MATCH + 0.01}
    )
    # Unfrozen 10ep crushes thaw → skip until0.5.
    assert "thaw_block_until0.5_10ep" not in wave2_todo(
        {"xl_unfrozen_10ep": 4.00, "thaw_block_10ep": 4.13}
    )
    assert "thaw_block_until0.5_10ep" in wave2_todo(
        {"xl_unfrozen_10ep": 4.20, "thaw_block_10ep": 4.13}
    )
    # 4-ep thaw matches 00 → skip 8ep / wsd / order.
    t4ok = {"thaw_block_4ep": CERT + 0.005}
    w2 = wave2_todo(t4ok)
    assert "thaw_block_8ep" not in w2
    assert "thaw_block_insideout_4ep" not in w2
    t4bad = {"thaw_block_4ep": CERT + MATCH + 0.05}
    w2b = wave2_todo(t4bad)
    assert "thaw_block_8ep" in w2b and "thaw_block_insideout_4ep" in w2b
    assert wave3_todo({"thaw_block_4ep": CERT}) == []
    w3 = wave3_todo({"thaw_block_4ep": CERT + 0.05})
    assert "thaw_block_seq_4ep" in w3
    assert "thaw_noiseinit_4ep" in w3
    w3wd = wave3_todo({
        "thaw_block_4ep": CERT + 0.05,
        "xl_unfrozen_4ep": 3.94,
        "xl_unfrozen_10ep": 4.20,
    })
    assert "thaw_block_10ep_wd1.6" in w3wd
    print("  campaign skip rules OK")


def test_loop_untie():
    from glt.loop import (
        apply_adjacent_loop, apply_ops, loop_slots_of, n_unique_blocks,
        plan_loop_untie, tied_runs, untie_halve_all,
    )
    from glt.muon import setup_optimizer

    cfg = _tiny_cfg(4, 16, 2, 1, 32)
    torch.manual_seed(0)
    m = GPT(cfg, pad_vocab_size_to=64)
    m.init_weights()
    x = torch.randint(0, 64, (2, 8))
    apply_adjacent_loop(m, 2, 2)
    assert n_unique_blocks(m) == 2
    assert loop_slots_of(m) == [0, 0, 1, 1], loop_slots_of(m)
    old = m(x).float()
    ev = untie_halve_all(m)
    assert len(ev) == 2
    assert n_unique_blocks(m) == 4
    assert loop_slots_of(m) == [0, 2, 1, 3], loop_slots_of(m)
    new = m(x).float()
    diff = (old - new).abs().max().item()
    assert diff < 1e-6, diff
    opt, _ = setup_optimizer(m, lr_multiplier=0.15, weight_decay=1.0)
    n_opt = sum(p.numel() for g in opt.param_groups for p in g["params"])
    assert n_opt == sum(p.numel() for p in m.parameters())
    print(f"  loop 2×2 untie |Δlogit|={diff:.3e} OK")

    cfg8 = _tiny_cfg(8, 16, 2, 1, 32)
    torch.manual_seed(1)
    m = GPT(cfg8, pad_vocab_size_to=64)
    m.init_weights()
    apply_adjacent_loop(m, 2, 4)
    assert loop_slots_of(m) == [0, 0, 0, 0, 1, 1, 1, 1]
    old = m(x).float()
    n1 = untie_halve_all(m)
    assert len(n1) == 2
    assert loop_slots_of(m) == [0, 0, 2, 2, 1, 1, 3, 3], loop_slots_of(m)
    mid = m(x).float()
    assert (old - mid).abs().max().item() < 1e-6
    n2 = untie_halve_all(m)
    assert len(n2) == 4
    assert n_unique_blocks(m) == 8
    assert len(tied_runs(loop_slots_of(m))) == 8
    last = m(x).float()
    assert (mid - last).abs().max().item() < 1e-6
    print("  loop 2×4 double-halve logits OK")

    spe, grow = 458, 1832
    p_cos = plan_loop_untie(
        "cosine", grow_steps=grow, steps_per_epoch=spe, n_unique=8, repeats=2,
    )
    assert p_cos == [(grow, "halve")], p_cos
    p_mid = plan_loop_untie(
        "midflat", grow_steps=grow, steps_per_epoch=spe, n_unique=8, repeats=2,
    )
    assert p_mid == [(grow // 2, "halve")], p_mid
    p_x4 = plan_loop_untie(
        "halve_mid_then_cos", grow_steps=grow, steps_per_epoch=spe,
        n_unique=4, repeats=4,
    )
    assert p_x4 == [(grow // 2, "halve"), (grow, "halve")], p_x4
    p_g = plan_loop_untie(
        "gradual", grow_steps=grow, steps_per_epoch=spe, n_unique=8, repeats=2,
    )
    pair_steps = [s for s, op in p_g if op != "halve"]
    assert pair_steps == [spe, 2 * spe, 3 * spe, grow], pair_steps
    assert p_g[-1] == (grow, "halve")
    assert p_g[-2][0] == grow and p_g[-2][1] != "halve"
    p_even = plan_loop_untie(
        "even", grow_steps=grow, steps_per_epoch=spe, n_unique=8, repeats=2,
    )
    even_steps = [s for s, _ in p_even]
    assert even_steps == [round((i + 1) * grow / 8) for i in range(7)] + [grow], even_steps
    assert all(op != "halve" for _, op in p_even)
    assert p_even[-1][0] == grow and p_even[-2][0] < grow
    assert plan_loop_untie(
        "none", grow_steps=grow, steps_per_epoch=spe, n_unique=8, repeats=2,
    ) == []
    assert len({s for s, _ in p_even}) == 8
    cfg = _tiny_cfg(4, 16, 2, 1, 32)
    torch.manual_seed(2)
    m = GPT(cfg, pad_vocab_size_to=64)
    m.init_weights()
    apply_adjacent_loop(m, 2, 2)
    old = m(x).float()
    apply_ops(m, [("pair", 0, 2), "halve"])
    assert n_unique_blocks(m) == 4
    assert (old - m(x).float()).abs().max().item() < 1e-6
    print("  loop plans + gradual ops OK")

    from glt.loop import apply_edge_loop, apply_stack_loop, apply_tied_lr_grads
    cfg16 = _tiny_cfg(16, 16, 2, 1, 32)
    torch.manual_seed(3)
    m = GPT(cfg16, pad_vocab_size_to=64)
    m.init_weights()
    apply_edge_loop(m, 4, 2)
    assert n_unique_blocks(m) == 12
    assert loop_slots_of(m) == [
        0, 1, 2, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 9, 10, 11
    ], loop_slots_of(m)
    old = m(x).float()
    ev = untie_halve_all(m)
    assert len(ev) == 4
    assert n_unique_blocks(m) == 16
    slots = loop_slots_of(m)
    assert len(slots) == 16 and len(set(slots)) == 16, slots
    assert (old - m(x).float()).abs().max().item() < 1e-6
    print("  loop edge=4 map + cosine-halve logits OK")

    cfg = _tiny_cfg(4, 16, 2, 1, 32)
    torch.manual_seed(4)
    m = GPT(cfg, pad_vocab_size_to=64)
    m.init_weights()
    apply_stack_loop(m, 2, 2)
    assert loop_slots_of(m) == [0, 1, 0, 1], loop_slots_of(m)
    old = m(x).float()
    ev = untie_halve_all(m)
    assert len(ev) == 2
    assert loop_slots_of(m) == [0, 1, 2, 3], loop_slots_of(m)
    assert (old - m(x).float()).abs().max().item() < 1e-6
    print("  loop stack 2×2 untying logits OK")

    p_midcos = plan_loop_untie(
        "midcos", grow_steps=1830, steps_per_epoch=458, n_unique=8, repeats=2,
        cosine_start=1830, cosine_steps=1832,
    )
    assert p_midcos == [(1830 + 916, "halve")], p_midcos
    p_late = plan_loop_untie(
        "latecos", grow_steps=1830, steps_per_epoch=458, n_unique=8, repeats=2,
        cosine_start=1830, cosine_steps=1832,
    )
    assert p_late == [(1830 + round(0.8 * 1832), "halve")], p_late
    p_cos_full = plan_loop_untie(
        "cosine", grow_steps=3664, steps_per_epoch=458, n_unique=8, repeats=2,
        cosine_start=1832, cosine_steps=3664,
    )
    assert p_cos_full == [(1832, "halve")], p_cos_full
    p_lad = plan_loop_untie(
        "ladder", grow_steps=1830, steps_per_epoch=458, n_unique=2, repeats=8,
        cosine_start=1830, cosine_steps=1832,
    )
    assert [s for s, op in p_lad] == [610, 1220, 1830], p_lad
    assert all(op == "halve" for _, op in p_lad)
    print("  loop midcos/latecos/cosine_full/ladder plans OK")

    cfg = _tiny_cfg(4, 16, 2, 1, 32)
    torch.manual_seed(5)
    m = GPT(cfg, pad_vocab_size_to=64)
    m.init_weights()
    apply_adjacent_loop(m, 2, 2)
    for p in m.parameters():
        p.grad = torch.ones_like(p)
    n = apply_tied_lr_grads(m, 0.5)
    assert n > 0
    for i, layer in enumerate(m.layers):
        scale = 0.5  # both unique blocks are tied in 2×2
        for p in layer.parameters():
            assert torch.allclose(p.grad, torch.full_like(p.grad, scale))
    print("  loop tied-lrm grad scale OK")

    from glt.loop import apply_loop
    cfg16 = _tiny_cfg(16, 16, 2, 1, 32)
    torch.manual_seed(6)
    m = GPT(cfg16, pad_vocab_size_to=64)
    m.init_weights()
    apply_loop(m, n_unique=8, repeats=2, topo="palindrome")
    assert loop_slots_of(m) == list(range(8)) + list(range(7, -1, -1)), loop_slots_of(m)
    assert n_unique_blocks(m) == 8
    old = m(x).float()
    ev = untie_halve_all(m)
    assert len(ev) == 8
    assert n_unique_blocks(m) == 16
    assert (old - m(x).float()).abs().max().item() < 1e-6
    print("  loop palindrome map + cosine-halve logits OK")

    p_atm = plan_loop_untie(
        "attn_then_mlp", grow_steps=1832, steps_per_epoch=458,
        n_unique=8, repeats=2,
    )
    assert p_atm == [(1832, "halve_attn"), (1832 + 458, "untie_mlp")], p_atm
    cfg = _tiny_cfg(4, 16, 2, 1, 32)
    torch.manual_seed(7)
    m = GPT(cfg, pad_vocab_size_to=64)
    m.init_weights()
    apply_adjacent_loop(m, 2, 2)
    old = m(x).float()
    ev = apply_ops(m, ["halve_attn"])
    assert len(ev) == 2
    assert n_unique_blocks(m) == 4
    assert all(
        id(m.layers[e["src"]].mlp) == id(m.layers[e["dst"]].mlp) for e in ev
    )
    assert (old - m(x).float()).abs().max().item() < 1e-6
    opt, _ = setup_optimizer(m, lr_multiplier=0.15, weight_decay=1.0)
    ids = [id(p) for g in opt.param_groups for p in g["params"]]
    assert len(ids) == len(set(ids)), "shared MLP registered twice in optimizer"
    n_opt = sum(p.numel() for g in opt.param_groups for p in g["params"])
    assert n_opt == sum(p.numel() for p in m.parameters())
    ev2 = apply_ops(m, ["untie_mlp"])
    assert len(ev2) == 2
    assert all(
        id(m.layers[e["src"]].mlp) != id(m.layers[e["dst"]].mlp) for e in ev2
    )
    assert (old - m(x).float()).abs().max().item() < 1e-6
    print("  loop attn_then_mlp logits + unique opt params OK")

    torch.manual_seed(8)
    m = GPT(cfg, pad_vocab_size_to=64)
    m.init_weights()
    apply_adjacent_loop(m, 2, 2)
    old = m(x).float()
    torch.manual_seed(0)
    ev = untie_halve_all(m, noise=1e-3)
    diff = (old - m(x).float()).abs().max().item()
    assert diff > 1e-4, diff
    print(f"  loop clone-noise |Δlogit|={diff:.3e} OK")

    from glt.muon import collect_optimizer_state, copy_optimizer_state_to_clones, restore_optimizer_state
    torch.manual_seed(9)
    m = GPT(cfg, pad_vocab_size_to=64)
    m.init_weights()
    apply_adjacent_loop(m, 2, 2)
    opt, _ = setup_optimizer(m, lr_multiplier=0.15, weight_decay=1.0)
    src_p = m.layers[0].self_attn.q_proj.weight
    src_ln = m.layers[0].input_layernorm.weight
    for group in opt.param_groups:
        if group["kind"] == "adamw":
            for p in group["params"]:
                st = opt.state[p]
                st["step"] = 4
                st["exp_avg"] = torch.randn_like(p)
                st["exp_avg_sq"] = torch.rand_like(p)
        elif group["kind"] == "muon" and group["params"]:
            params = group["params"]
            p0 = params[0]
            st = opt.state[p0]
            st["momentum_buffer"] = torch.randn(len(params), *p0.shape)
            if p0.shape[-2] >= p0.shape[-1]:
                st["second_momentum_buffer"] = torch.rand(
                    len(params), p0.shape[-2], 1)
            else:
                st["second_momentum_buffer"] = torch.rand(
                    len(params), 1, p0.shape[-1])
    adamw, muon = collect_optimizer_state(opt)
    old_mom = muon[id(src_p)]["momentum_buffer"].clone()
    old_avg = adamw[id(src_ln)]["exp_avg"].clone()
    events = untie_halve_all(m)
    n_copied = copy_optimizer_state_to_clones(m, events, adamw, muon)
    assert n_copied > 0
    ev0 = next(e for e in events if e["src"] == 0)
    dst_p = m.layers[ev0["dst"]].self_attn.q_proj.weight
    dst_ln = m.layers[ev0["dst"]].input_layernorm.weight
    assert torch.equal(muon[id(dst_p)]["momentum_buffer"], old_mom)
    assert torch.equal(adamw[id(dst_ln)]["exp_avg"], old_avg)
    opt2, _ = setup_optimizer(m, lr_multiplier=0.15, weight_decay=1.0)
    restore_optimizer_state(opt2, adamw, muon)
    adamw2, muon2 = collect_optimizer_state(opt2)
    assert torch.equal(muon2[id(dst_p)]["momentum_buffer"], old_mom)
    assert torch.equal(adamw2[id(dst_ln)]["exp_avg"], old_avg)
    print(f"  loop keep-opt copied {n_copied} clone rows OK")

    from glt.loop import alternate_slots, apply_ops, couple_loss, plan_loop_untie
    cfg = _tiny_cfg(4, 16, 2, 1, 32)
    torch.manual_seed(10)
    m = GPT(cfg, pad_vocab_size_to=64)
    m.init_weights()
    apply_adjacent_loop(m, 2, 2)
    x = torch.randint(0, 64, (2, 8))
    old = m(x).float()
    ev = apply_ops(m, ["halve_lora"], lora_rank=4)
    assert len(ev) == 2 and ev[0]["kind"] == "lora"
    diff = (old - m(x).float()).abs().max().item()
    assert diff < 1e-5, diff
    from glt.muon import setup_optimizer
    opt, _ = setup_optimizer(m, lr_multiplier=0.15, weight_decay=1.0)
    ids = [id(p) for g in opt.param_groups for p in g["params"]]
    assert len(ids) == len(set(ids))
    print(f"  loop lora untie |Δlogit|={diff:.3e} unique opt OK")

    torch.manual_seed(11)
    m = GPT(cfg, pad_vocab_size_to=64)
    m.init_weights()
    apply_adjacent_loop(m, 2, 2)
    old = m(x).float()
    evs = apply_ops(m, ["halve"])
    assert n_unique_blocks(m) == 4
    apply_ops(m, ["retie"])
    assert n_unique_blocks(m) == 2
    assert loop_slots_of(m) == [0, 0, 1, 1], loop_slots_of(m)
    assert (old - m(x).float()).abs().max().item() < 1e-5
    print("  loop retie merge logits OK")

    torch.manual_seed(12)
    m = GPT(cfg, pad_vocab_size_to=64)
    m.init_weights()
    apply_adjacent_loop(m, 2, 2)
    apply_ops(m, ["halve"])
    c = couple_loss(m, [(0, 2), (1, 3)])
    assert c.item() < 1e-8, c.item()
    m.layers[2].self_attn.q_proj.weight.data.add_(0.1)
    c2 = couple_loss(m, [(0, 2)])
    assert c2.item() > 0
    print("  loop couple loss OK")

    assert alternate_slots([0, 0, 1, 1]) == [0, 1, 0, 1]
    assert alternate_slots([0, 2, 1, 3]) == [3, 1, 2, 0]
    p_ret = plan_loop_untie(
        "retie_cycle", grow_steps=1832, steps_per_epoch=458, n_unique=8, repeats=2,
    )
    assert [op for _, op in p_ret] == ["halve", "retie", "halve"], p_ret
    p_lo = plan_loop_untie(
        "lora", grow_steps=1832, steps_per_epoch=458, n_unique=8, repeats=2,
    )
    assert p_lo == [(1832, "halve_lora")], p_lo
    print("  loop idea plans + alt slots OK")

    cfg4 = _tiny_cfg(4, 16, 2, 1, 32)
    torch.manual_seed(13)
    m = GPT(cfg4, pad_vocab_size_to=64)
    m.init_weights()
    apply_adjacent_loop(m, 2, 4)
    assert loop_slots_of(m) == [0, 0, 0, 0, 1, 1, 1, 1]
    assert n_unique_blocks(m) == 2
    old = m(x).float()
    apply_ops(m, ["halve"])
    assert n_unique_blocks(m) == 4
    assert (old - m(x).float()).abs().max().item() < 1e-5
    print("  loop extra unroll 2×4 logits OK")

    torch.manual_seed(14)
    m = GPT(cfg, pad_vocab_size_to=64)
    m.init_weights()
    apply_adjacent_loop(m, 2, 2)
    ev = apply_ops(m, ["halve"])
    m.loop_alias = {e["dst"]: e["src"] for e in ev}
    m.loop_drop_p = 1.0
    m.train()
    # p=1 always uses src; equivalent to stay-tied on the original two
    y_drop = m(x).float()
    m.loop_drop_p = 0.0
    m.eval()
    # eval ignores drop
    print("  loop drop-share forward OK")


def test_seq_consist():
    from glt.consist import consist_extra, prefix_depth

    assert prefix_depth(16) == 8
    assert prefix_depth(7) == 3
    cfg = _tiny_cfg(4, 16, 2, 1, 32, T=8, V=64)
    torch.manual_seed(0)
    m = GPT(cfg, pad_vocab_size_to=64)
    m.init_weights()
    m.train()
    x = torch.randint(0, 64, (2, 8))
    logits, hidden, prefix = m.sequential_decode(x)
    assert logits.shape[-1] == 64
    assert hidden.shape == prefix.shape == (2, 8, 16)
    saved = list(m.loop_slots)
    m.loop_slots = saved[::-1]
    rev, _, _ = m.sequential_decode(x)
    m.loop_slots = saved
    assert (rev - logits).abs().max().item() > 1e-4
    extra = consist_extra(
        m, x, logits, hidden, prefix,
        alt="prefix", space="hidden", stograd=False, weight=0.1,
    )
    extra.backward()
    extra2 = consist_extra(
        m, x, logits.detach(), hidden.detach(), prefix.detach(),
        alt="reverse", space="logit", stograd=True, weight=0.1,
    )
    assert extra2.item() >= 0
    for alt in ("swap", "roll", "perm", "interleave", "rev_prefix"):
        extra_a = consist_extra(
            m, x, logits.detach(), hidden.detach(), prefix.detach(),
            alt=alt, space="logit", stograd=True, weight=0.1,
        )
        assert extra_a.item() >= 0, alt
    extra_kl = consist_extra(
        m, x, logits.detach(), hidden.detach(), prefix.detach(),
        alt="reverse", space="logit", stograd=True, weight=0.1,
        kind="kl",
    )
    assert extra_kl.item() >= 0
    extra_cos = consist_extra(
        m, x, logits.detach(), hidden.detach(), prefix.detach(),
        alt="reverse", space="hidden", stograd=True, weight=0.1,
        kind="cosine",
    )
    assert extra_cos.item() >= 0
    assert prefix_depth(7, 6) == 6
    assert prefix_depth(7, 9) == 6
    _, _, p3 = m.sequential_decode(x, prefix_after=3)
    _, _, p1 = m.sequential_decode(x, prefix_after=1)
    assert p3.shape == p1.shape
    x2 = torch.randint(0, 64, (2, 8))
    logits2, hidden2, prefix2 = m.sequential_decode(x2)
    extra_last = consist_extra(
        m, x2, logits2, hidden2, prefix2,
        alt="last", space="hidden", stograd=False, weight=0.1,
    )
    extra_last.backward()
    extra_frac = consist_extra(
        m, x, logits.detach(), hidden.detach(), prefix.detach(),
        alt="reverse", space="hidden", stograd=True, weight=0.1,
        frac=0.5,
    )
    assert extra_frac.item() >= 0
    print("  seq consist prefix/reverse/alts OK")


def test_loop_campaign_wd_skip_rules():
    from campaign_wd import (
        BASE_WD16, HARD_STOP, MATCH, WIN_LEN, best_wd, gated_todo,
        match_moved, materialize, rename_wd, wave_b_always,
    )
    wd, v = best_wd({})
    assert wd == 1.6 and abs(v - BASE_WD16) < 1e-9
    assert best_wd({"loop8_wd1.5": BASE_WD16 - MATCH})[0] == 1.5
    assert best_wd({"loop8_wd1.5": BASE_WD16 - 0.001})[0] == 1.6
    b = wave_b_always({}, set())
    assert "loop8_lr0.18_wd1.6" in b
    assert "loop8_attn_then_mlp_wd1.6" in b
    b15 = wave_b_always({"loop8_wd1.5": BASE_WD16 - MATCH}, set())
    assert "loop8_lr0.18_wd1.5" in b15
    assert "loop8_lr0.18_wd1.6" not in b15
    assert gated_todo({}) == []
    g = gated_todo({"loop8_f4_c6_wd1.6": WIN_LEN})
    assert "loop8_f4_c8_wd1.6" in g
    assert "loop8_f4_c6_wd1.6_etamin02" in g
    g6 = gated_todo({"loop8_f6_c4_wd1.6": WIN_LEN})
    assert "loop8_f8_c4_wd1.6" in g6
    assert "loop8_f4_c8_wd1.6" not in gated_todo({"loop8_f4_c6_wd1.6": 3.895})
    assert match_moved({"loop8_wd1.5": BASE_WD16 - MATCH})
    assert not match_moved({"loop8_wd1.5": BASE_WD16 - 0.001})
    assert rename_wd("loop8_wd1.6_keepopt", 1.5) == "loop8_wd1.5_keepopt"
    assert materialize("loop8_wd1.6_keepopt", 1.6) == "loop8_wd1.6_keepopt"
    assert gated_todo({"loop8_f4_c6_wd1.6": HARD_STOP}) == []
    print("  loop campaign_wd skip rules OK")


def test_loop_campaign_skip_rules():
    from campaign_loop import (
        BASE_COS, HARD_STOP, hp_moved, wave2_gated, wave3_todo, winner_name,
    )
    assert wave2_gated({}) == []
    assert wave2_gated({"loop8_stay_tied": BASE_COS}) == []
    stay_lose = wave2_gated({"loop8_stay_tied": BASE_COS + 0.01})
    assert stay_lose == [
        "loop8_untie_midcos", "loop8_untie_latecos", "loop8_tied_lr_half",
    ], stay_lose
    assert wave2_gated({"loop8_stay_tied": HARD_STOP}) == []
    assert wave2_gated({"loop_e4_untie_cos": 3.905}) == ["loop2_x8_ladder"]
    e4_win = wave2_gated({"loop_e4_untie_cos": 3.890})
    assert e4_win == ["loop_e2_untie_cos", "loop_e5_untie_cos"], e4_win
    assert wave2_gated({"loop_e4_untie_cos": 3.925}) == []
    assert hp_moved({"loop8_untie_cos_wd1.6": 3.890})
    hp = wave2_gated({"loop8_untie_cos_wd1.6": 3.890})
    assert "loop8_untie_cos_wd2.0" in hp
    assert not hp_moved({"loop8_untie_cos_wd1.6": BASE_COS - 0.001})
    vals = {
        "loop8_untie_cos": BASE_COS,
        "loop8_untie_cos_lr0.10": 3.890,
        "loop8_stay_tied": BASE_COS - 0.0004,
    }
    assert winner_name(vals) == "loop8_stay_tied"
    w3 = wave3_todo(vals)
    assert any("lr0.1_wd" in n and "lr0.15" not in n for n in w3), w3
    print("  loop campaign skip rules OK")


def test_graph_loop():
    from glt.graph_loop import (
        apply_graph_loop, freeze_graph_edges, freeze_graph_nodes_from,
        graph_module_counts, identity_init_graph_nodes_from, thaw_graph_edges,
        thaw_graph_nodes_from, untie_shared_graph_edges, XL_READOUT_FF,
        XL_EDGE_N7_NOSELF_FF,
    )
    from glt.muon import setup_optimizer
    from glt.model import AttnEdge, Block, GraphAttnResMix, LinearEdge, MlpEdge

    cfg = _tiny_cfg(4, 16, 2, 1, 32)
    torch.manual_seed(0)
    m = GPT(cfg, pad_vocab_size_to=64)
    m.init_weights()
    x = torch.randint(0, 64, (2, 8))
    apply_graph_loop(m, n_nodes=3, cycles=2, edge="mlp", checkpoint=False)
    assert m.graph_nodes == 3 and m.graph_cycles == 2
    assert len(m.layers) == 3
    assert len(m.graph_edges) == 9
    assert torch.allclose(m.graph_lam_self, torch.ones(3))
    assert torch.allclose(m.graph_lam_0, torch.full((3,), 0.1))
    assert torch.count_nonzero(m.graph_lam_edge) == 0
    for e in m.graph_edges:
        assert torch.count_nonzero(e.self_attn.o_proj.weight) == 0
        assert torch.count_nonzero(e.mlp.down_proj.weight) == 0
    logits = m(x)
    assert logits.shape == (2, 8, 64)
    assert torch.isfinite(logits).all()

    # Iso node reshape: more Q/KV heads, thinner SwiGLU, same unique N.
    torch.manual_seed(0)
    mna = GPT(cfg, pad_vocab_size_to=64)
    mna.init_weights()
    apply_graph_loop(
        mna, n_nodes=3, cycles=2, edge="ffn", checkpoint=False,
        node_heads=4, node_kv=2, node_ff=16,
    )
    assert mna.layers[0].self_attn.n_head == 4
    assert mna.layers[0].self_attn.head_dim == 8
    y_na = mna(x)
    assert y_na.shape == (2, 8, 64)
    assert torch.isfinite(y_na).all()
    mna.train()
    loss_na = mna(x, x).float()
    loss_na.backward()
    assert mna.layers[0].self_attn.q_proj.weight.grad is not None
    opt_na, _ = setup_optimizer(mna, lr_multiplier=0.15, weight_decay=1.0)
    ids_na = {id(p) for g in opt_na.param_groups for p in g["params"]}
    assert id(mna.layers[0].self_attn.q_proj.weight) in ids_na

    # C only changes FLOPs, not unique params
    n2, _ = m.num_params()
    m.graph_cycles = 1
    n1, _ = m.num_params()
    m.graph_cycles = 4
    n4, _ = m.num_params()
    assert n1 == n2 == n4

    # last-cycle skip: C=1 writes (N-1)*N edges; C=2 adds a full N*N
    def count_apps(cycles, kind="mlp", **kw):
        mm = GPT(cfg, pad_vocab_size_to=64)
        mm.init_weights()
        apply_graph_loop(mm, 3, cycles, kind, checkpoint=False, **kw)
        calls = {"node": 0, "edge": 0}

        def wrap(mod, key):
            inner = mod.forward

            def f(*a, **k):
                calls[key] += 1
                return inner(*a, **k)

            mod.forward = f

        for b in mm.layers:
            wrap(b, "node")
        for e in mm.graph_edges:
            wrap(e, "edge")
        mm.eval()
        mm(x)
        return calls["node"], calls["edge"]

    n_n, n_e = count_apps(1)
    assert (n_n, n_e) == graph_module_counts(1, 3) == (3, 6), (n_n, n_e)
    n_n, n_e = count_apps(2)
    assert (n_n, n_e) == graph_module_counts(2, 3) == (6, 15), (n_n, n_e)
    n_n, n_e = count_apps(4)
    assert (n_n, n_e) == graph_module_counts(4, 3) == (12, 33), (n_n, n_e)

    # identity nodes + zero edges: output independent of C (embed → unembed)
    torch.manual_seed(0)
    ident = GPT(cfg, pad_vocab_size_to=64)
    ident.init_weights()
    apply_graph_loop(ident, 3, 1, "mlp", checkpoint=False)
    with torch.no_grad():
        for b in ident.layers:
            b.self_attn.o_proj.weight.zero_()
            b.mlp.down_proj.weight.zero_()
    ident.eval()
    ident.graph_cycles = 1
    a = ident(x).float()
    ident.graph_cycles = 2
    b = ident(x).float()
    ident.graph_cycles = 4
    c = ident(x).float()
    assert (a - b).abs().max().item() < 1e-4, (a - b).abs().max().item()
    assert (a - c).abs().max().item() < 1e-4, (a - c).abs().max().item()

    # cycles change logits once nodes do real work (λ_self carries previous A)
    torch.manual_seed(1)
    m1 = GPT(cfg, pad_vocab_size_to=64)
    m1.init_weights()
    apply_graph_loop(m1, 3, 1, "mlp", checkpoint=False)
    torch.manual_seed(1)
    m2 = GPT(cfg, pad_vocab_size_to=64)
    m2.init_weights()
    apply_graph_loop(m2, 3, 2, "mlp", checkpoint=False)
    m2.layers.load_state_dict(m1.layers.state_dict())
    m2.graph_edges.load_state_dict(m1.graph_edges.state_dict())
    m1.eval(); m2.eval()
    d = (m1(x).float() - m2(x).float()).abs().max().item()
    assert d > 1e-4, d

    # linear is smaller than mlp
    ml = GPT(cfg, pad_vocab_size_to=64)
    apply_graph_loop(ml, 3, 2, "linear", checkpoint=False)
    assert isinstance(ml.graph_edges[0], LinearEdge)
    assert torch.count_nonzero(ml.graph_edges[0].proj.weight) == 0
    n_lin, _ = ml.num_params()
    n_mlp, _ = m.num_params()
    assert n_lin < n_mlp

    # optimizer groups cover mix + edges
    opt, _ = setup_optimizer(m, lr_multiplier=0.15, weight_decay=1.0)
    ids = {id(p) for g in opt.param_groups for p in g["params"]}
    for p in m.parameters():
        assert id(p) in ids
    mix_ids = {id(m.graph_lam_self), id(m.graph_lam_0), id(m.graph_lam_edge)}
    for g in opt.param_groups:
        if any(id(p) in mix_ids for p in g["params"]):
            assert g["kind"] == "adamw"
            assert g["weight_decay"] == 0.0

    # backward (C=4 uses every edge at least once)
    m.train()
    loss = m(x, x).float()
    loss.backward()
    assert m.layers[0].self_attn.q_proj.weight.grad is not None
    assert m.graph_lam_self.grad is not None
    assert m.graph_edges[0].self_attn.o_proj.weight.grad is not None

    # C=1 leaves last-node edges unused; Muon still needs a grad tensor
    m1b = GPT(cfg, pad_vocab_size_to=64)
    m1b.init_weights()
    apply_graph_loop(m1b, 3, 1, "mlp", checkpoint=False)
    opt1, _ = setup_optimizer(m1b, lr_multiplier=0.15, weight_decay=1.0)
    m1b.train()
    loss1 = m1b(x, x).float()
    loss1.backward()
    n_none = sum(1 for p in m1b.parameters() if p.requires_grad and p.grad is None)
    assert n_none > 0
    for p in m1b.parameters():
        if p.requires_grad and p.grad is None:
            p.grad = torch.zeros_like(p)
    opt1.step()

    # XL param cap
    from glt.configs import shape_for
    spec = shape_for(16)
    cfg_xl = GPTConfig(
        n_layer=16, n_embd=spec["n_embd"], n_head=spec["n_head"],
        n_kv_head=spec["n_kv_head"], intermediate_size=spec["intermediate_size"],
    )
    with torch.device("meta"):
        xl = GPT(cfg_xl)
        apply_graph_loop(xl, 6, 2, "mlp", checkpoint=False)
        tot, _ = xl.num_params()
        apply_graph_loop(xl, 6, 4, "mlp", checkpoint=False)
        tot4, _ = xl.num_params()
        apply_graph_loop(xl, 6, 1, "mlp", checkpoint=False)
        tot1, _ = xl.num_params()
        apply_graph_loop(xl, 6, 2, "linear", checkpoint=False)
        tot_lin, _ = xl.num_params()
    assert tot == tot4 == tot1
    assert tot <= 1_112_082_432, tot
    assert tot_lin < tot
    assert tot_lin < 750_000_000

    # attention-only edges + per-channel mix
    ma = GPT(cfg, pad_vocab_size_to=64)
    apply_graph_loop(ma, 3, 2, "attn", checkpoint=False)
    assert isinstance(ma.graph_edges[0], AttnEdge)
    assert not hasattr(ma.graph_edges[0], "mlp")
    assert torch.count_nonzero(ma.graph_edges[0].self_attn.o_proj.weight) == 0
    n_n, n_e = count_apps(2, "attn")
    assert (n_n, n_e) == graph_module_counts(2, 3)
    n_attn, _ = ma.num_params()
    assert n_lin < n_attn < n_mlp
    opt_a, _ = setup_optimizer(ma, lr_multiplier=0.15, weight_decay=1.0)
    ids_a = {id(p) for g in opt_a.param_groups for p in g["params"]}
    for p in ma.parameters():
        assert id(p) in ids_a
    ma.train()
    loss_a = ma(x, x).float()
    loss_a.backward()
    assert ma.graph_edges[0].self_attn.o_proj.weight.grad is not None
    assert ma.graph_edges[0].input_layernorm.weight.grad is not None

    mc = GPT(cfg, pad_vocab_size_to=64)
    apply_graph_loop(mc, 3, 2, "mlp", checkpoint=False, mix="channel")
    d = cfg.n_embd
    assert mc.graph_mix == "channel"
    assert mc.graph_lam_self.shape == (3, d)
    assert mc.graph_lam_0.shape == (3, d)
    assert mc.graph_lam_edge.shape == (3, 3, d)
    assert torch.allclose(mc.graph_lam_self, torch.ones(3, d))
    assert torch.allclose(mc.graph_lam_0, torch.full((3, d), 0.1))
    assert torch.count_nonzero(mc.graph_lam_edge) == 0
    logits_c = mc(x)
    assert torch.isfinite(logits_c).all()
    opt_c, _ = setup_optimizer(mc, lr_multiplier=0.15, weight_decay=1.0)
    mix_ids_c = {id(mc.graph_lam_self), id(mc.graph_lam_0), id(mc.graph_lam_edge)}
    for g in opt_c.param_groups:
        if any(id(p) in mix_ids_c for p in g["params"]):
            assert g["kind"] == "adamw"
            assert g["weight_decay"] == 0.0
        for p in g["params"]:
            if id(p) in mix_ids_c:
                assert g["kind"] != "muon"
    opt_cwd, _ = setup_optimizer(
        mc, lr_multiplier=0.15, weight_decay=1.0, mix_wd=1.0,
    )
    for g in opt_cwd.param_groups:
        ids_g = {id(p) for p in g["params"]}
        if id(mc.graph_lam_edge) in ids_g:
            assert g["kind"] == "adamw"
            assert g["weight_decay"] == 1.0
        if id(mc.graph_lam_self) in ids_g or id(mc.graph_lam_0) in ids_g:
            assert g["weight_decay"] == 0.0
    mc.train()
    loss_c = mc(x, x).float()
    loss_c.backward()
    assert mc.graph_lam_self.grad is not None
    assert mc.graph_lam_self.grad.shape == (3, d)

    with torch.device("meta"):
        xl = GPT(cfg_xl)
        apply_graph_loop(xl, 6, 2, "attn", checkpoint=False)
        tot_attn, _ = xl.num_params()
        apply_graph_loop(xl, 6, 2, "mlp", checkpoint=False, mix="channel")
        tot_ch, _ = xl.num_params()
    extra = (6 + 6 + 36) * (2048 - 1)
    assert tot_ch == tot + extra, (tot_ch, tot, extra)
    assert tot_ch <= 1_112_082_432, tot_ch
    assert tot_lin < tot_attn < tot
    assert tot_attn < 800_000_000

    # λ_ji = 0.05 (65's s); identity-write edges are mixed in from step 0
    m005 = GPT(cfg, pad_vocab_size_to=64)
    apply_graph_loop(m005, 3, 2, "mlp", checkpoint=False, lam_edge=0.05)
    assert m005.graph_lam_edge_init == 0.05
    assert torch.allclose(m005.graph_lam_edge, torch.full((3, 3), 0.05))
    m005.init_weights()
    assert torch.allclose(m005.graph_lam_edge, torch.full((3, 3), 0.05))
    opt005, _ = setup_optimizer(m005, lr_multiplier=0.15, weight_decay=1.0)
    m005.train()
    loss005 = m005(x, x).float()
    loss005.backward()
    assert m005.graph_lam_edge.grad is not None

    # one shared mini-block; dir = self/forward/backward
    ms = GPT(cfg, pad_vocab_size_to=64)
    apply_graph_loop(ms, 3, 2, "mlp", checkpoint=False, share="all")
    assert ms.graph_share == "all"
    assert len(ms.graph_edges) == 1
    assert ms.graph_edge_index == [0] * 9
    n_n, n_e = count_apps(2, share="all")
    assert (n_n, n_e) == graph_module_counts(2, 3)
    n_share, _ = ms.num_params()
    assert n_share < n_mlp
    opt_s, _ = setup_optimizer(ms, lr_multiplier=0.15, weight_decay=1.0)
    ids_s = {id(p) for g in opt_s.param_groups for p in g["params"]}
    for p in ms.parameters():
        assert id(p) in ids_s
    ms.train()
    loss_s = ms(x, x).float()
    loss_s.backward()
    assert ms.graph_edges[0].self_attn.o_proj.weight.grad is not None

    md = GPT(cfg, pad_vocab_size_to=64)
    apply_graph_loop(md, 3, 2, "mlp", checkpoint=False, share="dir")
    assert len(md.graph_edges) == 3
    assert md.graph_edge_index == [0, 1, 1, 2, 0, 1, 2, 2, 0]
    n_dir, _ = md.num_params()
    assert n_share < n_dir < n_mlp

    msl = GPT(cfg, pad_vocab_size_to=64)
    apply_graph_loop(msl, 3, 2, "mlp", checkpoint=False, self_loops=False)
    assert msl.graph_edge_index[0] == -1
    assert msl.graph_edge_index[1] >= 0
    n_n, n_e = count_apps(2, self_loops=False)
    assert (n_n, n_e) == graph_module_counts(2, 3, self_loops=False)
    assert n_e < graph_module_counts(2, 3)[1]

    mg = GPT(cfg, pad_vocab_size_to=64)
    apply_graph_loop(mg, 3, 2, "none", checkpoint=False, lam_edge=0.05)
    assert len(mg.graph_edges) == 0
    opt_g, _ = setup_optimizer(mg, lr_multiplier=0.15, weight_decay=1.0)
    mg.train()
    loss_g = mg(x, x).float()
    loss_g.backward()
    assert mg.graph_lam_edge.grad is not None

    with torch.device("meta"):
        xl = GPT(cfg_xl)
        apply_graph_loop(xl, 6, 2, "mlp", checkpoint=False, share="all")
        tot_share, _ = xl.num_params()
        apply_graph_loop(
            xl, 6, 2, "mlp", checkpoint=False, share="all", node_ff=22016,
        )
        tot_share_ff, _ = xl.num_params()
        apply_graph_loop(xl, 6, 2, "mlp", checkpoint=False, lam_edge=0.05)
        tot_lam, _ = xl.num_params()
        apply_graph_loop(
            xl, 14, 2, "mlp", checkpoint=False, share="all",
            edge_width="xl", lam_edge=0.05,
        )
        tot_n14, _ = xl.num_params()
        apply_graph_loop(xl, 8, 2, "attn", checkpoint=False, lam_edge=0.05)
        tot_n8_attn, _ = xl.num_params()
        apply_graph_loop(xl, 6, 2, "mlp", checkpoint=False, share="half")
        tot_half, _ = xl.num_params()
    assert tot_lam == tot
    assert tot_share < tot_lin
    assert tot_share_ff <= 1_112_082_432, tot_share_ff
    assert tot_share_ff > tot_share
    assert tot_n14 <= 1_112_082_432, tot_n14
    assert tot_n8_attn <= 1_112_082_432, tot_n8_attn
    assert tot_share < tot_half < tot, (tot_share, tot_half, tot)
    assert tot_half <= 1_112_082_432, tot_half

    # Mix strategies: identity skip stays; only incoming messages change.
    # Equal λ / zero W_qW_k → softmax and attn match mean at init (edge=none).
    torch.manual_seed(0)
    mm = GPT(cfg, pad_vocab_size_to=64)
    mm.init_weights()
    apply_graph_loop(mm, 3, 2, "none", checkpoint=False, mix="mean", lam_edge=0.05)
    torch.manual_seed(0)
    ms = GPT(cfg, pad_vocab_size_to=64)
    ms.init_weights()
    apply_graph_loop(ms, 3, 2, "none", checkpoint=False, mix="softmax", lam_edge=0.05)
    torch.manual_seed(0)
    ma2 = GPT(cfg, pad_vocab_size_to=64)
    ma2.init_weights()
    apply_graph_loop(ma2, 3, 2, "none", checkpoint=False, mix="attn", lam_edge=0.05)
    mm.eval(); ms.eval(); ma2.eval()
    y_mean = mm(x).float()
    y_sm = ms(x).float()
    y_attn = ma2(x).float()
    assert (y_mean - y_sm).abs().max().item() < 1e-4, (y_mean - y_sm).abs().max().item()
    assert (y_mean - y_attn).abs().max().item() < 1e-4, (y_mean - y_attn).abs().max().item()
    assert ma2.graph_attn_mix is not None
    assert torch.count_nonzero(ma2.graph_attn_mix.q_proj.weight) == 0

    torch.manual_seed(0)
    msc = GPT(cfg, pad_vocab_size_to=64)
    msc.init_weights()
    apply_graph_loop(msc, 3, 2, "none", checkpoint=False, mix="scalar", lam_edge=0.05)
    msc.eval()
    y_sc = msc(x).float()
    assert (y_mean - y_sc).abs().max().item() > 1e-3

    for mix_name in ("softmax", "mean", "attn"):
        mx = GPT(cfg, pad_vocab_size_to=64)
        apply_graph_loop(mx, 3, 2, "mlp", checkpoint=False, mix=mix_name, lam_edge=0.05)
        opt_x, _ = setup_optimizer(mx, lr_multiplier=0.15, weight_decay=1.0)
        ids_x = {id(p) for g in opt_x.param_groups for p in g["params"]}
        for p in mx.parameters():
            assert id(p) in ids_x, mix_name
        mx.train()
        loss_x = mx(x, x).float()
        loss_x.backward()
        if mix_name == "softmax":
            assert mx.graph_lam_edge.grad is not None
        if mix_name == "attn":
            assert mx.graph_attn_mix.q_proj.weight.grad is not None
            assert mx.graph_attn_mix.k_proj.weight.grad is not None

    # AttnRes mixer: zero query → uniform softmax = mean at init.
    torch.manual_seed(0)
    mar = GPT(cfg, pad_vocab_size_to=64)
    mar.init_weights()
    apply_graph_loop(mar, 3, 2, "none", checkpoint=False, mix="attnres", lam_edge=0.05)
    mar.eval()
    assert mar.graph_attnres_mix is not None
    assert torch.count_nonzero(mar.graph_attnres_mix.query) == 0
    y_ar = mar(x).float()
    assert (y_mean - y_ar).abs().max().item() < 1e-4, (y_mean - y_ar).abs().max().item()
    mar.train()
    loss_ar = mar(x, x).float()
    loss_ar.backward()
    assert mar.graph_attnres_mix.query.grad is not None
    assert mar.graph_attnres_mix.key_norm.weight.grad is not None
    opt_ar, _ = setup_optimizer(mar, lr_multiplier=0.15, weight_decay=1.0)
    ids_ar = {id(p) for g in opt_ar.param_groups for p in g["params"]}
    for p in mar.parameters():
        assert id(p) in ids_ar
    scalar_lr = 0.5 * 0.15
    q_lr = kn_lr = None
    for g in opt_ar.param_groups:
        ids_g = {id(p) for p in g["params"]}
        if id(mar.graph_attnres_mix.query) in ids_g:
            q_lr = g["lr"]
            assert g["kind"] == "adamw"
        if id(mar.graph_attnres_mix.key_norm.weight) in ids_g:
            kn_lr = g["lr"]
            assert g["kind"] == "adamw"
            assert g["weight_decay"] == 0.0
    assert q_lr == scalar_lr, q_lr
    assert kn_lr == scalar_lr * 0.01, kn_lr
    # 1/√d: one-hot keys in d=4 → RMSNorm scale 2; q=e0 → scores [1, 0].
    ar_scale = GraphAttnResMix(1, 4)
    with torch.no_grad():
        ar_scale.query[0].copy_(torch.tensor([1.0, 0.0, 0.0, 0.0]))
    s0 = torch.zeros(1, 1, 4)
    s1 = torch.zeros(1, 1, 4)
    s0[..., 0] = 1.0
    s1[..., 1] = 1.0
    w0 = torch.softmax(torch.tensor([1.0, 0.0]), dim=0)
    got = ar_scale(0, [s0, s1])
    want = w0[0] * s0 + w0[1] * s1
    assert torch.allclose(got, want, atol=1e-5), (got, want)

    # Skip+embed in the mix softmax: not equal to skip-outside mean at init.
    try:
        apply_graph_loop(
            GPT(cfg, pad_vocab_size_to=64), 3, 2, "none", checkpoint=False,
            mix="mean", mix_in_skip=True,
        )
        raise AssertionError("mix-in-skip should reject mean")
    except ValueError as err:
        assert "mix-in-skip" in str(err)
    torch.manual_seed(0)
    mar_in = GPT(cfg, pad_vocab_size_to=64)
    mar_in.init_weights()
    apply_graph_loop(
        mar_in, 3, 2, "none", checkpoint=False, mix="attnres",
        lam_edge=0.05, mix_in_skip=True,
    )
    mar_in.eval()
    assert mar_in.graph_mix_in_skip
    y_ar_in = mar_in(x).float()
    assert (y_mean - y_ar_in).abs().max().item() > 1e-4
    mar_in.train()
    loss_ar_in = mar_in(x, x).float()
    loss_ar_in.backward()
    assert mar_in.graph_attnres_mix.query.grad is not None
    torch.manual_seed(0)
    msm_in = GPT(cfg, pad_vocab_size_to=64)
    msm_in.init_weights()
    apply_graph_loop(
        msm_in, 3, 2, "none", checkpoint=False, mix="softmax",
        lam_edge=0.05, mix_in_skip=True,
    )
    msm_in.eval()
    y_sm_in = msm_in(x).float()
    assert (y_sm - y_sm_in).abs().max().item() > 1e-4
    assert msm_in.graph_lam_self.grad is None
    msm_in.train()
    loss_sm_in = msm_in(x, x).float()
    loss_sm_in.backward()
    assert msm_in.graph_lam_self.grad is not None
    assert msm_in.graph_lam_0.grad is not None

    # Per-cycle mix: same as shared at init; perturbing cycle 1 changes the forward.
    try:
        apply_graph_loop(
            GPT(cfg, pad_vocab_size_to=64), 3, 2, "none", checkpoint=False,
            mix="mean", mix_per_cycle=True,
        )
        raise AssertionError("mix-per-cycle should reject mean")
    except ValueError as err:
        assert "mix-per-cycle" in str(err)
    torch.manual_seed(0)
    msm_pc = GPT(cfg, pad_vocab_size_to=64)
    msm_pc.init_weights()
    apply_graph_loop(
        msm_pc, 3, 2, "none", checkpoint=False, mix="softmax",
        lam_edge=0.05, mix_in_skip=True, mix_per_cycle=True,
    )
    assert msm_pc.graph_mix_per_cycle
    assert msm_pc.graph_lam_self.shape == (2, 3)
    assert msm_pc.graph_lam_0.shape == (2, 3)
    assert msm_pc.graph_lam_edge.shape == (2, 3, 3)
    msm_pc.eval()
    y_pc = msm_pc(x).float()
    assert (y_sm_in - y_pc).abs().max().item() < 1e-4, (
        y_sm_in - y_pc
    ).abs().max().item()
    with torch.no_grad():
        msm_pc.graph_lam_edge[1].fill_(2.0)
    y_pc2 = msm_pc(x).float()
    assert (y_pc - y_pc2).abs().max().item() > 1e-4
    msm_pc.train()
    loss_pc = msm_pc(x, x).float()
    loss_pc.backward()
    assert msm_pc.graph_lam_edge.grad is not None

    torch.manual_seed(0)
    mar_pc = GPT(cfg, pad_vocab_size_to=64)
    mar_pc.init_weights()
    apply_graph_loop(
        mar_pc, 3, 2, "none", checkpoint=False, mix="attnres",
        lam_edge=0.05, mix_in_skip=True, mix_per_cycle=True,
    )
    assert mar_pc.graph_attnres_mix.query.shape == (2, 3, cfg.n_embd)
    mar_pc.eval()
    y_ar_pc = mar_pc(x).float()
    assert (y_ar_in - y_ar_pc).abs().max().item() < 1e-4
    with torch.no_grad():
        mar_pc.graph_attnres_mix.query[1].fill_(1.0)
    y_ar_pc2 = mar_pc(x).float()
    assert (y_ar_pc - y_ar_pc2).abs().max().item() > 1e-4

    torch.manual_seed(0)
    ma_pc = GPT(cfg, pad_vocab_size_to=64)
    ma_pc.init_weights()
    apply_graph_loop(
        ma_pc, 3, 2, "none", checkpoint=False, mix="attn",
        lam_edge=0.05, mix_per_cycle=True,
    )
    assert len(list(ma_pc.graph_attn_mix)) == 2
    assert ma_pc.graph_attn_mix[0].q_proj is not ma_pc.graph_attn_mix[1].q_proj
    ma_pc.eval()
    y_attn_pc = ma_pc(x).float()
    assert (y_attn - y_attn_pc).abs().max().item() < 1e-4
    ma_pc.train()
    loss_attn_pc = ma_pc(x, x).float()
    loss_attn_pc.backward()
    assert ma_pc.graph_attn_mix[0].q_proj.weight.grad is not None
    assert ma_pc.graph_attn_mix[1].q_proj.weight.grad is not None
    opt_pc, _ = setup_optimizer(ma_pc, lr_multiplier=0.15, weight_decay=1.0)
    ids_pc = {id(p) for g in opt_pc.param_groups for p in g["params"]}
    for p in ma_pc.parameters():
        assert id(p) in ids_pc

    # Slow AttnRes query: 0.01× RMSNorm group, not mix LR.
    mar_sq = GPT(cfg, pad_vocab_size_to=64)
    apply_graph_loop(
        mar_sq, 3, 2, "none", checkpoint=False, mix="attnres", lam_edge=0.05,
    )
    mar_sq.graph_attnres_slow_q = True
    opt_sq, _ = setup_optimizer(mar_sq, lr_multiplier=0.15, weight_decay=1.0)
    q_lr_sq = kn_lr_sq = None
    for g in opt_sq.param_groups:
        ids_g = {id(p) for p in g["params"]}
        if id(mar_sq.graph_attnres_mix.query) in ids_g:
            q_lr_sq = g["lr"]
            assert g["kind"] == "adamw"
            assert g["weight_decay"] == 0.0
        if id(mar_sq.graph_attnres_mix.key_norm.weight) in ids_g:
            kn_lr_sq = g["lr"]
    assert q_lr_sq == scalar_lr * 0.01, q_lr_sq
    assert kn_lr_sq == scalar_lr * 0.01, kn_lr_sq

    # Cycle embedding: zero-init (C, d) is identity; perturbing cycle 1 changes.
    torch.manual_seed(0)
    m_rd = GPT(cfg, pad_vocab_size_to=64)
    m_rd.init_weights()
    apply_graph_loop(
        m_rd, 3, 2, "none", checkpoint=False, readout="mean",
    )
    m_rd.eval()
    y_rd = m_rd(x).float()
    n_rd = m_rd.num_params()[0]
    torch.manual_seed(0)
    mce = GPT(cfg, pad_vocab_size_to=64)
    mce.init_weights()
    apply_graph_loop(
        mce, 3, 2, "none", checkpoint=False, readout="mean", cycle_emb=True,
    )
    assert mce.graph_cycle_emb.shape == (2, cfg.n_embd)
    assert torch.count_nonzero(mce.graph_cycle_emb) == 0
    assert mce.num_params()[0] == n_rd + 2 * cfg.n_embd
    mce.eval()
    y_ce = mce(x).float()
    assert (y_rd - y_ce).abs().max().item() < 1e-4, (
        y_rd - y_ce
    ).abs().max().item()
    with torch.no_grad():
        mce.graph_cycle_emb[1].fill_(1.0)
    y_ce2 = mce(x).float()
    assert (y_ce - y_ce2).abs().max().item() > 1e-4
    mce.train()
    loss_ce = mce(x, x).float()
    loss_ce.backward()
    assert mce.graph_cycle_emb.grad is not None
    opt_ce, _ = setup_optimizer(mce, lr_multiplier=0.15, weight_decay=1.0)
    ids_ce = {id(p) for g in opt_ce.param_groups for p in g["params"]}
    for p in mce.parameters():
        assert id(p) in ids_ce
    ce_lr = None
    for g in opt_ce.param_groups:
        if id(mce.graph_cycle_emb) in {id(p) for p in g["params"]}:
            ce_lr = g["lr"]
            assert g["kind"] == "adamw"
    assert ce_lr == scalar_lr, ce_lr

    # Cycle FiLM: identity at init; perturb γ[1] changes C=2.
    torch.manual_seed(0)
    mfilm = GPT(cfg, pad_vocab_size_to=64)
    mfilm.init_weights()
    apply_graph_loop(
        mfilm, 3, 2, "none", checkpoint=False, readout="mean",
        mix="attnres", cycle_film=True,
    )
    assert mfilm.graph_cycle_film is not None
    assert mfilm.graph_cycle_film.gamma.shape == (2, cfg.n_embd)
    assert torch.count_nonzero(mfilm.graph_cycle_film.gamma) == 0
    mfilm.eval()
    y_film = mfilm(x).float()
    torch.manual_seed(0)
    m_ar = GPT(cfg, pad_vocab_size_to=64)
    m_ar.init_weights()
    apply_graph_loop(
        m_ar, 3, 2, "none", checkpoint=False, readout="mean", mix="attnres",
    )
    m_ar.eval()
    y_ar = m_ar(x).float()
    assert (y_ar - y_film).abs().max().item() < 1e-4
    with torch.no_grad():
        mfilm.graph_cycle_film.gamma[1].fill_(0.5)
    y_film2 = mfilm(x).float()
    assert (y_film - y_film2).abs().max().item() > 1e-4
    mfilm.train()
    loss_film = mfilm(x, x).float()
    loss_film.backward()
    assert mfilm.graph_cycle_film.gamma.grad is not None
    opt_film, _ = setup_optimizer(mfilm, lr_multiplier=0.15, weight_decay=1.0)
    ids_film = {id(p) for g in opt_film.param_groups for p in g["params"]}
    for p in mfilm.parameters():
        assert id(p) in ids_film

    # Cycle residual LoRA: B=0 identity; perturb B[1] changes; binary slots=2.
    torch.manual_seed(0)
    mlora = GPT(cfg, pad_vocab_size_to=64)
    mlora.init_weights()
    apply_graph_loop(
        mlora, 3, 2, "none", checkpoint=False, readout="mean",
        mix="attnres", cycle_lora="mlp", cycle_lora_rank=4,
        cycle_index="cway",
    )
    assert mlora.graph_cycle_lora is not None
    assert mlora.graph_cycle_lora.B.shape[1] == 2
    assert torch.count_nonzero(mlora.graph_cycle_lora.B) == 0
    assert float(mlora.graph_cycle_lora.gate.item()) == 0.0
    mlora.eval()
    y_lora = mlora(x).float()
    assert (y_ar - y_lora).abs().max().item() < 1e-4
    with torch.no_grad():
        mlora.graph_cycle_lora.gate.fill_(1.0)
        mlora.graph_cycle_lora.B[0, 1].fill_(0.1)
    y_lora2 = mlora(x).float()
    assert (y_lora - y_lora2).abs().max().item() > 1e-4
    mlora.train()
    loss_lora = mlora(x, x).float()
    loss_lora.backward()
    assert mlora.graph_cycle_lora.A.grad is not None
    assert mlora.graph_cycle_lora.gate.grad is not None
    opt_lora, _ = setup_optimizer(mlora, lr_multiplier=0.15, weight_decay=1.0)
    ids_lora = {id(p) for g in opt_lora.param_groups for p in g["params"]}
    for p in mlora.parameters():
        assert id(p) in ids_lora

    # rest index: cycle 0 identity even if B[0] is nonzero.
    torch.manual_seed(0)
    mrest = GPT(cfg, pad_vocab_size_to=64)
    mrest.init_weights()
    apply_graph_loop(
        mrest, 3, 2, "none", checkpoint=False, readout="mean",
        mix="attnres", cycle_lora="mlp", cycle_lora_rank=4,
        cycle_index="rest",
    )
    assert mrest.graph_cycle_lora.B.shape[1] == 1
    mrest.eval()
    y_rest0 = mrest(x).float()
    assert (y_ar - y_rest0).abs().max().item() < 1e-4
    with torch.no_grad():
        mrest.graph_cycle_lora.gate.fill_(1.0)
        mrest.graph_cycle_lora.B[0, 0].fill_(0.1)
    y_rest1 = mrest(x).float()
    assert (y_rest0 - y_rest1).abs().max().item() > 1e-4

    # share-A LoRA + both adapters.
    torch.manual_seed(0)
    mshare = GPT(cfg, pad_vocab_size_to=64)
    mshare.init_weights()
    apply_graph_loop(
        mshare, 3, 2, "none", checkpoint=False, readout="mean",
        mix="attnres", cycle_lora="both", cycle_lora_rank=4,
        cycle_lora_share_a=True, cycle_index="binary",
    )
    assert mshare.graph_cycle_lora.share_a
    assert mshare.graph_cycle_lora.A.shape[0] == 2
    assert mshare.graph_cycle_lora.B.shape[1] == 2
    with torch.device("meta"):
        xl_rest = GPT(cfg_xl)
        apply_graph_loop(
            xl_rest, 7, 8, "ffn", checkpoint=False, lam_edge=0.05,
            readout="mean", mix="attnres",
            cycle_lora="both", cycle_lora_rank=8, cycle_index="rest",
        )
        tot_both_rest, _ = xl_rest.num_params()
        apply_graph_loop(
            xl_rest, 7, 8, "ffn", checkpoint=False, lam_edge=0.05,
            readout="mean", mix="attnres",
            cycle_film=True, cycle_index="rest",
        )
        tot_film_rest, _ = xl_rest.num_params()
        apply_graph_loop(
            xl_rest, 7, 8, "ffn", checkpoint=False, lam_edge=0.05,
            readout="mean", mix="attnres",
            cycle_lora="attn", cycle_lora_rank=32, cycle_index="rest",
        )
        tot_attn_rest, _ = xl_rest.num_params()
    assert tot_both_rest <= 1_112_082_432, tot_both_rest
    assert tot_film_rest <= 1_112_082_432, tot_film_rest
    assert tot_attn_rest <= 1_112_082_432, tot_attn_rest
    mshare.eval()
    y_share = mshare(x).float()
    assert (y_ar - y_share).abs().max().item() < 1e-4
    opt_share, _ = setup_optimizer(mshare, lr_multiplier=0.15, weight_decay=1.0)
    ids_share = {id(p) for g in opt_share.param_groups for p in g["params"]}
    for p in mshare.parameters():
        assert id(p) in ids_share

    # mixsm + RMSNorm messages: extra unique N = d; changes the forward vs mixsm.
    torch.manual_seed(0)
    mkn = GPT(cfg, pad_vocab_size_to=64)
    mkn.init_weights()
    apply_graph_loop(
        mkn, 3, 2, "none", checkpoint=False, mix="softmax_knorm", lam_edge=0.05,
    )
    mkn.eval()
    assert mkn.graph_mix_key_norm is not None
    y_kn = mkn(x).float()
    assert (y_mean - y_kn).abs().max().item() > 1e-4
    mkn.train()
    loss_kn = mkn(x, x).float()
    loss_kn.backward()
    assert mkn.graph_mix_key_norm.weight.grad is not None
    opt_kn, _ = setup_optimizer(mkn, lr_multiplier=0.15, weight_decay=1.0)
    ids_kn = {id(p) for g in opt_kn.param_groups for p in g["params"]}
    for p in mkn.parameters():
        assert id(p) in ids_kn

    with torch.device("meta"):
        xl = GPT(cfg_xl)
        apply_graph_loop(xl, 6, 2, "mlp", checkpoint=False, mix="attn", lam_edge=0.05)
        tot_mixattn, _ = xl.num_params()
        apply_graph_loop(xl, 6, 2, "mlp", checkpoint=False, mix="softmax", lam_edge=0.05)
        tot_mixsm, _ = xl.num_params()
        apply_graph_loop(
            xl, 6, 2, "mlp", checkpoint=False, mix="softmax_knorm", lam_edge=0.05,
        )
        tot_knorm, _ = xl.num_params()
        apply_graph_loop(
            xl, 6, 2, "mlp", checkpoint=False, mix="attnres", lam_edge=0.05,
        )
        tot_attnres, _ = xl.num_params()
        apply_graph_loop(
            xl, 6, 2, "mlp", checkpoint=False, mix="softmax",
            lam_edge=0.05, mix_per_cycle=True,
        )
        tot_sm_pc, _ = xl.num_params()
        apply_graph_loop(
            xl, 6, 2, "mlp", checkpoint=False, mix="attnres",
            lam_edge=0.05, mix_per_cycle=True,
        )
        tot_ar_pc, _ = xl.num_params()
        apply_graph_loop(
            xl, 6, 2, "mlp", checkpoint=False, mix="attn",
            lam_edge=0.05, mix_per_cycle=True,
        )
        tot_at_pc, _ = xl.num_params()
    assert tot_mixsm == tot
    assert tot_knorm == tot + 2048, (tot_knorm, tot)
    assert tot_attnres == tot + 6 * 2048 + 2048, (tot_attnres, tot)
    assert tot_sm_pc == tot + (6 + 6 + 36), (tot_sm_pc, tot)
    assert tot_ar_pc == tot_attnres + 6 * 2048 + (6 + 6 + 36), (
        tot_ar_pc, tot_attnres,
    )
    assert tot_at_pc == tot + 2 * (2 * 2048 * 32) + (6 + 6 + 36), (
        tot_at_pc, tot,
    )
    assert tot_knorm <= 1_112_082_432
    assert tot_attnres <= 1_112_082_432
    assert tot_sm_pc <= 1_112_082_432
    assert tot_ar_pc <= 1_112_082_432
    assert tot_at_pc <= 1_112_082_432
    assert tot_mixattn == tot + 2 * 2048 * 32, (tot_mixattn, tot)
    assert tot_mixattn <= 1_112_082_432, tot_mixattn

    # reverse: last visit is node 0; still unembed node N-1. Same write count as async.
    n_n, n_e = count_apps(2, sched="reverse")
    assert (n_n, n_e) == graph_module_counts(2, 3, sched="reverse") == (6, 15)
    torch.manual_seed(2)
    masync = GPT(cfg, pad_vocab_size_to=64)
    masync.init_weights()
    apply_graph_loop(masync, 3, 2, "mlp", checkpoint=False, lam_edge=0.05)
    torch.manual_seed(2)
    mrev = GPT(cfg, pad_vocab_size_to=64)
    mrev.init_weights()
    apply_graph_loop(mrev, 3, 2, "mlp", checkpoint=False, lam_edge=0.05, sched="reverse")
    masync.eval(); mrev.eval()
    assert (masync(x).float() - mrev(x).float()).abs().max().item() > 1e-3

    # sync Jacobi: no last-cycle writes
    n_n, n_e = count_apps(2, sched="sync")
    assert (n_n, n_e) == graph_module_counts(2, 3, sched="sync") == (6, 9), (n_n, n_e)
    torch.manual_seed(2)
    msync = GPT(cfg, pad_vocab_size_to=64)
    msync.init_weights()
    apply_graph_loop(msync, 3, 2, "mlp", checkpoint=False, lam_edge=0.05, sched="sync")
    msync.eval()
    y_sync = msync(x).float()
    assert (masync(x).float() - y_sync).abs().max().item() > 1e-3
    msync.graph_cycles = 1
    y_s1 = msync(x).float()
    msync.graph_cycles = 2
    y_s2 = msync(x).float()
    assert (y_s1 - y_s2).abs().max().item() > 1e-4

    # readout mean vs last; learned mix in AdamW
    torch.manual_seed(2)
    mmean = GPT(cfg, pad_vocab_size_to=64)
    mmean.init_weights()
    apply_graph_loop(mmean, 3, 2, "mlp", checkpoint=False, lam_edge=0.05, readout="mean")
    mmean.eval()
    assert (masync(x).float() - mmean(x).float()).abs().max().item() > 1e-3
    torch.manual_seed(2)
    mcyc = GPT(cfg, pad_vocab_size_to=64)
    mcyc.init_weights()
    apply_graph_loop(
        mcyc, 3, 2, "mlp", checkpoint=False, lam_edge=0.05, readout="cycmean",
    )
    mcyc.eval()
    y_cyc = mcyc(x).float()
    assert (mmean(x).float() - y_cyc).abs().max().item() > 1e-3
    assert mcyc.num_params()[0] == mmean.num_params()[0]
    torch.manual_seed(3)
    m1m = GPT(cfg, pad_vocab_size_to=64)
    m1m.init_weights()
    apply_graph_loop(m1m, 3, 1, "mlp", checkpoint=False, lam_edge=0.05, readout="mean")
    torch.manual_seed(3)
    m1c = GPT(cfg, pad_vocab_size_to=64)
    m1c.init_weights()
    apply_graph_loop(
        m1c, 3, 1, "mlp", checkpoint=False, lam_edge=0.05, readout="cycmean",
    )
    m1m.eval(); m1c.eval()
    assert torch.allclose(m1m(x).float(), m1c(x).float(), atol=1e-5)
    mcyc.train()
    loss_c = mcyc(x, x).float()
    loss_c.backward()
    torch.manual_seed(2)
    mlogit = GPT(cfg, pad_vocab_size_to=64)
    mlogit.init_weights()
    apply_graph_loop(
        mlogit, 3, 2, "mlp", checkpoint=False, lam_edge=0.05, readout="logitmean",
    )
    mlogit.eval()
    y_logit = mlogit(x).float()
    assert (mmean(x).float() - y_logit).abs().max().item() > 1e-3
    assert (masync(x).float() - y_logit).abs().max().item() > 1e-3
    mlogit.train()
    loss_l = mlogit(x, x).float()
    loss_l.backward()
    mmix = GPT(cfg, pad_vocab_size_to=64)
    apply_graph_loop(mmix, 3, 2, "mlp", checkpoint=False, lam_edge=0.05, readout="mix")
    assert mmix.graph_readout == "mix"
    assert mmix.graph_read_logits.shape == (3,)
    assert mmix.graph_read_logits[-1].item() == 4.0
    opt_r, _ = setup_optimizer(mmix, lr_multiplier=0.15, weight_decay=1.0)
    ids_r = {id(p) for g in opt_r.param_groups for p in g["params"]}
    assert id(mmix.graph_read_logits) in ids_r
    mmix.train()
    loss_r = mmix(x, x).float()
    loss_r.backward()
    assert mmix.graph_read_logits.grad is not None

    torch.manual_seed(5)
    mblk = GPT(cfg, pad_vocab_size_to=64)
    mblk.init_weights()
    apply_graph_loop(
        mblk, 3, 2, "mlp", checkpoint=False, lam_edge=0.05, readout="meanblock",
    )
    assert mblk.graph_readout == "meanblock"
    assert isinstance(mblk.graph_read_block, Block)
    assert torch.count_nonzero(mblk.graph_read_block.self_attn.o_proj.weight) == 0
    assert torch.count_nonzero(mblk.graph_read_block.mlp.down_proj.weight) == 0
    mblk.eval()
    with torch.no_grad():
        y_blk = mblk(x).float()
        mblk.graph_readout = "mean"
        y_mean = mblk(x).float()
        mblk.graph_readout = "meanblock"
        assert torch.allclose(y_blk, y_mean, atol=1e-5)
    opt_b, _ = setup_optimizer(mblk, lr_multiplier=0.15, weight_decay=1.0)
    ids_b = {id(p) for g in opt_b.param_groups for p in g["params"]}
    for p in mblk.parameters():
        assert id(p) in ids_b
    mblk.train()
    loss_b = mblk(x, x).float()
    loss_b.backward()
    assert mblk.graph_read_block.self_attn.o_proj.weight.grad is not None
    assert mblk.graph_read_block.mlp.down_proj.weight.grad is not None

    with torch.device("meta"):
        xl = GPT(cfg_xl)
        apply_graph_loop(xl, 6, 2, "mlp", checkpoint=False, lam_edge=0.05, readout="mix")
        tot_rdmix, _ = xl.num_params()
        apply_graph_loop(
            xl, 6, 2, "mlp", checkpoint=False, lam_edge=0.05, readout="logitmean",
        )
        tot_rdlogit, _ = xl.num_params()
        apply_graph_loop(xl, 6, 2, "mlp", checkpoint=False, lam_edge=0.05, sched="sync")
        tot_sync, _ = xl.num_params()
        apply_graph_loop(xl, 6, 2, "ffn", checkpoint=False, lam_edge=0.05)
        tot_ffn, _ = xl.num_params()
        apply_graph_loop(
            xl, 6, 2, "ffn", checkpoint=False, lam_edge=0.05,
            node_heads=32, node_kv=16, node_ff=5120,
        )
        tot_nodeattn, _ = xl.num_params()
        assert tot_nodeattn == tot_ffn, (tot_nodeattn, tot_ffn)
        assert xl.graph_node_heads == 32
        assert xl.graph_node_kv == 16
        assert xl.graph_node_ff == 5120
        assert xl.layers[0].self_attn.n_head == 32
        assert xl.layers[0].self_attn.n_kv_head == 16
        assert xl.layers[0].self_attn.head_dim == 128
        assert xl.layers[0].mlp.gate_proj.out_features == 5120
        assert isinstance(xl.graph_edges[0], MlpEdge)
        apply_graph_loop(
            xl, 6, 2, "mlp", checkpoint=False, lam_edge=0.05,
            node_width="skinny", edge_width="fat",
        )
        tot_skfat, _ = xl.num_params()
        apply_graph_loop(
            xl, 6, 2, "mlp", checkpoint=False, lam_edge=0.05, self_loops=False,
        )
        tot_noself, _ = xl.num_params()
        apply_graph_loop(
            xl, 6, 2, "mlp", checkpoint=False, lam_edge=0.05, self_loops=False,
            edge_width="restuff",
        )
        tot_restuff, _ = xl.num_params()
        apply_graph_loop(
            xl, 6, 2, "mlp", checkpoint=False, lam_edge=0.05, share="dir",
        )
        tot_dir, _ = xl.num_params()
        apply_graph_loop(
            xl, 6, 2, "mlp", checkpoint=False, lam_edge=0.05, order="perm",
        )
        tot_perm, _ = xl.num_params()
        apply_graph_loop(
            xl, 6, 2, "mlp", checkpoint=False, lam_edge=0.05, order="router",
        )
        tot_router, _ = xl.num_params()
        apply_graph_loop(
            xl, 6, 2, "mlp", checkpoint=False, lam_edge=0.05, order="walk",
        )
        tot_walk, _ = xl.num_params()
        apply_graph_loop(
            xl, 6, 2, "mlp", checkpoint=False, lam_edge=0.05, order="soft",
        )
        tot_soft, _ = xl.num_params()
        apply_graph_loop(
            xl, 6, 2, "ffn", checkpoint=False, lam_edge=0.05, edge_ff=2559,
        )
        tot_edgeff, _ = xl.num_params()
        apply_graph_loop(
            xl, 6, 2, "ffn", checkpoint=False, lam_edge=0.05, node_ff=13695,
        )
        tot_nodeff, _ = xl.num_params()
        apply_graph_loop(xl, 7, 2, "ffn", checkpoint=False, lam_edge=0.05)
        tot_n7, _ = xl.num_params()
        apply_graph_loop(
            xl, 7, 2, "ffn", checkpoint=False, lam_edge=0.05,
            readout="mean", mix="softmax",
        )
        tot_headline, _ = xl.num_params()
        apply_graph_loop(
            xl, 7, 2, "ffn", checkpoint=False, lam_edge=0.05,
            readout="mean", mix="softmax_knorm",
        )
        tot_n7_knorm, _ = xl.num_params()
        apply_graph_loop(
            xl, 7, 2, "ffn", checkpoint=False, lam_edge=0.05,
            readout="mean", mix="attnres",
        )
        tot_n7_attnres, _ = xl.num_params()
        apply_graph_loop(
            xl, 7, 2, "ffn", checkpoint=False, lam_edge=0.05, readout="mean",
            self_loops=False, edge_ff=XL_EDGE_N7_NOSELF_FF,
        )
        tot_n7_noself, _ = xl.num_params()
        apply_graph_loop(
            xl, 7, 2, "ffn", checkpoint=False, lam_edge=0.05, readout="mean",
            edge_ema=True,
        )
        tot_n7_ema, _ = xl.num_params()
        apply_graph_loop(xl, 8, 2, "ffn", checkpoint=False, lam_edge=0.05)
        tot_n8, _ = xl.num_params()
        apply_graph_loop(
            xl, 7, 2, "ffn", checkpoint=False, lam_edge=0.05, readout="meanblock",
        )
        tot_n7_rdblock, _ = xl.num_params()
        apply_graph_loop(
            xl, 6, 2, "mlp", checkpoint=False, lam_edge=0.05, edge_ema=True,
        )
        tot_ema, _ = xl.num_params()
        apply_graph_loop(
            xl, 6, 2, "mlp", checkpoint=False, lam_edge=0.05, readout="meanblock",
        )
        tot_rdblock, _ = xl.num_params()
    assert tot_rdmix == tot + 6, (tot_rdmix, tot)
    assert tot_rdlogit == tot, (tot_rdlogit, tot)
    assert tot_sync == tot
    assert tot_rdmix <= 1_112_082_432
    assert tot_lin < tot_attn < tot_ffn < tot, (tot_lin, tot_attn, tot_ffn, tot)
    assert tot_ffn <= 1_112_082_432
    assert tot_skfat <= 1_112_082_432, tot_skfat
    assert abs(tot_skfat - tot) < 20_000, (tot_skfat, tot)
    assert tot_noself < tot, (tot_noself, tot)
    assert tot_noself < tot_restuff <= 1_112_082_432, (tot_noself, tot_restuff)
    assert tot < tot_restuff < tot + 5_000_000, (tot, tot_restuff)
    assert tot_dir < tot_noself, (tot_dir, tot_noself)
    assert tot_perm == tot + 36, (tot_perm, tot)
    assert tot_soft == tot + 36, (tot_soft, tot)
    assert tot_router == tot + 2048 * 36 + 36, (tot_router, tot)
    assert tot_walk == tot_router, (tot_walk, tot_router)
    assert tot_router <= 1_112_082_432
    assert tot_ffn < tot_edgeff <= 1_112_082_432, (tot_ffn, tot_edgeff)
    assert tot_ffn < tot_nodeff <= 1_112_082_432, (tot_ffn, tot_nodeff)
    assert tot_n7 == 1_045_692_479, tot_n7
    assert tot_headline == tot_n7, (tot_headline, tot_n7)
    assert tot_n7_knorm == tot_n7 + 2048, (tot_n7_knorm, tot_n7)
    assert tot_n7_attnres == tot_n7 + 7 * 2048 + 2048, (tot_n7_attnres, tot_n7)
    assert tot_n7_attnres == 1_045_708_863, tot_n7_attnres
    assert tot_n7_knorm <= 1_112_082_432
    assert tot_n7_attnres <= 1_112_082_432
    assert tot_ffn < tot_n7 <= 1_112_082_432, (tot_ffn, tot_n7)
    assert tot_n7_noself == 1_111_910_463, tot_n7_noself
    assert tot_n7 < tot_n7_noself <= 1_112_082_432, (tot_n7, tot_n7_noself)
    assert tot_n7_ema == tot_n7 + 49, (tot_n7_ema, tot_n7)
    assert tot_n7_ema <= 1_112_082_432
    assert tot_n7 < tot_n8, (tot_n7, tot_n8)
    assert tot_n7 < tot_n7_rdblock <= 1_112_082_432, (tot_n7, tot_n7_rdblock)
    assert tot_ema == tot + 36, (tot_ema, tot)
    assert tot_ema <= 1_112_082_432
    d, hd = 2048, 128
    extra_rb = (
        2 * d
        + (8 + 4 + 4) * hd * d
        + 8 * hd * d
        + 3 * d * XL_READOUT_FF
    )
    assert tot_rdblock == tot + extra_rb, (tot_rdblock, tot, extra_rb)
    assert tot_rdblock <= 1_112_082_432, tot_rdblock
    assert tot_n7_rdblock == tot_n7 + extra_rb, (tot_n7_rdblock, tot_n7, extra_rb)
    assert tot_n7_rdblock == tot_n7 + extra_rb, (tot_n7_rdblock, tot_n7, extra_rb)
    # 36 FFN edges: +1087 hidden vs skinny 1472. 6 nodes: +6527 vs 7168.
    assert tot_edgeff - tot_ffn == 36 * 3 * 2048 * (2559 - 1472), (
        tot_edgeff, tot_ffn)
    assert tot_nodeff - tot_ffn == 6 * 3 * 2048 * (13695 - 7168), (
        tot_nodeff, tot_ffn)

    mff = GPT(cfg, pad_vocab_size_to=64)
    apply_graph_loop(mff, 3, 2, "ffn", checkpoint=False, lam_edge=0.05)
    assert isinstance(mff.graph_edges[0], MlpEdge)
    assert not hasattr(mff.graph_edges[0], "self_attn")
    assert torch.count_nonzero(mff.graph_edges[0].mlp.down_proj.weight) == 0
    n_n, n_e = count_apps(2, "ffn")
    assert (n_n, n_e) == graph_module_counts(2, 3)
    mff_cap = GPT(cfg, pad_vocab_size_to=64)
    apply_graph_loop(
        mff_cap, 3, 2, "ffn", checkpoint=False, lam_edge=0.05, edge_ff=2559,
    )
    assert mff_cap.graph_edge_ff == 2559
    assert mff_cap.graph_edges[0].mlp.gate_proj.out_features == 2559
    assert torch.count_nonzero(mff_cap.graph_edges[0].mlp.down_proj.weight) == 0
    mn7 = GPT(cfg, pad_vocab_size_to=64)
    apply_graph_loop(mn7, 7, 2, "ffn", checkpoint=False, lam_edge=0.05)
    assert mn7.graph_nodes == 7
    assert len(mn7.graph_edges) == 49
    n_n7, n_e7 = graph_module_counts(2, 7)
    assert n_n7 == 14 and n_e7 == 7 * 7 * 2 - 7
    mn7ns = GPT(cfg, pad_vocab_size_to=64)
    apply_graph_loop(
        mn7ns, 7, 2, "ffn", checkpoint=False, lam_edge=0.05,
        self_loops=False, edge_ff=XL_EDGE_N7_NOSELF_FF,
    )
    assert mn7ns.graph_self_loops is False
    assert len(mn7ns.graph_edges) == 42
    assert mn7ns.graph_edge_ff == XL_EDGE_N7_NOSELF_FF
    n_n7ns, n_e7ns = graph_module_counts(2, 7, self_loops=False)
    assert n_n7ns == 14 and n_e7ns == 7 * 6 * 2 - 6
    opt_f, _ = setup_optimizer(mff, lr_multiplier=0.15, weight_decay=1.0)
    ids_f = {id(p) for g in opt_f.param_groups for p in g["params"]}
    for p in mff.parameters():
        assert id(p) in ids_f
    mff.train()
    loss_f = mff(x, x).float()
    loss_f.backward()
    assert mff.graph_edges[0].mlp.down_proj.weight.grad is not None

    msf = GPT(cfg, pad_vocab_size_to=64)
    apply_graph_loop(
        msf, 3, 2, "mlp", checkpoint=False, lam_edge=0.05,
        node_width="skinny", edge_width="fat",
    )
    assert msf.graph_node_width == "skinny"
    assert msf.graph_edge_width == "fat"
    assert (
        msf.graph_edges[0].mlp.gate_proj.weight.shape[0]
        > msf.layers[0].mlp.gate_proj.weight.shape[0]
    )
    msf.train()
    setup_optimizer(msf, lr_multiplier=0.15, weight_decay=1.0)
    loss_sf = msf(x, x).float()
    loss_sf.backward()

    mrs = GPT(cfg, pad_vocab_size_to=64)
    apply_graph_loop(
        mrs, 3, 2, "mlp", checkpoint=False, lam_edge=0.05,
        self_loops=False, edge_width="restuff",
    )
    assert mrs.graph_self_loops is False
    assert mrs.graph_edge_width == "restuff"
    assert mrs.graph_edge_index[0] == -1
    assert (
        mrs.graph_edges[0].mlp.gate_proj.weight.shape[0]
        >= m.graph_edges[0].mlp.gate_proj.weight.shape[0]
    )
    n_n, n_e = count_apps(2, self_loops=False)
    assert (n_n, n_e) == graph_module_counts(2, 3, self_loops=False)
    mrs.train()
    setup_optimizer(mrs, lr_multiplier=0.15, weight_decay=1.0)
    loss_rs = mrs(x, x).float()
    loss_rs.backward()

    mp = GPT(cfg, pad_vocab_size_to=64)
    apply_graph_loop(mp, 3, 2, "mlp", checkpoint=False, lam_edge=0.05, order="perm")
    assert mp.graph_order == "perm"
    assert mp.graph_order_logits.shape == (3, 3)
    assert torch.allclose(mp.graph_order_logits.diag(), torch.full((3,), 4.0))
    mp.eval()
    with torch.no_grad():
        order, _ = mp._learned_perm(mp.embed_tokens(x))
        assert order == [0, 1, 2]
        logits_perm = mp(x)
        mp.graph_order = "fixed"
        logits_fix = mp(x)
        mp.graph_order = "perm"
    assert torch.allclose(logits_perm, logits_fix, atol=1e-5)
    mp.train()
    for _ in range(16):
        o, scales = mp._learned_perm(mp.embed_tokens(x))
        assert len(set(o)) == 3
        assert all(s is not None for s in scales)
    opt_p, _ = setup_optimizer(mp, lr_multiplier=0.15, weight_decay=1.0)
    ids_p = {id(p) for g in opt_p.param_groups for p in g["params"]}
    for p in mp.parameters():
        assert id(p) in ids_p
    loss_p = mp(x, x).float()
    loss_p.backward()
    assert mp.graph_order_logits.grad is not None
    assert mp.graph_order_logits.grad.abs().sum() > 0

    mr = GPT(cfg, pad_vocab_size_to=64)
    apply_graph_loop(mr, 3, 2, "mlp", checkpoint=False, lam_edge=0.05, order="router")
    assert mr.graph_order == "router"
    assert torch.count_nonzero(mr.graph_order_router.weight) == 0
    xa = torch.zeros(2, 8, dtype=torch.long)
    xb = torch.ones(2, 8, dtype=torch.long)
    with torch.no_grad():
        same_a = mr._order_matrix(mr.embed_tokens(xa))
        same_b = mr._order_matrix(mr.embed_tokens(xb))
    assert torch.allclose(same_a, same_b)
    mr.graph_order_router.weight.data.normal_(0, 0.5)
    with torch.no_grad():
        la = mr._order_matrix(mr.embed_tokens(xa))
        lb = mr._order_matrix(mr.embed_tokens(xb))
        xc = xa.clone()
        xc[:, 1:] = 3
        lc = mr._order_matrix(mr.embed_tokens(xc))
    assert not torch.allclose(la, lb)
    assert torch.allclose(la, lc)
    opt_r, _ = setup_optimizer(mr, lr_multiplier=0.15, weight_decay=1.0)
    ids_r = {id(p) for g in opt_r.param_groups for p in g["params"]}
    for p in mr.parameters():
        assert id(p) in ids_r
    mr.train()
    loss_r = mr(x, x).float()
    loss_r.backward()
    assert mr.graph_order_router.weight.grad is not None
    assert mr.graph_order_router.bias.grad is not None

    torch.manual_seed(2)
    mfixw = GPT(cfg, pad_vocab_size_to=64)
    mfixw.init_weights()
    apply_graph_loop(mfixw, 3, 2, "mlp", checkpoint=False, lam_edge=0.05)
    torch.manual_seed(2)
    mw = GPT(cfg, pad_vocab_size_to=64)
    mw.init_weights()
    apply_graph_loop(mw, 3, 2, "mlp", checkpoint=False, lam_edge=0.05, order="walk")
    assert mw.graph_order == "walk"
    assert len(mw.graph_walk_heads) == 3
    for i, lin in enumerate(mw.graph_walk_heads):
        assert torch.count_nonzero(lin.weight) == 0
        assert lin.bias[(i + 1) % 3].item() == 4.0
    mfixw.eval(); mw.eval()
    with torch.no_grad():
        assert torch.allclose(mfixw(x).float(), mw(x).float(), atol=1e-5)
    n_n, n_e = count_apps(2, order="walk")
    assert (n_n, n_e) == graph_module_counts(2, 3)
    opt_w, _ = setup_optimizer(mw, lr_multiplier=0.15, weight_decay=1.0)
    ids_w = {id(p) for g in opt_w.param_groups for p in g["params"]}
    for p in mw.parameters():
        assert id(p) in ids_w
    mw.train()
    loss_w = mw(x, x).float()
    loss_w.backward()
    assert mw.graph_walk_heads[0].weight.grad is not None
    assert mw.graph_walk_heads[0].weight.grad.abs().sum() > 0

    torch.manual_seed(5)
    mrd = GPT(cfg, pad_vocab_size_to=64)
    mrd.init_weights()
    apply_graph_loop(
        mrd, 3, 2, "mlp", checkpoint=False, lam_edge=0.05, readout="mean",
    )
    torch.manual_seed(5)
    mwn = GPT(cfg, pad_vocab_size_to=64)
    mwn.init_weights()
    apply_graph_loop(
        mwn, 3, 2, "mlp", checkpoint=False, lam_edge=0.05,
        order="walk", readout="mean", ste_gumbel=False,
    )
    assert mwn.graph_ste_gumbel is False
    assert mwn.graph_readout == "mean"
    mrd.eval(); mwn.eval()
    with torch.no_grad():
        assert torch.allclose(mrd(x).float(), mwn(x).float(), atol=1e-5)
    mrd.train(); mwn.train()
    torch.manual_seed(7)
    y_rd = mrd(x).float()
    torch.manual_seed(7)
    y_wn = mwn(x).float()
    assert torch.allclose(y_rd, y_wn, atol=1e-5)
    mwn.zero_grad(set_to_none=True)
    mwn(x, x).float().backward()
    assert mwn.graph_walk_heads[0].weight.grad.abs().sum() > 0
    used = torch.zeros(3, dtype=torch.bool)
    used[0] = True
    row = torch.zeros(3)
    mwn.train()
    det = {mwn._ste_pick(row, used)[0] for _ in range(16)}
    assert det == {1}
    mw.graph_ste_gumbel = True
    mw.train()
    gum = {mw._ste_pick(row, used)[0] for _ in range(80)}
    assert gum == {1, 2}, gum

    torch.manual_seed(5)
    mbfs = GPT(cfg, pad_vocab_size_to=64)
    mbfs.init_weights()
    apply_graph_loop(
        mbfs, 3, 2, "mlp", checkpoint=False, lam_edge=0.05,
        order="walkbfs", readout="mean",
    )
    assert mbfs.graph_order == "walkbfs"
    assert len(mbfs.graph_walk_heads) == 3
    n_n, n_e = count_apps(2, order="walkbfs", readout="mean")
    assert (n_n, n_e) == graph_module_counts(2, 3) == (6, 15), (n_n, n_e)
    torch.manual_seed(5)
    mbfs1 = GPT(cfg, pad_vocab_size_to=64)
    mbfs1.init_weights()
    apply_graph_loop(
        mbfs1, 3, 1, "mlp", checkpoint=False, lam_edge=0.05,
        order="walkbfs", readout="mean",
    )
    torch.manual_seed(5)
    mfix1 = GPT(cfg, pad_vocab_size_to=64)
    mfix1.init_weights()
    apply_graph_loop(
        mfix1, 3, 1, "mlp", checkpoint=False, lam_edge=0.05, readout="mean",
    )
    mbfs1.eval(); mfix1.eval()
    with torch.no_grad():
        assert torch.allclose(mbfs1(x).float(), mfix1(x).float(), atol=1e-5)
    mbfs.eval(); mrd.eval()
    with torch.no_grad():
        assert not torch.allclose(mbfs(x).float(), mrd(x).float(), atol=1e-4)
    opt_bfs, _ = setup_optimizer(mbfs, lr_multiplier=0.15, weight_decay=1.0)
    ids_bfs = {id(p) for g in opt_bfs.param_groups for p in g["params"]}
    for p in mbfs.parameters():
        assert id(p) in ids_bfs
    mbfs.train()
    mbfs(x, x).float().backward()
    assert mbfs.graph_walk_heads[0].weight.grad.abs().sum() > 0

    torch.manual_seed(5)
    mfree = GPT(cfg, pad_vocab_size_to=64)
    mfree.init_weights()
    apply_graph_loop(
        mfree, 3, 2, "mlp", checkpoint=False, lam_edge=0.05,
        order="walkfree", readout="mean", ste_gumbel=False,
    )
    assert mfree.graph_order == "walkfree"
    n_n, n_e = count_apps(2, order="walkfree", readout="mean")
    assert (n_n, n_e) == graph_module_counts(2, 3) == (6, 15), (n_n, n_e)
    mfree.eval(); mrd.eval()
    with torch.no_grad():
        assert torch.allclose(mfree(x).float(), mrd(x).float(), atol=1e-5)
    opt_free, _ = setup_optimizer(mfree, lr_multiplier=0.15, weight_decay=1.0)
    ids_free = {id(p) for g in opt_free.param_groups for p in g["params"]}
    for p in mfree.parameters():
        assert id(p) in ids_free
    mfree.train()
    mfree(x, x).float().backward()
    assert mfree.graph_walk_heads[0].weight.grad.abs().sum() > 0
    unused = torch.zeros(3, dtype=torch.bool)
    row0 = torch.tensor([2.0, 0.0, 0.0])
    mfree.graph_ste_gumbel = False
    picks = {mfree._ste_pick(row0, unused)[0] for _ in range(8)}
    assert picks == {0}

    torch.manual_seed(5)
    mseq = GPT(cfg, pad_vocab_size_to=64)
    mseq.init_weights()
    apply_graph_loop(
        mseq, 3, 2, "mlp", checkpoint=False, lam_edge=0.05,
        order="walk", readout="mean", ste_gumbel=False, walk_grain="seq",
    )
    assert mseq.graph_walk_grain == "seq"
    torch.manual_seed(5)
    mtok = GPT(cfg, pad_vocab_size_to=64)
    mtok.init_weights()
    apply_graph_loop(
        mtok, 3, 2, "mlp", checkpoint=False, lam_edge=0.05,
        order="walk", readout="mean", ste_gumbel=False, walk_grain="token",
    )
    assert mtok.graph_walk_grain == "token"
    mrd.eval(); mseq.eval(); mtok.eval()
    with torch.no_grad():
        assert torch.allclose(mrd(x).float(), mseq(x).float(), atol=1e-5)
        assert torch.allclose(mrd(x).float(), mtok(x).float(), atol=1e-5)
    n_n, n_e = count_apps(2, order="walk", readout="mean", walk_grain="seq")
    assert (n_n, n_e) == graph_module_counts(2, 3) == (6, 15), (n_n, n_e)
    n_n, n_e = count_apps(2, order="walk", readout="mean", walk_grain="token")
    assert (n_n, n_e) == graph_module_counts(2, 3) == (6, 15), (n_n, n_e)
    mrd.train(); mseq.train(); mtok.train()
    torch.manual_seed(7)
    y_rd = mrd(x).float()
    torch.manual_seed(7)
    y_seq = mseq(x).float()
    torch.manual_seed(7)
    y_tok = mtok(x).float()
    assert torch.allclose(y_rd, y_seq, atol=1e-5)
    assert torch.allclose(y_rd, y_tok, atol=1e-5)
    mseq.zero_grad(set_to_none=True)
    mseq(x, x).float().backward()
    assert mseq.graph_walk_heads[0].weight.grad.abs().sum() > 0
    mtok.zero_grad(set_to_none=True)
    mtok(x, x).float().backward()
    assert mtok.graph_walk_heads[0].weight.grad.abs().sum() > 0
    torch.manual_seed(5)
    mfree_tok = GPT(cfg, pad_vocab_size_to=64)
    mfree_tok.init_weights()
    apply_graph_loop(
        mfree_tok, 3, 2, "mlp", checkpoint=False, lam_edge=0.05,
        order="walkfree", readout="mean", ste_gumbel=False, walk_grain="token",
    )
    assert mfree_tok.graph_walk_grain == "token"
    mrd.eval(); mfree_tok.eval()
    with torch.no_grad():
        assert torch.allclose(mrd(x).float(), mfree_tok(x).float(), atol=1e-5)
    mfree_tok.train()
    mfree_tok.zero_grad(set_to_none=True)
    mfree_tok(x, x).float().backward()
    assert mfree_tok.graph_walk_heads[0].weight.grad.abs().sum() > 0
    try:
        apply_graph_loop(
            GPT(cfg, pad_vocab_size_to=64), 3, 2, "mlp",
            checkpoint=False, walk_grain="seq",
        )
        raise AssertionError("walk grain on fixed order should fail")
    except ValueError as e:
        assert "walk" in str(e).lower()
    x4 = torch.randint(0, 64, (4, 8))
    torch.manual_seed(9)
    mdiv = GPT(cfg, pad_vocab_size_to=64)
    mdiv.init_weights()
    apply_graph_loop(
        mdiv, 3, 2, "mlp", checkpoint=False, lam_edge=0.05,
        order="walk", readout="mean", walk_grain="token",
    )
    with torch.no_grad():
        for lin in mdiv.graph_walk_heads:
            lin.bias.zero_()
    calls = {"node": 0, "edge": 0}

    def wrap(mod, key):
        inner = mod.forward

        def f(*a, **k):
            calls[key] += 1
            return inner(*a, **k)

        mod.forward = f

    for b in mdiv.layers:
        wrap(b, "node")
    for e in mdiv.graph_edges:
        wrap(e, "edge")
    mdiv.train()
    torch.manual_seed(11)
    mdiv(x4)
    assert calls["node"] > graph_module_counts(2, 3)[0], calls

    def _assert_prefix_causal(order, grain="batch", readout="last"):
        torch.manual_seed(13)
        mleak = GPT(cfg, pad_vocab_size_to=64)
        mleak.init_weights()
        kw = dict(
            checkpoint=False, lam_edge=0.05, order=order, readout=readout,
            ste_gumbel=False,
        )
        if order in ("walk", "walkfree"):
            kw["walk_grain"] = grain
        apply_graph_loop(mleak, 3, 2, "mlp", **kw)
        with torch.no_grad():
            heads = getattr(mleak, "graph_walk_heads", None)
            if heads is not None:
                for lin in heads:
                    lin.weight.normal_(0, 1.0)
                    lin.bias.zero_()
            router = getattr(mleak, "graph_order_router", None)
            if router is not None:
                router.weight.normal_(0, 1.0)
        tokens = torch.randint(0, 64, (2, 8))
        cut = 3
        scrambled = tokens.clone()
        scrambled[:, cut + 1:] = (scrambled[:, cut + 1:] + 17) % 64
        mleak.eval()
        with torch.no_grad():
            a = mleak(tokens).float()
            b = mleak(scrambled).float()
        assert torch.allclose(a[:, : cut + 1], b[:, : cut + 1], atol=1e-4), (
            order, grain
        )

    _assert_prefix_causal("fixed")
    _assert_prefix_causal("router")
    _assert_prefix_causal("walk")
    _assert_prefix_causal("walk", grain="seq")
    _assert_prefix_causal("walkbfs", readout="mean")
    _assert_prefix_causal("walkfree", readout="mean")

    torch.manual_seed(5)
    mfix6 = GPT(cfg, pad_vocab_size_to=64)
    mfix6.init_weights()
    apply_graph_loop(
        mfix6, 6, 2, "mlp", checkpoint=False, lam_edge=0.05, readout="mean",
    )
    torch.manual_seed(5)
    mpack = GPT(cfg, pad_vocab_size_to=64)
    mpack.init_weights()
    apply_graph_loop(
        mpack, 6, 2, "mlp", checkpoint=False, lam_edge=0.05,
        order="twopath", readout="mean", ste_gumbel=False, walk_attn="packed",
    )
    torch.manual_seed(5)
    mcomp = GPT(cfg, pad_vocab_size_to=64)
    mcomp.init_weights()
    apply_graph_loop(
        mcomp, 6, 2, "mlp", checkpoint=False, lam_edge=0.05,
        order="twopath", readout="mean", ste_gumbel=False, walk_attn="compact",
    )
    assert mpack._two_paths() == (
        [0, 1, 2, 3, 4, 5], [0, 1, 3, 2, 4, 5],
    )
    assert torch.count_nonzero(mpack.graph_path_router.weight) == 0
    assert mpack.graph_path_router.bias[0].item() == 4.0
    assert mcomp.graph_walk_attn == "compact"
    mfix6.eval(); mpack.eval(); mcomp.eval()
    with torch.no_grad():
        y_fix = mfix6(x).float()
        y_pack = mpack(x).float()
        y_comp = mcomp(x).float()
        assert torch.allclose(y_fix, y_pack, atol=1e-4)
        assert torch.allclose(y_fix, y_comp, atol=1e-4)
    torch.manual_seed(5)
    mdense = GPT(cfg, pad_vocab_size_to=64)
    mdense.init_weights()
    apply_graph_loop(
        mdense, 6, 2, "mlp", checkpoint=False, lam_edge=0.05,
        order="twopath", readout="mean", ste_gumbel=False, walk_attn="dense",
    )
    assert mdense.graph_walk_attn == "dense"
    mdense.eval()
    with torch.no_grad():
        y_dense = mdense(x).float()
        assert torch.allclose(y_fix, y_dense, atol=1e-4)
    torch.manual_seed(5)
    mpack_g = GPT(cfg, pad_vocab_size_to=64)
    mpack_g.init_weights()
    apply_graph_loop(
        mpack_g, 6, 2, "mlp", checkpoint=False, lam_edge=0.05,
        order="twopath", readout="mean", ste_gumbel=True, walk_attn="packed",
        path_bias=0.0,
    )
    torch.manual_seed(5)
    mdense_g = GPT(cfg, pad_vocab_size_to=64)
    mdense_g.init_weights()
    apply_graph_loop(
        mdense_g, 6, 2, "mlp", checkpoint=False, lam_edge=0.05,
        order="twopath", readout="mean", ste_gumbel=True, walk_attn="dense",
        path_bias=0.0,
    )
    torch.manual_seed(0)
    mdense_g.train()
    y_ds = mdense_g(x).float()
    torch.manual_seed(0)
    mpack_g.train()
    y_pk = mpack_g(x).float()
    assert not torch.allclose(y_ds, y_pk, atol=1e-4)
    opt_tp, _ = setup_optimizer(mpack, lr_multiplier=0.15, weight_decay=1.0)
    ids_tp = {id(p) for g in opt_tp.param_groups for p in g["params"]}
    for p in mpack.parameters():
        assert id(p) in ids_tp
    mpack.train()
    mpack(x, x).float().backward()
    assert mpack.graph_path_router.weight.grad.abs().sum() > 0
    mcomp.train()
    mcomp.zero_grad(set_to_none=True)
    mcomp(x, x).float().backward()
    assert mcomp.graph_path_router.weight.grad.abs().sum() > 0
    with torch.no_grad():
        mcomp.graph_path_router.weight.normal_(0, 1.0)
        mcomp.graph_path_router.bias.zero_()
    tokens = torch.randint(0, 64, (2, 8))
    cut = 3
    scrambled = tokens.clone()
    scrambled[:, cut + 1:] = (scrambled[:, cut + 1:] + 17) % 64
    mcomp.eval()
    with torch.no_grad():
        a = mcomp(tokens).float()
        b = mcomp(scrambled).float()
    assert torch.allclose(a[:, : cut + 1], b[:, : cut + 1], atol=1e-4)
    torch.manual_seed(5)
    mseq = GPT(cfg, pad_vocab_size_to=64)
    mseq.init_weights()
    apply_graph_loop(
        mseq, 6, 2, "mlp", checkpoint=False, lam_edge=0.05,
        order="twopath", readout="mean", ste_gumbel=False,
        walk_attn="compact", walk_grain="seq",
    )
    assert mseq.graph_walk_grain == "seq"
    mseq.eval()
    with torch.no_grad():
        assert torch.allclose(mfix6(x).float(), mseq(x).float(), atol=1e-4)
    tot_seq, _ = mseq.num_params()
    tot_pack, _ = mpack.num_params()
    assert tot_seq == tot_pack
    shapes = []
    orig_fwd = mseq.graph_path_router.forward

    def rec(inp):
        shapes.append(tuple(inp.shape))
        return orig_fwd(inp)

    mseq.graph_path_router.forward = rec
    with torch.no_grad():
        mseq(x)
    mseq.graph_path_router.forward = orig_fwd
    assert shapes and shapes[0] == (x.shape[0], cfg.n_embd), shapes
    with torch.no_grad():
        mseq.graph_path_router.weight.normal_(0, 1.0)
        mseq.graph_path_router.bias.zero_()
    tokens = torch.randint(0, 64, (2, 8))
    cut = 3
    scrambled = tokens.clone()
    scrambled[:, cut + 1:] = (scrambled[:, cut + 1:] + 17) % 64
    mseq.eval()
    with torch.no_grad():
        a = mseq(tokens).float()
        b = mseq(scrambled).float()
    assert torch.allclose(a[:, : cut + 1], b[:, : cut + 1], atol=1e-4)
    try:
        apply_graph_loop(
            GPT(cfg, pad_vocab_size_to=64), 3, 2, "mlp",
            checkpoint=False, order="twopath",
        )
        raise AssertionError("twopath on n=3 should fail")
    except ValueError as e:
        assert "twopath" in str(e).lower() or "n>=5" in str(e).lower()

    torch.manual_seed(5)
    mabf = GPT(cfg, pad_vocab_size_to=64)
    mabf.init_weights()
    apply_graph_loop(
        mabf, 6, 2, "mlp", checkpoint=False, lam_edge=0.05,
        order="twopath", readout="mean", ste_gumbel=False,
        walk_attn="compact", walk_grain="seq",
        path_prefix=2, path_suffix=1, npaths=2,
    )
    assert mabf._two_paths() == (
        [0, 1, 2, 3, 4, 5], [0, 1, 4, 3, 2, 5],
    )
    torch.manual_seed(5)
    mab = GPT(cfg, pad_vocab_size_to=64)
    mab.init_weights()
    apply_graph_loop(
        mab, 6, 2, "mlp", checkpoint=False, lam_edge=0.05,
        order="twopath", readout="mean", ste_gumbel=False,
        walk_attn="compact", walk_grain="seq",
        path_prefix=2, path_suffix=0, npaths=2,
    )
    assert mab._two_paths() == (
        [0, 1, 2, 3, 4, 5], [0, 1, 5, 4, 3, 2],
    )
    mabf.eval(); mab.eval()
    with torch.no_grad():
        assert torch.allclose(mfix6(x).float(), mabf(x).float(), atol=1e-4)
        assert torch.allclose(mfix6(x).float(), mab(x).float(), atol=1e-4)
    mk3 = GPT(cfg, pad_vocab_size_to=64)
    apply_graph_loop(
        mk3, 6, 2, "mlp", checkpoint=False, lam_edge=0.05,
        order="twopath", readout="mean", ste_gumbel=False,
        walk_attn="compact", walk_grain="seq",
        path_prefix=2, path_suffix=1, npaths=3,
    )
    assert mk3._npath_catalog() == [
        [0, 1, 2, 3, 4, 5],
        [0, 1, 4, 3, 2, 5],
        [0, 1, 3, 4, 2, 5],
    ]
    assert mk3.graph_path_router.out_features == 3
    mb0 = GPT(cfg, pad_vocab_size_to=64)
    apply_graph_loop(
        mb0, 6, 2, "mlp", checkpoint=False, lam_edge=0.05,
        order="twopath", readout="mean", path_bias=0.0,
    )
    assert mb0.graph_path_router.bias[0].item() == 0.0
    mseq.eval()
    mseq.reset_path_eval_counts()
    with torch.no_grad():
        mseq.graph_path_router.weight.zero_()
        mseq.graph_path_router.bias.zero_()
        mseq.graph_path_router.bias[1] = 4.0
        mseq(x)
    frac = mseq.path_eval_frac()
    assert frac is not None and len(frac) == 2
    assert frac[1] > 0.99, frac

    # consist alt on twopath: sync = Jacobi of unique nodes (same as rdmean).
    torch.manual_seed(5)
    mfix_cs = GPT(cfg, pad_vocab_size_to=64)
    mfix_cs.init_weights()
    apply_graph_loop(
        mfix_cs, 6, 2, "mlp", checkpoint=False, lam_edge=0.05, readout="mean",
    )
    torch.manual_seed(5)
    mtp_cs = GPT(cfg, pad_vocab_size_to=64)
    mtp_cs.init_weights()
    apply_graph_loop(
        mtp_cs, 6, 2, "mlp", checkpoint=False, lam_edge=0.05,
        order="twopath", readout="mean", ste_gumbel=False,
        walk_attn="compact", walk_grain="seq",
        path_prefix=1, path_suffix=0, npaths=2,
    )
    mfix_cs.eval(); mtp_cs.eval()
    with torch.no_grad():
        y_async = mtp_cs(x).float()
        mtp_cs.graph_sched = "sync"
        mfix_cs.graph_sched = "sync"
        y_sync = mtp_cs(x).float()
        y_fix_sync = mfix_cs(x).float()
        mtp_cs.graph_sched = "reverse"
        y_rev = mtp_cs(x).float()
        mtp_cs.graph_sched = "async"
        mfix_cs.graph_sched = "async"
    assert F.mse_loss(y_async, y_sync) > 0
    assert F.mse_loss(y_async, y_rev) > 0
    assert not torch.allclose(y_sync, y_rev)
    assert torch.allclose(y_sync, y_fix_sync, atol=1e-4)

    torch.manual_seed(5)
    mfix_rot = GPT(cfg, pad_vocab_size_to=64)
    mfix_rot.init_weights()
    apply_graph_loop(
        mfix_rot, 6, 2, "mlp", checkpoint=False, lam_edge=0.05, readout="mean",
    )
    torch.manual_seed(5)
    mrot = GPT(cfg, pad_vocab_size_to=64)
    mrot.init_weights()
    apply_graph_loop(
        mrot, 6, 2, "mlp", checkpoint=False, lam_edge=0.05,
        order="twopath", readout="mean", ste_gumbel=False,
        walk_attn="compact", walk_grain="seq",
        path_prefix=0, path_suffix=0, npaths=2,
        path_catalog="rotate", path_bias=0.0,
    )
    assert mrot._npath_catalog() == [
        [0, 1, 2, 3, 4, 5],
        [1, 2, 3, 4, 5, 0],
    ]
    msw = GPT(cfg, pad_vocab_size_to=64)
    apply_graph_loop(
        msw, 6, 2, "mlp", checkpoint=False, lam_edge=0.05,
        order="twopath", readout="mean", ste_gumbel=False,
        walk_attn="compact", walk_grain="seq",
        path_prefix=0, path_suffix=0, npaths=2,
        path_catalog="swap", path_bias=0.0,
    )
    assert msw._npath_catalog() == [
        [0, 1, 2, 3, 4, 5],
        [1, 0, 2, 3, 4, 5],
    ]
    mfix_rot.eval(); mrot.eval()
    with torch.no_grad():
        assert torch.allclose(mfix_rot(x).float(), mrot(x).float(), atol=1e-4)
    mrot.train()
    mrot.reset_path_train_counts()
    loss_rot = mrot(x, x).float()
    assert mrot._path_balance_loss is not None
    assert mrot._path_balance_loss.item() > 0
    (loss_rot + 0.1 * mrot._path_balance_loss).backward()
    assert mrot.graph_path_router.weight.grad.abs().sum() > 0
    frac_tr = mrot.path_train_frac()
    assert frac_tr is not None and frac_tr[0] > 0.99, frac_tr

    mrot.eval()
    with torch.no_grad():
        y0 = mrot(x).float()
        mrot.graph_path_force = 1
        y1 = mrot(x).float()
        mrot.graph_path_force = None
    assert F.mse_loss(y0, y1) > 0
    maf = GPT(cfg, pad_vocab_size_to=64)
    apply_graph_loop(
        maf, 6, 2, "mlp", checkpoint=False, lam_edge=0.05,
        order="twopath", readout="mean",
        path_prefix=1, path_suffix=1, npaths=2,
    )
    assert maf._npath_catalog() == [
        [0, 1, 2, 3, 4, 5],
        [0, 4, 3, 2, 1, 5],
    ]
    mbc = GPT(cfg, pad_vocab_size_to=64)
    apply_graph_loop(
        mbc, 6, 2, "mlp", checkpoint=False, lam_edge=0.05,
        order="twopath", readout="mean",
        path_prefix=1, path_suffix=3, npaths=2, path_catalog="swap",
    )
    mtok = GPT(cfg, pad_vocab_size_to=64)
    apply_graph_loop(
        mtok, 6, 2, "mlp", checkpoint=False, lam_edge=0.05,
        order="twopath", readout="mean", ste_gumbel=False,
        walk_attn="compact", walk_grain="token",
        path_prefix=2, path_suffix=2, npaths=2,
        path_catalog="swap", path_bias=0.0,
    )
    assert mtok._npath_catalog() == [
        [0, 1, 2, 3, 4, 5],
        [0, 1, 3, 2, 4, 5],
    ]
    mtok.train()
    mtok.reset_path_train_counts()
    loss_tok = mtok(x, x).float()
    assert mtok._path_balance_loss is not None
    (loss_tok + 0.01 * mtok._path_balance_loss).backward()
    frac_tok = mtok.path_train_frac()
    assert frac_tok is not None and abs(sum(frac_tok) - 1.0) < 1e-4, frac_tok
    assert mbc._npath_catalog() == [
        [0, 1, 2, 3, 4, 5],
        [0, 2, 1, 3, 4, 5],
    ]
    mk3s = GPT(cfg, pad_vocab_size_to=64)
    apply_graph_loop(
        mk3s, 6, 2, "mlp", checkpoint=False, lam_edge=0.05,
        order="twopath", readout="mean",
        path_prefix=2, path_suffix=1, npaths=3, path_catalog="swap",
    )
    assert mk3s._npath_catalog() == [
        [0, 1, 2, 3, 4, 5],
        [0, 1, 3, 2, 4, 5],
        [0, 1, 2, 4, 3, 5],
    ]

    torch.manual_seed(5)
    mfixr = GPT(cfg, pad_vocab_size_to=64)
    mfixr.init_weights()
    apply_graph_loop(
        mfixr, 3, 2, "mlp", checkpoint=False, lam_edge=0.05, readout="mean",
    )
    torch.manual_seed(5)
    mrand = GPT(cfg, pad_vocab_size_to=64)
    mrand.init_weights()
    apply_graph_loop(
        mrand, 3, 2, "mlp", checkpoint=False, lam_edge=0.05,
        order="random", readout="mean",
    )
    assert mrand.graph_order == "random"
    assert getattr(mrand, "graph_order_logits", None) is None
    assert getattr(mrand, "graph_walk_heads", None) is None
    tot_rand, _ = mrand.num_params()
    tot_fixr, _ = mfixr.num_params()
    assert tot_rand == tot_fixr
    n_n, n_e = count_apps(2, order="random", readout="mean")
    assert (n_n, n_e) == graph_module_counts(2, 3)
    real_randperm = torch.randperm

    def ident_perm(n, device=None, **kw):
        return torch.arange(n, device=device)

    torch.randperm = ident_perm
    try:
        mfixr.eval(); mrand.eval()
        with torch.no_grad():
            assert torch.allclose(mfixr(x).float(), mrand(x).float(), atol=1e-5)
        mrand.train()
        opt_rand, _ = setup_optimizer(mrand, lr_multiplier=0.15, weight_decay=1.0)
        ids_rand = {id(p) for g in opt_rand.param_groups for p in g["params"]}
        for p in mrand.parameters():
            assert id(p) in ids_rand
        mrand(x, x).float().backward()
    finally:
        torch.randperm = real_randperm

    seen = []

    def rec_perm(n, device=None, **kw):
        t = real_randperm(n, device=device)
        seen.append(tuple(t.tolist()))
        return t

    torch.randperm = rec_perm
    try:
        mrand.eval()
        with torch.no_grad():
            mrand(x)
            mrand(x)
        assert len(seen) == 2
        assert all(len(set(o)) == 3 for o in seen)
    finally:
        torch.randperm = real_randperm

    ms = GPT(cfg, pad_vocab_size_to=64)
    apply_graph_loop(ms, 3, 2, "mlp", checkpoint=False, lam_edge=0.05, order="soft")
    assert ms.graph_order == "soft"
    assert torch.allclose(ms.graph_fire_logits.diag(), torch.full((3,), 8.0))
    ms.eval()
    with torch.no_grad():
        logits_soft = ms(x)
        ms.graph_order = "fixed"
        logits_async = ms(x)
        ms.graph_order = "soft"
    assert not torch.allclose(logits_soft, logits_async)
    opt_s, _ = setup_optimizer(ms, lr_multiplier=0.15, weight_decay=1.0)
    ids_s = {id(p) for g in opt_s.param_groups for p in g["params"]}
    for p in ms.parameters():
        assert id(p) in ids_s
    ms.train()
    loss_s = ms(x, x).float()
    loss_s.backward()
    assert ms.graph_fire_logits.grad is not None
    assert ms.graph_fire_logits.grad.abs().sum() > 0

    mc = GPT(cfg, pad_vocab_size_to=64)
    apply_graph_loop(mc, 3, 2, "mlp", checkpoint=False, lam_edge=0.05)
    mc.eval()
    with torch.no_grad():
        logits_a = mc(x)
        saved = mc.graph_sched
        mc.graph_sched = "reverse"
        logits_rev = mc(x)
        mc.graph_sched = saved
    mse = F.mse_loss(logits_a, logits_rev)
    assert mse > 0
    loss_c = F.cross_entropy(
        logits_a.reshape(-1, logits_a.size(-1)),
        x.reshape(-1),
        ignore_index=-1,
    ) + 0.1 * mse
    assert torch.isfinite(loss_c)

    torch.manual_seed(8)
    mdual = GPT(cfg, pad_vocab_size_to=64)
    mdual.init_weights()
    apply_graph_loop(
        mdual, 3, 2, "mlp", checkpoint=False, lam_edge=0.05, readout="mean",
        ensemble_reverse=True,
    )
    assert mdual.graph_ensemble_reverse is True
    mdual.eval()
    with torch.no_grad():
        x0 = mdual.embed_tokens(x)
        cos_sin = mdual.cos[:, :x.size(1)], mdual.sin[:, :x.size(1)]
        mdual.graph_ensemble_reverse = False
        h_fwd = mdual._graph_forward(x0, cos_sin)
        mdual.graph_sched = "reverse"
        h_rev = mdual._graph_forward(x0, cos_sin)
        mdual.graph_sched = "async"
        mdual.graph_ensemble_reverse = True
        h_dual = mdual._graph_forward(x0, cos_sin)
        assert torch.allclose(h_dual, (h_fwd + h_rev) * 0.5, atol=1e-5)
        assert not torch.allclose(h_fwd, h_rev, atol=1e-4)
        y_dual = mdual(x).float()
        y_fwd = mdual._unembed(h_fwd)
        assert not torch.allclose(y_dual, y_fwd, atol=1e-4)
    n_n, n_e = count_apps(2, readout="mean", ensemble_reverse=True)
    assert (n_n, n_e) == graph_module_counts(2, 3, ensemble_reverse=True) == (
        12, 30,
    ), (n_n, n_e)
    mdual.train()
    loss_d = mdual(x, x).float()
    loss_d.backward()
    assert torch.isfinite(loss_d)
    with torch.device("meta"):
        xl_d = GPT(cfg_xl)
        apply_graph_loop(
            xl_d, 6, 2, "mlp", checkpoint=False, lam_edge=0.05, readout="mean",
        )
        tot_rdmean, _ = xl_d.num_params()
        apply_graph_loop(
            xl_d, 6, 2, "mlp", checkpoint=False, lam_edge=0.05, readout="mean",
            ensemble_reverse=True,
        )
        tot_dual, _ = xl_d.num_params()
    assert tot_dual == tot_rdmean, (tot_dual, tot_rdmean)
    assert tot_dual <= 1_112_082_432

    torch.manual_seed(3)
    mfix = GPT(cfg, pad_vocab_size_to=64)
    apply_graph_loop(mfix, 3, 2, "mlp", checkpoint=False, lam_edge=0.05)
    torch.manual_seed(3)
    mema = GPT(cfg, pad_vocab_size_to=64)
    apply_graph_loop(
        mema, 3, 2, "mlp", checkpoint=False, lam_edge=0.05, edge_ema=True,
    )
    assert mema.graph_edge_ema is True
    assert mema.graph_lam_ema_init == 0.0
    assert mema.graph_ema_decay == 0.8
    assert mema.graph_lam_ema.shape == (3, 3)
    assert torch.count_nonzero(mema.graph_lam_ema) == 0
    torch.manual_seed(4)
    mfix.init_weights()
    torch.manual_seed(4)
    mema.init_weights()
    assert torch.count_nonzero(mema.graph_lam_ema) == 0
    mfix.eval(); mema.eval()
    with torch.no_grad():
        y_fix = mfix(x).float()
        y_ema0 = mema(x).float()
        assert torch.allclose(y_fix, y_ema0, atol=1e-5)
        mema.graph_lam_ema.fill_(1.0)
        mema.graph_cycles = 1
        mfix.graph_cycles = 1
        assert torch.allclose(mfix(x).float(), mema(x).float(), atol=1e-5)
        mema.graph_cycles = 2
        mfix.graph_cycles = 2
        y_ema1 = mema(x).float()
        assert not torch.allclose(y_fix, y_ema1, atol=1e-4)
        mema.graph_lam_ema.zero_()
    opt_e, _ = setup_optimizer(mema, lr_multiplier=0.15, weight_decay=1.0)
    ids_e = {id(p) for g in opt_e.param_groups for p in g["params"]}
    assert id(mema.graph_lam_ema) in ids_e
    for g in opt_e.param_groups:
        if any(id(p) == id(mema.graph_lam_ema) for p in g["params"]):
            assert g["kind"] == "adamw"
            assert g["weight_decay"] == 0.0
            assert g["kind"] != "muon"
    mema.train()
    loss_e = mema(x, x).float()
    loss_e.backward()
    assert mema.graph_lam_ema.grad is not None
    assert mema.graph_lam_ema.grad.abs().sum() > 0

    # reverse vs sync consist alts differ; CE/eval stay async.
    mc.eval()
    with torch.no_grad():
        logits_async = mc(x)
        saved = mc.graph_sched
        mc.graph_sched = "reverse"
        logits_rev = mc(x)
        mc.graph_sched = "sync"
        logits_sync = mc(x)
        mc.graph_sched = saved
    assert F.mse_loss(logits_async, logits_rev) > 0
    assert F.mse_loss(logits_async, logits_sync) > 0
    assert not torch.allclose(logits_rev, logits_sync)

    # freeze edges: edge params drop out of Muon; thaw restores them.
    mfe = GPT(cfg, pad_vocab_size_to=64)
    mfe.init_weights()
    apply_graph_loop(mfe, 3, 2, "mlp", checkpoint=False, lam_edge=0.05)
    n_fr = freeze_graph_edges(mfe)
    assert n_fr > 0
    opt_fr, _ = setup_optimizer(mfe, lr_multiplier=0.15, weight_decay=1.0)
    ids_fr = {id(p) for g in opt_fr.param_groups for p in g["params"]}
    for e in mfe.graph_edges:
        for p in e.parameters():
            assert id(p) not in ids_fr
    thaw_graph_edges(mfe)
    opt_th, _ = setup_optimizer(mfe, lr_multiplier=0.15, weight_decay=1.0)
    ids_th = {id(p) for g in opt_th.param_groups for p in g["params"]}
    for e in mfe.graph_edges:
        for p in e.parameters():
            assert p.requires_grad and id(p) in ids_th
    # train.py compiles edges after the first optimizer build; curriculum
    # rebuilds after thaw and must still group 1D RMSNorms on _orig_mod.
    mfe.graph_edges = torch.nn.ModuleList(
        [torch.compile(e, dynamic=False) for e in mfe.graph_edges]
    )
    freeze_graph_edges(mfe)
    setup_optimizer(mfe, lr_multiplier=0.15, weight_decay=1.0)
    thaw_graph_edges(mfe)
    opt_c, _ = setup_optimizer(mfe, lr_multiplier=0.15, weight_decay=1.0)
    ids_c = {id(p) for g in opt_c.param_groups for p in g["params"]}
    for e in mfe.graph_edges:
        for p in e.parameters():
            assert p.requires_grad and id(p) in ids_c

    # freeze later unique nodes after identity-init writes.
    mfn = GPT(cfg, pad_vocab_size_to=64)
    mfn.init_weights()
    apply_graph_loop(mfn, 4, 2, "mlp", checkpoint=False, lam_edge=0.05)
    identity_init_graph_nodes_from(mfn, start=2)
    n_fn = freeze_graph_nodes_from(mfn, start=2)
    assert n_fn > 0
    assert not any(p.requires_grad for p in mfn.layers[2].parameters())
    assert all(p.requires_grad for p in mfn.layers[0].parameters())
    thaw_graph_nodes_from(mfn, start=2)
    assert all(p.requires_grad for p in mfn.layers[2].parameters())

    # share=all → unique clones: logits match, unique edge count grows.
    mu = GPT(cfg, pad_vocab_size_to=64)
    mu.init_weights()
    apply_graph_loop(
        mu, 3, 2, "mlp", checkpoint=False, lam_edge=0.05, share="all",
        readout="mean",
    )
    assert len(mu.graph_edges) == 1
    mu.eval()
    with torch.no_grad():
        y_share = mu(x).float()
        n_u = untie_shared_graph_edges(mu)
        y_untie = mu(x).float()
    assert n_u == 9
    assert len(mu.graph_edges) == 9
    assert mu.graph_share == "none"
    assert torch.allclose(y_share, y_untie, atol=1e-5)

    # share=half: A=C, B=D and (s,d)~(s+2,d+2); clone both at once.
    mh = GPT(cfg, pad_vocab_size_to=64)
    mh.init_weights()
    apply_graph_loop(
        mh, 4, 2, "mlp", checkpoint=False, lam_edge=0.05, share="half",
        readout="mean",
    )
    assert mh.graph_share == "half"
    assert len(mh.layers) == 2
    assert mh.loop_slots == [0, 1, 0, 1]
    assert mh._graph_node(0) is mh._graph_node(2)
    assert mh._graph_node(1) is mh._graph_node(3)
    assert mh._graph_node(0) is not mh._graph_node(1)
    assert len(mh.graph_edges) == 8
    idx = mh.graph_edge_index
    n = 4
    assert idx[0 * n + 0] == idx[2 * n + 2]
    assert idx[0 * n + 1] == idx[2 * n + 3]
    assert idx[0 * n + 0] != idx[0 * n + 1]
    n_half, _ = mh.num_params()
    mh.eval()
    with torch.no_grad():
        y_half = mh(x).float()
        n_uh = untie_shared_graph_edges(mh)
        y_hu = mh(x).float()
    assert n_uh == 16
    assert len(mh.layers) == 4
    assert mh.loop_slots == [0, 1, 2, 3]
    assert mh._graph_node(0) is not mh._graph_node(2)
    assert len(mh.graph_edges) == 16
    assert mh.graph_share == "none"
    assert torch.allclose(y_half, y_hu, atol=1e-5)
    n_full, _ = mh.num_params()
    assert n_half < n_full
    opt_h, _ = setup_optimizer(mh, lr_multiplier=0.15, weight_decay=1.0)
    ids_h = {id(p) for g in opt_h.param_groups for p in g["params"]}
    for p in mh.parameters():
        assert id(p) in ids_h
    try:
        apply_graph_loop(
            GPT(cfg, pad_vocab_size_to=64), 3, 2, "mlp",
            checkpoint=False, share="half",
        )
        raise AssertionError("odd n share=half should fail")
    except ValueError as e:
        assert "even" in str(e).lower()

    print(
        f"  graph loop OK  XL mlp {tot:,}  linear {tot_lin:,}  "
        f"attn {tot_attn:,}  channel {tot_ch:,}  "
        f"share {tot_share:,}  share_ff {tot_share_ff:,}  half {tot_half:,}  "
        f"n14_xl {tot_n14:,}  n8_attn {tot_n8_attn:,}  "
        f"mixattn {tot_mixattn:,}  rdmix {tot_rdmix:,}  "
        f"ffn {tot_ffn:,}  nodeattn {tot_nodeattn:,}  skfat {tot_skfat:,}  "
        f"noself {tot_noself:,}  restuff {tot_restuff:,}  dir {tot_dir:,}  "
        f"perm {tot_perm:,}  router {tot_router:,}  soft {tot_soft:,}  "
        f"ema {tot_ema:,}  rdblock {tot_rdblock:,}  "
        f"n7 {tot_n7:,}  mixsm {tot_headline:,}  attnres {tot_n7_attnres:,}  "
        f"n7_noself {tot_n7_noself:,}  "
        f"n8 {tot_n8:,}  n7_rdblock {tot_n7_rdblock:,}"
    )


def test_dist_muon_construct():
    from glt.muon import ADAM_BETAS, ADAM_EPS, DistMuonAdamW
    p = torch.nn.Parameter(torch.zeros(32, 16))
    opt = DistMuonAdamW(
        [dict(
            kind="adamw", params=[p], lr=0.1, betas=ADAM_BETAS,
            eps=ADAM_EPS, weight_decay=0.0, lrm_role="new",
        )],
        rank=1, world_size=2,
    )
    assert opt.rank == 1 and opt.world_size == 2
    print("  DistMuonAdamW construct OK")


def test_dataloader_rank_shard():
    """Union of ranks at loader step t is the next world_size serial microbatches."""
    from glt.data import DataLoader
    T = 8
    n = 32
    seqs = torch.arange(n * (T + 1)).view(n, T + 1)
    r0 = DataLoader("x", 2, T, 0, 2, device="cpu", seed=0, seqs=seqs.clone())
    r1 = DataLoader("x", 2, T, 1, 2, device="cpu", seed=0, seqs=seqs.clone())
    serial = DataLoader("x", 2, T, 0, 1, device="cpu", seed=0, seqs=seqs.clone())
    x0, _, _ = next(r0)
    x1, _, _ = next(r1)
    s0, _, _ = next(serial)
    s1, _, _ = next(serial)
    assert torch.equal(torch.cat([x0, x1], 0), torch.cat([s0, s1], 0))
    print("  DataLoader rank shard OK")


def test_dist_helpers_import():
    import glt.dist_train as dist_train
    assert dist_train.WORLD == 1
    print("  dist_train import OK")


def test_huginn():
    from glt.huginn import (
        L_HUGINN_CORE_FF, L_HUGINN_PARAMS, L_PARAM_CAP,
        XL_HUGINN_CORE_FF, XL_HUGINN_PARAMS, apply_huginn, graph_cell_flops,
        headline_graph_flops, huginn_forward_flops, r_for_isoflop,
        sample_recurrence, split_for_width,
    )
    from glt.graph_loop import XL_PARAM_CAP
    from glt.muon import setup_optimizer

    cfg = _tiny_cfg(8, 32, 4, 2, 64)
    torch.manual_seed(0)
    m = GPT(cfg, pad_vocab_size_to=64)
    m.init_weights()
    apply_huginn(
        m, prelude=2, core=4, coda=2, r=3, core_ff=0, checkpoint=False,
    )
    assert m.huginn_prelude_n == 2 and m.huginn_core_n == 4
    assert m.huginn_coda_n == 2 and m.huginn_r == 3
    assert m.huginn_adapter is not None
    assert m.huginn_adapter.weight.shape == (32, 64)
    n3, _ = m.num_params()
    m.huginn_r = 8
    n8, _ = m.num_params()
    assert n3 == n8

    x = torch.randint(0, 64, (2, 8))
    m.eval()
    m.huginn_r = 2
    torch.manual_seed(1)
    a = m(x).float()
    torch.manual_seed(1)
    a2 = m(x).float()
    assert (a - a2).abs().max().item() < 1e-5
    m.huginn_r = 4
    torch.manual_seed(1)
    b = m(x).float()
    assert (a - b).abs().max().item() > 1e-3, (a - b).abs().max().item()

    torch.manual_seed(2)
    s0a = m(x).float()
    torch.manual_seed(3)
    s0b = m(x).float()
    assert (s0a - s0b).abs().max().item() > 1e-3

    m.huginn_s0 = "embed"
    torch.manual_seed(2)
    e1 = m(x).float()
    torch.manual_seed(3)
    e2 = m(x).float()
    assert (e1 - e2).abs().max().item() < 1e-5

    m.huginn_s0 = "random"
    m.huginn_r = 3
    m.train()
    opt, _ = setup_optimizer(m, lr_multiplier=0.15, weight_decay=1.0)
    ids = {id(p) for g in opt.param_groups for p in g["params"]}
    leftover = [n for n, p in m.named_parameters() if id(p) not in ids]
    assert not leftover, leftover
    assert id(m.huginn_adapter.weight) in ids
    loss = m(x, x).float()
    loss.backward()
    assert m.embed_tokens.weight.grad is not None
    assert m.layers[0].self_attn.q_proj.weight.grad is not None
    assert m.huginn_adapter.weight.grad is not None
    assert m.layers[2].self_attn.q_proj.weight.grad is not None

    n, k = sample_recurrence(8, 0, True, "fixed")
    assert (n, k) == (0, 8)
    n, k = sample_recurrence(8, 3, True, "fixed")
    assert (n, k) == (5, 3)
    n, k = sample_recurrence(8, 8, False, "poisson")
    assert (n, k) == (0, 8)

    madd = GPT(cfg, pad_vocab_size_to=64)
    madd.init_weights()
    apply_huginn(
        madd, prelude=2, core=4, coda=2, r=2, core_ff=0,
        inject="add", checkpoint=False,
    )
    assert madd.huginn_adapter is None
    madd.eval()
    madd(x)

    spec = shape_for(16)
    cfg_xl = GPTConfig(
        n_layer=16, n_embd=spec["n_embd"], n_head=spec["n_head"],
        n_kv_head=spec["n_kv_head"], intermediate_size=spec["intermediate_size"],
        head_dim=spec["head_dim"],
    )
    with torch.device("meta"):
        xl = GPT(cfg_xl)
        apply_huginn(xl, r=8)
        tot, _ = xl.num_params()
        r8_flop = huginn_forward_flops(xl, 8)
        apply_huginn(xl, r=2)
        tot2, _ = xl.num_params()
        iso_r = r_for_isoflop(xl, headline_graph_flops(8))
    assert tot == tot2 == XL_HUGINN_PARAMS, tot
    assert tot <= XL_PARAM_CAP
    assert xl.huginn_core_ff == XL_HUGINN_CORE_FF
    assert iso_r >= 8
    iso_flop = huginn_forward_flops(xl, iso_r)
    target = headline_graph_flops(8)
    rel = abs(iso_flop - target) / target
    assert rel < 0.08, (iso_r, iso_flop, target, rel)
    assert r8_flop < iso_flop
    print(
        f"  huginn XL {tot:,}  isoflop r={iso_r} "
        f"({iso_flop:,} vs graph {target:,}, rel={rel:.3f}) OK"
    )

    assert split_for_width(1280) == (2, 5, 2)
    spec_l = shape_for(10)
    cfg_l = GPTConfig(
        n_layer=10, n_embd=spec_l["n_embd"], n_head=spec_l["n_head"],
        n_kv_head=spec_l["n_kv_head"], intermediate_size=spec_l["intermediate_size"],
        head_dim=spec_l["head_dim"],
    )
    with torch.device("meta"):
        lg = GPT(cfg_l)
        apply_huginn(lg, r=12)
        tot_l, _ = lg.num_params()
        r12_l = huginn_forward_flops(lg, 12)
        iso_l = r_for_isoflop(lg, graph_cell_flops("L", 8))
    assert tot_l == L_HUGINN_PARAMS, tot_l
    assert tot_l <= L_PARAM_CAP
    assert lg.huginn_prelude_n == 2 and lg.huginn_core_n == 5
    assert lg.huginn_coda_n == 2
    assert lg.huginn_core_ff == L_HUGINN_CORE_FF
    assert iso_l in (10, 11, 12), iso_l
    print(
        f"  huginn L {tot_l:,}  r=12 flop={r12_l:,}  "
        f"isoflop r={iso_l} OK"
    )

    from glt.huginn import (
        M_HUGINN_CORE_FF, M_HUGINN_PARAMS, M_PARAM_CAP,
        S_HUGINN_CORE_FF, S_HUGINN_PARAMS, S_PARAM_CAP,
    )
    assert split_for_width(512) == (1, 1, 1)
    assert split_for_width(768) == (1, 3, 1)
    spec_s = shape_for(4)
    spec_m = shape_for(6)
    cfg_s = GPTConfig(
        n_layer=4, n_embd=spec_s["n_embd"], n_head=spec_s["n_head"],
        n_kv_head=spec_s["n_kv_head"], intermediate_size=spec_s["intermediate_size"],
        head_dim=spec_s["head_dim"],
    )
    cfg_m = GPTConfig(
        n_layer=6, n_embd=spec_m["n_embd"], n_head=spec_m["n_head"],
        n_kv_head=spec_m["n_kv_head"], intermediate_size=spec_m["intermediate_size"],
        head_dim=spec_m["head_dim"],
    )
    with torch.device("meta"):
        sm = GPT(cfg_s)
        apply_huginn(sm, r=12)
        tot_s, _ = sm.num_params()
        md = GPT(cfg_m)
        apply_huginn(md, r=12)
        tot_m, _ = md.num_params()
    assert tot_s == S_HUGINN_PARAMS and tot_s <= S_PARAM_CAP, tot_s
    assert sm.huginn_core_ff == S_HUGINN_CORE_FF
    assert sm.huginn_prelude_n == 1 and sm.huginn_core_n == 1
    assert tot_m == M_HUGINN_PARAMS and tot_m <= M_PARAM_CAP, tot_m
    assert md.huginn_core_ff == M_HUGINN_CORE_FF
    assert md.huginn_prelude_n == 1 and md.huginn_core_n == 3
    print(f"  huginn S {tot_s:,}  M {tot_m:,} OK")

    from glt.huginn_cd_configs import DEVICE_BATCH_SIZE, NPROC, grad_accum
    assert NPROC == 4 and DEVICE_BATCH_SIZE == 8
    assert grad_accum() == 1
    from search_huginn import train_cmd
    cmd, rid, _ = train_cmd({"lr": 0.15, "epochs": 8, "wd": 1.6, "bs": 65536})
    assert rid == "huginnL_lr0.15_ep8_wd1.6_s0"
    assert cmd[cmd.index("--huginn-r") + 1] == "12"
    assert cmd[cmd.index("--device-batch-size") + 1] == "8"
    assert cmd[cmd.index("--start-layers") + 1] == "10"
    assert "--size-tag" not in cmd
    print("  huginn OK")


def test_replication_arms():
    from launch import CERTIFIED_00, GRAPH_ARMS

    def flag(extra, name):
        val = None
        for i, tok in enumerate(extra):
            if tok == name and i + 1 < len(extra):
                val = extra[i + 1]
        return val

    extra0 = CERTIFIED_00[0]["extra"]
    assert CERTIFIED_00[0]["name"] == "00_baseline"
    assert flag(extra0, "--epochs") == "4"
    by_name = {a["name"]: a["extra"] for a in GRAPH_ARMS}
    parent = "graph7_c8_ffn_lam005_rdmean_lr018_mixattnres_mixwd1"
    mixsm = "graph7_c8_ffn_lam005_rdmean_lr018_mixsm_ep8_wd20"
    assert parent in by_name, sorted(by_name)
    assert mixsm in by_name
    x = by_name[parent]
    assert flag(x, "--graph-mix") == "attnres"
    assert flag(x, "--graph-mix-wd") == "1.0"
    assert flag(x, "--epochs") == "4"
    assert "--weight-decay" not in x
    y = by_name[mixsm]
    assert flag(y, "--graph-mix") == "softmax"
    assert flag(y, "--epochs") == "8"
    assert flag(y, "--weight-decay") == "2.0"
    film_rest = "graph7_c8_ffn_lam005_rdmean_lr018_mixattnres_mixwd1_cycfilm_rest"
    attn_rest = (
        "graph7_c8_ffn_lam005_rdmean_lr018_mixattnres_mixwd1_cyclora_attn_r32_rest"
    )
    assert "--graph-cycle-film" in by_name[film_rest]
    assert flag(by_name[film_rest], "--graph-cycle-index") == "rest"
    assert flag(by_name[attn_rest], "--graph-cycle-lora") == "attn"
    assert flag(by_name[attn_rest], "--graph-cycle-index") == "rest"
    assert "graph6_c2_share_xl" in by_name
    assert flag(by_name["graph6_c2_share_xl"], "--graph-edge-width") == "xl"
    assert flag(by_name["graph8_c4_attn_lam005"], "--graph-cycles") == "4"
    assert flag(by_name["graph6_c2_mlp_lam005_rdmean_soft"], "--graph-order") == "soft"
    print("  replication arms OK")


if __name__ == "__main__":
    test_ladder_aspect()
    test_placement_double()
    test_placement_plus2()
    test_expand_logits()
    test_expand_ladder_rung()
    test_expand_skip_rung()
    test_parse_ladder()
    test_triggers()
    test_lr_schedule()
    test_optimizer_after_tiny_expand()
    test_split_old_lrm()
    test_split_old_at_flags()
    test_thaw_schedule_and_freeze()
    test_thaw_keep_opt_state()
    test_copy_identity_from_neighbor()
    test_thaw_burst_writes_warmup()
    test_thaw_orders()
    test_campaign_skip_rules()
    test_loop_untie()
    test_seq_consist()
    test_loop_campaign_skip_rules()
    test_loop_campaign_wd_skip_rules()
    test_graph_loop()
    test_huginn()
    test_dist_muon_construct()
    test_dataloader_rank_shard()
    test_dist_helpers_import()
    test_replication_arms()
    print("all smoke tests passed")

"""Multi-stage function-preserving grow on the XL-aspect ladder.

Same FineWeb 30M / GPT-2 / 2048 / Muon cell as conventional-30m-baseline
00_baseline, except:

  - LR default is warmup then constant (no cosine tail)
  - cap 20 epochs
  - start small (L=2) and expand toward XL when a val trigger fires
  - stop once the model is XL and full-val has bottomed (patience 2 epoch-ends)

`--lr-schedule` overlays certified-00-style decay on a grow run:
  constant         warmup then flat (legacy)
  wsd_xl           re-warmup+stable after each expand; 4-ep cosine once XL
  wsd_xl_nowarm    warmup only at step 0; stable after expands; 4-ep cosine at XL
  wsd_xl_plateau   re-warmup+stable; XL cosine starts on val plateau
  cosine_each      4-ep warmup+cosine from every expand
  cosine_full      one warmup+cosine over --cosine-epochs; does not reset on expand

`--ladder` walks a subset of the aspect rungs (default L2..L16).
`--cosine-eta-min` floors non-XL cosine_each (XL still to 0).
`--split-old-lrm` if set, keeps copied-block / embed / head params at that
multiplier after expand (0 = freeze). Off unless the flag is passed.
Default is non-XL only; `--split-old-include-xl` also splits on the last expand.

`--thaw module|block|attn_mlp` starts at full XL: identity-init the middle
layers (`o_proj`/`down_proj`=0) unless `--thaw-no-identity`, freeze them,
then unfreeze units on a grid so every param is live by `--thaw-until-frac`
of the thaw horizon (`--thaw-order` picks the sequence).
`--thaw-keep-opt` copies Muon/AdamW buffers for already-live tensors across
a thaw (new tensors still start cold). Default rebuilds the optimizer empty.
`--thaw-copy-neighbor` at each thaw copies the nearest live layer into the
thawed block, then re-zeros o_proj/down_proj (function-preserving).
`--thaw-burst` thaws every remaining unit at `until` (cosine start on
thaw_wsd). `--thaw-warmup-steps W` ramps newly thawed tensors over W steps
via grad scale (Muon cannot split mixed live/warming tensors).
`--thaw-writes-only` freezes only o_proj/down_proj in the middle; the rest
of those layers are live from step 0.

`--lr-schedule thaw_wsd`: warmup+flat for `--epochs`, then `--cosine-epochs`
of cosine to 0. Thaw grid is over the flat phase (until_frac=1 → last thaw
at the start of cosine).

`--loop-unique N --loop-repeats R` keeps N unique XL-width blocks and
applies each R times (`--loop-topo adjacent` = in a row; `stack` = the
whole unique stack, repeated; `palindrome` = 0..N-1 then N-1..0, needs
2N = n_layer). N×R must equal n_layer except palindrome (2N = n_layer).
`--loop-edge E` keeps the first/last E slots unique ×1 and tiles the middle by R.
`--loop-untie` clones a still-shared block (function-preserving):
  cosine              all remaining ties at cosine start (or 50% of
                      cosine_full)
  midflat             all at the midpoint of the flat
  midcos / latecos    all at 50% / 80% of the cosine phase
  gradual             one outside-in pair per flat epoch; rest at cosine
  even                one pair at a time, equally spaced over the flat;
                      cosine start unrolls the last pair only
  halve_mid_then_cos  every run halves at mid-flat, then again at cosine
  ladder              log2(repeats) halves, last at cosine start
  attn_then_mlp       clone attention at cosine; clone MLP one epoch later
`--loop-keep-opt` copies Muon/AdamW buffers from src onto the clone
(default rebuilds cold). `--loop-clone-noise σ` adds N(0,σ) to dst only.
`--loop-tied-lrm` scales grads of still-tied unique blocks (Muon cannot
split mixed tied/unique matrix groups). Muon is rebuilt after each untie.

`--huginn-r R` is the Geiping et al. 2025 recurrent-depth baseline:
prelude / shared core × R / coda, concat adapter, random s0. Unique
params stay ≤ XL. `--huginn-isoflop-cycles C` snaps R so linear FLOPs
match the N=7 FFN graph at that C.

    python train.py --trigger val_plateau --save-result runs/val_plateau/result.json
    python train.py --start-layers 16 --trigger none   # 00_baseline
    python train.py --start-layers 16 --trigger none --thaw module --epochs 10 --lr-schedule cosine_full --cosine-epochs 10

    # one run, several GPUs (same --total-batch-size; --gpu ignored):
    CUDA_VISIBLE_DEVICES=6,7 torchrun --standalone --nproc_per_node=2 train.py \\
        --start-layers 16 --trigger none --lr-schedule cosine_full --epochs 4 --cosine-epochs 4
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time

os.environ["PYTORCH_ALLOC_CONF"] = "expandable_segments:True"

import tiktoken
import torch
import torch._dynamo as dynamo
import torch.nn.functional as F

from glt.configs import CERTIFIED, LADDER, is_xl, parse_ladder, shape_for
from glt.data import DataLoader, evaluate
import glt.dist_train as dt
from glt.expand import copied_param_ids, expand_gpt, layer_placement, next_rung_layer
from glt.graph_loop import (
    XL_PARAM_CAP, apply_graph_loop, freeze_graph_edges, freeze_graph_nodes_from,
    identity_init_graph_nodes_from, thaw_graph_edges, thaw_graph_nodes_from,
    untie_shared_graph_edges,
)
from glt.huginn import (
    L_PARAM_CAP, apply_huginn, huginn_forward_flops, is_huginn, split_for_width,
)
from glt.consist import consist_extra
from glt.loop import (
    alternate_slots, apply_loop, apply_ops, apply_tied_lr_grads, couple_loss,
    edge_n_unique, loop_slots_of, n_unique_blocks, plan_loop_untie,
)
from glt.model import GPT, GPTConfig, set_attn
from glt.muon import (
    collect_optimizer_state, copy_optimizer_state_to_clones,
    restore_optimizer_state, setup_optimizer,
)
from glt.thaw import (
    apply_thaw_warmup_grads, copy_identity_from_neighbor, freeze_middle,
    freeze_writes_only, identity_init_middle, live_nparams, plan_thaw,
    thaw_unit,
)
from glt.triggers import build_trigger
import glt.paths as paths

MAX_SEQ_LEN = 2048


def warmup_then_constant(step, warmup_steps):
    warmup = max(1, int(warmup_steps))
    if step < warmup:
        return (step + 1) / warmup
    return 1.0


def cosine_decay(step, total, warmup_steps=0, eta_min=0.0):
    """Linear warmup, then cosine to `eta_min`. `step` is 0-indexed in this phase.

    Same formula as conventional-30m-baseline `cosine_lr` (certified 00)
    when `eta_min=0`. `warmup_steps=0` starts at lrm=1 (used when decay
    begins from a plateau).
    """
    total = max(1, int(total))
    warmup = max(0, int(warmup_steps))
    floor = float(eta_min)
    if warmup > 0 and step < warmup:
        return (step + 1) / warmup
    progress = (step - warmup) / max(1, total - warmup)
    progress = min(1.0, max(0.0, progress))
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return floor + (1.0 - floor) * cosine


def schedule_lrm(kind, sched_step, *, is_xl_now, cosine_active, warmup_steps,
                 cosine_steps, global_step, eta_min=0.0, stable_steps=0):
    if kind == "constant":
        return warmup_then_constant(global_step, warmup_steps)
    if kind == "wsd_xl":
        if is_xl_now:
            return cosine_decay(sched_step, cosine_steps, warmup_steps)
        return warmup_then_constant(sched_step, warmup_steps)
    if kind == "wsd_xl_nowarm":
        if is_xl_now:
            return cosine_decay(sched_step, cosine_steps, 0)
        return warmup_then_constant(global_step, warmup_steps)
    if kind == "wsd_xl_plateau":
        if cosine_active:
            return cosine_decay(sched_step, cosine_steps, 0)
        return warmup_then_constant(sched_step, warmup_steps)
    if kind == "cosine_each":
        # Floor only on restarts: XL still goes to 0 like certified 00.
        floor = 0.0 if is_xl_now else float(eta_min)
        return cosine_decay(sched_step, cosine_steps, warmup_steps, eta_min=floor)
    if kind == "cosine_full":
        # One cosine over the whole run. Use global_step so expand does not
        # restart warmup/decay even if sched_step is cleared.
        return cosine_decay(global_step, cosine_steps, warmup_steps, eta_min=eta_min)
    if kind == "thaw_wsd":
        # Warmup+flat for `stable_steps`, then cosine over `cosine_steps`.
        if global_step < max(1, int(stable_steps)):
            return warmup_then_constant(global_step, warmup_steps)
        return cosine_decay(
            global_step - int(stable_steps), cosine_steps, 0, eta_min=eta_min,
        )
    raise ValueError(f"unknown lr schedule {kind!r}")


def terminal_cosine(kind, *, is_xl_now, cosine_active):
    if kind == "wsd_xl":
        return is_xl_now
    if kind == "wsd_xl_nowarm":
        return is_xl_now
    if kind == "wsd_xl_plateau":
        return cosine_active
    if kind == "cosine_each":
        return is_xl_now
    if kind == "cosine_full":
        return True
    if kind == "thaw_wsd":
        return True
    return False


def split_old_at(args, n_layer):
    """Copied-weight split is on for this size."""
    if args.split_old_lrm is None:
        return False
    if is_xl(n_layer) and not getattr(args, "split_old_include_xl", False):
        return False
    return True


def build_parser():
    p = argparse.ArgumentParser()
    p.add_argument("--size", type=str, default=CERTIFIED["size"])
    p.add_argument("--size-tag", type=str, default="",
                   help="Graph CD cell S/M/L/XL. Locks architecture and "
                        "method HPs; tune only lr/epochs/WD.")
    p.add_argument("--seq-size", type=str, default="",
                   choices=["", "S", "M", "L", "XL"],
                   help="Paper sequential shape. S/M are multi-head at head "
                        "dim 64; L is 24 layers at d=1024 with 16/8 heads; "
                        "XL matches --start-layers 16. Pass --trigger none.")
    p.add_argument("--start-layers", type=int, default=LADDER[0],
                   choices=list(LADDER),
                   help="Ladder rung to start on. 16 = XL 00_baseline.")
    p.add_argument("--epochs", type=float, default=CERTIFIED["epochs"])
    p.add_argument("--total-batch-size", type=int, default=CERTIFIED["bs"])
    p.add_argument("--device-batch-size", type=int, default=CERTIFIED["device_batch_size"])
    p.add_argument("--weight-decay", type=float, default=CERTIFIED["wd"])
    p.add_argument("--lr", type=float, default=CERTIFIED["lr"])
    p.add_argument("--warmup-frac", type=float, default=0.01)
    p.add_argument("--warmup-steps", type=int, default=0,
                   help="If >0, overrides warmup-frac · (cosine length for "
                        "non-constant schedules, else total_steps).")
    p.add_argument("--lr-schedule", type=str, default="constant",
                   choices=["constant", "wsd_xl", "wsd_xl_nowarm",
                            "wsd_xl_plateau", "cosine_each", "cosine_full",
                            "thaw_wsd"],
                   help="constant: global warmup then flat. "
                        "wsd_xl: re-warmup+stable after each expand; "
                        "certified 4-ep cosine once XL. "
                        "wsd_xl_nowarm: warmup only at start; stable after "
                        "expands; 4-ep cosine from lrm=1 once XL. "
                        "wsd_xl_plateau: same as wsd_xl, XL cosine after val plateau. "
                        "cosine_each: certified 4-ep cosine from every expand. "
                        "cosine_full: one warmup+cosine over --cosine-epochs; "
                        "does not restart on expand. "
                        "thaw_wsd: warmup+flat for --epochs, then "
                        "--cosine-epochs cosine to 0.")
    p.add_argument("--cosine-epochs", type=float, default=4.0,
                   help="Cosine phase length (certified 00 is 4).")
    p.add_argument("--cosine-eta-min", type=float, default=0.0,
                   help="Cosine floor. For cosine_each this applies on non-XL "
                        "rungs (restart is floor→1, not 0→1); XL still decays "
                        "to 0.")
    p.add_argument("--split-old-lrm", type=float, default=None,
                   help="If set, after expand keep copied blocks, embed, "
                        "lm_head, and model.norm at this LR multiplier "
                        "(0 freezes them). New identity blocks get the cosine. "
                        "Unset = off. Non-XL only unless "
                        "--split-old-include-xl.")
    p.add_argument("--split-old-include-xl", action="store_true",
                   help="Also split old/new after the last expand to XL. "
                        "Without this, XL uses one cosine on all weights.")
    p.add_argument("--ladder", type=str, default="",
                   help="Comma list of layer counts to walk (subset of the "
                        "aspect ladder). Empty = L2,4,...,16. "
                        "Example: 2,6,10,14,16")
    p.add_argument("--expand-every-epochs", type=float, default=0,
                   help="fixed trigger: expand every this many epochs, "
                        "aligned to the eval grid. Overrides "
                        "--expand-every-steps if >0.")
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument("--seed", type=int, default=CERTIFIED["seed"])
    p.add_argument("--log-every", type=int, default=50)
    p.add_argument("--eval-every-steps", type=int, default=25)
    p.add_argument("--curve-batches", type=int, default=128,
                   help="Train/val microbatches for the expand trigger.")
    p.add_argument("--early-stop-patience", type=int, default=18,
                   help="XL curve-val stall used to *start* wsd_xl_plateau cosine "
                        "(and as XL stop if --full-val-stop-patience is 0). "
                        "18 evals ≈ 1 epoch at eval-every 25.")
    p.add_argument("--early-stop-delta", type=float, default=0.0)
    p.add_argument("--full-val-stop-patience", type=int, default=2,
                   help="XL-only: stop after this many epoch-end 5M vals with "
                        "no improvement. Cuts cosine tails. 0 = off. "
                        "2 = spike insurance; 1 = stop after one worse epoch.")
    p.add_argument("--full-val-stop-delta", type=float, default=0.0)
    p.add_argument("--trigger", type=str, default="val_plateau",
                   choices=["none", "fixed", "val_plateau", "val_up",
                            "gap_widen", "train_floor"])
    p.add_argument("--trigger-patience", type=int, default=8)
    p.add_argument("--trigger-delta", type=float, default=1e-4)
    p.add_argument("--expand-every-steps", type=int, default=200,
                   help="fixed trigger: steps between expands.")
    p.add_argument("--train-floor", type=float, default=0.0,
                   help="train_floor: also fire if train CE ≤ this (0 = off).")
    p.add_argument("--gap-min-open", type=float, default=0.05,
                   help="gap_widen: min extra gap vs this size's first "
                        "post-cooldown eval (~2.5× p95 curve |Δgap|).")
    p.add_argument("--gap-floor", type=float, default=0.15,
                   help="gap_widen: absolute val−train gap floor (0 = off).")
    p.add_argument("--cooldown-evals", type=int, default=4,
                   help="Min evals after an expand before another is allowed.")
    p.add_argument("--force-after-evals", type=int, default=36,
                   help="Force the next rung after this many evals at the "
                        "current size. Overridden by --force-after-epochs.")
    p.add_argument("--force-after-epochs", type=float, default=0,
                   help="If >0, force after this many epochs at the current "
                        "size (round(epochs · steps_per_epoch / eval_interval)).")
    p.add_argument("--thaw", type=str, default="none",
                   choices=["none", "module", "block", "attn_mlp"],
                   help="XL progressive unfreeze. module = one tensor; "
                        "block = one middle layer; attn_mlp = attn then mlp "
                        "per middle layer. Identity-init + freeze middle "
                        "unless --thaw-no-identity.")
    p.add_argument("--thaw-until-frac", type=float, default=0.8,
                   help="Last thaw at this fraction of the thaw horizon "
                        "(total_steps, or --epochs for thaw_wsd).")
    p.add_argument("--thaw-edge-layers", type=int, default=2,
                   help="First and last this many layers are live from step 0.")
    p.add_argument("--thaw-order", type=str, default="random",
                   choices=["random", "seq", "inside_out", "outside_in",
                            "resid_safe"],
                   help="Unit order. resid_safe: o_proj/down_proj before "
                        "other tensors in that block.")
    p.add_argument("--thaw-no-identity", action="store_true",
                   help="Do not zero o_proj/down_proj on frozen middle layers.")
    p.add_argument("--thaw-keep-opt", action="store_true",
                   help="Keep Muon/AdamW state for already-live tensors when "
                        "rebuilding the optimizer after a thaw.")
    p.add_argument("--thaw-copy-neighbor", action="store_true",
                   help="At thaw, copy the nearest live layer into the thawed "
                        "block, then zero o_proj/down_proj so logits are unchanged.")
    p.add_argument("--thaw-burst", action="store_true",
                   help="Thaw every remaining unit at until (not staggered).")
    p.add_argument("--thaw-warmup-steps", type=int, default=0,
                   help="Per-thaw linear warmup on newly unfrozen tensors only "
                        "(grad scale). 0 = off. Does not change already-live LR.")
    p.add_argument("--thaw-writes-only", action="store_true",
                   help="Freeze only o_proj/down_proj in middle layers; other "
                        "middle tensors stay live from step 0.")
    p.add_argument("--loop-unique", type=int, default=0,
                   help="Keep this many unique residual blocks and loop them. "
                        "0 = off unless --loop-edge is set. Unique × repeats "
                        "must equal n_layer (uniform loop).")
    p.add_argument("--loop-repeats", type=int, default=2,
                   help="Applications of each unique middle/uniform block.")
    p.add_argument("--loop-edge", type=int, default=0,
                   help="First/last this many slots stay unique ×1; the "
                        "middle is tiled by --loop-repeats. 0 = uniform loop "
                        "from --loop-unique.")
    p.add_argument("--loop-topo", type=str, default="adjacent",
                   choices=["adjacent", "stack", "palindrome"],
                   help="adjacent: AABBCC…  stack: ABC…ABC…  "
                        "palindrome: 0..N-1 then N-1..0. "
                        "Ignored when --loop-edge > 0 (always adjacent).")
    p.add_argument("--loop-untie", type=str, default="none",
                   choices=["none", "cosine", "midflat", "midcos", "latecos",
                            "gradual", "even", "halve_mid_then_cos", "ladder",
                            "attn_then_mlp", "lora", "retie_cycle"],
                   help="When to clone a tied run into two unique blocks. "
                        "none = stay tied. cosine = all at cosine start "
                        "(50%% of cosine_full). midflat = midpoint of the "
                        "flat. midcos/latecos = 50%%/80%% of the cosine. "
                        "gradual = one outside-in pair per flat epoch, "
                        "rest at cosine. even = one pair at a time, equally "
                        "spaced over the flat; last pair only at cosine. "
                        "halve_mid_then_cos = every run halves at mid-flat, "
                        "then again at cosine start. ladder = log2(repeats) "
                        "halves, last at cosine start. attn_then_mlp = "
                        "clone attention at cosine, MLP one epoch later. "
                        "lora = LoRA wrap at cosine. retie_cycle = clone, "
                        "average-merge one epoch later, clone again.")
    p.add_argument("--loop-tied-lrm", type=float, default=None,
                   help="If set, scale grads of unique blocks that are still "
                        "applied more than once (effective LR on tied "
                        "weights). Unset = off.")
    p.add_argument("--loop-keep-opt", action="store_true",
                   help="Copy Muon/AdamW state from src onto cloned dst "
                        "params at untie. Default rebuilds those tensors cold.")
    p.add_argument("--loop-clone-noise", type=float, default=0.0,
                   help="Add N(0, σ) to cloned dst weights only. 0 = exact "
                        "copy (logits match).")
    p.add_argument("--loop-apps", type=int, default=0,
                   help="Forward applications (slot length). 0 = n_layer. "
                        "Set to unique×repeats when that exceeds n_layer "
                        "(extra unrolls, same unique weights).")
    p.add_argument("--loop-couple", type=float, default=0.0,
                   help="Soft-tying L2 on clone pairs, scaled by lrm. 0 = off.")
    p.add_argument("--loop-lora-rank", type=int, default=32,
                   help="Rank for --loop-untie lora.")
    p.add_argument("--loop-consist", type=float, default=0.0,
                   help="MSE between logits under the training map and an "
                        "alternate map (stack if still tied, else reverse). "
                        "0 = off.")
    p.add_argument("--consist", type=float, default=0.0,
                   help="Sequential consist MSE weight on the unique stack. "
                        "No --loop-* / --graph-* / --thaw. 0 = off.")
    p.add_argument("--consist-alt", type=str, default="reverse",
                   choices=["reverse", "prefix", "swap", "roll", "perm",
                            "interleave", "rev_prefix", "last"],
                   help="Alt map. reverse/swap/roll/perm/interleave = 2nd "
                        "stack. prefix = midpoint of the same 0→L−1 forward. "
                        "rev_prefix = reverse + prefix. last = one extra "
                        "application of the last unique slot.")
    p.add_argument("--consist-space", type=str, default="logit",
                   choices=["logit", "hidden"],
                   help="MSE on logits or RMSNorm hidden states.")
    p.add_argument("--consist-kind", type=str, default="mse",
                   choices=["mse", "kl", "cosine"],
                   help="mse = MSE (space). kl = symmetric KL on logits. "
                        "cosine = 1−cos on RMSNorm hidden.")
    p.add_argument("--consist-temp", type=float, default=1.0,
                   help="Temperature on logits for mse/kl consist.")
    p.add_argument("--consist-stograd", action="store_true",
                   help="Stop-grad the alt view (no backward through it).")
    p.add_argument("--consist-every", type=int, default=1,
                   help="Apply sequential consist every k optimizer steps.")
    p.add_argument("--consist-prefix-depth", type=int, default=0,
                   help="Prefix consist residual after this many slots. "
                        "0 = midpoint (L//2). Clamped to [1, L−1].")
    p.add_argument("--consist-frac", type=float, default=1.0,
                   help="Token fraction for a second-stack / last alt. "
                        "<1 crops a random contiguous span (RoPE preserved).")
    p.add_argument("--loop-drop-share", type=float, default=0.0,
                   help="After clone, with this prob apply src instead of dst. "
                        "0 = off. Eval always uses dst.")
    p.add_argument("--distill-from", type=str, default="",
                   help="Path to a saved teacher checkpoint (model.pt). "
                        "Adds KL(student || teacher) on logits.")
    p.add_argument("--distill-kl", type=float, default=0.5,
                   help="Weight on the distill KL term.")
    p.add_argument("--graph-nodes", type=int, default=0,
                   help="All-to-all looped graph: this many unique nodes. "
                        "0 = off (sequential GPT).")
    p.add_argument("--graph-cycles", type=int, default=2,
                   help="Round-robin cycles over the graph nodes.")
    p.add_argument("--graph-edge", type=str, default="mlp",
                   choices=["mlp", "linear", "attn", "none", "ffn"],
                   help="mlp = attn+MLP on each directed edge. "
                        "attn = attention only. ffn = SwiGLU only. "
                        "linear = d→d. none = identity messages (gates only).")
    p.add_argument("--graph-mix", type=str, default="scalar",
                   choices=["scalar", "channel", "softmax", "softmax_knorm",
                            "mean", "attn", "attnres"],
                   help="How incoming messages combine. Identity skip stays. "
                        "scalar = unbounded λ_ji (55). channel = λ ∈ R^d. "
                        "softmax = 65-style competition among messages. "
                        "softmax_knorm = softmax on RMSNorm'd messages. "
                        "mean = uniform average of available messages. "
                        "attn = GAT-style scores, query = previous node state. "
                        "attnres = learned per-node query, RMSNorm keys, "
                        "scores / √d.")
    p.add_argument("--graph-mix-in-skip", action="store_true",
                   help="Put identity skip and E[t] in the mix softmax "
                        "(paper AttnRes). Only softmax / softmax_knorm / "
                        "attnres. Default keeps skip/embed outside.")
    p.add_argument("--graph-mix-per-cycle", action="store_true",
                   help="Independent mix logits / AttnRes query / GAT "
                        "projections per Gauss–Seidel cycle. Init copies "
                        "the shared values across cycles.")
    p.add_argument("--graph-cycle-emb", action="store_true",
                   help="Zero-init cycle embedding added to the mixed node "
                        "input each Gauss–Seidel cycle. Identity at t=0. "
                        "Shape follows --graph-cycle-index "
                        "(and --graph-cycle-emb-nodes).")
    p.add_argument("--graph-cycle-emb-nodes", action="store_true",
                   help="Per-node cycle emb (slots, N, d). Requires "
                        "--graph-cycle-emb.")
    p.add_argument("--graph-cycle-index", type=str, default="cway",
                   choices=["cway", "binary", "rest"],
                   help="cway = one slot per cycle. binary = first vs rest. "
                        "rest = identity on cycle 0, adapters on later cycles.")
    p.add_argument("--graph-cycle-film", action="store_true",
                   help="Zero-init cycle FiLM on mixed input: "
                        "x←x⊙(1+γ)+β. Identity at t=0.")
    p.add_argument("--graph-cycle-lora", type=str, default="none",
                   choices=["none", "mlp", "attn", "both"],
                   help="Residual cycle LoRA outside the compiled node: "
                        "y←node(x)+B A x. B=0 at init. mlp/attn = one "
                        "adapter; both = two summed adapters.")
    p.add_argument("--graph-cycle-lora-rank", type=int, default=16,
                   help="Rank for --graph-cycle-lora.")
    p.add_argument("--graph-cycle-lora-share-a", action="store_true",
                   help="Share LoRA A across cycle slots; B stays per-slot.")
    p.add_argument("--graph-attnres-slow-q", action="store_true",
                   help="Put AttnRes query on the 0.01× RMSNorm AdamW "
                        "group (same as key RMSNorm). Default is mix-group "
                        "LR. Combats per-token query overfitting.")
    p.add_argument("--graph-share", type=str, default="none",
                   choices=["none", "all", "dir", "half"],
                   help="none = unique mini-block per directed edge. "
                        "all = one shared mini-block. "
                        "dir = one each for self / forward / backward. "
                        "half = node i shares with i+N/2; edge (s,d) "
                        "shares with (s+N/2, d+N/2). Mix λ stays unique.")
    p.add_argument("--graph-edge-width", type=str, default="skinny",
                   choices=["skinny", "xl", "fat", "restuff"],
                   help="skinny = 8q/4kv h=1472. fat = 8q/4kv h=2592. "
                        "restuff = 8q/4kv h=1984 (30-edge noself budget). "
                        "xl = same shape as an XL node.")
    p.add_argument("--graph-node-width", type=str, default="xl",
                   choices=["xl", "skinny"],
                   help="xl = full node block. skinny = 8q/4kv h=1472 "
                        "(pair with --graph-edge-width fat).")
    p.add_argument("--graph-lam-edge", type=float, default=0.0,
                   help="Init λ_ji for every directed edge (65 uses 0.05).")
    p.add_argument("--graph-mix-wd", type=float, default=0.0,
                   help="AdamW weight decay on graph mix tensors except "
                        "λ_self / λ_0 (those stay 0). 0 = off, matching "
                        "every prior arm. 1.0 matches matrix wd at 4-ep.")
    p.add_argument("--graph-edge-ema", action="store_true",
                   help="Second mix stream per edge: EMA of overwritten "
                        "latest writes. Latest Gauss–Seidel overwrite stays. "
                        "λ_ema init 0 = dead at t=0.")
    p.add_argument("--graph-lam-ema", type=float, default=0.0,
                   help="Init λ for the EMA stream. 0 = off at step 0.")
    p.add_argument("--graph-ema-decay", type=float, default=0.8,
                   help="EMA decay on the discarded latest before overwrite. "
                        "0.8 = 0.8·old EMA + 0.2·new write. First overwrite "
                        "copies the old latest (decay unused).")
    p.add_argument("--graph-lam-0", type=float, default=0.1,
                   help="Init λ_0 on the embed mix (55 uses 0.1). 0 = off.")
    p.add_argument("--graph-node-ff", type=int, default=0,
                   help="Override node SwiGLU hidden size. 0 = shape default.")
    p.add_argument("--graph-node-heads", type=int, default=0,
                   help="Override node Q heads. 0 = XL 16. Pair with "
                        "--graph-node-ff so node params stay iso. "
                        "32q/16kv h=5120 is iso with 16q/8kv h=7168.")
    p.add_argument("--graph-node-kv", type=int, default=0,
                   help="Override node KV heads. 0 = keep the parent GQA "
                        "ratio unless --graph-node-heads is set.")
    p.add_argument("--graph-node-head-dim", type=int, default=0,
                   help="Override node head_dim. 0 = XL 128. Required so "
                        "more Q heads do not shrink head_dim.")
    p.add_argument("--graph-edge-ff", type=int, default=0,
                   help="Override edge SwiGLU hidden size. 0 = width default. "
                        "2559 fills the XL cap on 36 unique FFN edges.")
    p.add_argument("--graph-topo", type=str, default="complete",
                   choices=["complete", "forward"],
                   help="complete = all-to-all. forward = src<dst only.")
    p.add_argument("--no-graph-self-loops", dest="graph_self_loops",
                   action="store_false",
                   help="Drop AA/BB/... edges (identity skip still on).")
    p.add_argument("--graph-self-loops", dest="graph_self_loops",
                   action="store_true", default=True)
    p.add_argument("--graph-sched", type=str, default="async",
                   choices=["async", "reverse", "sync"],
                   help="async = round-robin A..F, same-cycle writes visible. "
                        "reverse = F..A, still unembed node F. "
                        "sync = Jacobi: all nodes read a frozen snapshot, then write.")
    p.add_argument("--graph-readout", type=str, default="last",
                   choices=["last", "mean", "mix", "logitmean", "meanblock",
                            "cycmean"],
                   help="last = unembed node F. mean = average all node states. "
                        "mix = learned softmax over nodes (any-node readout). "
                        "logitmean = per-node RMSNorm+lm_head, then average logits. "
                        "meanblock = mean of nodes, then a skinny residual block "
                        "(8q/4kv, h=1261, identity writes) before unembed. "
                        "cycmean = mean of all C×N cycle snapshots (C=1 "
                        "matches mean; C=2 is last-2 = all visits).")
    p.add_argument("--graph-order", type=str, default="fixed",
                   choices=["fixed", "perm", "router", "soft", "walk",
                            "walkbfs", "walkfree", "random", "twopath"],
                   help="fixed = A…F (or --graph-sched). "
                        "perm = learned static permutation (STE). "
                        "router = input-dependent order (one perm per batch, "
                        "from token 0). "
                        "soft = softmax blend of all nodes at every slot. "
                        "walk = start at A; each node STE-picks the next "
                        "(already-picked banned). Grain: --graph-walk-grain "
                        "batch|seq|token (default batch = one path / batch). "
                        "walkbfs = start node commits the rest of the cycle; "
                        "next cycle starts at the first child. "
                        "walkfree = greedy STE next node, repeats allowed; "
                        "C cycles = N×C visits. "
                        "random = a new Hamiltonian perm each batch, same "
                        "for all cycles (train and eval). "
                        "twopath = pick among K Hamiltonians that share a "
                        "prefix/suffix (default N=6 K=2: ABCD EF vs ABDC EF). "
                        "--graph-path-prefix / --graph-path-suffix / "
                        "--graph-npaths set the catalog. Default / grain="
                        "batch|token = per-token from h_t after the prefix; "
                        "grain=seq = one path per sequence from that row's "
                        "token 0. Attn: --graph-walk-attn packed|compact|dense.")
    p.add_argument("--no-graph-ste-gumbel", dest="graph_ste_gumbel",
                   action="store_false",
                   help="STE walk/perm/router: greedy argmax at train too "
                        "(no Gumbel). Eval is already greedy. Default on.")
    p.add_argument("--graph-ste-gumbel", dest="graph_ste_gumbel",
                   action="store_true", default=True)
    p.add_argument("--graph-walk-grain", type=str, default="batch",
                   choices=["batch", "seq", "token"],
                   help="walk / walkfree / twopath. batch = one path for "
                        "the whole batch (from token 0, mean over B) for "
                        "walk; twopath batch aliases per-token. seq = one "
                        "path per sequence (from that row's token 0). "
                        "token = one path per token from h_t.")
    p.add_argument("--graph-walk-attn", type=str, default="packed",
                   choices=["packed", "compact", "dense"],
                   help="twopath only. packed = Q at routed tokens, K/V from "
                        "states[destination] (empty on first visit). compact "
                        "= DNA among tokens at this node this step. dense = "
                        "split slots take K/V from a Jacobi snapshot of each "
                        "token's last residual; unsplit slots stay self-attn.")
    p.add_argument("--graph-path-prefix", type=int, default=2,
                   help="twopath: number of shared leading nodes (gate after "
                        "this many visits). 2 = pick after B.")
    p.add_argument("--graph-path-suffix", type=int, default=2,
                   help="twopath: number of shared trailing nodes. 2 = E,F "
                        "fixed; 1 = F fixed; 0 = middle is the rest.")
    p.add_argument("--graph-npaths", type=int, default=2,
                   help="twopath: catalog size. Path 0=identity middle, "
                        "1=reverse middle, then rotations.")
    p.add_argument("--graph-path-bias", type=float, default=4.0,
                   help="twopath: init bias on path 0 so t=0 matches identity.")
    p.add_argument("--graph-path-catalog", type=str, default="rev",
                   choices=["rev", "rotate", "swap"],
                   help="twopath catalog. rev = identity, reverse-middle, "
                        "then rotations of middle. rotate = cyclic rotations "
                        "of the middle (path 0 = identity). swap = identity "
                        "then adjacent transpositions of the middle.")
    p.add_argument("--graph-path-balance", type=float, default=0.0,
                   help="Switch-style load-balance aux on twopath picks "
                        "(K·Σ f_i P_i). 0 = off.")
    p.add_argument("--graph-path-consist", type=float, default=0.0,
                   help="Twopath analog of --graph-consist: MSE between CE "
                        "logits and a second forward with path forced to 1. "
                        "CE/eval stay on the router. 0 = off.")
    p.add_argument("--graph-consist", type=float, default=0.0,
                   help="MSE between async logits and reverse-schedule logits. "
                        "CE/eval stay async. 0 = off.")
    p.add_argument("--graph-consist-sched", type=str, default="reverse",
                   choices=["reverse", "sync"],
                   help="Alt map for --graph-consist. reverse = F…A. "
                        "sync = Jacobi snapshot.")
    p.add_argument("--graph-thaw-edges-frac", type=float, default=0.0,
                   help="Freeze all graph edges until this fraction of "
                        "steps, then unfreeze. 0 = off.")
    p.add_argument("--graph-thaw-nodes-frac", type=float, default=0.0,
                   help="Freeze unique nodes [2:] until this fraction of "
                        "steps, then unfreeze. 0 = off.")
    p.add_argument("--graph-untie-edges-frac", type=float, default=0.0,
                   help="Clone shared graph modules to unique at this "
                        "fraction of steps. share=all: unique edges. "
                        "share=half: unique nodes and edges. Logits match. "
                        "0 = off.")
    p.add_argument("--graph-ensemble-reverse", action="store_true",
                   help="Second independent F…A sweep; mean of the two "
                        "readouts. Same unique N; ~2× graph FLOPs.")
    p.add_argument("--huginn-r", type=int, default=0,
                   help="Huginn recurrences (Geiping et al. 2025). 0 = off. "
                        "Train and eval use this r unless --huginn-train-r "
                        "poisson or --huginn-isoflop-cycles snaps it.")
    p.add_argument("--huginn-prelude", type=int, default=4,
                   help="Unique prelude blocks. Default (4,8,3) is XL; "
                        "L (d=1280) snaps to (2,5,2) unless overridden.")
    p.add_argument("--huginn-core", type=int, default=8,
                   help="Unique core blocks, reused every recurrence.")
    p.add_argument("--huginn-coda", type=int, default=3,
                   help="Unique coda blocks.")
    p.add_argument("--huginn-core-ff", type=int, default=0,
                   help="Core SwiGLU hidden size. 0 fills the size cap at "
                        "concat S/M/L/XL (9388 / 11606 / 10295 / 8149); "
                        "else the spec FF.")
    p.add_argument("--huginn-inject", type=str, default="concat",
                   choices=["concat", "add"],
                   help="How the prelude state re-enters the core. "
                        "concat = paper adapter A:[s;e]→d. add = s+e.")
    p.add_argument("--huginn-s0", type=str, default="random",
                   choices=["random", "embed", "zero"],
                   help="Latent init. random = TruncNormal σ=√(2/5).")
    p.add_argument("--huginn-train-r", type=str, default="fixed",
                   choices=["fixed", "poisson"],
                   help="fixed = train at --huginn-r. poisson = paper "
                        "log-normal Poisson with that mean.")
    p.add_argument("--huginn-bptt-k", type=int, default=0,
                   help="Backprop through this many last cores. 0 = full "
                        "BPTT (matched graph comparison). 8 = paper.")
    p.add_argument("--huginn-isoflop-cycles", type=int, default=0,
                   help="Set r so linear FLOPs match the same-width graph "
                        "CD cell at this C (N=7 XL / N=6 L). 0 = off. "
                        "Incompatible with --huginn-r > 0.")
    p.add_argument("--no-huginn-checkpoint", dest="huginn_checkpoint",
                   action="store_false",
                   help="Store all Huginn core activations (more memory).")
    p.add_argument("--huginn-checkpoint", dest="huginn_checkpoint",
                   action="store_true", default=True)
    p.add_argument("--no-graph-checkpoint", dest="graph_checkpoint",
                   action="store_false",
                   help="Store all graph activations (more memory).")
    p.add_argument("--graph-checkpoint", dest="graph_checkpoint",
                   action="store_true", default=True)
    p.add_argument("--log-full-val", action="store_true",
                   help="Log epoch-end 5M val even when full-val stop is off.")
    p.add_argument("--save-result", type=str, default="")
    p.add_argument("--save-path", type=str, default="")
    p.add_argument("--compile", action="store_true", default=True)
    p.add_argument("--no-compile", dest="compile", action="store_false")
    p.add_argument("--max-steps", type=int, default=0)
    p.add_argument("--gpu", type=int, default=0,
                   help="CUDA index for a single-process run. Ignored under "
                        "torchrun (uses LOCAL_RANK / CUDA_VISIBLE_DEVICES).")
    p.add_argument("--attn", type=str, default="sdpa",
                   choices=["sdpa", "fa3", "auto"],
                   help="Attention kernel. sdpa (default) is what every "
                        "published graph log and certified 00 printed "
                        "('Using SDPA fallback'). fa3 is FlashAttention-3 "
                        "on Hopper. auto uses FA3 if it loads.")
    p.add_argument("--skip-full-val-until-end", action="store_true",
                   help="Skip epoch-end 5M vals and full-val stop (smoke). "
                        "XL curve-val stop still applies on constant LR.")
    return p


def make_model(spec, vocab_size, device, seed):
    config = GPTConfig(
        sequence_len=MAX_SEQ_LEN,
        vocab_size=vocab_size,
        n_layer=spec["n_layer"],
        n_head=spec["n_head"],
        n_kv_head=spec["n_kv_head"],
        n_embd=spec["n_embd"],
        intermediate_size=spec["intermediate_size"],
        head_dim=spec.get("head_dim", 0) or 0,
    )
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    with torch.device("meta"):
        model = GPT(config)
    model.to_empty(device=device)
    model.init_weights()
    return model


def wrap(model, do_compile):
    return torch.compile(model, dynamic=False) if do_compile else model


def load_distill_teacher(path, vocab_size, device):
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    cargs = ckpt.get("args") or {}
    start = int(cargs.get("start_layers", 16))
    spec = shape_for(start)
    teacher = make_model(spec, vocab_size, device, int(cargs.get("seed", 0)))
    lu = int(cargs.get("loop_unique", 0) or 0)
    le = int(cargs.get("loop_edge", 0) or 0)
    if lu > 0 or le > 0:
        apply_loop(
            teacher,
            n_unique=lu,
            repeats=int(cargs.get("loop_repeats", 2) or 2),
            edge=le,
            topo=str(cargs.get("loop_topo", "adjacent") or "adjacent"),
        )
    sd = ckpt.get("state_dict", ckpt)
    teacher.load_state_dict(sd, strict=True)
    teacher.eval()
    for p in teacher.parameters():
        p.requires_grad = False
    return teacher


def cpu_state(model):
    return {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}


def main():
    args = build_parser().parse_args()
    if args.device_batch_size <= 0:
        args.device_batch_size = CERTIFIED["device_batch_size"]
    cd_cell = None
    if args.seq_size and args.size_tag:
        sys.exit("pass --seq-size or --size-tag, not both")
    if args.seq_size and (args.graph_nodes > 0 or args.huginn_r > 0
                          or args.huginn_isoflop_cycles > 0):
        sys.exit("--seq-size is the sequential ladder, not a graph or recurrent-depth run")
    if args.size_tag:
        from glt.graph_cd_configs import apply_graph_cd_to_args
        try:
            cd_cell = apply_graph_cd_to_args(args)
        except ValueError as e:
            sys.exit(str(e))
    try:
        grow_ladder = parse_ladder(args.ladder)
    except ValueError as e:
        sys.exit(str(e))
    if not args.size_tag and args.start_layers not in grow_ladder:
        sys.exit(
            f"--start-layers {args.start_layers} is not on ladder {grow_ladder}"
        )
    looping = args.loop_unique > 0 or args.loop_edge > 0
    graphing = args.graph_nodes > 0
    huginn = args.huginn_r > 0 or args.huginn_isoflop_cycles > 0
    if args.consist > 0:
        if looping or graphing or huginn or args.thaw != "none":
            sys.exit("--consist is sequential-only (no --loop-* / --graph-* / --huginn-* / --thaw)")
        if args.loop_consist > 0:
            sys.exit("use --consist or --loop-consist, not both")
        if args.consist_every < 1:
            sys.exit("--consist-every must be >= 1")
        if args.consist_frac <= 0 or args.consist_frac > 1:
            sys.exit("--consist-frac must be in (0, 1]")
        if args.consist_prefix_depth < 0:
            sys.exit("--consist-prefix-depth must be >= 0")
    if looping and graphing:
        sys.exit("cannot combine --graph-* with --loop-*")
    if huginn and (looping or graphing):
        sys.exit("cannot combine --huginn-* with --loop-* or --graph-*")
    if huginn and args.thaw != "none":
        sys.exit("cannot combine --huginn-* with --thaw")
    if huginn and args.trigger != "none":
        sys.exit("--huginn-* requires --trigger none (no grow)")
    if huginn and args.huginn_r > 0 and args.huginn_isoflop_cycles > 0:
        sys.exit("use --huginn-r or --huginn-isoflop-cycles, not both")
    if huginn and args.huginn_r < 0:
        sys.exit("--huginn-r must be ≥ 0")
    if graphing and args.thaw != "none":
        sys.exit("cannot combine --graph-* with --thaw")
    if graphing and args.graph_untie_edges_frac > 0 and args.graph_share not in (
        "all", "half",
    ):
        sys.exit("--graph-untie-edges-frac requires --graph-share all or half")
    if graphing and args.trigger != "none":
        sys.exit("--graph-* requires --trigger none (no grow)")
    if looping:
        if args.thaw != "none":
            sys.exit("cannot combine --loop-* with --thaw")
        spec_layers = shape_for(args.start_layers)["n_layer"]
        n_apps = args.loop_apps if args.loop_apps > 0 else spec_layers
        if args.loop_topo == "palindrome":
            if args.loop_edge > 0:
                sys.exit("--loop-topo palindrome is incompatible with --loop-edge")
            if 2 * args.loop_unique != spec_layers:
                sys.exit(
                    f"palindrome needs 2 × --loop-unique {args.loop_unique} "
                    f"== n_layer {spec_layers}"
                )
        elif args.loop_edge > 0:
            if args.loop_topo != "adjacent":
                sys.exit("--loop-edge requires --loop-topo adjacent")
            try:
                edge_n_unique(spec_layers, args.loop_edge, args.loop_repeats)
            except ValueError as e:
                sys.exit(str(e))
        elif args.loop_unique * args.loop_repeats != n_apps:
            sys.exit(
                f"--loop-unique {args.loop_unique} × --loop-repeats "
                f"{args.loop_repeats} != apps {n_apps}"
            )

    t_start = time.time()
    if args.thaw_keep_opt or args.loop_keep_opt:
        # DistMuon shards optimizer state; collect/restore assume full tensors.
        world = int(os.environ.get("WORLD_SIZE", 1))
        if world > 1:
            sys.exit(
                "--thaw-keep-opt / --loop-keep-opt are not supported under "
                "torchrun (ZeRO-1 optimizer state is sharded)"
            )
    rank, world, device = dt.init(args.gpu)
    torch.set_float32_matmul_precision("high")
    dynamo.config.recompile_limit = 64
    if args.thaw != "none":
        dynamo.config.recompile_limit = 256
        dynamo.config.cache_size_limit = 256
    if looping or huginn:
        dynamo.config.recompile_limit = max(dynamo.config.recompile_limit, 64)
        dynamo.config.cache_size_limit = max(dynamo.config.cache_size_limit, 64)
    autocast_ctx = torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16)
    try:
        attn = set_attn(args.attn)
    except RuntimeError as e:
        sys.exit(str(e))
    print("Using Flash Attention 3" if attn == "fa3" else "Using SDPA fallback")
    print(f"World size {world}")

    encoder = tiktoken.get_encoding("gpt2")
    vocab_size = encoder.n_vocab
    eot_id = encoder._special_tokens["<|endoftext|>"]
    token_bytes = torch.tensor(
        [0 if i == eot_id else len(encoder.decode_single_token_bytes(i)) for i in range(vocab_size)],
        dtype=torch.int32, device=device,
    )

    if cd_cell is not None:
        from glt.graph_cd_configs import spec_from_cd
        spec = spec_from_cd(cd_cell)
    elif args.seq_size:
        from glt.paper_shapes import PAPER_SEQ
        spec = dict(PAPER_SEQ[args.seq_size])
    else:
        spec = shape_for(args.start_layers)
    train_path = paths.train_file(args.size)
    val_path = paths.val_file(args.size)
    ok, msg = paths.verify_data(args.size)
    print(msg)
    if not ok:
        sys.exit(1)

    model = make_model(spec, vocab_size, device, args.seed)
    if looping:
        apply_loop(
            model,
            n_unique=args.loop_unique,
            repeats=args.loop_repeats,
            edge=args.loop_edge,
            topo=args.loop_topo,
        )
    if graphing:
        apply_graph_loop(
            model,
            n_nodes=args.graph_nodes,
            cycles=args.graph_cycles,
            edge=args.graph_edge,
            checkpoint=args.graph_checkpoint,
            mix=args.graph_mix,
            mix_in_skip=bool(getattr(args, "graph_mix_in_skip", False)),
            mix_per_cycle=bool(getattr(args, "graph_mix_per_cycle", False)),
            cycle_emb=bool(getattr(args, "graph_cycle_emb", False)),
            cycle_emb_nodes=bool(getattr(args, "graph_cycle_emb_nodes", False)),
            cycle_index=str(getattr(args, "graph_cycle_index", "cway") or "cway"),
            cycle_film=bool(getattr(args, "graph_cycle_film", False)),
            cycle_lora=str(getattr(args, "graph_cycle_lora", "none") or "none"),
            cycle_lora_rank=int(getattr(args, "graph_cycle_lora_rank", 16) or 16),
            cycle_lora_share_a=bool(
                getattr(args, "graph_cycle_lora_share_a", False)
            ),
            share=args.graph_share,
            lam_edge=args.graph_lam_edge,
            node_ff=args.graph_node_ff,
            node_heads=args.graph_node_heads,
            node_kv=args.graph_node_kv,
            node_head_dim=args.graph_node_head_dim,
            edge_ff=args.graph_edge_ff,
            edge_width=args.graph_edge_width,
            lam_0=args.graph_lam_0,
            self_loops=args.graph_self_loops,
            topo=args.graph_topo,
            sched=args.graph_sched,
            readout=args.graph_readout,
            node_width=args.graph_node_width,
            order=args.graph_order,
            ste_gumbel=args.graph_ste_gumbel,
            walk_grain=args.graph_walk_grain,
            walk_attn=args.graph_walk_attn,
            path_prefix=args.graph_path_prefix,
            path_suffix=args.graph_path_suffix,
            npaths=args.graph_npaths,
            path_bias=args.graph_path_bias,
            path_catalog=args.graph_path_catalog,
            edge_ema=args.graph_edge_ema,
            lam_ema=args.graph_lam_ema,
            ema_decay=args.graph_ema_decay,
            ensemble_reverse=args.graph_ensemble_reverse,
        )
        model.graph_attnres_slow_q = bool(
            getattr(args, "graph_attnres_slow_q", False)
        )
        if args.graph_thaw_edges_frac > 0:
            n_fr = freeze_graph_edges(model)
            print(
                f"graph freeze edges {n_fr:,} until "
                f"frac={args.graph_thaw_edges_frac:g}",
                flush=True,
            )
        if args.graph_thaw_nodes_frac > 0:
            identity_init_graph_nodes_from(model, start=2)
            n_fr = freeze_graph_nodes_from(model, start=2)
            print(
                f"graph freeze nodes[2:] {n_fr:,} until "
                f"frac={args.graph_thaw_nodes_frac:g}",
                flush=True,
            )
    if huginn:
        if (
            args.huginn_prelude == 4
            and args.huginn_core == 8
            and args.huginn_coda == 3
        ):
            try:
                p, c, k = split_for_width(spec["n_embd"])
            except ValueError as e:
                sys.exit(str(e))
            args.huginn_prelude, args.huginn_core, args.huginn_coda = p, c, k
        try:
            apply_huginn(
                model,
                prelude=args.huginn_prelude,
                core=args.huginn_core,
                coda=args.huginn_coda,
                r=max(1, args.huginn_r),
                core_ff=args.huginn_core_ff,
                inject=args.huginn_inject,
                s0=args.huginn_s0,
                train_r=args.huginn_train_r,
                bptt_k=args.huginn_bptt_k,
                checkpoint=args.huginn_checkpoint,
                isoflop_cycles=args.huginn_isoflop_cycles,
            )
        except ValueError as e:
            sys.exit(str(e))
        args.huginn_r = int(model.huginn_r)
    if args.thaw != "none":
        if not args.thaw_no_identity:
            identity_init_middle(model, args.thaw_edge_layers)
        if args.thaw_writes_only:
            freeze_writes_only(model, args.thaw_edge_layers)
        else:
            freeze_middle(model, args.thaw_edge_layers)
    n_total, n_blocks = model.num_params()
    if cd_cell is not None:
        cap = int(cd_cell["param_cap"])
        if n_total > cap:
            sys.exit(
                f"--size-tag {args.size_tag}: unique params {n_total:,} "
                f"exceed cap {cap:,}"
            )
    if huginn and n_total > XL_PARAM_CAP:
        sys.exit(
            f"huginn unique params {n_total:,} exceed XL cap {XL_PARAM_CAP:,}"
        )
    if huginn and spec["n_embd"] == 1280 and n_total > L_PARAM_CAP:
        sys.exit(
            f"huginn unique params {n_total:,} exceed L cap {L_PARAM_CAP:,}"
        )
    ff = getattr(model, "graph_node_ff", 0) or model.config.intermediate_size
    node_h = getattr(model, "graph_node_heads", None) or model.config.n_head
    node_kv = getattr(model, "graph_node_kv", None) or model.config.n_kv_head
    print(
        f"Start L{model.config.n_layer} d{model.config.n_embd} "
        f"h{node_h}/{node_kv} "
        f"ff{ff}: "
        f"{n_total:,} parameters ({n_blocks:,} non-embedding)"
        + (f"  loop={n_unique_blocks(model)} unique ×{args.loop_repeats} "
           f"edge={args.loop_edge} topo={args.loop_topo} "
           f"slots={len(loop_slots_of(model))} untie={args.loop_untie}"
           if looping else "")
        + (f"  graph={model.graph_nodes} nodes ×{model.graph_cycles} cycles "
           f"edge={model.graph_edge_kind}/{model.graph_edge_width} "
           f"node={getattr(model, 'graph_node_width', 'xl')} "
           f"share={model.graph_share} topo={model.graph_topo} "
           f"self={int(model.graph_self_loops)} mix={model.graph_mix} "
           f"inskip={int(getattr(model, 'graph_mix_in_skip', False))} "
           f"percyc={int(getattr(model, 'graph_mix_per_cycle', False))} "
           f"cycemb={int(getattr(model, 'graph_cycle_emb', None) is not None)} "
           f"cycfilm={int(getattr(model, 'graph_cycle_film', None) is not None)} "
           f"cyclora={getattr(model, 'graph_cycle_lora_kind', 'none')}/"
           f"r{int(getattr(model, 'graph_cycle_lora_rank', 0) or 0)}/"
           f"{getattr(model, 'graph_cycle_index', 'cway')} "
           f"slowq={int(getattr(model, 'graph_attnres_slow_q', False))} "
           f"sched={model.graph_sched} order={getattr(model, 'graph_order', 'fixed')} "
           f"grain={getattr(model, 'graph_walk_grain', 'batch')} "
           f"attn={getattr(model, 'graph_walk_attn', 'packed')} "
           + (
               f"npath={int(getattr(model, 'graph_npaths', 2))}/"
               f"p{int(getattr(model, 'graph_path_prefix', 2))}/"
               f"s{int(getattr(model, 'graph_path_suffix', 2))}/"
               f"{getattr(model, 'graph_path_catalog', 'rev')} "
               if getattr(model, "graph_order", "fixed") == "twopath"
               else ""
           )
           + f"gumbel={int(getattr(model, 'graph_ste_gumbel', True))} "
           f"bal={float(getattr(args, 'graph_path_balance', 0.0) or 0.0):g} "
           f"readout={model.graph_readout} "
           f"consist={args.graph_consist:g}/{args.graph_consist_sched} "
           f"pathconsist={float(getattr(args, 'graph_path_consist', 0.0) or 0.0):g} "
           f"thaw_e={args.graph_thaw_edges_frac:g} "
           f"thaw_n={args.graph_thaw_nodes_frac:g} "
           f"untie_e={args.graph_untie_edges_frac:g} "
           f"ensrev={int(getattr(model, 'graph_ensemble_reverse', False))} "
           f"node_ff={getattr(model, 'graph_node_ff', 0)} "
           f"node_h={getattr(model, 'graph_node_heads', 0)}/"
           f"{getattr(model, 'graph_node_kv', 0)} "
           f"edge_ff={getattr(model, 'graph_edge_ff', 0)} "
           f"lam_e={model.graph_lam_edge_init:g} lam_0={model.graph_lam_0_init:g} "
           f"mix_wd={args.graph_mix_wd:g} "
           f"ema={int(getattr(model, 'graph_edge_ema', False))} "
           f"decay={getattr(model, 'graph_ema_decay', 0.8):g} "
           f"lam_ema={getattr(model, 'graph_lam_ema_init', 0.0):g} "
           f"ckpt={int(model.graph_checkpoint)}"
           if graphing else "")
        + (f"  consist λ={args.consist:g} alt={args.consist_alt} "
           f"space={args.consist_space} kind={args.consist_kind} "
           f"temp={args.consist_temp:g} stograd={int(args.consist_stograd)} "
           f"every={args.consist_every} prefix_d={args.consist_prefix_depth} "
           f"frac={args.consist_frac:g}"
           if args.consist > 0 else "")
        + (f"  huginn=({model.huginn_prelude_n},{model.huginn_core_n},"
           f"{model.huginn_coda_n}) r={model.huginn_r} "
           f"core_ff={model.huginn_core_ff} inject={model.huginn_inject} "
           f"s0={model.huginn_s0} train_r={model.huginn_train_r} "
           f"bptt_k={model.huginn_bptt_k} "
           f"isoflop_c={model.huginn_isoflop_cycles} "
           f"flop/tok={huginn_forward_flops(model):,} "
           f"ckpt={int(model.huginn_checkpoint)}"
           if huginn else "")
    )
    if graphing and getattr(model, "graph_order", "") == "twopath":
        print(
            f"  twopath catalog={model._npath_catalog()} "
            f"kind={getattr(model, 'graph_path_catalog', 'rev')} "
            f"bias={float(getattr(model, 'graph_path_bias', 4.0)):g}",
            flush=True,
        )
    dt.broadcast_params(model)
    if graphing:
        args.compile = False
        print("graph loop: compile node/edge blocks (not the full GPT)")
    if huginn:
        args.compile = False
        print("huginn: compile unique blocks (not the full GPT)")
    compiled = wrap(model, args.compile)

    def _setup_opt(m, **kw):
        return setup_optimizer(
            m, lr_multiplier=args.lr, weight_decay=args.weight_decay,
            mix_wd=args.graph_mix_wd, rank=rank, world_size=world, **kw,
        )

    optimizer, lrs = _setup_opt(model)
    if graphing:
        model.layers = torch.nn.ModuleList(
            [torch.compile(b, dynamic=False) for b in model.layers]
        )
        if model.graph_edge_kind in ("mlp", "attn", "ffn"):
            model.graph_edges = torch.nn.ModuleList(
                [torch.compile(e, dynamic=False) for e in model.graph_edges]
            )
        rb = getattr(model, "graph_read_block", None)
        if rb is not None:
            model.graph_read_block = torch.compile(rb, dynamic=False)
    if huginn:
        model.layers = torch.nn.ModuleList(
            [torch.compile(b, dynamic=False) for b in model.layers]
        )
    teacher = None
    if args.distill_from:
        if not os.path.isfile(args.distill_from):
            sys.exit(f"--distill-from not found: {args.distill_from}")
        teacher = load_distill_teacher(args.distill_from, vocab_size, device)
        print(f"Distill teacher from {args.distill_from} kl={args.distill_kl:g}")

    bs = args.total_batch_size
    tokens_per_fwd = world * args.device_batch_size * MAX_SEQ_LEN
    assert bs % tokens_per_fwd == 0, (
        f"--total-batch-size ({bs}) must be a multiple of "
        f"world*device_batch_size*{MAX_SEQ_LEN} ({tokens_per_fwd})"
    )
    grad_accum = bs // tokens_per_fwd

    train_loader = DataLoader(
        train_path, args.device_batch_size, MAX_SEQ_LEN, rank, world,
        device=device, seed=args.seed,
    )
    x, y, _ = next(train_loader)
    tokens_per_epoch = train_loader.total_tokens
    steps_per_epoch = max(1, round(tokens_per_epoch / bs))
    grow_steps = max(1, round(args.epochs * tokens_per_epoch / bs))
    cosine_steps = max(1, round(args.cosine_epochs * steps_per_epoch))
    n_rungs = sum(1 for L in grow_ladder if L >= args.start_layers)
    if args.lr_schedule == "cosine_each":
        # One cosine phase per remaining rung, including XL.
        total_steps = n_rungs * cosine_steps
    elif args.lr_schedule == "cosine_full":
        total_steps = cosine_steps
    elif args.lr_schedule in ("wsd_xl", "wsd_xl_nowarm", "wsd_xl_plateau",
                              "thaw_wsd"):
        total_steps = grow_steps + cosine_steps
    else:
        total_steps = grow_steps
    if args.max_steps > 0:
        total_steps = min(total_steps, args.max_steps)
    if args.warmup_steps > 0:
        warmup_steps = args.warmup_steps
    elif args.lr_schedule != "constant":
        warmup_steps = max(1, int(cosine_steps * args.warmup_frac))
    else:
        warmup_steps = max(1, int(grow_steps * args.warmup_frac))
    thaw_plan, thaw_until, thaw_cursor, thaws = [], 0, 0, []
    thaw_born = {}
    if args.thaw != "none":
        thaw_horizon = grow_steps if args.lr_schedule == "thaw_wsd" else total_steps
        thaw_plan, thaw_until = plan_thaw(
            model, args.thaw, args.seed, thaw_horizon,
            args.thaw_until_frac, args.thaw_edge_layers,
            order=args.thaw_order,
            burst=args.thaw_burst,
            writes_only=args.thaw_writes_only,
        )
    untie_plan, untie_cursor, untyings = [], 0, []
    if looping and args.loop_untie != "none":
        if args.lr_schedule not in ("thaw_wsd", "cosine_full"):
            sys.exit("--loop-untie requires --lr-schedule thaw_wsd or cosine_full")
        if args.lr_schedule == "cosine_full":
            cosine_start = total_steps // 2
        else:
            cosine_start = grow_steps
        untie_plan = plan_loop_untie(
            args.loop_untie,
            grow_steps=grow_steps,
            steps_per_epoch=steps_per_epoch,
            n_unique=n_unique_blocks(model),
            repeats=args.loop_repeats,
            cosine_start=cosine_start,
            cosine_steps=cosine_steps,
        )
        untie_plan = [
            (min(int(s), total_steps - 1), op) for s, op in untie_plan
        ]
    eval_interval = max(1, args.eval_every_steps)
    if args.expand_every_epochs > 0:
        n_eval = max(
            1, round(args.expand_every_epochs * steps_per_epoch / eval_interval),
        )
        args.expand_every_steps = n_eval * eval_interval
    if args.force_after_epochs > 0:
        args.force_after_evals = max(
            1, round(args.force_after_epochs * steps_per_epoch / eval_interval),
        )
    val_eval_steps = DataLoader(
        val_path, args.device_batch_size, MAX_SEQ_LEN, rank, world,
        device=device, seed=0,
    ).num_steps
    train_eval_steps = DataLoader(
        train_path, args.device_batch_size, MAX_SEQ_LEN, rank, world,
        device=device, seed=0,
    ).num_steps
    curve_val_steps = min(val_eval_steps, max(1, args.curve_batches // world))
    curve_train_steps = min(train_eval_steps, max(1, args.curve_batches // world))

    trigger = build_trigger(
        args.trigger,
        every_steps=args.expand_every_steps,
        patience=args.trigger_patience,
        delta=args.trigger_delta,
        abs_floor=args.train_floor,
        min_open=args.gap_min_open,
        gap_floor=args.gap_floor,
    )

    def val_loader():
        return DataLoader(
            val_path, args.device_batch_size, MAX_SEQ_LEN, rank, world,
            device=device, seed=0,
        )

    def train_eval_loader():
        return DataLoader(
            train_path, args.device_batch_size, MAX_SEQ_LEN, rank, world,
            device=device, seed=0,
        )

    last_path_frac = [None]
    last_path_train = [None]

    def curve_eval():
        compiled.eval()
        train_fn = getattr(model, "path_train_frac", None)
        last_path_train[0] = train_fn() if callable(train_fn) else None
        reset_tr = getattr(model, "reset_path_train_counts", None)
        if callable(reset_tr):
            reset_tr()
        reset = getattr(model, "reset_path_eval_counts", None)
        if callable(reset):
            reset()
        with autocast_ctx:
            _, vloss = evaluate(compiled, val_loader(), curve_val_steps, token_bytes)
            frac_fn = getattr(model, "path_eval_frac", None)
            last_path_frac[0] = frac_fn() if callable(frac_fn) else None
            _, tloss = evaluate(compiled, train_eval_loader(), curve_train_steps, token_bytes)
        compiled.train()
        return tloss, vloss

    def path_tag():
        bits = []
        frac = last_path_frac[0]
        if frac:
            bits.append("path=" + ",".join(f"{x:.2f}" for x in frac))
        tr = last_path_train[0]
        if tr:
            bits.append("train_path=" + ",".join(f"{x:.2f}" for x in tr))
        return (" " + " ".join(bits)) if bits else ""

    def full_val_eval():
        compiled.eval()
        with autocast_ctx:
            bpb, vloss = evaluate(
                compiled, val_loader(), val_eval_steps, token_bytes,
            )
        compiled.train()
        return bpb, vloss

    print(
        f"\n  epochs={args.epochs:g}  tokens/epoch={tokens_per_epoch:,}  bs={bs}  "
        f"grad_accum={grad_accum}x{world}x{args.device_batch_size}  total_steps={total_steps}  "
        f"({steps_per_epoch} steps/epoch)  eval every {eval_interval} steps "
        f"(curve {curve_train_steps} train / {curve_val_steps} val; "
        f"full val {val_eval_steps})\n"
        f"  wd={args.weight_decay:g}  mix_wd={args.graph_mix_wd:g}  lr_mult={args.lr:g}  "
        f"matrix_lr={lrs['matrix_lr']:g} embed_lr={lrs['embedding_lr']:g} "
        f"unembed_lr={lrs['unembedding_lr']:g}  "
        f"seed={args.seed}  trigger={trigger.name}  start_L={args.start_layers}  "
        f"ladder={','.join(str(L) for L in grow_ladder)}  "
        f"early_stop={args.early_stop_patience} after XL  "
        f"force_after={args.force_after_evals} evals  "
        f"expand_every={args.expand_every_steps} steps  "
        f"lr_schedule={args.lr_schedule}  warmup={warmup_steps} steps  "
        f"cosine={args.cosine_epochs:g}ep/{cosine_steps} steps  "
        f"eta_min={args.cosine_eta_min:g}  "
        f"split_old_lrm="
        f"{'off' if args.split_old_lrm is None else f'{args.split_old_lrm:g}'}  "
        f"split_old_xl={int(bool(args.split_old_include_xl))}  "
        f"full_val_stop={args.full_val_stop_patience} ep"
        + (f"  thaw={args.thaw} order={args.thaw_order} "
           f"units={len(thaw_plan)} until={thaw_until} "
           f"live0={live_nparams(model):,}/{n_total:,}"
           f" ident={int(not args.thaw_no_identity)}"
           f" keep_opt={int(args.thaw_keep_opt)}"
           f" copy_nbr={int(args.thaw_copy_neighbor)}"
           f" burst={int(args.thaw_burst)}"
           f" twarm={args.thaw_warmup_steps}"
           f" writes={int(args.thaw_writes_only)}"
           if args.thaw != "none" else "")
        + (f"  loop={n_unique_blocks(model)}×{args.loop_repeats} "
           f"edge={args.loop_edge} topo={args.loop_topo} "
           f"untie={args.loop_untie} events={len(untie_plan)}"
           f" tied_lrm="
           f"{'off' if args.loop_tied_lrm is None else f'{args.loop_tied_lrm:g}'}"
           f" keep_opt={int(args.loop_keep_opt)}"
           f" clone_noise={args.loop_clone_noise:g}"
           f" couple={args.loop_couple:g}"
           f" consist={args.loop_consist:g}"
           f" drop_share={args.loop_drop_share:g}"
           f" apps={len(loop_slots_of(model))}"
           f" lora_rank={args.loop_lora_rank}"
           if looping else "")
        + (f"  gap_floor={args.gap_floor:g} gap_min_open={args.gap_min_open:g}"
           if args.trigger == "gap_widen" else "")
        + "\n"
    )

    compiled.train()
    trajectory = []
    expansions = []
    smooth = 0.0
    t_train = time.time()
    last_expand_step = 0
    evals_at_size = 0
    evals_since_expand = 10**9
    best_xl_val = None
    best_xl_step = None
    best_xl_state = None
    xl_stall = 0
    best_full_val = None
    best_full_step = None
    best_full_state = None
    full_stall = 0
    full_val_log = []
    stopped = False
    stop_reason = "horizon"
    sched_step = 0
    cosine_active = False
    lrm = 1.0
    n_total, n_blocks = model.num_params()

    def snapshot_shape():
        return {
            "n_layer": model.config.n_layer,
            "n_embd": model.config.n_embd,
            "n_head": model.config.n_head,
            "n_kv_head": model.config.n_kv_head,
            "intermediate_size": (
                int(getattr(model, "graph_node_ff", 0) or 0)
                or model.config.intermediate_size
            ),
            "params": n_total,
            "params_blocks": n_blocks,
            "params_live": live_nparams(model),
            "n_unique": n_unique_blocks(model),
            "loop_slots": loop_slots_of(model),
            "size_tag": getattr(args, "size_tag", "") or "",
            "graph_nodes": int(getattr(model, "graph_nodes", 0) or 0),
            "graph_cycles": int(getattr(model, "graph_cycles", 0) or 0),
            "graph_edge": getattr(model, "graph_edge_kind", "") or "",
            "graph_mix": getattr(model, "graph_mix", "") or "",
            "graph_mix_in_skip": bool(
                getattr(model, "graph_mix_in_skip", False)
            ),
            "graph_mix_per_cycle": bool(
                getattr(model, "graph_mix_per_cycle", False)
            ),
            "graph_cycle_emb": bool(
                getattr(model, "graph_cycle_emb", None) is not None
            ),
            "graph_cycle_emb_nodes": bool(
                getattr(model, "graph_cycle_emb", None) is not None
                and int(getattr(model, "graph_cycle_emb").dim()) == 3
            ),
            "graph_cycle_index": getattr(model, "graph_cycle_index", "cway")
            or "cway",
            "graph_cycle_film": bool(
                getattr(model, "graph_cycle_film", None) is not None
            ),
            "graph_cycle_lora": getattr(model, "graph_cycle_lora_kind", "none")
            or "none",
            "graph_cycle_lora_rank": int(
                getattr(model, "graph_cycle_lora_rank", 0) or 0
            ),
            "graph_cycle_lora_share_a": bool(
                getattr(model, "graph_cycle_lora_share_a", False)
            ),
            "graph_attnres_slow_q": bool(
                getattr(model, "graph_attnres_slow_q", False)
            ),
            "graph_share": getattr(model, "graph_share", "") or "",
            "graph_edge_width": getattr(model, "graph_edge_width", "") or "",
            "graph_node_width": getattr(model, "graph_node_width", "xl") or "xl",
            "graph_topo": getattr(model, "graph_topo", "") or "",
            "graph_self_loops": bool(getattr(model, "graph_self_loops", True)),
            "graph_sched": getattr(model, "graph_sched", "async") or "async",
            "graph_order": getattr(model, "graph_order", "fixed") or "fixed",
            "graph_walk_grain": getattr(model, "graph_walk_grain", "batch")
            or "batch",
            "graph_walk_attn": getattr(model, "graph_walk_attn", "packed")
            or "packed",
            "graph_npaths": int(getattr(model, "graph_npaths", 0) or 0),
            "graph_path_prefix": int(getattr(model, "graph_path_prefix", 0) or 0),
            "graph_path_suffix": int(getattr(model, "graph_path_suffix", 0) or 0),
            "graph_path_eval": last_path_frac[0],
            "graph_path_train": last_path_train[0],
            "graph_path_catalog": getattr(model, "graph_path_catalog", "rev")
            or "rev",
            "graph_path_balance": float(
                getattr(args, "graph_path_balance", 0.0) or 0.0
            ),
            "graph_path_consist": float(
                getattr(args, "graph_path_consist", 0.0) or 0.0
            ),
            "graph_ste_gumbel": bool(getattr(model, "graph_ste_gumbel", True)),
            "graph_readout": getattr(model, "graph_readout", "last") or "last",
            "graph_ensemble_reverse": bool(
                getattr(model, "graph_ensemble_reverse", False)
            ),
            "graph_consist": float(getattr(args, "graph_consist", 0.0) or 0.0),
            "graph_consist_sched": getattr(args, "graph_consist_sched", "reverse")
            or "reverse",
            "consist": float(getattr(args, "consist", 0.0) or 0.0),
            "consist_alt": getattr(args, "consist_alt", "reverse") or "reverse",
            "consist_space": getattr(args, "consist_space", "logit") or "logit",
            "consist_kind": getattr(args, "consist_kind", "mse") or "mse",
            "consist_temp": float(getattr(args, "consist_temp", 1.0) or 1.0),
            "consist_stograd": bool(getattr(args, "consist_stograd", False)),
            "consist_every": int(getattr(args, "consist_every", 1) or 1),
            "consist_prefix_depth": int(getattr(args, "consist_prefix_depth", 0) or 0),
            "consist_frac": float(getattr(args, "consist_frac", 1.0) or 1.0),
            "graph_thaw_edges_frac": float(
                getattr(args, "graph_thaw_edges_frac", 0.0) or 0.0
            ),
            "graph_thaw_nodes_frac": float(
                getattr(args, "graph_thaw_nodes_frac", 0.0) or 0.0
            ),
            "graph_untie_edges_frac": float(
                getattr(args, "graph_untie_edges_frac", 0.0) or 0.0
            ),
            "graph_node_ff": int(getattr(model, "graph_node_ff", 0) or 0),
            "graph_node_heads": int(
                getattr(model, "graph_node_heads", 0) or 0
            ),
            "graph_node_kv": int(getattr(model, "graph_node_kv", 0) or 0),
            "graph_node_head_dim": int(
                getattr(model, "graph_node_head_dim", 0) or 0
            ),
            "graph_edge_ff": int(getattr(model, "graph_edge_ff", 0) or 0),
            "graph_lam_edge_init": float(
                getattr(model, "graph_lam_edge_init", 0.0) or 0.0
            ),
            "graph_lam_ema_init": float(
                getattr(model, "graph_lam_ema_init", 0.0) or 0.0
            ),
            "graph_edge_ema": bool(getattr(model, "graph_edge_ema", False)),
            "graph_ema_decay": float(
                getattr(model, "graph_ema_decay", 0.8) or 0.0
            ),
            "graph_lam_0_init": float(
                getattr(model, "graph_lam_0_init", 0.1) or 0.0
            ),
            "n_graph_edges": (
                len(model.graph_edges) if getattr(model, "graph_edges", None) is not None
                else 0
            ),
            "huginn_prelude": int(getattr(model, "huginn_prelude_n", 0) or 0),
            "huginn_core": int(getattr(model, "huginn_core_n", 0) or 0),
            "huginn_coda": int(getattr(model, "huginn_coda_n", 0) or 0),
            "huginn_r": int(getattr(model, "huginn_r", 0) or 0),
            "huginn_core_ff": int(getattr(model, "huginn_core_ff", 0) or 0),
            "huginn_inject": getattr(model, "huginn_inject", "") or "",
            "huginn_s0": getattr(model, "huginn_s0", "") or "",
            "huginn_train_r": getattr(model, "huginn_train_r", "") or "",
            "huginn_bptt_k": int(getattr(model, "huginn_bptt_k", 0) or 0),
            "huginn_isoflop_cycles": int(
                getattr(model, "huginn_isoflop_cycles", 0) or 0
            ),
            "huginn_flops": (
                huginn_forward_flops(model) if is_huginn(model) else 0
            ),
        }

    def do_expand(step, reason, rec):
        nonlocal model, compiled, optimizer, lrs, n_total, n_blocks
        nonlocal last_expand_step, evals_at_size, evals_since_expand, x, y
        nonlocal sched_step
        nxt = next_rung_layer(model.config.n_layer, grow_ladder)
        if nxt is None:
            return None
        before = snapshot_shape()
        probe = x[:1].contiguous()
        compiled.eval()
        with torch.no_grad():
            old_logits = compiled(probe).float().cpu()
        compiled.train()

        new_model = expand_gpt(model, nxt)
        new_model.eval()
        with torch.no_grad():
            new_logits = new_model(probe).float().cpu()
        max_diff = (old_logits - new_logits).abs().max().item()
        del old_logits, new_logits
        model = new_model
        n_total, n_blocks = model.num_params()
        old_ids = None
        if split_old_at(args, nxt):
            place = layer_placement(before["n_layer"], nxt)
            old_ids = copied_param_ids(model, place)
        optimizer, lrs = _setup_opt(model, old_param_ids=old_ids)
        dynamo.reset()
        compiled = wrap(model, args.compile)
        dt.broadcast_params(model)
        torch.cuda.empty_cache()
        last_expand_step = step
        evals_at_size = 0
        evals_since_expand = 0
        if args.lr_schedule != "cosine_full":
            sched_step = 0
        trigger.reset(rec)
        after = snapshot_shape()
        event = {
            "step": step,
            "epoch": round(step / steps_per_epoch, 3),
            "reason": reason,
            "max_logit_diff": max_diff,
            "before": before,
            "after": after,
        }
        expansions.append(event)
        print(
            f"  [expand] step {step} L{before['n_layer']}→{after['n_layer']} "
            f"d{before['n_embd']}→{after['n_embd']}  "
            f"|Δlogit|={max_diff:.3e}  ({reason})"
            + (f"  split_old={len(old_ids)} tensors @ lrm={args.split_old_lrm:g}"
               if old_ids else ""),
            flush=True,
        )
        return event

    def do_thaw(step):
        nonlocal optimizer, compiled, thaw_cursor
        due_units = []
        while thaw_cursor < len(thaw_plan):
            sched, unit = thaw_plan[thaw_cursor]
            if sched > step and step < thaw_until:
                break
            due_units.append((sched, unit))
            thaw_cursor += 1
        if not due_units:
            return
        # Copy every due layer first. Burst + copy-neighbor must not copy from
        # a sibling that just became live in this same step.
        copies = []
        if args.thaw_copy_neighbor:
            for _sched, unit in due_units:
                src = copy_identity_from_neighbor(model, unit)
                if src is not None:
                    copies.append((unit[0], src))
        due = []
        for sched, unit in due_units:
            was_frozen = [p for p in unit[1] if not p.requires_grad]
            n = thaw_unit(unit)
            for p in was_frozen:
                thaw_born[id(p)] = step
            due.append((unit[0], n, sched))
        kept = None
        if args.thaw_keep_opt:
            kept = collect_optimizer_state(optimizer)
        optimizer, _lrs = _setup_opt(model)
        n_kept = 0
        if kept is not None:
            n_kept = restore_optimizer_state(optimizer, *kept)
        dynamo.reset()
        compiled = wrap(model, args.compile)
        dt.broadcast_params(model)
        torch.cuda.empty_cache()
        live = live_nparams(model)
        names = ",".join(name for name, _, _ in due)
        n_new = sum(n for _, n, _ in due)
        event = {
            "step": step,
            "epoch": round(step / steps_per_epoch, 3),
            "units": [name for name, _, _ in due],
            "n_new": n_new,
            "params_live": live,
            "params": n_total,
        }
        if copies:
            event["copy_from"] = {name: src for name, src in copies}
        thaws.append(event)
        print(
            f"  [thaw] step {step} +{len(due)} {args.thaw} "
            f"live={live:,}/{n_total:,} (+{n_new:,})  {names}"
            + (f"  keep_opt={n_kept}" if args.thaw_keep_opt else "")
            + (f"  copy_from={copies}" if copies else ""),
            flush=True,
        )

    def do_untie(step):
        nonlocal model, compiled, optimizer, lrs, n_total, n_blocks
        nonlocal untie_cursor
        due = []
        while untie_cursor < len(untie_plan):
            sched, op = untie_plan[untie_cursor]
            if sched > step:
                break
            due.append(op)
            untie_cursor += 1
        if not due:
            return
        probe = x[:1].contiguous()
        compiled.eval()
        with torch.no_grad():
            old_logits = compiled(probe).float().cpu()
        compiled.train()
        before = snapshot_shape()
        kept = None
        if args.loop_keep_opt:
            kept = collect_optimizer_state(optimizer)
        events = apply_ops(
            model, due, noise=args.loop_clone_noise, lora_rank=args.loop_lora_rank,
        )
        n_total, n_blocks = model.num_params()
        if not events:
            return
        if args.loop_couple > 0 or args.loop_drop_share > 0:
            pairs = list(getattr(model, "loop_couple_pairs", []))
            alias = dict(getattr(model, "loop_alias", {}) or {})
            for ev in events:
                if ev.get("kind") == "retie":
                    continue
                if "src" in ev and "dst" in ev:
                    pairs.append((int(ev["src"]), int(ev["dst"])))
                    alias[int(ev["dst"])] = int(ev["src"])
            if any(ev.get("kind") == "retie" for ev in events):
                pairs, alias = [], {}
                model.loop_drop_p = 0.0
            model.loop_couple_pairs = pairs
            model.loop_alias = alias
            if args.loop_drop_share > 0 and alias:
                model.loop_drop_p = float(args.loop_drop_share)
        model.eval()
        with torch.no_grad():
            new_logits = model(probe).float().cpu()
        max_diff = (old_logits - new_logits).abs().max().item()
        del old_logits, new_logits
        model.train()
        n_kept = 0
        if kept is not None:
            copy_optimizer_state_to_clones(model, events, kept[0], kept[1])
        optimizer, lrs = _setup_opt(model)
        if kept is not None:
            n_kept = restore_optimizer_state(optimizer, *kept)
        dynamo.reset()
        compiled = wrap(model, args.compile)
        dt.broadcast_params(model)
        torch.cuda.empty_cache()
        after = snapshot_shape()
        event = {
            "step": step,
            "epoch": round(step / steps_per_epoch, 3),
            "ops": [op if isinstance(op, str) else list(op) for op in due],
            "clones": events,
            "max_logit_diff": max_diff,
            "before": before,
            "after": after,
        }
        if args.loop_keep_opt:
            event["keep_opt"] = n_kept
        untyings.append(event)
        print(
            f"  [untie] step {step} +{len(events)} clones  "
            f"unique {before['n_unique']}→{after['n_unique']}  "
            f"|Δlogit|={max_diff:.3e}  params={after['params']:,}"
            + (f"  keep_opt={n_kept}" if args.loop_keep_opt else ""),
            flush=True,
        )

    graph_thaw_e_done = args.graph_thaw_edges_frac <= 0
    graph_thaw_n_done = args.graph_thaw_nodes_frac <= 0
    graph_untie_e_done = args.graph_untie_edges_frac <= 0

    def _graph_frac_step(frac):
        s = int(round(float(frac) * total_steps))
        return min(max(s, 0), total_steps - 1)

    def do_graph_curriculum(step):
        nonlocal optimizer, lrs, n_total, n_blocks
        nonlocal graph_thaw_e_done, graph_thaw_n_done, graph_untie_e_done
        rebuilt = False
        if not graph_thaw_e_done and step >= _graph_frac_step(args.graph_thaw_edges_frac):
            n = thaw_graph_edges(model)
            graph_thaw_e_done = True
            rebuilt = True
            print(f"  [graph-thaw-edges] step {step} +{n:,} params", flush=True)
        if not graph_thaw_n_done and step >= _graph_frac_step(args.graph_thaw_nodes_frac):
            n = thaw_graph_nodes_from(model, start=2)
            graph_thaw_n_done = True
            rebuilt = True
            print(f"  [graph-thaw-nodes] step {step} +{n:,} params", flush=True)
        if not graph_untie_e_done and step >= _graph_frac_step(args.graph_untie_edges_frac):
            model.eval()
            probe = x[:1].contiguous()
            with torch.no_grad():
                old_logits = model(probe).float().cpu()
            n_u = untie_shared_graph_edges(model)
            def _compile_new(mod):
                return mod if hasattr(mod, "_orig_mod") else torch.compile(
                    mod, dynamic=False,
                )
            model.layers = torch.nn.ModuleList(
                [_compile_new(b) for b in model.layers]
            )
            if model.graph_edge_kind in ("mlp", "attn", "ffn"):
                model.graph_edges = torch.nn.ModuleList(
                    [_compile_new(e) for e in model.graph_edges]
                )
            with torch.no_grad():
                new_logits = model(probe).float().cpu()
            max_diff = (old_logits - new_logits).abs().max().item()
            del old_logits, new_logits
            model.train()
            n_total, n_blocks = model.num_params()
            graph_untie_e_done = True
            rebuilt = True
            print(
                f"  [graph-untie] step {step} nodes={len(model.layers)} "
                f"edges={n_u} |Δlogit|={max_diff:.3e} params={n_total:,}",
                flush=True,
            )
        if rebuilt:
            optimizer, lrs = _setup_opt(model)
            dynamo.reset()
            torch.cuda.empty_cache()
            dt.broadcast_params(model)

    for step in range(total_steps):
        if graphing:
            do_graph_curriculum(step)
        if thaw_plan:
            do_thaw(step)
        if untie_plan:
            do_untie(step)
        batches = []
        for _ in range(grad_accum):
            batches.append((x, y))
            x, y, _ = next(train_loader)
        last = None
        need_logits = (
            args.loop_consist > 0
            or args.graph_consist > 0
            or args.graph_path_consist > 0
            or args.consist > 0
            or (teacher is not None and args.distill_kl > 0)
        )
        do_consist = (
            args.consist > 0
            and (step % max(1, args.consist_every) == 0)
        )
        for xb, yb in batches:
            with autocast_ctx:
                if do_consist:
                    need_h = (
                        args.consist_alt in ("prefix", "rev_prefix", "last")
                        or args.consist_space == "hidden"
                        or args.consist_kind == "cosine"
                    )
                    if need_h:
                        logits, hidden, prefix = model.sequential_decode(
                            xb, prefix_after=args.consist_prefix_depth or None,
                        )
                    else:
                        logits = compiled(xb)
                        hidden, prefix = None, None
                    loss = F.cross_entropy(
                        logits.view(-1, logits.size(-1)),
                        yb.view(-1),
                        ignore_index=-1,
                    )
                    loss = loss + consist_extra(
                        model, xb, logits, hidden, prefix,
                        alt=args.consist_alt,
                        space=args.consist_space,
                        stograd=args.consist_stograd,
                        weight=args.consist,
                        kind=args.consist_kind,
                        temp=args.consist_temp,
                        frac=args.consist_frac,
                    )
                elif need_logits:
                    logits = compiled(xb)
                    loss = F.cross_entropy(
                        logits.view(-1, logits.size(-1)),
                        yb.view(-1),
                        ignore_index=-1,
                    )
                    if args.loop_consist > 0:
                        saved_slots = list(model.loop_slots)
                        model.loop_slots = alternate_slots(saved_slots)
                        logits_b = model(xb)
                        model.loop_slots = saved_slots
                        loss = loss + args.loop_consist * F.mse_loss(logits, logits_b)
                    if args.graph_consist > 0:
                        saved_sched = model.graph_sched
                        try:
                            model.graph_sched = args.graph_consist_sched
                            logits_b = model(xb)
                        finally:
                            model.graph_sched = saved_sched
                        loss = loss + args.graph_consist * F.mse_loss(
                            logits, logits_b
                        )
                    if args.graph_path_consist > 0:
                        saved_force = getattr(model, "graph_path_force", None)
                        try:
                            model.graph_path_force = 1
                            logits_b = model(xb)
                        finally:
                            model.graph_path_force = saved_force
                        loss = loss + args.graph_path_consist * F.mse_loss(
                            logits, logits_b
                        )
                    if teacher is not None and args.distill_kl > 0:
                        with torch.no_grad():
                            t_logits = teacher(xb)
                        s = F.log_softmax(logits, dim=-1)
                        t = F.softmax(t_logits, dim=-1)
                        loss = loss + args.distill_kl * F.kl_div(
                            s, t, reduction="batchmean",
                        )
                else:
                    loss = compiled(xb, yb)
                bal_w = float(getattr(args, "graph_path_balance", 0.0) or 0.0)
                if bal_w > 0:
                    bal = getattr(model, "_path_balance_loss", None)
                    if bal is not None:
                        loss = loss + bal_w * bal
                if args.loop_couple > 0:
                    pairs = getattr(model, "loop_couple_pairs", None)
                    if pairs:
                        loss = loss + args.loop_couple * lrm * couple_loss(model, pairs)
            (loss / (grad_accum * world)).backward()
            last = loss.detach()
        if graphing:
            for p in model.parameters():
                if p.requires_grad and p.grad is None:
                    p.grad = torch.zeros_like(p)
        dt.sync_grads(model)
        if last is not None:
            last = dt.avg_tensor(last)
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=args.grad_clip)
        if args.thaw_warmup_steps > 0:
            apply_thaw_warmup_grads(
                model.parameters(), thaw_born, step, args.thaw_warmup_steps,
            )
        if args.loop_tied_lrm is not None:
            apply_tied_lr_grads(model, args.loop_tied_lrm)
        lrm = schedule_lrm(
            args.lr_schedule, sched_step,
            is_xl_now=is_xl(model.config.n_layer),
            cosine_active=cosine_active,
            warmup_steps=warmup_steps,
            cosine_steps=cosine_steps,
            global_step=step,
            eta_min=args.cosine_eta_min,
            stable_steps=grow_steps if args.lr_schedule == "thaw_wsd" else 0,
        )
        lrm_old = lrm
        has_old = any(g.get("lrm_role") == "old" for g in optimizer.param_groups)
        if has_old:
            lrm_old = args.split_old_lrm
        for g in optimizer.param_groups:
            role = g.get("lrm_role", "new")
            g["lr"] = g["initial_lr"] * (lrm_old if role == "old" else lrm)
        optimizer.step()
        compiled.zero_grad(set_to_none=True)
        smooth = 0.9 * smooth + 0.1 * last.item()
        deb = smooth / (1 - 0.9 ** (step + 1))
        sched_step += 1

        if args.lr_schedule == "cosine_full":
            cosine_clock = step + 1
        elif args.lr_schedule == "thaw_wsd":
            cosine_clock = max(0, step + 1 - grow_steps)
        else:
            cosine_clock = sched_step
        cosine_done = (
            terminal_cosine(
                args.lr_schedule,
                is_xl_now=is_xl(model.config.n_layer),
                cosine_active=cosine_active,
            )
            and cosine_clock >= cosine_steps
        )
        if cosine_done:
            stopped = True
            stop_reason = (
                f"cosine done ({args.cosine_epochs:g} ep, {cosine_steps} steps, "
                f"lrm={lrm:.4f})"
            )

        if step % args.log_every == 0 or step == total_steps - 1 or cosine_done:
            print(
                f"  step {step:5d}/{total_steps} L{model.config.n_layer} "
                f"loss={deb:.4f} lrm={lrm:.3f}"
                + (f" lrm_old={lrm_old:.3f}" if has_old else "")
                + f" {(time.time() - t_train) / 60:.1f}min",
                flush=True,
            )

        at_eval = (step + 1) % eval_interval == 0
        at_end = step == total_steps - 1 or cosine_done
        at_epoch = (step + 1) % steps_per_epoch == 0
        if not (at_eval or at_end or at_epoch):
            continue

        if at_eval or at_end:
            tloss, vloss = curve_eval()
            rec = {
                "step": step + 1,
                "epoch": round((step + 1) / steps_per_epoch, 3),
                "train_loss": tloss,
                "val_loss": vloss,
                "gap": vloss - tloss,
                "lrm": lrm,
                "lrm_old": lrm_old,
                "sched_step": sched_step,
                **snapshot_shape(),
            }
            trajectory.append(rec)
            print(
                f"  [eval] step {step + 1:5d} epoch {rec['epoch']:6.2f} "
                f"L{rec['n_layer']:2d} train={tloss:.4f} val={vloss:.4f} "
                f"gap={vloss - tloss:.4f} lrm={lrm:.3f}"
                + (f" lrm_old={lrm_old:.3f}" if has_old else "")
                + path_tag(),
                flush=True,
            )

            evals_at_size += 1
            evals_since_expand += 1
            if args.lr_schedule in ("constant", "wsd_xl_nowarm", "cosine_full",
                                    "thaw_wsd"):
                warmed = (step + 1) >= warmup_steps
            else:
                warmed = sched_step >= warmup_steps
            can_expand = (
                not graphing
                and not bool(getattr(args, "size_tag", "") or "")
                and warmed
                and not is_xl(model.config.n_layer)
                and evals_since_expand >= args.cooldown_evals
            )
            fire, why = False, ""
            if can_expand:
                fire, why = trigger.observe({
                    "step": step + 1,
                    "val": vloss,
                    "train": tloss,
                    "gap": vloss - tloss,
                })
            if can_expand and args.force_after_evals > 0 and evals_at_size >= args.force_after_evals:
                fire, why = True, f"force after {evals_at_size} evals at L{model.config.n_layer}"
            if can_expand and fire:
                event = do_expand(step + 1, why, {
                    "step": step + 1, "val": vloss, "train": tloss, "gap": vloss - tloss,
                })
                if event is not None:
                    rec["expanded"] = True
                    rec["expand_reason"] = why
                    rec["max_logit_diff"] = event["max_logit_diff"]
                    rec.update({f"after_{k}": v for k, v in event["after"].items()})
                    tloss, vloss = curve_eval()
                    rec["val_loss_after"] = vloss
                    rec["train_loss_after"] = tloss
                    print(
                        f"  [eval-after] train={tloss:.4f} val={vloss:.4f} "
                        f"Δval={vloss - rec['val_loss']:+.4f}",
                        flush=True,
                    )
                    rec["val_loss"] = vloss
                    rec["train_loss"] = tloss
                    rec["gap"] = vloss - tloss

            if is_xl(model.config.n_layer) and args.early_stop_patience > 0:
                improved = (
                    best_xl_val is None
                    or vloss < best_xl_val - args.early_stop_delta
                )
                if improved:
                    best_xl_val = vloss
                    best_xl_step = step + 1
                    best_xl_state = cpu_state(model)
                    xl_stall = 0
                elif not cosine_active:
                    xl_stall += 1
                rec["xl_stall"] = xl_stall
                rec["best_xl_val"] = best_xl_val
                if (
                    args.lr_schedule == "wsd_xl_plateau"
                    and not cosine_active
                    and xl_stall >= args.early_stop_patience
                ):
                    if best_xl_state is not None:
                        model.load_state_dict(best_xl_state)
                    cosine_active = True
                    sched_step = 0
                    rec["cosine_start"] = True
                    print(
                        f"  [cosine] val plateau (best {best_xl_val:.4f} at step "
                        f"{best_xl_step}, stall {xl_stall}); restore-best and "
                        f"{args.cosine_epochs:g}-ep cosine to 0",
                        flush=True,
                    )
                elif (
                    (args.full_val_stop_patience <= 0
                     or args.skip_full_val_until_end)
                    and args.lr_schedule == "constant"
                    and xl_stall >= args.early_stop_patience
                ):
                    stopped = True
                    stop_reason = (
                        f"xl val min (best {best_xl_val:.4f} at step {best_xl_step}, "
                        f"stall {xl_stall})"
                    )
                    print(f"  [early-stop] {stop_reason}", flush=True)
                    break

        if (
            at_epoch
            and is_xl(model.config.n_layer)
            and not args.skip_full_val_until_end
            and (args.full_val_stop_patience > 0 or args.log_full_val)
        ):
            fv_bpb, fv = full_val_eval()
            improved = (
                best_full_val is None
                or fv < best_full_val - args.full_val_stop_delta
            )
            if improved:
                best_full_val = fv
                best_full_step = step + 1
                best_full_state = cpu_state(model)
                full_stall = 0
            else:
                full_stall += 1
            entry = {
                "step": step + 1,
                "epoch": round((step + 1) / steps_per_epoch, 3),
                "full_val": fv,
                "full_val_bpb": fv_bpb,
                "best_full_val": best_full_val,
                "full_stall": full_stall,
                "lrm": lrm,
            }
            full_val_log.append(entry)
            print(
                f"  [full-val] step {step + 1:5d} epoch {entry['epoch']:6.2f} "
                f"val={fv:.4f} best={best_full_val:.4f} stall={full_stall}/"
                f"{args.full_val_stop_patience} lrm={lrm:.3f}",
                flush=True,
            )
            if trajectory and trajectory[-1].get("step") == step + 1:
                trajectory[-1]["full_val"] = fv
                trajectory[-1]["full_stall"] = full_stall
            if (
                args.full_val_stop_patience > 0
                and full_stall >= args.full_val_stop_patience
            ):
                stopped = True
                stop_reason = (
                    f"xl full val min (best {best_full_val:.4f} at step "
                    f"{best_full_step}, stall {full_stall} ep)"
                )
                print(f"  [early-stop] {stop_reason}", flush=True)
                break

        if cosine_done:
            print(f"  [stop] {stop_reason}", flush=True)
            break
        if at_end:
            break

    if best_full_state is not None:
        model.load_state_dict(best_full_state)
    elif best_xl_state is not None and (
        args.lr_schedule == "constant"
        or (args.lr_schedule == "wsd_xl_plateau" and not cosine_active)
    ):
        model.load_state_dict(best_xl_state)

    final_val_steps = curve_val_steps if args.skip_full_val_until_end else val_eval_steps
    compiled.eval()
    with autocast_ctx:
        val_bpb, val_loss = evaluate(compiled, val_loader(), final_val_steps, token_bytes)
        train_bpb, train_loss = evaluate(
            compiled, train_eval_loader(),
            curve_train_steps, token_bytes,
        )
    compiled.train()

    final = {
        "train_bpb": train_bpb,
        "train_loss": train_loss,
        "val_bpb": val_bpb,
        "val_loss": val_loss,
        "gap": val_loss - train_loss,
        "stop_reason": stop_reason,
        "stopped_early": stopped,
        "best_xl_val": best_xl_val,
        "best_xl_step": best_xl_step,
        "best_full_val": best_full_val,
        "best_full_step": best_full_step,
        "n_expands": len(expansions),
        "n_thaws": len(thaws),
        "n_unties": len(untyings),
        **snapshot_shape(),
    }
    print(
        f"  ===== Final | train {train_loss:.4f} | val {val_loss:.4f} | gap "
        f"{val_loss - train_loss:.4f} | val bpb {val_bpb:.4f} | "
        f"{stop_reason} =====",
        flush=True,
    )

    train_secs = time.time() - t_train
    curve_vals = [t["val_loss"] for t in trajectory]
    best_curve = min(curve_vals) if curve_vals else val_loss
    print(
        f"\nbest_curve_val={best_curve:.4f}  "
        f"best_full_val="
        f"{best_full_val if best_full_val is not None else float('nan'):.4f}  "
        f"final_full_val={val_loss:.4f}  "
        f"expands={len(expansions)}  train {train_secs / 60:.1f} min"
    )

    if args.save_path and dt.is_main():
        os.makedirs(os.path.dirname(os.path.abspath(args.save_path)) or ".", exist_ok=True)
        torch.save(
            {
                "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                "config": vars(model.config),
                "args": vars(args),
                **final,
            },
            args.save_path,
        )
        print(f"Saved {args.save_path}")
    if args.save_result and dt.is_main():
        os.makedirs(os.path.dirname(os.path.abspath(args.save_result)) or ".", exist_ok=True)
        with open(args.save_result, "w") as f:
            json.dump({
                **final,
                "best_curve_val": best_curve,
                "trajectory": trajectory,
                "expansions": expansions,
                "thaws": thaws,
                "untyings": untyings,
                "full_val_log": full_val_log,
                "tokens_per_epoch": tokens_per_epoch,
                "total_steps": total_steps,
                "steps_per_epoch": steps_per_epoch,
                "warmup_steps": warmup_steps,
                "cosine_steps": cosine_steps,
                "world_size": world,
                "train_secs": train_secs,
                "wall_secs": time.time() - t_start,
                "args": vars(args),
            }, f, indent=2)
        print(f"Saved {args.save_result}")
    print(f"Total wall: {time.time() - t_start:.1f}s")
    dt.destroy()


if __name__ == "__main__":
    main()

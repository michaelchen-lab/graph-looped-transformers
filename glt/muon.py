"""Muon (block matrices) + AdamW (embeddings, RMSNorm). Same Polar-Express step as
data-constrained-baselines / nanochat / Slowrun baseline (not MuonEq-R).
"""
from __future__ import annotations

import torch
import torch.distributed as dist

from .model import AttnEdge, Block, MlpEdge

polar_express_coeffs = [
    (8.156554524902461, -22.48329292557795, 15.878769915207462),
    (4.042929935166739, -2.808917465908714, 0.5000178451051316),
    (3.8916678022926607, -2.772484153217685, 0.5060648178503393),
    (3.285753657755655, -2.3681294933425376, 0.46449024233003106),
    (2.3465413258596377, -1.7097828382687081, 0.42323551169305323),
]

# Base LRs; --lr is a multiplier on all four (data-constrained-baselines / nanochat).
BASE_MATRIX_LR = 0.08
BASE_SCALAR_LR = 0.5
BASE_EMBEDDING_LR = 0.3
BASE_UNEMBEDDING_LR = 0.004
ADAM_BETAS = (0.8, 0.95)
ADAM_EPS = 1e-10
MUON_MOMENTUM = 0.95
MUON_NS_STEPS = 5


@torch.compile(dynamic=False, fullgraph=True)
def adamw_step_fused(p, grad, exp_avg, exp_avg_sq, step_t, lr_t, beta1_t, beta2_t, eps_t, wd_t):
    p.mul_(1 - lr_t * wd_t)
    exp_avg.lerp_(grad, 1 - beta1_t)
    exp_avg_sq.lerp_(grad.square(), 1 - beta2_t)
    bias1 = 1 - beta1_t ** step_t
    bias2 = 1 - beta2_t ** step_t
    p.add_(exp_avg / ((exp_avg_sq / bias2).sqrt() + eps_t), alpha=-(lr_t / bias1))


@torch.compile(dynamic=False, fullgraph=True)
def muon_step_fused(stacked_grads, stacked_params, momentum_buffer, second_momentum_buffer,
                    momentum_t, lr_t, wd_t, beta2_t, ns_steps, red_dim):
    momentum = momentum_t.to(stacked_grads.dtype)
    momentum_buffer.lerp_(stacked_grads, 1 - momentum)
    g = stacked_grads.lerp_(momentum_buffer, momentum)
    X = g.bfloat16()
    X = X / (X.norm(dim=(-2, -1), keepdim=True) * 1.02 + 1e-6)
    if g.size(-2) > g.size(-1):
        for a, b, c in polar_express_coeffs[:ns_steps]:
            A = X.mT @ X
            X = a * X + X @ (b * A + c * (A @ A))
    else:
        for a, b, c in polar_express_coeffs[:ns_steps]:
            A = X @ X.mT
            X = a * X + (b * A + c * (A @ A)) @ X
    g = X
    beta2 = beta2_t.to(g.dtype)
    v_mean = g.float().square().mean(dim=red_dim, keepdim=True)
    red_dim_size = g.size(red_dim)
    v_norm_sq = v_mean.sum(dim=(-2, -1), keepdim=True) * red_dim_size
    v_norm = v_norm_sq.sqrt()
    second_momentum_buffer.lerp_(v_mean.to(dtype=second_momentum_buffer.dtype), 1 - beta2)
    step_size = second_momentum_buffer.clamp_min(1e-10).rsqrt()
    scaled_sq_sum = (v_mean * red_dim_size) * step_size.float().square()
    v_norm_new = scaled_sq_sum.sum(dim=(-2, -1), keepdim=True).sqrt()
    final_scale = step_size * (v_norm / v_norm_new.clamp_min(1e-10))
    g = g * final_scale.to(g.dtype)
    lr = lr_t.to(g.dtype)
    wd = wd_t.to(g.dtype)
    # Cautious WD: decay only elements whose decay agrees in sign with the update.
    mask = (g * stacked_params) >= 0
    stacked_params.sub_(lr * g + lr * wd * stacked_params * mask)


@torch.compile(dynamic=False, fullgraph=True)
def muon_step_fused_sens(stacked_grads, stacked_params, momentum_buffer, second_momentum_buffer,
                         momentum_t, lr_t, wd_t, beta2_t, ns_steps, red_dim, stacked_sens):
    momentum = momentum_t.to(stacked_grads.dtype)
    momentum_buffer.lerp_(stacked_grads, 1 - momentum)
    g = stacked_grads.lerp_(momentum_buffer, momentum)
    X = g.bfloat16()
    X = X / (X.norm(dim=(-2, -1), keepdim=True) * 1.02 + 1e-6)
    if g.size(-2) > g.size(-1):
        for a, b, c in polar_express_coeffs[:ns_steps]:
            A = X.mT @ X
            X = a * X + X @ (b * A + c * (A @ A))
    else:
        for a, b, c in polar_express_coeffs[:ns_steps]:
            A = X @ X.mT
            X = a * X + (b * A + c * (A @ A)) @ X
    g = X
    beta2 = beta2_t.to(g.dtype)
    v_mean = g.float().square().mean(dim=red_dim, keepdim=True)
    red_dim_size = g.size(red_dim)
    v_norm_sq = v_mean.sum(dim=(-2, -1), keepdim=True) * red_dim_size
    v_norm = v_norm_sq.sqrt()
    second_momentum_buffer.lerp_(v_mean.to(dtype=second_momentum_buffer.dtype), 1 - beta2)
    step_size = second_momentum_buffer.clamp_min(1e-10).rsqrt()
    scaled_sq_sum = (v_mean * red_dim_size) * step_size.float().square()
    v_norm_new = scaled_sq_sum.sum(dim=(-2, -1), keepdim=True).sqrt()
    final_scale = step_size * (v_norm / v_norm_new.clamp_min(1e-10))
    g = g * final_scale.to(g.dtype)
    lr = lr_t.to(g.dtype)
    wd = wd_t.to(g.dtype)
    mask = (g * stacked_params) >= 0
    eta = lr_t.to(stacked_sens.dtype)
    lam = wd_t.to(stacked_sens.dtype)
    m = mask.to(stacked_sens.dtype)
    theta = stacked_params.to(stacked_sens.dtype)
    stacked_sens.mul_(1 - eta * lam * m)
    stacked_sens.add_(-eta * m * theta)
    stacked_params.sub_(lr * g + lr * wd * stacked_params * mask)


class MuonAdamW(torch.optim.Optimizer):
    """Single-process optimizer: AdamW groups and Muon groups, dispatched by group['kind']."""

    def __init__(self, param_groups):
        super().__init__(param_groups, defaults={})
        self._adamw_step_t = torch.tensor(0.0)
        self._adamw_lr_t = torch.tensor(0.0)
        self._adamw_beta1_t = torch.tensor(0.0)
        self._adamw_beta2_t = torch.tensor(0.0)
        self._adamw_eps_t = torch.tensor(0.0)
        self._adamw_wd_t = torch.tensor(0.0)
        self._muon_momentum_t = torch.tensor(0.0)
        self._muon_lr_t = torch.tensor(0.0)
        self._muon_wd_t = torch.tensor(0.0)
        self._muon_beta2_t = torch.tensor(0.0)

    def _step_adamw(self, group):
        for p in group["params"]:
            if p.grad is None:
                continue
            state = self.state[p]
            if not state:
                state["step"] = 0
                state["exp_avg"] = torch.zeros_like(p)
                state["exp_avg_sq"] = torch.zeros_like(p)
            if getattr(self, "track_wd_sens", False) and "wd_sens" not in state:
                if float(group.get("weight_decay", 0.0)) != 0.0 or float(
                    group.get("initial_weight_decay", 0.0)
                ) != 0.0:
                    state["wd_sens"] = torch.zeros(p.shape, dtype=torch.float32, device=p.device)
            if "wd_sens" in state:
                lr = float(group["lr"])
                wd = float(group["weight_decay"])
                v = state["wd_sens"]
                v.mul_(1.0 - lr * wd)
                v.add_(p.detach().float(), alpha=-lr)
            state["step"] += 1
            self._adamw_step_t.fill_(state["step"])
            self._adamw_lr_t.fill_(group["lr"])
            self._adamw_beta1_t.fill_(group["betas"][0])
            self._adamw_beta2_t.fill_(group["betas"][1])
            self._adamw_eps_t.fill_(group["eps"])
            self._adamw_wd_t.fill_(group["weight_decay"])
            adamw_step_fused(
                p, p.grad, state["exp_avg"], state["exp_avg_sq"],
                self._adamw_step_t, self._adamw_lr_t, self._adamw_beta1_t,
                self._adamw_beta2_t, self._adamw_eps_t, self._adamw_wd_t,
            )

    def _step_muon(self, group):
        params = group["params"]
        if not params:
            return
        p = params[0]
        state = self.state[p]
        shape, device, dtype = p.shape, p.device, p.dtype
        if "momentum_buffer" not in state:
            state["momentum_buffer"] = torch.zeros(len(params), *shape, dtype=dtype, device=device)
        if "second_momentum_buffer" not in state:
            s = (len(params), shape[-2], 1) if shape[-2] >= shape[-1] else (len(params), 1, shape[-1])
            state["second_momentum_buffer"] = torch.zeros(s, dtype=dtype, device=device)
        red_dim = -1 if shape[-2] >= shape[-1] else -2
        stacked_grads = torch.stack([
            p.grad if p.grad is not None else torch.zeros_like(p) for p in params
        ])
        stacked_params = torch.stack(params)
        self._muon_momentum_t.fill_(group["momentum"])
        self._muon_beta2_t.fill_(group["beta2"])
        self._muon_lr_t.fill_(group["lr"] * max(1.0, shape[-2] / shape[-1]) ** 0.5)
        self._muon_wd_t.fill_(group["weight_decay"])
        if getattr(self, "track_wd_sens", False):
            if "wd_sens" not in state:
                state["wd_sens"] = torch.zeros(
                    len(params), *shape, dtype=torch.float32, device=device,
                )
            muon_step_fused_sens(
                stacked_grads, stacked_params, state["momentum_buffer"],
                state["second_momentum_buffer"], self._muon_momentum_t, self._muon_lr_t,
                self._muon_wd_t, self._muon_beta2_t, group["ns_steps"], red_dim,
                state["wd_sens"],
            )
        else:
            muon_step_fused(
                stacked_grads, stacked_params, state["momentum_buffer"],
                state["second_momentum_buffer"], self._muon_momentum_t, self._muon_lr_t,
                self._muon_wd_t, self._muon_beta2_t, group["ns_steps"], red_dim,
            )
        torch._foreach_copy_(params, list(stacked_params.unbind(0)))

    @torch.no_grad()
    def step(self):
        for group in self.param_groups:
            if group["kind"] == "adamw":
                self._step_adamw(group)
            elif group["kind"] == "muon":
                self._step_muon(group)


class DistMuonAdamW(MuonAdamW):
    """ZeRO-1 twin of MuonAdamW for torchrun.

    Identical update math; optimizer STATE is sharded. The trainer all-reduces
    grads before step(), so every rank holds the global-batch gradient and each
    shard's update is what the single-GPU optimizer would compute.

    AdamW tensors with numel ≥ 1024 and rows divisible by world_size are
    row-sharded. Smaller tensors (mix λs) stay replicated. Muon shards each
    stacked shape group as whole matrices (Newton–Schulz needs complete mats).

    `track_wd_sens` is not sharded: every rank runs the full replicated step.
    """

    def __init__(self, param_groups, rank, world_size):
        super().__init__(param_groups)
        self.rank = rank
        self.world_size = world_size
        self._gathers = []

    def _step_adamw(self, group):
        if getattr(self, "track_wd_sens", False):
            return super()._step_adamw(group)
        W, r = self.world_size, self.rank
        for p in group["params"]:
            if p.grad is None:
                continue
            sharded = p.numel() >= 1024 and p.shape[0] % W == 0
            if sharded:
                rs = p.shape[0] // W
                p_slice = p[r * rs:(r + 1) * rs]
                g_slice = p.grad[r * rs:(r + 1) * rs]
            else:
                p_slice, g_slice = p, p.grad
            state = self.state[p]
            if not state:
                state["step"] = 0
                state["exp_avg"] = torch.zeros_like(p_slice)
                state["exp_avg_sq"] = torch.zeros_like(p_slice)
            state["step"] += 1
            self._adamw_step_t.fill_(state["step"])
            self._adamw_lr_t.fill_(group["lr"])
            self._adamw_beta1_t.fill_(group["betas"][0])
            self._adamw_beta2_t.fill_(group["betas"][1])
            self._adamw_eps_t.fill_(group["eps"])
            self._adamw_wd_t.fill_(group["weight_decay"])
            adamw_step_fused(
                p_slice, g_slice, state["exp_avg"], state["exp_avg_sq"],
                self._adamw_step_t, self._adamw_lr_t, self._adamw_beta1_t,
                self._adamw_beta2_t, self._adamw_eps_t, self._adamw_wd_t,
            )
            if sharded:
                buf = p_slice.contiguous()
                work = dist.all_gather_into_tensor(p, buf, async_op=True)
                self._gathers.append((work, buf))

    def _step_muon(self, group):
        if getattr(self, "track_wd_sens", False):
            return super()._step_muon(group)
        params = group["params"]
        if not params:
            return
        W, r = self.world_size, self.rank
        chunk = (len(params) + W - 1) // W
        start = r * chunk
        num_owned = min(chunk, max(0, len(params) - start))
        p = params[0]
        shape, device, dtype = p.shape, p.device, p.dtype
        state = self.state[p]
        if "momentum_buffer" not in state:
            state["momentum_buffer"] = torch.zeros(
                chunk, *shape, dtype=dtype, device=device,
            )
        if "second_momentum_buffer" not in state:
            s = (
                (chunk, shape[-2], 1) if shape[-2] >= shape[-1]
                else (chunk, 1, shape[-1])
            )
            state["second_momentum_buffer"] = torch.zeros(
                s, dtype=dtype, device=device,
            )
        red_dim = -1 if shape[-2] >= shape[-1] else -2
        updated = torch.empty(chunk, *shape, dtype=dtype, device=device)
        if num_owned > 0:
            stacked_grads = torch.stack(
                [params[start + i].grad for i in range(num_owned)]
            )
            owned = torch.stack([params[start + i] for i in range(num_owned)])
            self._muon_momentum_t.fill_(group["momentum"])
            self._muon_beta2_t.fill_(group["beta2"])
            self._muon_lr_t.fill_(
                group["lr"] * max(1.0, shape[-2] / shape[-1]) ** 0.5
            )
            self._muon_wd_t.fill_(group["weight_decay"])
            muon_step_fused(
                stacked_grads, owned,
                state["momentum_buffer"][:num_owned],
                state["second_momentum_buffer"][:num_owned],
                self._muon_momentum_t, self._muon_lr_t,
                self._muon_wd_t, self._muon_beta2_t, group["ns_steps"], red_dim,
            )
            updated[:num_owned].copy_(owned)
        if num_owned < chunk:
            updated[num_owned:].zero_()
        full = torch.empty(chunk * W, *shape, dtype=dtype, device=device)
        dist.all_gather_into_tensor(full, updated)
        torch._foreach_copy_(params, list(full[:len(params)].unbind(0)))

    @torch.no_grad()
    def step(self):
        self._gathers = []
        super().step()
        for item in self._gathers:
            work = item[0] if isinstance(item, tuple) else item
            work.wait()
        self._gathers = []


def _matrix_params(module):
    return [p for p in module.parameters() if p.ndim == 2]


def _unwrap_mod(mod):
    return getattr(mod, "_orig_mod", mod)


def _residual_blocks(model):
    blocks = [_unwrap_mod(b) for b in model.layers]
    rb = getattr(model, "graph_read_block", None)
    if rb is not None:
        rb = _unwrap_mod(rb)
    if isinstance(rb, Block):
        blocks.append(rb)
    for e in getattr(model, "graph_edges", None) or []:
        e = _unwrap_mod(e)
        if isinstance(e, Block):
            blocks.append(e)
    return blocks


def _extra_matrices(model):
    mats = []
    for e in getattr(model, "graph_edges", None) or []:
        e = _unwrap_mod(e)
        if isinstance(e, AttnEdge):
            mats.extend(_attn_weights(e))
        elif not isinstance(e, Block):
            mats.extend([p for p in e.parameters() if p.ndim == 2])
    adapter = getattr(model, "huginn_adapter", None)
    if adapter is not None:
        mats.append(adapter.weight)
    return mats


def _attn_weights(layer):
    return _matrix_params(layer.self_attn)


def _mlp_weights(layer):
    return _matrix_params(layer.mlp)


def _unique_params(params, seen=None):
    """Drop duplicate tensor objects (shared submodules after partial untie)."""
    if seen is None:
        seen = set()
    out = []
    for p in params:
        i = id(p)
        if i in seen:
            continue
        seen.add(i)
        out.append(p)
    return out


def muon_matrix_buckets(model, wd_split=None):
    """Yield (wd_key, params) for Muon 2D weights.

    wd_split:
      None        one key 'muon' (all matrices, grouped by shape later)
      'attn_mlp'  keys 'attn' / 'mlp' (still stacked across layers by shape)
      'block'     keys 'block0'..'block{L-1}' (shape-stacked inside each layer)
      'layer_am'  keys 'attn0'/'mlp0'..'attn{L-1}'/'mlp{L-1}' (per-layer module)
      'attn_mlps' fused 'attn' + per-layer 'mlp0'..'mlp{L-1}'
      'mlp_attns' fused 'mlp' + per-layer 'attn0'..'attn{L-1}'
    """
    if wd_split not in (None, "attn_mlp", "block", "layer_am", "attn_mlps", "mlp_attns"):
        raise ValueError(f"unknown wd_split {wd_split!r}")
    seen = set()

    def take(params):
        return _unique_params(params, seen)

    if wd_split is None:
        mats = []
        for layer in _residual_blocks(model):
            mats.extend(_attn_weights(layer))
            mats.extend(_mlp_weights(layer))
        mats.extend(_extra_matrices(model))
        yield "muon", take(mats)
        return
    if wd_split == "attn_mlp":
        attn, mlp = [], []
        for layer in _residual_blocks(model):
            attn.extend(_attn_weights(layer))
            mlp.extend(_mlp_weights(layer))
        yield "attn", take(attn)
        yield "mlp", take(mlp + _extra_matrices(model))
        return
    if wd_split == "attn_mlps":
        attn = []
        for i, layer in enumerate(_residual_blocks(model)):
            attn.extend(_attn_weights(layer))
            yield f"mlp{i}", take(_mlp_weights(layer))
        yield "attn", take(attn + _extra_matrices(model))
        return
    if wd_split == "mlp_attns":
        mlp = []
        for i, layer in enumerate(_residual_blocks(model)):
            yield f"attn{i}", take(_attn_weights(layer))
            mlp.extend(_mlp_weights(layer))
        yield "mlp", take(mlp + _extra_matrices(model))
        return
    if wd_split == "layer_am":
        for i, layer in enumerate(_residual_blocks(model)):
            yield f"attn{i}", take(_attn_weights(layer))
            yield f"mlp{i}", take(_mlp_weights(layer))
        extra = _extra_matrices(model)
        if extra:
            yield "edge", take(extra)
        return
    for i, layer in enumerate(_residual_blocks(model)):
        yield f"block{i}", take(_attn_weights(layer) + _mlp_weights(layer))
    extra = _extra_matrices(model)
    if extra:
        yield "edge", take(extra)


def _append_muon_groups(param_groups, params, wd_key, matrix_lr, weight_decay,
                        lrm_role="new"):
    if not params:
        return
    for shape in sorted({p.shape for p in params}):
        group_params = [p for p in params if p.shape == shape]
        param_groups.append(dict(
            kind="muon", params=group_params, lr=matrix_lr,
            momentum=MUON_MOMENTUM, ns_steps=MUON_NS_STEPS, beta2=0.95,
            weight_decay=weight_decay, wd_key=wd_key, lrm_role=lrm_role,
        ))


def _split_by_old(params, old_param_ids):
    if not old_param_ids:
        return [], list(params)
    old, new = [], []
    for p in params:
        (old if id(p) in old_param_ids else new).append(p)
    return old, new


def _trainable(params):
    return [p for p in params if p.requires_grad]


def setup_optimizer(model, lr_multiplier, weight_decay, wd_split=None,
                    old_param_ids=None, mix_wd=0.0, rank=0, world_size=1):
    """Muon on every 2D block weight; AdamW on embeddings / lm_head / RMSNorm.

    `--lr` is the nanochat/baselines multiplier on the four base LRs.
    `wd_split` is optional (None / 'attn_mlp' / 'block' / 'layer_am' /
    'attn_mlps' / 'mlp_attns'); default grouping is unchanged. Each decayed
    group is tagged with `wd_key`.

    `old_param_ids`: if set, split groups into `lrm_role` 'old' / 'new' so
    copied weights can keep a floor LR after expand.

    Frozen (`requires_grad=False`) tensors are accounted for but left out of
    the optimizer. Rebuild after thawing.

    `mix_wd`: AdamW weight decay on graph mix tensors except λ_self / λ_0
    (those stay 0 so the identity skip and embed mix are not pulled to 0).
    Default 0 matches every prior arm.

    `rank` / `world_size`: if world_size > 1, use DistMuonAdamW (ZeRO-1).
    The trainer must all-reduce grads before step().
    """
    matrix_lr = BASE_MATRIX_LR * lr_multiplier
    scalar_lr = BASE_SCALAR_LR * lr_multiplier
    embedding_lr = BASE_EMBEDDING_LR * lr_multiplier
    unembedding_lr = BASE_UNEMBEDDING_LR * lr_multiplier
    old_ids = set(old_param_ids) if old_param_ids else set()

    embed_params = [model.embed_tokens.weight]
    lm_head_params = [model.lm_head.weight]
    norm_params = [model.norm.weight]
    matrix_params = []
    blocks = [_unwrap_mod(b) for b in model.layers]
    rb = getattr(model, "graph_read_block", None)
    if rb is not None:
        rb = _unwrap_mod(rb)
    if isinstance(rb, Block):
        blocks.append(rb)
    for e in getattr(model, "graph_edges", None) or []:
        e = _unwrap_mod(e)
        if isinstance(e, Block):
            blocks.append(e)
        elif isinstance(e, AttnEdge):
            norm_params.append(e.input_layernorm.weight)
            matrix_params.extend(_attn_weights(e))
        elif isinstance(e, MlpEdge):
            norm_params.append(e.input_layernorm.weight)
            matrix_params.extend(_mlp_weights(e))
        else:
            matrix_params.extend([p for p in e.parameters() if p.ndim == 2])
    for layer in blocks:
        norm_params.append(layer.input_layernorm.weight)
        norm_params.append(layer.post_attention_layernorm.weight)
        matrix_params.extend(_attn_weights(layer))
        matrix_params.extend(_mlp_weights(layer))
    huginn_adapter = getattr(model, "huginn_adapter", None)
    if huginn_adapter is not None:
        matrix_params.append(huginn_adapter.weight)
    mix_params = []
    for name in ("graph_lam_self", "graph_lam_0", "graph_lam_edge",
                 "graph_lam_ema", "graph_read_logits", "graph_order_logits",
                 "graph_fire_logits", "graph_cycle_emb"):
        p = getattr(model, name, None)
        if p is not None:
            mix_params.append(p)
    mix_mod = getattr(model, "graph_attn_mix", None)
    if mix_mod is not None:
        mix_params.extend(list(mix_mod.parameters()))
    film = getattr(model, "graph_cycle_film", None)
    if film is not None:
        mix_params.extend(list(film.parameters()))
    lora = getattr(model, "graph_cycle_lora", None)
    if lora is not None:
        mix_params.extend(list(lora.parameters()))
    attnres = getattr(model, "graph_attnres_mix", None)
    if attnres is not None:
        if getattr(model, "graph_attnres_slow_q", False):
            # Same 0.01× group as key RMSNorm. Mix-group LR overfits the
            # per-token query on train; this is the LR analog of mix WD.
            norm_params.append(attnres.query)
        else:
            mix_params.append(attnres.query)
        # Same 0.01× scalar LR as every other RMSNorm. Mix-group LR (0.075
        # at lr×0.15) was 100× too fast and helped saturate unscaled scores.
        norm_params.append(attnres.key_norm.weight)
    key_norm = getattr(model, "graph_mix_key_norm", None)
    if key_norm is not None:
        mix_params.append(key_norm.weight)
    order_router = getattr(model, "graph_order_router", None)
    if order_router is not None:
        mix_params.extend(list(order_router.parameters()))
    walk_heads = getattr(model, "graph_walk_heads", None)
    if walk_heads is not None:
        mix_params.extend(list(walk_heads.parameters()))
    path_router = getattr(model, "graph_path_router", None)
    if path_router is not None:
        mix_params.extend(list(path_router.parameters()))
    norm_params = _unique_params(norm_params)
    matrix_params = _unique_params(matrix_params)

    grouped = {id(p) for p in embed_params + lm_head_params + norm_params + matrix_params + mix_params}
    leftover = [n for n, p in model.named_parameters() if id(p) not in grouped]
    if leftover:
        raise RuntimeError(f"parameters not in any optimizer group: {leftover}")
    embed_params = _trainable(embed_params)
    lm_head_params = _trainable(lm_head_params)
    norm_params = _trainable(norm_params)
    mix_params = _trainable(mix_params)
    skip_mix_ids = {
        id(p) for p in (
            getattr(model, "graph_lam_self", None),
            getattr(model, "graph_lam_0", None),
        ) if p is not None
    }
    mix_plain = [p for p in mix_params if id(p) in skip_mix_ids]
    mix_decay = [p for p in mix_params if id(p) not in skip_mix_ids]
    mix_wd = float(mix_wd or 0.0)

    def add_adamw(params, lr, wd, wd_key=None, lrm_role="new"):
        if not params:
            return
        kw = dict(kind="adamw", params=params, lr=lr, betas=ADAM_BETAS,
                  eps=ADAM_EPS, weight_decay=wd, lrm_role=lrm_role)
        if wd_key is not None:
            kw["wd_key"] = wd_key
        param_groups.append(kw)

    param_groups = []
    for params, lr, wd, key in (
        (lm_head_params, unembedding_lr, weight_decay, "head"),
        (embed_params, embedding_lr, weight_decay, "embed"),
        (norm_params, scalar_lr * 0.01, 0.0, None),
        (mix_plain, scalar_lr, 0.0, None),
        (mix_decay, scalar_lr, mix_wd, "mix" if mix_wd else None),
    ):
        old_p, new_p = _split_by_old(params, old_ids)
        if old_ids:
            add_adamw(old_p, lr, wd, key, lrm_role="old")
            add_adamw(new_p, lr, wd, key, lrm_role="new")
        else:
            add_adamw(params, lr, wd, key, lrm_role="new")
    for wd_key, params in muon_matrix_buckets(model, wd_split):
        params = _trainable(params)
        if old_ids:
            old_p, new_p = _split_by_old(params, old_ids)
            _append_muon_groups(param_groups, old_p, wd_key, matrix_lr, weight_decay,
                                lrm_role="old")
            _append_muon_groups(param_groups, new_p, wd_key, matrix_lr, weight_decay,
                                lrm_role="new")
        else:
            _append_muon_groups(param_groups, params, wd_key, matrix_lr, weight_decay,
                                lrm_role="new")

    optimizer = (
        DistMuonAdamW(param_groups, rank, world_size)
        if world_size > 1 else MuonAdamW(param_groups)
    )
    for group in optimizer.param_groups:
        group["initial_lr"] = group["lr"]
        group["initial_weight_decay"] = group["weight_decay"]
    return optimizer, dict(
        matrix_lr=matrix_lr, scalar_lr=scalar_lr,
        embedding_lr=embedding_lr, unembedding_lr=unembedding_lr,
    )


def _clone_state_entry(v):
    return v.detach().clone() if torch.is_tensor(v) else v


def collect_optimizer_state(optimizer):
    """Per-param snapshots. Muon stacked buffers are split into one row per tensor."""
    adamw, muon = {}, {}
    for group in optimizer.param_groups:
        kind = group.get("kind")
        if kind == "adamw":
            for p in group["params"]:
                st = optimizer.state.get(p)
                if st:
                    adamw[id(p)] = {k: _clone_state_entry(v) for k, v in st.items()}
        elif kind == "muon":
            params = group["params"]
            if not params:
                continue
            st = optimizer.state.get(params[0], {})
            mom = st.get("momentum_buffer")
            if mom is None:
                continue
            sec = st.get("second_momentum_buffer")
            for i, p in enumerate(params):
                row = {"momentum_buffer": mom[i].detach().clone()}
                if sec is not None:
                    row["second_momentum_buffer"] = sec[i].detach().clone()
                muon[id(p)] = row
    return adamw, muon


def restore_optimizer_state(optimizer, adamw, muon):
    """Copy live-tensor state into a rebuilt optimizer. New tensors stay zero."""
    n_kept = 0
    for group in optimizer.param_groups:
        kind = group.get("kind")
        if kind == "adamw":
            for p in group["params"]:
                st = adamw.get(id(p))
                if st is None:
                    continue
                optimizer.state[p].update(
                    {k: _clone_state_entry(v) for k, v in st.items()}
                )
                n_kept += 1
        elif kind == "muon":
            params = group["params"]
            if not params:
                continue
            p0 = params[0]
            shape, device, dtype = p0.shape, p0.device, p0.dtype
            mom = torch.zeros(len(params), *shape, dtype=dtype, device=device)
            if shape[-2] >= shape[-1]:
                sec = torch.zeros(len(params), shape[-2], 1, dtype=dtype, device=device)
            else:
                sec = torch.zeros(len(params), 1, shape[-1], dtype=dtype, device=device)
            for i, p in enumerate(params):
                row = muon.get(id(p))
                if row is None:
                    continue
                mom[i].copy_(row["momentum_buffer"])
                if "second_momentum_buffer" in row:
                    sec[i].copy_(row["second_momentum_buffer"])
                n_kept += 1
            st = optimizer.state[p0]
            st["momentum_buffer"] = mom
            st["second_momentum_buffer"] = sec
    return n_kept


def copy_optimizer_state_to_clones(model, events, adamw, muon):
    """Duplicate src Muon/AdamW rows onto newly cloned dst params.

    Shared submodules (same `id`) are skipped so a partial untie does not
    alias one buffer onto two names.
    """
    n = 0
    for ev in events:
        src_i, dst_i = ev.get("src"), ev.get("dst")
        if src_i is None or dst_i is None:
            continue
        src_map = dict(model.layers[src_i].named_parameters())
        dst_map = dict(model.layers[dst_i].named_parameters())
        for name, dst_p in dst_map.items():
            src_p = src_map.get(name)
            if src_p is None or id(src_p) == id(dst_p):
                continue
            for store in (adamw, muon):
                if id(dst_p) not in store and id(src_p) in store:
                    store[id(dst_p)] = {
                        k: _clone_state_entry(v) for k, v in store[id(src_p)].items()
                    }
                    n += 1
    return n

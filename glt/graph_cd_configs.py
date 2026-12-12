"""Locked S/M/L/XL graph cells for the 30M unique-token 3-axis CD.

N scales 4→5→6→7 with unique-param caps from the sequential 30M ladder
(not Kim Table 2 layer counts). Width follows the XL winner (GQA 2:1,
head_dim=128). XL is the headline 1.046B cell — not restuffed to 1.112B.

Method HPs locked: feed-forward edges, edge scale 0.05, mean readout,
scaled attention-residual mixer, mix weight decay 1.0, 8 cycles.
Tune only lr × epochs × WD. Global batch frozen at 65,536.
"""
from __future__ import annotations

HEAD_DIM = 128
VOCAB_SIZE = 50257
SEQ_LEN = 2048
TOTAL_BATCH = 65536
NPROC = 4

# Sequential 30M unique-N caps (GPT-2 vocab).
PARAM_CAPS = {
    "S": 74_324_480,
    "M": 179_915_520,
    "L": 442_811_392,
    "XL": 1_112_082_432,
}

# Unique-N from CPU materialization of the locked cells. Rechecked by
# `python graph_cd_configs.py`.
EXPECTED_UNIQUE = {
    "S": 74_302_488,
    "M": 179_907_875,
    "L": 442_793_008,
    "XL": 1_045_708_863,
}

GRAPH_CD_SIZES = {
    "S": dict(
        n_embd=512, n_head=4, n_kv_head=2, head_dim=HEAD_DIM,
        graph_nodes=4, graph_cycles=8,
        graph_node_ff=1755, graph_edge_ff=360,
        start_layers=4, device_batch_size=8,
        param_cap=PARAM_CAPS["S"],
    ),
    "M": dict(
        n_embd=768, n_head=6, n_kv_head=3, head_dim=HEAD_DIM,
        graph_nodes=5, graph_cycles=8,
        graph_node_ff=4014, graph_edge_ff=825,
        start_layers=6, device_batch_size=4,
        param_cap=PARAM_CAPS["M"],
    ),
    "L": dict(
        n_embd=1280, n_head=10, n_kv_head=5, head_dim=HEAD_DIM,
        graph_nodes=6, graph_cycles=8,
        graph_node_ff=5530, graph_edge_ff=1136,
        start_layers=10, device_batch_size=2,
        param_cap=PARAM_CAPS["L"],
    ),
    "XL": dict(
        n_embd=2048, n_head=16, n_kv_head=8, head_dim=HEAD_DIM,
        graph_nodes=7, graph_cycles=8,
        graph_node_ff=7168, graph_edge_ff=1472,
        start_layers=16, device_batch_size=4,
        param_cap=PARAM_CAPS["XL"],
    ),
}

SIZE_ORDER = ("S", "M", "L", "XL")

# Closest legal grid point to the XL winner (0.18, 8, 2.0). 0.18 and 2.0
# are not on the conventional 30M grids and are not added.
CD_SEED = dict(lr=0.15, epochs=8, wd=1.6, bs=TOTAL_BATCH)

LR_GRID = [0.1, 0.15, 0.25, 0.35, 0.5, 0.7]
EP_GRID = [1, 2, 4, 8, 16, 32, 64]
WD_GRID = [0.0, 0.1, 0.25, 0.5, 1.0, 1.6, 3.2, 6.4]

# 4-GPU graph-loop wall estimates (seconds / epoch). Logging / queue only.
SECS_PER_EPOCH = {"S": 180, "M": 420, "L": 960, "XL": 1800}
COMPILE_SECS = 180

METHOD_FLAGS = [
    "--trigger", "none",
    "--lr-schedule", "cosine_full",
    "--full-val-stop-patience", "0",
    "--log-full-val",
    "--no-compile",
    "--force-after-evals", "0",
    "--graph-edge", "ffn",
    "--graph-lam-edge", "0.05",
    "--graph-readout", "mean",
    "--graph-mix", "attnres",
    "--graph-mix-wd", "1.0",
    "--graph-cycles", "8",
]


def spec_from_cd(cell: dict) -> dict:
    return dict(
        n_layer=int(cell["graph_nodes"]),
        n_embd=int(cell["n_embd"]),
        n_head=int(cell["n_head"]),
        n_kv_head=int(cell["n_kv_head"]),
        intermediate_size=int(cell["graph_node_ff"]),
        head_dim=int(cell["head_dim"]),
    )


def apply_graph_cd_to_args(args):
    tag = str(getattr(args, "size_tag", "") or "")
    if tag not in GRAPH_CD_SIZES:
        raise ValueError(f"unknown --size-tag {tag!r}; choose from {SIZE_ORDER}")
    cell = GRAPH_CD_SIZES[tag]
    args.graph_nodes = int(cell["graph_nodes"])
    args.graph_cycles = int(cell["graph_cycles"])
    args.graph_edge = "ffn"
    args.graph_lam_edge = 0.05
    args.graph_readout = "mean"
    args.graph_mix = "attnres"
    args.graph_mix_wd = 1.0
    args.graph_node_ff = int(cell["graph_node_ff"])
    args.graph_edge_ff = int(cell["graph_edge_ff"])
    args.trigger = "none"
    args.lr_schedule = "cosine_full"
    args.full_val_stop_patience = 0
    args.compile = False
    args.start_layers = int(cell["start_layers"])
    args.cosine_epochs = float(args.epochs)
    args.size = "30M"
    args.log_full_val = True
    args.force_after_evals = 0
    args.force_after_epochs = 0.0
    return cell


def fmt_lr(lr):
    return f"{lr:g}"


def fmt_wd(wd):
    if wd == 0:
        return "0"
    return f"{wd:g}"


def run_id(size, lr, epochs, wd, seed=0):
    return (
        f"{size}_lr{fmt_lr(lr)}_ep{int(epochs)}_wd{fmt_wd(wd)}_s{seed}"
    )


def neighbors(h):
    """2m axis-neighbors of h over (lr, epochs, wd). Batch is frozen."""
    out = []
    for key, grid in (("lr", LR_GRID), ("epochs", EP_GRID), ("wd", WD_GRID)):
        val = h[key]
        i = min(range(len(grid)), key=lambda j: (abs(grid[j] - val), j))
        if i > 0:
            nxt = dict(h)
            nxt[key] = grid[i - 1]
            out.append(nxt)
        if i + 1 < len(grid):
            nxt = dict(h)
            nxt[key] = grid[i + 1]
            out.append(nxt)
    seen, uniq = set(), []
    for n in out:
        t = (n["lr"], n["epochs"], n["wd"])
        if t not in seen:
            seen.add(t)
            uniq.append(n)
    return uniq


def count_unique(tag: str) -> int:
    import torch
    from .graph_loop import apply_graph_loop
    from .model import GPT, GPTConfig

    cell = GRAPH_CD_SIZES[tag]
    spec = spec_from_cd(cell)
    cfg = GPTConfig(sequence_len=SEQ_LEN, vocab_size=VOCAB_SIZE, **spec)
    with torch.device("meta"):
        model = GPT(cfg)
    model.to_empty(device="cpu")
    apply_graph_loop(
        model,
        n_nodes=cell["graph_nodes"],
        cycles=cell["graph_cycles"],
        edge="ffn",
        mix="attnres",
        lam_edge=0.05,
        node_ff=cell["graph_node_ff"],
        edge_ff=cell["graph_edge_ff"],
        readout="mean",
    )
    n_total, _ = model.num_params()
    return int(n_total)


if __name__ == "__main__":
    for tag in SIZE_ORDER:
        cell = GRAPH_CD_SIZES[tag]
        n = count_unique(tag)
        cap = cell["param_cap"]
        exp = EXPECTED_UNIQUE[tag]
        slack = cap - n
        print(
            f"{tag}: unique={n:,}  expected={exp:,}  cap={cap:,}  "
            f"slack={slack:,}  N={cell['graph_nodes']} d={cell['n_embd']} "
            f"ffn={cell['graph_node_ff']} edge={cell['graph_edge_ff']} "
            f"dbs={cell['device_batch_size']}"
        )
        if n != exp:
            raise SystemExit(f"{tag}: unique {n} != expected {exp}")
        if n > cap:
            raise SystemExit(f"{tag}: unique {n} exceeds cap {cap}")
    seed = dict(CD_SEED)
    print("CD seed", seed)
    print("neighbors:")
    for h in neighbors(seed):
        print(" ", run_id("S", h["lr"], h["epochs"], h["wd"]))

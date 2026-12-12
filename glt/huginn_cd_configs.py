"""Locked S/M/L/XL Huginn looping cells for the 30M 3-axis CD.

Architecture is frozen per size: drop-one split, r=12, concat, random s0,
full BPTT. Core FF fills the same unique-param cap as the graph CD cell
at that width. Tune only lr × epochs × WD. Global batch frozen at 65,536.

Microbatch was swept for L on 8× RTX PRO 6000 96GB (SDPA, compiled unique
blocks, activation checkpoint). Constraint: world × dbs × 2048 divides
65,536. Fastest 4-GPU setting is dbs=8 → grad_accum=1 (15.5 GB / 96 GB).
S, M, and XL use that same microbatch on H200.
"""
from __future__ import annotations

from .graph_cd_configs import (
    CD_SEED,
    PARAM_CAPS,
    TOTAL_BATCH,
    fmt_lr,
    fmt_wd,
    neighbors,
)

SEQ_LEN = 2048
NPROC = 4
DEVICE_BATCH_SIZE = 8  # 4 GPUs × 8 × 2048 = 65,536 → accum 1
COMPILE_SECS = 180
# L: 458 steps/epoch × 1.756 s/step on 4× RTX PRO 6000 at dbs=8.
# Other sizes scale by the graph CD epoch ratios (180:420:960:1800).
SECS_PER_EPOCH = {"S": 151, "M": 352, "L": 804, "XL": 1508}

HUGINN_SIZES = {
    "S": dict(
        n_embd=512,
        n_head=4,
        n_kv_head=2,
        head_dim=128,
        start_layers=4,
        huginn_prelude=1,
        huginn_core=1,
        huginn_coda=1,
        huginn_r=12,
        core_ff=9388,
        device_batch_size=DEVICE_BATCH_SIZE,
        param_cap=PARAM_CAPS["S"],
        expected_unique=74_323_456,
    ),
    "M": dict(
        n_embd=768,
        n_head=6,
        n_kv_head=3,
        head_dim=128,
        start_layers=6,
        huginn_prelude=1,
        huginn_core=3,
        huginn_coda=1,
        huginn_r=12,
        core_ff=11606,
        device_batch_size=DEVICE_BATCH_SIZE,
        param_cap=PARAM_CAPS["M"],
        expected_unique=179_909_376,
    ),
    "L": dict(
        n_embd=1280,
        n_head=10,
        n_kv_head=5,
        head_dim=128,
        start_layers=10,
        huginn_prelude=2,
        huginn_core=5,
        huginn_coda=2,
        huginn_r=12,
        core_ff=10295,
        device_batch_size=DEVICE_BATCH_SIZE,
        param_cap=PARAM_CAPS["L"],
        expected_unique=442_792_960,
    ),
    "XL": dict(
        n_embd=2048,
        n_head=16,
        n_kv_head=8,
        head_dim=128,
        start_layers=16,
        huginn_prelude=4,
        huginn_core=8,
        huginn_coda=3,
        huginn_r=12,
        core_ff=8149,
        device_batch_size=DEVICE_BATCH_SIZE,
        param_cap=PARAM_CAPS["XL"],
        expected_unique=1_112_061_952,
    ),
}

SIZE_ORDER = ("S", "M", "L", "XL")
HUGINN_L = HUGINN_SIZES["L"]

METHOD_FLAGS = [
    "--trigger", "none",
    "--lr-schedule", "cosine_full",
    "--full-val-stop-patience", "0",
    "--log-full-val",
    "--no-compile",
    "--force-after-evals", "0",
]


def grad_accum(nproc=NPROC, dbs=DEVICE_BATCH_SIZE, total=TOTAL_BATCH, seq=SEQ_LEN):
    tok = int(nproc) * int(dbs) * int(seq)
    if tok <= 0 or int(total) % tok != 0:
        raise ValueError(
            f"world={nproc} dbs={dbs} seq={seq} does not divide total={total}"
        )
    return int(total) // tok


def run_id(lr, epochs, wd, seed=0, size="huginnL"):
    return f"{size}_lr{fmt_lr(lr)}_ep{int(epochs)}_wd{fmt_wd(wd)}_s{seed}"


def arch_flags(cell):
    return [
        "--huginn-prelude", str(cell["huginn_prelude"]),
        "--huginn-core", str(cell["huginn_core"]),
        "--huginn-coda", str(cell["huginn_coda"]),
        "--huginn-r", str(cell["huginn_r"]),
        "--huginn-core-ff", str(cell["core_ff"]),
    ]


def count_unique(tag: str) -> int:
    import torch
    from .configs import shape_for
    from .huginn import apply_huginn
    from .model import GPT, GPTConfig

    cell = HUGINN_SIZES[tag]
    spec = shape_for(cell["start_layers"])
    cfg = GPTConfig(sequence_len=SEQ_LEN, vocab_size=50257, **spec)
    with torch.device("meta"):
        model = GPT(cfg)
        apply_huginn(
            model,
            prelude=cell["huginn_prelude"],
            core=cell["huginn_core"],
            coda=cell["huginn_coda"],
            r=cell["huginn_r"],
            core_ff=cell["core_ff"],
            inject="concat",
            checkpoint=False,
        )
        n_total, _ = model.num_params()
    return int(n_total)


if __name__ == "__main__":
    acc = grad_accum()
    print(
        f"nproc={NPROC} dbs={DEVICE_BATCH_SIZE} "
        f"accum={acc} total={TOTAL_BATCH} seq={SEQ_LEN}"
    )
    if acc != 1:
        raise SystemExit(f"expected accum=1, got {acc}")
    for tag in SIZE_ORDER:
        cell = HUGINN_SIZES[tag]
        n = count_unique(tag)
        cap = cell["param_cap"]
        exp = cell["expected_unique"]
        split = (
            cell["huginn_prelude"], cell["huginn_core"], cell["huginn_coda"],
        )
        print(
            f"{tag}: unique={n:,}  expected={exp:,}  cap={cap:,}  "
            f"slack={cap - n:,}  split={split} d={cell['n_embd']} "
            f"ff={cell['core_ff']} dbs={cell['device_batch_size']}"
        )
        if n != exp:
            raise SystemExit(f"{tag}: unique {n} != expected {exp}")
        if n > cap:
            raise SystemExit(f"{tag}: unique {n} exceeds cap {cap}")
    print("CD seed", dict(CD_SEED))
    print("neighbors:")
    for h in neighbors(dict(CD_SEED)):
        print(" ", run_id(h["lr"], h["epochs"], h["wd"]))

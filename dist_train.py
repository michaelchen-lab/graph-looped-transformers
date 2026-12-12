"""torchrun helpers. WORLD_SIZE=1 keeps the existing single-GPU path.

Same recipe as data-constrained-baselines/train.py: per-rank microbatch,
all-reduce SUM of grads (loss scaled by 1/(grad_accum * world)), DistMuon
ZeRO-1. Token set per optimizer step matches single-GPU at the same
--total-batch-size. CUDA reduction order is not bit-identical.
"""
from __future__ import annotations

import datetime
import os
import sys

import torch
import torch.distributed as dist

RANK = 0
WORLD = 1


def init(gpu: int = 0):
    """Bind this process to a GPU. Under torchrun, --gpu is ignored."""
    global RANK, WORLD
    RANK = int(os.environ.get("RANK", 0))
    WORLD = int(os.environ.get("WORLD_SIZE", 1))
    if WORLD > 1:
        if RANK != 0:
            sys.stdout = open(os.devnull, "w")
        local = int(os.environ["LOCAL_RANK"])
        device = torch.device("cuda", local)
        torch.cuda.set_device(device)
        try:
            dist.init_process_group(
                backend="nccl",
                device_id=device,
                timeout=datetime.timedelta(hours=48),
            )
        except TypeError:
            dist.init_process_group(
                backend="nccl",
                timeout=datetime.timedelta(hours=48),
            )
        dist.barrier()
    else:
        device = torch.device("cuda", gpu)
        torch.cuda.set_device(device)
    return RANK, WORLD, device


def is_main() -> bool:
    return RANK == 0


def broadcast_params(model):
    if WORLD <= 1:
        return
    with torch.no_grad():
        for p in model.parameters():
            dist.broadcast(p, src=0)


def sync_grads(model):
    """All-reduce SUM so every rank holds the same global-batch gradient."""
    if WORLD <= 1:
        return
    works = [
        dist.all_reduce(p.grad, async_op=True)
        for p in model.parameters()
        if p.grad is not None
    ]
    for w in works:
        w.wait()


def avg_tensor(t: torch.Tensor) -> torch.Tensor:
    if WORLD <= 1:
        return t
    dist.all_reduce(t, op=dist.ReduceOp.AVG)
    return t


def destroy():
    if WORLD > 1 and dist.is_initialized():
        dist.destroy_process_group()

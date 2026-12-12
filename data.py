"""Pre-tokenized FineWeb loader and full-split evaluator.

Copied from data-constrained-baselines/model.py so val NLL is on the same
sequences, with the same reduction (mean token CE + bits per byte).
"""
from __future__ import annotations

import math

import torch
import torch.distributed as dist


def load_all_seqs(filepath, T):
    data = torch.load(filepath, weights_only=True)
    chunks = data["chunks"]
    valid_counts = data["valid_counts"]
    file_B = data["batch_size"]
    sequence_size = data["sequence_size"]
    file_T = sequence_size - 1
    all_seqs = []
    for chunk, vc in zip(chunks, valid_counts):
        rows = chunk.view(file_B, sequence_size)[:vc]
        all_seqs.append(rows)
    full_seqs = torch.cat(all_seqs, dim=0).long()
    if T == file_T:
        return full_seqs
    assert T < file_T and file_T % T == 0, (
        f"Target T={T} must be <= file_T={file_T} and file_T must be a multiple of T"
    )
    split_factor = file_T // T
    sub_seqs = [full_seqs[:, i * T: i * T + T + 1] for i in range(split_factor)]
    return torch.cat(sub_seqs, dim=0)


def sequence_partition_ids(seqs, n_partitions=2, seed=0):
    """Deterministic content hash of each sequence → {0, …, n_partitions−1}.

    Mixes a few token positions so the split is i.i.d. w.r.t. FineWeb file
    order, not a contiguous cut. Do not use Python's `hash()` (randomized).
    """
    T = seqs.size(1)
    positions = [0, 1, 2, T // 4, T // 2, (3 * T) // 4, max(T - 2, 0), T - 1]
    coefs = (
        0x9E3779B1,
        0x85EBCA77,
        0xC2B2AE3D,
        0x27D4EB2F,
        0x165667B1,
        0x85EBCA6B,
        0xC2B2AE35,
        0x27D4EB2D,
    )
    h = torch.zeros(seqs.size(0), dtype=torch.int64)
    for pos, a in zip(positions, coefs):
        h = torch.bitwise_xor(h, seqs[:, pos].to(torch.int64) * a)
    h = h + int(seed) * 0x9E3779B1
    h = torch.bitwise_and(h, 0x7FFFFFFFFFFFFFFF)
    return h % n_partitions


def split_partition_seqs(all_seqs, n_partitions, seed, B, world_size):
    """Hash-split sequences, then drop so every partition has the same usable N."""
    ids = sequence_partition_ids(all_seqs, n_partitions, seed)
    raw = [(ids == p).sum().item() for p in range(n_partitions)]
    seqs_per_step = B * world_size
    n_keep = min((ids == p).sum().item() for p in range(n_partitions))
    n_keep = (n_keep // seqs_per_step) * seqs_per_step
    parts = []
    for p in range(n_partitions):
        part = all_seqs[ids == p][:n_keep]
        parts.append(part.contiguous())
    return parts, raw, n_keep


class DataLoader:
    """Per-epoch shuffle; rank-sharded under torchrun. Yields (x, y, epoch)."""

    def __init__(self, filepath, B, T, rank=0, world_size=1, device="cuda", seed=0,
                 seqs=None):
        all_seqs = seqs if seqs is not None else load_all_seqs(filepath, T)
        seqs_per_step = B * world_size
        num_steps = len(all_seqs) // seqs_per_step
        usable = num_steps * seqs_per_step
        self.all_seqs = all_seqs[:usable]
        self.B = B
        self.rank = rank
        self.world_size = world_size
        self.num_steps = num_steps
        self.seqs_per_step = seqs_per_step
        self.total_tokens = usable * T
        self.device = device
        self.seed = seed
        self.pos = 0
        self.epoch = 1
        self._shuffle_and_shard()

    def _shuffle_and_shard(self):
        g = torch.Generator()
        g.manual_seed(self.seed * 1000003 + self.epoch)
        perm = torch.randperm(len(self.all_seqs), generator=g)
        shuffled = self.all_seqs[perm]
        shaped = shuffled.view(self.num_steps, self.world_size, self.B, -1)
        self.rank_data = shaped[:, self.rank].contiguous()

    def __iter__(self):
        return self

    def __next__(self):
        if self.pos >= self.num_steps:
            self.pos = 0
            self.epoch += 1
            self._shuffle_and_shard()
        batch = self.rank_data[self.pos].to(self.device, non_blocking=True)
        self.pos += 1
        return batch[:, :-1].contiguous(), batch[:, 1:].contiguous(), self.epoch


@torch.no_grad()
def evaluate(model, loader, steps, token_bytes):
    """(bits per byte, mean cross-entropy) over `steps` batches."""
    dev = model.get_device()
    total_nats = torch.tensor(0.0, dtype=torch.float32, device=dev)
    total_bytes = torch.tensor(0, dtype=torch.int64, device=dev)
    total_loss = torch.tensor(0.0, dtype=torch.float32, device=dev)
    total_tokens = torch.tensor(0, dtype=torch.int64, device=dev)
    for _ in range(steps):
        x, y, _ = next(loader)
        loss2d = model(x, y, loss_reduction="none").view(-1)
        y = y.view(-1)
        mask = y != -1
        total_loss += loss2d[mask].sum()
        total_tokens += mask.sum()
        num_bytes2d = token_bytes[y]
        total_nats += (loss2d * (num_bytes2d > 0)).sum()
        total_bytes += num_bytes2d.sum()
    if dist.is_initialized():
        for t in (total_nats, total_bytes, total_loss, total_tokens):
            dist.all_reduce(t)
    total_nats, total_bytes = total_nats.item(), total_bytes.item()
    total_loss, total_tokens = total_loss.item(), total_tokens.item()
    bpb = total_nats / (math.log(2) * total_bytes) if total_bytes > 0 else float("inf")
    loss = total_loss / total_tokens if total_tokens > 0 else float("inf")
    return bpb, loss

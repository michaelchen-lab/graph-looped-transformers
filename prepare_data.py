#!/usr/bin/env python3
"""Fetch + pre-tokenize FineWeb into the hash-locked 30M train / 5M val splits.

Byte-identical to data-constrained-baselines `data.py --size 30M`. Certified
`00_baseline` 3.9338 and every graph arm were measured on these files.

    python prepare_data.py --size 30M          # tokenize if missing, then verify
    python prepare_data.py --size 30M --verify # hashes only; fail if missing/mismatch
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np
import tiktoken
import torch
from datasets import load_dataset
from tqdm import tqdm

import glt.paths as paths

SEQUENCE_LENGTH = 2048
SEQUENCE_SIZE = SEQUENCE_LENGTH + 1
BATCH_SIZE = 16

BUDGETS = {
    "5M": (5_000_000, 1_000_000),
    "30M": (30_000_000, 5_000_000),
    "100M": (100_000_000, 10_000_000),
}

# 5M / 100M hashes from data-constrained-baselines (not used in this study).
EXPECTED_HASHES = {
    **paths.EXPECTED_HASHES,
    "5M": {
        "fineweb_val.pt": "3d96cdc3b2a619d3985221ac0b1a8091c51c506cc69d3e39bc74f0033d23e8e9",
        "fineweb_train.pt": "58bcfac4502e52d65c3281a6fff6e0fa4b3d0b4fc8c9ee3b62d50f2499ae0c96",
    },
    "100M": {
        "fineweb_val.pt": "80e7e430d3a7d10892c2ff32579370c5b65fbe833579d7ea5d55cbd0504c8462",
        "fineweb_train.pt": "e7e089aedbccb6865ce76c78453fa473c823969846fccd4000f5f13aef54e70e",
    },
}


def tokenize_documents(dataset_iter, encoder, total_tokens):
    eot = encoder._special_tokens["<|endoftext|>"]
    tokens = []
    pbar = tqdm(total=total_tokens, unit="tok")
    for doc in dataset_iter:
        doc_tokens = [eot] + encoder.encode_ordinary(doc["text"])
        tokens.extend(doc_tokens)
        pbar.update(len(doc_tokens))
        if len(tokens) >= total_tokens:
            tokens = tokens[:total_tokens]
            break
    pbar.close()
    return tokens


def create_sequences(tokens, sequence_size):
    tokens = np.array(tokens, dtype=np.uint16)
    num_sequences = len(tokens) // sequence_size
    tokens = tokens[:num_sequences * sequence_size]
    return tokens.reshape(num_sequences, sequence_size)


def write_datafile(filename, sequences, batch_size):
    if len(sequences) == 0:
        print(f"Warning: no sequences to write to {filename}")
        return
    sequence_size = sequences.shape[1]
    num_sequences = sequences.shape[0]
    num_full_batches = num_sequences // batch_size
    leftover = num_sequences % batch_size
    chunks, valid_counts = [], []
    for i in range(num_full_batches):
        start = i * batch_size
        chunks.append(sequences[start:start + batch_size].reshape(-1))
        valid_counts.append(batch_size)
    if leftover > 0:
        leftover_data = sequences[num_full_batches * batch_size:]
        padding = np.zeros((batch_size - leftover, sequence_size), dtype=np.uint16)
        chunks.append(np.concatenate([leftover_data, padding], axis=0).reshape(-1))
        valid_counts.append(leftover)
    print(f"Writing {len(chunks):,} chunks to {filename}")
    torch.save({
        "chunks": [torch.from_numpy(chunk.copy()) for chunk in chunks],
        "valid_counts": valid_counts,
        "batch_size": batch_size,
        "sequence_size": sequence_size,
    }, filename)


def verify_hash(filepath, size):
    basename = os.path.basename(filepath)
    actual = paths.sha256_file(filepath)
    expected = EXPECTED_HASHES.get(size, {}).get(basename)
    if expected is None:
        print(f"  Hash for {basename}: {actual}")
        return True
    if actual == expected:
        print(f"  Hash OK for {basename}: {actual}")
        return True
    print(f"  HASH MISMATCH for {basename}!")
    print(f"    expected: {expected}")
    print(f"    actual:   {actual}")
    return False


def preprocess(train_tokens, val_tokens, local_dir, size, force=False):
    train_path = os.path.join(local_dir, "fineweb_train.pt")
    val_path = os.path.join(local_dir, "fineweb_val.pt")
    if not force and os.path.exists(train_path) and os.path.exists(val_path):
        print(f"Dataset already present in {local_dir}/ — nothing to do "
              f"(pass --force to re-tokenize).")
        ok_v = verify_hash(val_path, size)
        ok_t = verify_hash(train_path, size)
        if not (ok_v and ok_t):
            sys.exit(1)
        return

    encoder = tiktoken.get_encoding("gpt2")
    print(f"{'=' * 60}")
    print("Preprocessing FineWeb with GPT-2 tokenizer")
    print(f"Val:   {val_tokens:>13,} raw tokens")
    print(f"Train: {train_tokens:>13,} raw tokens")
    print(f"Output: {local_dir}/")
    print(f"{'=' * 60}")
    os.makedirs(local_dir, exist_ok=True)

    dataset = load_dataset(
        "HuggingFaceFW/fineweb", name="sample-10BT", split="train", streaming=True,
    )
    dataset_iter = iter(dataset)

    print(f"\nTokenizing val ({val_tokens:,} tokens)...")
    val_raw = tokenize_documents(dataset_iter, encoder, val_tokens)
    val_sequences = create_sequences(val_raw, SEQUENCE_SIZE)
    np.random.seed(42)
    np.random.shuffle(val_sequences)

    print(f"\nTokenizing train ({train_tokens:,} tokens)...")
    train_raw = tokenize_documents(dataset_iter, encoder, train_tokens)
    train_sequences = create_sequences(train_raw, SEQUENCE_SIZE)
    np.random.seed(43)
    np.random.shuffle(train_sequences)

    write_datafile(val_path, val_sequences, BATCH_SIZE)
    write_datafile(train_path, train_sequences, BATCH_SIZE)
    ok_v = verify_hash(val_path, size)
    ok_t = verify_hash(train_path, size)
    if not (ok_v and ok_t):
        # Streaming the dataset alongside torch aborts in C++ shutdown.
        os._exit(1)
    print(f"\nDone! Files saved to {local_dir}/")
    os._exit(0)


def main():
    parser = argparse.ArgumentParser(
        description="Preprocess FineWeb with the GPT-2 tokenizer",
    )
    parser.add_argument("--size", type=str, default="30M")
    parser.add_argument("--train_tokens", type=int, default=None)
    parser.add_argument("--val_tokens", type=int, default=None)
    parser.add_argument("--local_dir", type=str, default=None)
    parser.add_argument("--force", action="store_true")
    parser.add_argument(
        "--verify", action="store_true",
        help="Only check hashes. Exit 1 if files are missing or mismatch.",
    )
    args = parser.parse_args()
    default_tokens = BUDGETS.get(args.size)
    train_tokens = args.train_tokens if args.train_tokens is not None else (
        None if default_tokens is None else default_tokens[0]
    )
    val_tokens = args.val_tokens if args.val_tokens is not None else (
        None if default_tokens is None else default_tokens[1]
    )
    if train_tokens is None or val_tokens is None:
        parser.error(
            f"--size '{args.size}' is not in BUDGETS {sorted(BUDGETS)}; "
            f"pass --train_tokens and --val_tokens."
        )
    local_dir = args.local_dir or paths.data_dir(args.size)
    if args.verify:
        ok, msg = paths.verify_data(args.size)
        print(msg)
        sys.exit(0 if ok else 1)
    preprocess(
        train_tokens=train_tokens, val_tokens=val_tokens,
        local_dir=local_dir, size=args.size, force=args.force,
    )


if __name__ == "__main__":
    main()

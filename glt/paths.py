"""Data and run locations. Train/val are the hash-locked FineWeb 30M files.

Defaults live inside the clone:

    data/fineweb_data_30M/{fineweb_train,fineweb_val}.pt   (python prepare_data.py --size 30M)
    runs/<arm>/{train.log,result.json}                     (python launch.py ...)

Override per machine:

    export FINEWEB_DATA_ROOT=/path/to/shared/data     # holds fineweb_data_30M/
    export FUNCTION_GROW_RUN_ROOT=/path/to/runs
"""
from __future__ import annotations

import hashlib
import os
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

DATA_ROOT = os.environ.get("FINEWEB_DATA_ROOT", os.path.join(REPO, "data"))
RUN_ROOT = os.environ.get(
    "FUNCTION_GROW_RUN_ROOT",
    os.path.join(REPO, "runs"),
)
PYTHON = os.environ.get("CONV30M_PYTHON", sys.executable)

# Same SHA-256 locks as data-constrained-baselines. Certified 00 and every
# graph arm were measured on these bytes.
EXPECTED_HASHES = {
    "30M": {
        "fineweb_val.pt": (
            "469643aebd5e1813cd39d7963957fe762981f295bc5fe2b971eacc51602db548"
        ),
        "fineweb_train.pt": (
            "030b9ec00e60e304f2bb7660fa9966751206e2f7e6cb499635b1f121d08a1ac9"
        ),
    },
}


def data_dir(size="30M"):
    return os.path.join(DATA_ROOT, f"fineweb_data_{size}")


def train_file(size="30M"):
    return os.path.join(data_dir(size), "fineweb_train.pt")


def val_file(size="30M"):
    return os.path.join(data_dir(size), "fineweb_val.pt")


def sha256_file(filepath):
    h = hashlib.sha256()
    with open(filepath, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_data(size="30M"):
    """Check train/val hashes. Returns (ok, message).

    Set SKIP_DATA_HASH=1 to skip (not recommended for published numbers).
    """
    if os.environ.get("SKIP_DATA_HASH", "").strip() in ("1", "true", "yes"):
        return True, "SKIP_DATA_HASH=1; not checking FineWeb SHA-256"
    expected = EXPECTED_HASHES.get(size, {})
    missing = []
    mismatched = []
    checked = []
    for name, path in (("fineweb_train.pt", train_file(size)),
                       ("fineweb_val.pt", val_file(size))):
        if not os.path.isfile(path):
            missing.append(path)
            continue
        want = expected.get(name)
        if want is None:
            continue
        got = sha256_file(path)
        if got != want:
            mismatched.append(f"{path}\n    expected {want}\n    actual   {got}")
        else:
            checked.append(name)
    if missing:
        shown = "\n  ".join(missing)
        return False, (
            f"FineWeb {size} files not found:\n  {shown}\n"
            f"Run `python prepare_data.py --size {size}` or set "
            f"FINEWEB_DATA_ROOT to a directory that contains "
            f"fineweb_data_{size}/."
        )
    if mismatched:
        return False, (
            "FineWeb SHA-256 mismatch — this is not the locked 30M cell "
            "used for certified 00_baseline 3.9338:\n  "
            + "\n  ".join(mismatched)
        )
    return True, f"FineWeb {size} hashes OK ({', '.join(checked)})"


def lab_launch_allowed():
    return os.environ.get("FUNCTION_GROW_HUNT", "").strip().lower() in (
        "1", "true", "yes",
    )


def require_lab_launch(script: str) -> None:
    """Lab refill scripts launch GPU jobs. Opt in with FUNCTION_GROW_HUNT=1."""
    if lab_launch_allowed():
        return
    sys.stderr.write(
        f"{script} launches GPU jobs on this machine. "
        "Set FUNCTION_GROW_HUNT=1 to opt in. "
        "For published 30M numbers use "
        "`python launch.py --certified-00` or `--graph-arms`.\n"
    )
    raise SystemExit(2)

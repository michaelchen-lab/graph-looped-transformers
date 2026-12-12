"""3-axis coordinate descent of the Huginn looping baseline.

Tune lr × epochs × WD only. Global batch frozen at 65,536. Cells are
locked in glt/huginn_cd_configs.py (r=12, concat, dbs=8 / accum=1 on 4 GPUs).

One process owns one or more sizes and fills every free 4-GPU pack:

    python scripts/search_huginn.py --sizes S,M --gpus 0,1,2,3 --nproc 4
    python scripts/search_huginn.py --sizes XL --gpus 0,1,2,3,4,5,6,7 --nproc 4

Each finished run rewrites HUGINN_CD_RESULTS.md. Concurrent searches
lock that rewrite and keep rows they do not own (including the certified
L leaderboard).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import signal
import subprocess
import sys
import time

if hasattr(signal, "SIGHUP"):
    signal.signal(signal.SIGHUP, signal.SIG_IGN)

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import glt.huginn_cd_configs as cfg
import glt.paths as paths
from glt.graph_cd_configs import neighbors as cd_neighbors

TRAIN = os.path.join(HERE, "train.py")
FREE_MEM_MIB = 3000
RUN_ROOT = os.path.join(paths.RUN_ROOT, "huginn_cd_30M")
RESULTS_PATH = os.path.join(HERE, "HUGINN_CD_RESULTS.md")
# Beside the markdown so two run directories lock the same rewrite.
RESULTS_LOCK = RESULTS_PATH + ".lock"

_RUN_RE = re.compile(r"^huginn(S|M|L|XL)_")
_CERT_OLD = re.compile(
    r"^Certified:\s+`(huginn(S|M|L|XL)_[^`]+)`\s+final val\s+([0-9.]+)"
)
_CERT_NEW = re.compile(
    r"^- \*\*(S|M|L|XL)\*\*: `(huginn(?:S|M|L|XL)_[^`]+)`\s+final val\s+([0-9.]+)"
)
_SEARCH_NEW = re.compile(
    r"^- (S|M|L|XL): searching, center `(huginn(?:S|M|L|XL)_[^`]*)`"
)


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sizes", type=str, default="L")
    ap.add_argument("--run-name", type=str, default="huginn_cd_30M",
                    help="Subdir of FUNCTION_GROW_RUN_ROOT. Separate names "
                         "do not share trials or search state.")
    ap.add_argument("--gpus", type=str, default="0,1,2,3,4,5,6,7")
    ap.add_argument("--nproc", type=int, default=cfg.NPROC)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--poll", type=float, default=30.0)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--status", action="store_true")
    ap.add_argument("--no-wait", action="store_true")
    return ap.parse_args()


def cuda_visible_physical():
    """Physical GPU ids from the job's CUDA_VISIBLE_DEVICES, or None."""
    raw = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    if not raw.strip():
        return None
    out = []
    for x in raw.split(","):
        x = x.strip()
        if x == "":
            continue
        out.append(int(x))
    return out or None


# Frozen at process start so launch() can remap pack-local 0..k-1 back to
# the Slurm-assigned physical ids (node-sharing on gpuH200x8).
PARENT_VISIBLE = cuda_visible_physical()


def gpu_memory_used():
    out = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=index,memory.used",
         "--format=csv,noheader,nounits"],
        text=True,
    )
    used = {}
    for line in out.strip().splitlines():
        idx, mem = [x.strip() for x in line.split(",")]
        used[int(idx)] = float(mem)
    if PARENT_VISIBLE is None:
        return used
    remapped = {}
    for i, phys in enumerate(PARENT_VISIBLE):
        remapped[i] = used.get(phys, used.get(i, 0.0))
    return remapped


def packs_from_gpus(gpus, nproc):
    if nproc < 1:
        sys.exit("--nproc must be >= 1")
    if len(gpus) % nproc != 0:
        sys.exit(f"{len(gpus)} GPUs not divisible by --nproc {nproc}")
    return [tuple(gpus[i:i + nproc]) for i in range(0, len(gpus), nproc)]


def state_path(sizes):
    if sizes == ["L"]:
        return os.path.join(RUN_ROOT, "search_state.json")
    tag = "".join(sizes)
    return os.path.join(RUN_ROOT, f"search_state_{tag}.json")


def hkey(size, h, seed=0):
    return cfg.run_id(h["lr"], h["epochs"], h["wd"], seed=seed, size=f"huginn{size}")


def size_of_run(name):
    m = _RUN_RE.match(name or "")
    return m.group(1) if m else ""


def run_dir(rid):
    return os.path.join(RUN_ROOT, rid)


def result_path(rid):
    return os.path.join(run_dir(rid), "result.json")


def done(rid):
    return os.path.isfile(result_path(rid))


def load_result(rid):
    with open(result_path(rid)) as f:
        return json.load(f)


def cd_loss(rid):
    r = load_result(rid)
    v = float(r.get("cd_val_loss", r["val_loss"]))
    if not math.isfinite(v):
        raise ValueError(f"non-finite val in {rid}")
    return v


def live(rid):
    needle = rid.encode()
    pid_path = os.path.join(run_dir(rid), "pid")
    pids = []
    if os.path.isfile(pid_path):
        try:
            pids.append(int(open(pid_path).read().strip().split()[0]))
        except (OSError, ValueError):
            pass
    if os.path.isdir("/proc"):
        for name in os.listdir("/proc"):
            if name.isdigit():
                pids.append(int(name))
    seen = set()
    for pid in pids:
        if pid in seen:
            continue
        seen.add(pid)
        try:
            raw = open(f"/proc/{pid}/cmdline", "rb").read()
        except OSError:
            continue
        if needle in raw and (
            b"train.py" in raw
            or b"distributed.run" in raw
            or b"torchrun" in raw
        ):
            try:
                os.kill(pid, 0)
            except ProcessLookupError:
                continue
            except PermissionError:
                return True
            return True
    return False


def estimated_secs(size, epochs):
    return cfg.COMPILE_SECS + cfg.SECS_PER_EPOCH[size] * float(epochs)


def train_cmd(h, seed=0, nproc=cfg.NPROC, size="L"):
    rid = hkey(size, h, seed)
    rd = run_dir(rid)
    cell = cfg.HUGINN_SIZES[size]
    cmd = [
        paths.PYTHON, "-u", "-m", "torch.distributed.run",
        "--standalone",
        f"--nproc_per_node={nproc}",
        TRAIN,
        "--size", "30M",
        "--start-layers", str(cell["start_layers"]),
        "--epochs", str(h["epochs"]),
        "--cosine-epochs", str(h["epochs"]),
        "--total-batch-size", str(int(h["bs"])),
        "--device-batch-size", str(cell["device_batch_size"]),
        "--weight-decay", str(h["wd"]),
        "--lr", str(h["lr"]),
        "--seed", str(seed),
        "--save-result", os.path.join(rd, "result.json"),
        *cfg.METHOD_FLAGS,
        *cfg.arch_flags(cell),
    ]
    return cmd, rid, rd


def launch(cmd, rd, pack, threads, master_port):
    os.makedirs(rd, exist_ok=True)
    with open(os.path.join(rd, "cmd.txt"), "w") as f:
        f.write(" ".join(cmd) + "\n")
    with open(os.path.join(rd, "gpus.txt"), "w") as f:
        f.write(",".join(str(g) for g in pack) + "\n")
    logf = open(os.path.join(rd, "train.log"), "w")
    if PARENT_VISIBLE is None:
        vis = ",".join(str(g) for g in pack)
    else:
        vis = ",".join(str(PARENT_VISIBLE[g]) for g in pack)
    env = dict(
        os.environ,
        CUDA_VISIBLE_DEVICES=vis,
        OMP_NUM_THREADS=str(threads),
        MKL_NUM_THREADS=str(threads),
        MASTER_PORT=str(master_port),
    )
    full = list(cmd)
    try:
        i = full.index("--standalone")
        full[i + 1:i + 1] = ["--master_port", str(master_port)]
    except ValueError:
        full[3:3] = ["--master_port", str(master_port)]
    proc = subprocess.Popen(
        full, stdout=logf, stderr=subprocess.STDOUT, env=env, cwd=HERE,
        start_new_session=True,
    )
    with open(os.path.join(rd, "pid"), "w") as f:
        f.write(str(proc.pid) + "\n")
    return proc, logf


def write_state(path, state):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(state, f, indent=2)
    os.replace(tmp, path)


def _cells(line):
    return [c.strip() for c in line.strip().strip("|").split("|")]


def _num(text):
    text = text.replace(",", "").strip()
    if text == "":
        return None
    try:
        return float(text)
    except ValueError:
        return None


def parse_leaderboard(text):
    """Rows and certified lines already in HUGINN_CD_RESULTS.md."""
    rows = {}
    cert = {}
    for line in text.splitlines():
        m = _CERT_OLD.match(line.strip())
        if m:
            cert[m.group(2)] = {
                "certified": True,
                "center": m.group(1),
                "center_loss": float(m.group(3)),
            }
            continue
        m = _CERT_NEW.match(line.strip())
        if m:
            cert[m.group(1)] = {
                "certified": True,
                "center": m.group(2),
                "center_loss": float(m.group(3)),
            }
            continue
        m = _SEARCH_NEW.match(line.strip())
        if m:
            cert.setdefault(m.group(1), {
                "certified": False,
                "center": m.group(2),
                "center_loss": None,
            })
            continue
        if not line.startswith("|") or line.startswith("|---") or "final val" in line:
            continue
        cells = _cells(line)
        if len(cells) < 9:
            continue
        if cells[2].startswith("`"):
            # Legacy L table: no size column.
            run = cells[2].strip("`")
            size = size_of_run(run)
            n_i, r_i, ep_i, lr_i, wd_i, bs_i, dbs_i = 3, 4, 5, 6, 7, 8, 9
            min_i = 1
            fv = _num(cells[0])
        elif len(cells) >= 10 and cells[3].startswith("`"):
            run = cells[3].strip("`")
            size = cells[2] or size_of_run(run)
            n_i, r_i, ep_i, lr_i, wd_i, bs_i, dbs_i = 4, 5, 6, 7, 8, 9, 10
            min_i = 1
            fv = _num(cells[0])
        else:
            continue
        if fv is None or not run:
            continue
        rows[run] = {
            "fv": fv,
            "mv": _num(cells[min_i]) if min_i < len(cells) else None,
            "size": size,
            "name": run,
            "n": cells[n_i] if n_i < len(cells) else "",
            "r": cells[r_i] if r_i < len(cells) else "",
            "ep": cells[ep_i] if ep_i < len(cells) else "",
            "lr": cells[lr_i] if lr_i < len(cells) else "",
            "wd": cells[wd_i] if wd_i < len(cells) else "",
            "bs": cells[bs_i] if bs_i < len(cells) else "",
            "dbs": cells[dbs_i] if dbs_i < len(cells) else "",
        }
    return rows, cert


def rows_from_disk():
    rows = {}
    if not os.path.isdir(RUN_ROOT):
        return rows
    for name in os.listdir(RUN_ROOT):
        p = os.path.join(RUN_ROOT, name, "result.json")
        if not os.path.isfile(p):
            continue
        try:
            r = json.load(open(p))
            fv = float(r.get("cd_val_loss", r.get("val_loss")))
        except (OSError, ValueError, TypeError, json.JSONDecodeError, KeyError):
            continue
        args = r.get("args") or {}
        mv = r.get("best_full_val")
        try:
            mv = float(mv)
        except (TypeError, ValueError):
            mv = None
        n = r.get("params")
        rows[name] = {
            "fv": fv,
            "mv": mv,
            "size": size_of_run(name),
            "name": name,
            "n": f"{int(n):,}" if isinstance(n, int) else (str(n) if n else ""),
            "r": _fmt_num(args.get("huginn_r") or r.get("huginn_r") or 12),
            "ep": _fmt_num(args.get("epochs")),
            "lr": _fmt_num(args.get("lr")),
            "wd": _fmt_num(args.get("weight_decay")),
            "bs": _fmt_num(args.get("total_batch_size"), integer=True),
            "dbs": _fmt_num(args.get("device_batch_size"), integer=True),
        }
    return rows


def _fmt_num(v, integer=False):
    if isinstance(v, bool) or v is None:
        return ""
    if isinstance(v, (int, float)):
        if integer:
            return str(int(v))
        return f"{v:g}"
    return str(v)


def _fmt_cell(v, digits=None):
    if v is None or v == "":
        return ""
    if digits is not None and isinstance(v, (int, float)) and math.isfinite(v):
        return f"{v:.{digits}f}"
    if isinstance(v, float) and not math.isfinite(v):
        return "nan"
    return str(v)


def write_leaderboard(state, sizes):
    """Merge this search into HUGINN_CD_RESULTS.md without dropping other sizes."""
    os.makedirs(RUN_ROOT, exist_ok=True)
    try:
        import fcntl
    except ImportError:
        _write_leaderboard_locked(state, sizes)
        return
    with open(RESULTS_LOCK, "a+") as lockf:
        fcntl.flock(lockf.fileno(), fcntl.LOCK_EX)
        try:
            _write_leaderboard_locked(state, sizes)
        finally:
            fcntl.flock(lockf.fileno(), fcntl.LOCK_UN)


def _write_leaderboard_locked(state, sizes):
    prev_text = ""
    if os.path.isfile(RESULTS_PATH):
        with open(RESULTS_PATH) as f:
            prev_text = f.read()
    rows, cert = parse_leaderboard(prev_text)
    for name, row in rows_from_disk().items():
        rows[name] = row
    for s in sizes:
        st = state["sizes"].get(s, {})
        nxt = {
            "certified": bool(st.get("certified")),
            "center": st.get("center") or "",
            "center_loss": st.get("center_loss"),
        }
        prev = cert.get(s)
        # A second XL search must not wipe a certification already on disk.
        if prev and prev.get("certified") and not nxt["certified"]:
            continue
        if (
            prev and prev.get("certified") and nxt["certified"]
            and isinstance(prev.get("center_loss"), (int, float))
            and isinstance(nxt.get("center_loss"), (int, float))
            and nxt["center_loss"] > prev["center_loss"]
        ):
            continue
        cert[s] = nxt
    ordered = sorted(
        rows.values(),
        key=lambda r: (
            not isinstance(r["fv"], (int, float)) or not math.isfinite(r["fv"]),
            r["fv"] if isinstance(r["fv"], (int, float)) and math.isfinite(r["fv"]) else 0.0,
        ),
    )
    lines = [
        "# Huginn recurrent-depth 30M — 3-axis CD leaderboard",
        "",
        "Objective is **final val loss** (cosine to 0). Batch frozen at 65,536.",
        "Tune lr × epochs × WD only. Architecture locked per size, **r=12**, "
        "concat inject, random s0, full BPTT.",
        "S (1, 1, 1) d=512 core FF 9388. M (1, 3, 1) d=768 core FF 11606. "
        "L (2, 5, 2) d=1280 core FF 10295. XL (4, 8, 3) d=2048 core FF 8149.",
        "4-GPU packs, `--device-batch-size 8` (grad_accum=1).",
        "",
        "| final val | min full val | size | run | N | r | ep | lr | wd | bs | dbs |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for row in ordered:
        fv = row["fv"]
        mv = row["mv"]
        lines.append(
            "| {fv} | {mv} | {size} | `{name}` | {n} | {r} | {ep} | {lr} | {wd} | {bs} | {dbs} |".format(
                fv=_fmt_cell(fv, 4),
                mv=_fmt_cell(mv, 4) if isinstance(mv, (int, float)) else "",
                size=row.get("size") or "",
                name=row["name"],
                n=row.get("n") or "",
                r=row.get("r") or "",
                ep=row.get("ep") or "",
                lr=row.get("lr") or "",
                wd=row.get("wd") or "",
                bs=row.get("bs") or "",
                dbs=row.get("dbs") or "",
            )
        )
    lines.append("")
    lines.append("Certified per size:")
    lines.append("")
    report = list(dict.fromkeys(list(cfg.SIZE_ORDER) + list(cert)))
    for s in report:
        st = cert.get(s)
        if not st or not st.get("center"):
            continue
        if st.get("certified"):
            loss = st.get("center_loss")
            loss_s = f"{loss:.4f}" if isinstance(loss, (int, float)) else "?"
            lines.append(f"- **{s}**: `{st['center']}`  final val {loss_s}")
        else:
            lines.append(f"- {s}: searching, center `{st['center']}`")
    lines.append("")
    os.makedirs(os.path.dirname(RESULTS_PATH), exist_ok=True)
    tmp = RESULTS_PATH + ".tmp"
    with open(tmp, "w") as f:
        f.write("\n".join(lines) + "\n")
    os.replace(tmp, RESULTS_PATH)


def fresh_size(seed):
    h = dict(cfg.CD_SEED)
    return {
        "center": None,  # filled by caller once size is known
        "center_h": h,
        "certified": False,
        "center_loss": None,
        "queued": [],
    }


def default_state(sizes, seed):
    state = {"sizes": {}, "failed": []}
    for s in sizes:
        st = fresh_size(seed)
        st["center"] = hkey(s, st["center_h"], seed)
        state["sizes"][s] = st
    return state


def active_order(sizes):
    return [s for s in cfg.SIZE_ORDER if s in sizes]


def apply_run_name(name):
    global RUN_ROOT
    name = str(name).strip().strip("/")
    if not name or "/" in name or name.startswith("."):
        sys.exit(f"invalid --run-name {name!r}")
    RUN_ROOT = os.path.join(paths.RUN_ROOT, name)


def main():
    args = parse_args()
    apply_run_name(args.run_name)
    sizes = [s.strip() for s in args.sizes.split(",") if s.strip()]
    for s in sizes:
        if s not in cfg.HUGINN_SIZES:
            sys.exit(f"unknown size {s}; choose from {list(cfg.SIZE_ORDER)}")
    if args.nproc != cfg.NPROC:
        sys.stderr.write(
            f"warning: --nproc {args.nproc} != locked {cfg.NPROC}; "
            f"dbs={cfg.DEVICE_BATCH_SIZE} assumes 4 GPUs for accum=1\n"
        )
    allowed = [int(x) for x in args.gpus.split(",") if x.strip() != ""]
    packs = packs_from_gpus(allowed, args.nproc)
    seed = args.seed
    spath = state_path(sizes)

    if os.path.isfile(spath):
        state = json.load(open(spath))
        state.setdefault("sizes", {})
        state.setdefault("failed", [])
        for s in sizes:
            if s not in state["sizes"]:
                st = fresh_size(seed)
                st["center"] = hkey(s, st["center_h"], seed)
                state["sizes"][s] = st
    else:
        state = default_state(sizes, seed)

    order = active_order(sizes)

    def size_unlocked(size):
        i = order.index(size)
        if i <= 1:
            return True
        gate = order[i - 2]
        return bool(state["sizes"].get(gate, {}).get("certified"))

    def neighbors_unlocked(size):
        i = order.index(size)
        if i == 0:
            return True
        prev = order[i - 1]
        return bool(state["sizes"].get(prev, {}).get("certified"))

    def try_certify(size):
        st = state["sizes"][size]
        if st["certified"]:
            return
        cand_h = [st["center_h"]] + cd_neighbors(st["center_h"])
        cand = []
        for h in cand_h:
            rid_c = hkey(size, h, seed)
            if live(rid_c):
                return
            if rid_c in state["failed"]:
                continue
            if not done(rid_c):
                return
            try:
                cand.append((cd_loss(rid_c), h, rid_c))
            except (TypeError, ValueError, KeyError):
                continue
        if not cand:
            return
        cand.sort(key=lambda x: x[0])
        best_loss, best_h, best_id = cand[0]
        st["center_loss"] = best_loss
        if best_id == st["center"]:
            st["certified"] = True
            print(f"  CERTIFIED {size}  {best_id}  val={best_loss:.4f}", flush=True)
        else:
            print(
                f"  MOVE {size}  {st['center']} -> {best_id}  "
                f"val={best_loss:.4f}",
                flush=True,
            )
            st["center"] = best_id
            st["center_h"] = best_h
        write_state(spath, state)
        write_leaderboard(state, sizes)

    def pending_for(size):
        if not size_unlocked(size):
            return []
        st = state["sizes"][size]
        if st["certified"]:
            return []
        jobs = [st["center_h"]]
        if neighbors_unlocked(size):
            jobs = jobs + cd_neighbors(st["center_h"])
            if done(st["center"]):
                try:
                    best_h, best_loss = st["center_h"], cd_loss(st["center"])
                except (TypeError, ValueError, KeyError):
                    best_h = None
                if best_h is not None:
                    for h in cd_neighbors(st["center_h"]):
                        rid = hkey(size, h, seed)
                        if not done(rid):
                            continue
                        try:
                            loss = cd_loss(rid)
                        except (TypeError, ValueError, KeyError):
                            continue
                        if loss < best_loss:
                            best_loss, best_h = loss, h
                if best_h is not None and (
                    best_h["lr"], best_h["epochs"], best_h["wd"]
                ) != (
                    st["center_h"]["lr"], st["center_h"]["epochs"],
                    st["center_h"]["wd"],
                ):
                    jobs = jobs + [best_h] + cd_neighbors(best_h)
        out = []
        seen = set()
        for h in jobs:
            h = dict(h)
            h.setdefault("bs", cfg.TOTAL_BATCH)
            rid = hkey(size, h, seed)
            if rid in seen or done(rid) or rid in state["failed"] or live(rid):
                continue
            seen.add(rid)
            is_center = rid == st["center"]
            out.append((size, h, rid, estimated_secs(size, h["epochs"]), is_center))
        return out

    def job_sort_key(job):
        size, h, rid, secs, is_center = job
        return (0 if is_center else 1, cfg.SIZE_ORDER.index(size), -int(h["epochs"]))

    def enqueue_all():
        jobs = []
        for s in sizes:
            jobs.extend(pending_for(s))
        jobs.sort(key=job_sort_key)
        return jobs

    def pack_free(pack, busy_packs):
        if pack in busy_packs:
            return False
        used = gpu_memory_used()
        return all(used.get(g, 1e9) < FREE_MEM_MIB for g in pack)

    def status_line():
        used = gpu_memory_used()
        bits = []
        for s in sizes:
            st = state["sizes"].get(s, {})
            if st.get("certified"):
                bits.append(f"{s}=certified")
            elif not size_unlocked(s):
                bits.append(f"{s}=locked")
            else:
                bits.append(f"{s}=searching")
        busy = set()
        for p in packs:
            if any(used.get(g, 1e9) >= FREE_MEM_MIB for g in p):
                busy.add(p)
        n_free = len(packs) - len(busy)
        n_pending = len(enqueue_all())
        running = len(busy)
        if all(state["sizes"].get(s, {}).get("certified") for s in sizes):
            return "certified"
        return (
            f"searching pending~={n_pending} free_packs={n_free} "
            f"running_packs={running} " + " ".join(bits)
        )

    if args.status:
        print(status_line())
        return

    if args.dry_run:
        for job in enqueue_all():
            size, h, rid, secs, is_center = job
            cmd, _, _ = train_cmd(h, seed, nproc=args.nproc, size=size)
            mark = "center" if is_center else "nbr"
            print(f"[{secs:5.0f}s] {mark:6s} {rid}")
            print(" ", " ".join(cmd))
        return

    print("Huginn 30M 3-axis CD r=12 sizes=" + ",".join(sizes))
    print(f"  train={paths.train_file('30M')}")
    print(f"  val={paths.val_file('30M')}")
    print(f"  runs={RUN_ROOT}")
    print(f"  results={RESULTS_PATH}")
    print(f"  state={spath}")
    print(f"  packs={['+'.join(map(str, p)) for p in packs]}")
    print(f"  nproc={args.nproc} dbs={cfg.DEVICE_BATCH_SIZE} "
          f"accum={cfg.grad_accum(args.nproc, cfg.DEVICE_BATCH_SIZE)}")
    print(f"Python {paths.PYTHON}")
    for s in sizes:
        st = state["sizes"][s]
        if st["certified"]:
            mark = "certified"
        elif size_unlocked(s):
            mark = "searching"
        else:
            mark = "locked"
        print(f"  {s}: {mark} center={st['center']}")
    write_state(spath, state)
    write_leaderboard(state, sizes)

    if all(state["sizes"][s]["certified"] for s in sizes):
        print("All requested sizes certified.")
        return

    if not args.no_wait:
        print(
            f"Waiting for free 4-GPU packs "
            f"(memory.used < {FREE_MEM_MIB} MiB).",
            flush=True,
        )
        while not any(pack_free(p, set()) for p in packs):
            time.sleep(args.poll)
            print(f"  still waiting  {gpu_memory_used()}", flush=True)

    threads = max(4, (os.cpu_count() or 32) // 16)
    active = {}
    n_done = 0
    t0 = time.time()

    while True:
        for s in sizes:
            try_certify(s)
        if all(state["sizes"][s]["certified"] for s in sizes) and not active:
            break

        busy_packs = set(active)
        for pack in packs:
            if not pack_free(pack, busy_packs):
                continue
            queue = [
                j for j in enqueue_all()
                if j[2] not in {a[2] for a in active.values()}
            ]
            if not queue:
                break
            size, h, rid, secs, is_center = queue[0]
            cmd, rid, rd = train_cmd(h, seed, nproc=args.nproc, size=size)
            port = 29800 + 10 * packs.index(pack) + pack[0]
            proc, logf = launch(cmd, rd, pack, threads, port)
            active[pack] = (proc, logf, rid, time.time())
            busy_packs.add(pack)
            mark = "center" if is_center else "nbr"
            print(
                f"  START pack{list(pack)} {mark} {rid}  "
                f"(~{secs / 60:.0f} min, {len(active)} running)",
                flush=True,
            )

        if not active:
            if all(state["sizes"][s]["certified"] for s in sizes):
                break
            still = enqueue_all()
            if still and not any(pack_free(p, set()) for p in packs):
                time.sleep(args.poll)
                continue
            if not still:
                time.sleep(args.poll)
                continue

        time.sleep(min(10.0, args.poll))
        for pack in list(active):
            proc, logf, rid, t_start = active[pack]
            rc = proc.poll()
            if rc is None:
                continue
            logf.close()
            elapsed = time.time() - t_start
            del active[pack]
            n_done += 1
            if rc != 0 or not done(rid):
                print(
                    f"  FAIL  pack{list(pack)} {rid} rc={rc}  "
                    f"{elapsed / 60:.1f} min",
                    flush=True,
                )
                if rid not in state["failed"]:
                    state["failed"].append(rid)
                write_state(spath, state)
            else:
                try:
                    loss = cd_loss(rid)
                except (TypeError, ValueError, KeyError):
                    print(
                        f"  FAIL  pack{list(pack)} {rid} non-finite val  "
                        f"{elapsed / 60:.1f} min",
                        flush=True,
                    )
                    if rid not in state["failed"]:
                        state["failed"].append(rid)
                    write_state(spath, state)
                    continue
                print(
                    f"  DONE  pack{list(pack)} {rid}  val={loss:.4f}  "
                    f"{elapsed / 60:.1f} min  ({n_done} finished, "
                    f"{(time.time() - t0) / 3600:.1f} h)",
                    flush=True,
                )
                write_leaderboard(state, sizes)
            try_certify(size_of_run(rid))

    write_leaderboard(state, sizes)
    print("Huginn CD finished sizes=" + ",".join(sizes), flush=True)


if __name__ == "__main__":
    main()

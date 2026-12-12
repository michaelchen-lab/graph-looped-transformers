"""3-axis coordinate descent of graph looping at 30M unique FineWeb tokens.

Tune lr × epochs × WD only. Global batch frozen at 65,536. Method HPs and
S/M/L/XL cells are locked in glt/graph_cd_configs.py.

Two concurrent 4-GPU packs on one 8×H100 node:

    python scripts/search_graph.py --gpus 0,1,2,3,4,5,6,7 --nproc 4
"""
from __future__ import annotations

import argparse
import json
import math
import os
import signal
import subprocess
import sys
import time

if hasattr(signal, "SIGHUP"):
    signal.signal(signal.SIGHUP, signal.SIG_IGN)

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import glt.graph_cd_configs as cfg
import glt.paths as paths

TRAIN = os.path.join(HERE, "train.py")
FREE_MEM_MIB = 3000
RUN_ROOT = os.path.join(paths.RUN_ROOT, "graph_cd_30M")
RESULTS_PATH = os.path.join(HERE, "GRAPH_CD_RESULTS.md")
STATE_PATH = os.path.join(RUN_ROOT, "search_state.json")


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sizes", type=str, default="S,M,L,XL")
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


def hkey(size, h, seed=0):
    return cfg.run_id(size, h["lr"], h["epochs"], h["wd"], seed=seed)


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


def train_cmd(size, h, seed=0, nproc=cfg.NPROC):
    rid = hkey(size, h, seed)
    rd = run_dir(rid)
    spec = cfg.GRAPH_CD_SIZES[size]
    cmd = [
        paths.PYTHON, "-u", "-m", "torch.distributed.run",
        "--standalone",
        f"--nproc_per_node={nproc}",
        TRAIN,
        "--size", "30M",
        "--size-tag", size,
        "--epochs", str(h["epochs"]),
        "--cosine-epochs", str(h["epochs"]),
        "--total-batch-size", str(int(h["bs"])),
        "--device-batch-size", str(spec["device_batch_size"]),
        "--weight-decay", str(h["wd"]),
        "--lr", str(h["lr"]),
        "--seed", str(seed),
        "--graph-nodes", str(spec["graph_nodes"]),
        "--graph-node-ff", str(spec["graph_node_ff"]),
        "--graph-edge-ff", str(spec["graph_edge_ff"]),
        "--save-result", os.path.join(rd, "result.json"),
        *cfg.METHOD_FLAGS,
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
    # Insert master_port after --standalone so two packs do not collide.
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


def write_state(state):
    os.makedirs(os.path.dirname(STATE_PATH), exist_ok=True)
    tmp = STATE_PATH + ".tmp"
    with open(tmp, "w") as f:
        json.dump(state, f, indent=2)
    os.replace(tmp, STATE_PATH)


def write_leaderboard(state, sizes):
    rows = []
    if os.path.isdir(RUN_ROOT):
        for name in sorted(os.listdir(RUN_ROOT)):
            p = os.path.join(RUN_ROOT, name, "result.json")
            if not os.path.isfile(p):
                continue
            r = json.load(open(p))
            fv = r.get("cd_val_loss", r.get("val_loss"))
            try:
                fv = float(fv)
            except (TypeError, ValueError):
                continue
            args = r.get("args") or {}
            rows.append((
                fv,
                r.get("best_full_val"),
                r.get("size_tag") or args.get("size_tag"),
                name,
                r.get("params"),
                args.get("epochs"),
                args.get("lr"),
                args.get("weight_decay"),
                args.get("total_batch_size"),
            ))
    rows.sort(key=lambda x: (not math.isfinite(x[0]),
                             x[0] if math.isfinite(x[0]) else 0.0))
    lines = [
        "# Graph looping 30M — 3-axis CD leaderboard",
        "",
        "Objective is **final val loss** (cosine to 0). Batch frozen at 65,536.",
        "Tune lr × epochs × WD only. Architectures: N=4/5/6/7, C=8, AttnRes, "
        "λ=0.05, mean readout, mix WD 1.0.",
        "",
        "| final val | min full val | size | run | N | ep | lr | wd | bs |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for fv, mv, sz, name, n, ep, lr, wd, bs in rows:
        fv_s = f"{fv:.4f}" if math.isfinite(fv) else "nan"
        mv_s = (
            f"{mv:.4f}"
            if isinstance(mv, (int, float)) and math.isfinite(mv)
            else ""
        )
        n_s = f"{n:,}" if n else ""
        ep_s = f"{ep:g}" if isinstance(ep, (int, float)) else ""
        lr_s = f"{lr:g}" if isinstance(lr, (int, float)) else ""
        wd_s = f"{wd:g}" if isinstance(wd, (int, float)) else ""
        lines.append(
            f"| {fv_s} | {mv_s} | {sz} | `{name}` | {n_s} | {ep_s} | "
            f"{lr_s} | {wd_s} | {bs} |"
        )
    lines.append("")
    lines.append("Certified per size:")
    lines.append("")
    report_sizes = list(dict.fromkeys(list(state.get("sizes", {})) + list(sizes)))
    for sz in report_sizes:
        st = state["sizes"].get(sz, {})
        if st.get("certified"):
            loss = st.get("center_loss")
            loss_s = (
                f"{loss:.4f}" if isinstance(loss, (int, float)) else "?"
            )
            lines.append(f"- **{sz}**: `{st['center']}`  final val {loss_s}")
        else:
            lines.append(f"- {sz}: searching, center `{st.get('center')}`")
    lines.append("")
    os.makedirs(os.path.dirname(RESULTS_PATH), exist_ok=True)
    with open(RESULTS_PATH, "w") as f:
        f.write("\n".join(lines) + "\n")


def default_state(sizes, seed):
    state = {"sizes": {}, "failed": []}
    for s in sizes:
        h = dict(cfg.CD_SEED)
        state["sizes"][s] = {
            "center": hkey(s, h, seed),
            "center_h": h,
            "certified": False,
            "center_loss": None,
            "queued": [],
        }
    return state


def status_line(state, sizes, packs, allowed):
    used = gpu_memory_used()
    n_pending = 0
    bits = []
    for s in sizes:
        st = state["sizes"].get(s, {})
        i = cfg.SIZE_ORDER.index(s) if s in cfg.SIZE_ORDER else 99
        if st.get("certified"):
            bits.append(f"{s}=certified")
        elif i > 1 and not bool(
            state["sizes"].get("S" if i == 2 else "M", {}).get("certified")
        ):
            bits.append(f"{s}=locked")
        else:
            bits.append(f"{s}=searching")
    busy = set()
    for p in packs:
        if any(used.get(g, 1e9) >= FREE_MEM_MIB for g in p):
            busy.add(p)
    n_free = len(packs) - len(busy)
    # cheap pending estimate: unlocked unfinished centers/neighbors
    for s in sizes:
        st = state["sizes"].get(s, {})
        if st.get("certified"):
            continue
        n_pending += 1
    running = sum(1 for p in packs if p in busy)
    if all(state["sizes"].get(s, {}).get("certified") for s in sizes):
        return "certified"
    return (
        f"searching pending~={n_pending} free_packs={n_free} "
        f"running_packs={running} " + " ".join(bits)
    )


def main():
    args = parse_args()
    sizes = [s.strip() for s in args.sizes.split(",") if s.strip()]
    for s in sizes:
        if s not in cfg.GRAPH_CD_SIZES:
            sys.exit(f"unknown size {s}; choose from {list(cfg.GRAPH_CD_SIZES)}")
    allowed = [int(x) for x in args.gpus.split(",") if x.strip() != ""]
    packs = packs_from_gpus(allowed, args.nproc)
    seed = args.seed

    if os.path.isfile(STATE_PATH):
        state = json.load(open(STATE_PATH))
        for s in sizes:
            if s not in state["sizes"]:
                h = dict(cfg.CD_SEED)
                state["sizes"][s] = {
                    "center": hkey(s, h, seed),
                    "center_h": h,
                    "certified": False,
                    "center_loss": None,
                    "queued": [],
                }
        state.setdefault("failed", [])
    else:
        state = default_state(sizes, seed)

    def size_unlocked(size):
        i = cfg.SIZE_ORDER.index(size)
        if i <= 1:
            return True
        if i == 2:
            return bool(state["sizes"].get("S", {}).get("certified"))
        return bool(state["sizes"].get("M", {}).get("certified"))

    def neighbors_unlocked(size):
        i = cfg.SIZE_ORDER.index(size)
        if i == 0:
            return True
        prev = cfg.SIZE_ORDER[i - 1]
        return bool(state["sizes"].get(prev, {}).get("certified"))

    def try_certify(size):
        st = state["sizes"][size]
        if st["certified"]:
            return
        cand_h = [st["center_h"]] + cfg.neighbors(st["center_h"])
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
            print(f"  CERTIFIED {size}  {best_id}  val={best_loss:.4f}",
                  flush=True)
        else:
            print(f"  MOVE {size}  {st['center']} -> {best_id}  "
                  f"val={best_loss:.4f}", flush=True)
            st["center"] = best_id
            st["center_h"] = best_h
        write_state(state)
        write_leaderboard(state, sizes)

    def pending_for(size):
        if not size_unlocked(size):
            return []
        st = state["sizes"][size]
        if st["certified"]:
            return []
        jobs = [st["center_h"]]
        if neighbors_unlocked(size):
            jobs = jobs + cfg.neighbors(st["center_h"])
            if done(st["center"]):
                try:
                    best_h, best_loss = st["center_h"], cd_loss(st["center"])
                except (TypeError, ValueError, KeyError):
                    best_h = None
                if best_h is not None:
                    for h in cfg.neighbors(st["center_h"]):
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
                    jobs = jobs + [best_h] + cfg.neighbors(best_h)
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
            out.append((size, h, rid, estimated_secs(size, h["epochs"]),
                        is_center))
        return out

    def job_sort_key(job):
        # S center, M center (prefetch), S neighbors, M neighbors,
        # L center, XL center (prefetch once M is certified), L/XL neighbors.
        size, h, rid, secs, is_center = job
        prio = {
            ("S", True): 0,
            ("M", True): 1,
            ("S", False): 2,
            ("M", False): 3,
            ("L", True): 4,
            ("XL", True): 5,
            ("L", False): 6,
            ("XL", False): 7,
        }[(size, is_center)]
        return (prio, -int(h["epochs"]))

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

    if args.status:
        print(status_line(state, sizes, packs, allowed))
        return

    if args.dry_run:
        for job in enqueue_all():
            size, h, rid, secs, is_center = job
            cmd, _, _ = train_cmd(size, h, seed, nproc=args.nproc)
            mark = "center" if is_center else "nbr"
            print(f"[{secs:5.0f}s] {mark:6s} {rid}")
            print(" ", " ".join(cmd))
        return

    print("Graph 30M 3-axis CD sizes=" + ",".join(sizes))
    print(f"  train={paths.train_file('30M')}")
    print(f"  val={paths.val_file('30M')}")
    print(f"  runs={RUN_ROOT}")
    print(f"  packs={['+'.join(map(str, p)) for p in packs]}")
    print(f"Python {paths.PYTHON}")
    for s in sizes:
        st = state["sizes"][s]
        mark = "certified" if st["certified"] else (
            "searching" if size_unlocked(s) else "locked"
        )
        print(f"  {s}: {mark} center={st['center']}")
    write_state(state)
    write_leaderboard(state, sizes)

    if all(state["sizes"][s]["certified"] for s in sizes):
        print("All sizes certified.")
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
            queue = enqueue_all()
            queue = [
                j for j in queue
                if j[2] not in {a[3] for a in active.values()}
            ]
            if not queue:
                break
            size, h, rid, secs, is_center = queue[0]
            cmd, rid, rd = train_cmd(size, h, seed, nproc=args.nproc)
            port = 29700 + 10 * packs.index(pack) + pack[0]
            proc, logf = launch(cmd, rd, pack, threads, port)
            active[pack] = (proc, logf, size, rid, time.time())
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
                # Waiting on live jobs launched outside this process.
                time.sleep(args.poll)
                continue

        time.sleep(min(10.0, args.poll))
        for pack in list(active):
            proc, logf, size, rid, t_start = active[pack]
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
                write_state(state)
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
                    write_state(state)
                    continue
                print(
                    f"  DONE  pack{list(pack)} {rid}  val={loss:.4f}  "
                    f"{elapsed / 60:.1f} min  ({n_done} finished, "
                    f"{(time.time() - t0) / 3600:.1f} h)",
                    flush=True,
                )
                write_leaderboard(state, sizes)
            try_certify(size)

    write_leaderboard(state, sizes)
    print("Graph 30M CD finished.", flush=True)


if __name__ == "__main__":
    main()

#!/usr/bin/env bash
# Follow the README smoke path on a fresh clone.
#   python -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt
#   export FINEWEB_DATA_ROOT=...   # if data lives outside the clone
#   bash scripts/smoke.sh
# GPU 3-step trains (needs a free H100):
#   SMOKE_GPU=1 SMOKE_GPU_INDEX=0 bash scripts/smoke.sh
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
PYTHON="${PYTHON:-${CONV30M_PYTHON:-python3}}"

echo "== CPU unit tests =="
"$PYTHON" scripts/smoke_test.py

echo "== FineWeb 30M hashes =="
"$PYTHON" prepare_data.py --size 30M --verify

HEADLINE=graph7_c8_ffn_lam005_rdmean_lr018_mixattnres_mixwd1
echo "== Launch dry-runs (certified 00 + paper graph) =="
"$PYTHON" launch.py --certified-00 --dry-run
"$PYTHON" launch.py --graph-arms --arms "$HEADLINE" --dry-run
"$PYTHON" scripts/search_graph.py --sizes S --dry-run >/dev/null
"$PYTHON" scripts/search_huginn.py --sizes S --dry-run >/dev/null

if [[ "${SMOKE_GPU:-0}" == "1" ]]; then
  GPU="${SMOKE_GPU_INDEX:-0}"
  OUT="${SMOKE_OUT:-$ROOT/runs/_smoke}"
  mkdir -p "$OUT/00_baseline" "$OUT/$HEADLINE"
  echo "== GPU 3-step certified 00_baseline (gpu $GPU) =="
  "$PYTHON" -u train.py --start-layers 16 --trigger none \
    --lr-schedule cosine_full --epochs 4 --cosine-epochs 4 \
    --full-val-stop-patience 0 --max-steps 3 --eval-every-steps 10000 \
    --curve-batches 1 --skip-full-val-until-end --gpu "$GPU" \
    --save-result "$OUT/00_baseline/result.json"
  echo "== GPU 3-step $HEADLINE (gpu $GPU) =="
  "$PYTHON" -u train.py --start-layers 16 --trigger none \
    --lr-schedule cosine_full --epochs 4 --cosine-epochs 4 \
    --full-val-stop-patience 0 \
    --graph-nodes 7 --graph-cycles 8 --graph-edge ffn \
    --graph-lam-edge 0.05 --graph-readout mean --graph-mix attnres \
    --graph-mix-wd 1.0 --lr 0.18 --no-compile \
    --max-steps 3 --eval-every-steps 10000 --curve-batches 1 \
    --skip-full-val-until-end --gpu "$GPU" \
    --save-result "$OUT/$HEADLINE/result.json"
fi

echo "smoke ok"

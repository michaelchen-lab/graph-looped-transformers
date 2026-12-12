# Graph-Looped Transformer

Training code for the Graph-Looped Transformer (GLT) experiments: a small complete graph of decoder blocks, unrolled for several cycles, trained on 30 million FineWeb tokens under a parameter cap matched to a sequential baseline.

The reported number is validation cross-entropy at the end of a cosine schedule, after the learning rate has reached zero. A gap of at most 0.002 is a tie. Seed 0 is the seed in the tables unless a run says otherwise.

`EXPERIMENTS.md` names every run in the paper and the command that trains it. This file is the setup those commands assume.

## What you need

- Python 3.10+
- PyTorch 2.10+ with CUDA. The published runs used SDPA (`--attn sdpa`), which prints `Using SDPA fallback`.
- One GPU with enough memory for the run. The certified sequential XL baseline is about an hour on one H100 80GB. A six-node, two-cycle graph is about two hours. The seven-node, eight-cycle graph is about eight hours for 4 epochs and about fourteen hours for 8 epochs. Several GPUs split one run with `torchrun`; keep the global batch at 65,536 tokens.
- Hugging Face access to `HuggingFaceFW/fineweb`, sample `sample-10BT`, the first time you tokenize the data.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

On Windows, activate with `.venv\Scripts\Activate.ps1`.

## Data

The training set is 30 million unique FineWeb tokens. The validation set is the preceding 5 million. Both are packed to length 2048 with the GPT-2 tokenizer. The files are not in this repository. `prepare_data.py` streams `HuggingFaceFW/fineweb` (`sample-10BT`), writes them, and checks the SHA-256 hashes the published runs were measured on.

```bash
python prepare_data.py --size 30M
```

That writes `data/fineweb_data_30M/fineweb_train.pt` and `fineweb_val.pt`. To use a copy that already exists:

```bash
export FINEWEB_DATA_ROOT=/path/to/dir
python prepare_data.py --size 30M --verify
```

`FINEWEB_DATA_ROOT` must contain `fineweb_data_30M/`. The hashes are:

```
fineweb_val.pt    469643aebd5e1813cd39d7963957fe762981f295bc5fe2b971eacc51602db548
fineweb_train.pt  030b9ec00e60e304f2bb7660fa9966751206e2f7e6cb499635b1f121d08a1ac9
```

`train.py` refuses to start if the hashes do not match. `SKIP_DATA_HASH=1` skips the check and will not reproduce the published numbers.

## A run

`launch.py` with no flags does not start training. Pick a wave, then an arm. `--dry-run` prints the command.

```bash
python launch.py --certified-00 --dry-run
python -u launch.py --certified-00
```

That is the 1.11B sequential baseline: 16 layers, width 2048, 4 epochs, learning-rate multiplier 0.15, weight decay 1.0. The result is `runs/00_baseline/result.json`, and `val_loss` should be 3.9338.

A named graph arm:

```bash
python -u launch.py --graph-arms --arms graph6_c2_mlp_lam005
```

`launch.py` skips an arm that already has `runs/<name>/result.json` unless you pass `--force`. Results and logs go under `runs/`. Override that directory with `FUNCTION_GROW_RUN_ROOT`.

One run on several GPUs, same global batch:

```bash
torchrun --standalone --nproc_per_node=4 train.py \
  --start-layers 16 --trigger none --lr-schedule cosine_full \
  --epochs 4 --cosine-epochs 4 --full-val-stop-patience 0 \
  --total-batch-size 65536 --device-batch-size 8
```

`world size × device batch × 2048` must divide 65,536. On one GPU the published microbatch is `--device-batch-size 2`.

Before a long run:

```bash
python scripts/smoke_test.py
python prepare_data.py --size 30M --verify
bash scripts/smoke.sh
```

`scripts/smoke_test.py` and `launch.py --dry-run` do not need data or a GPU. `prepare_data.py --verify` needs the tokenized files.

## Where the paper runs live

| Piece | How to launch it |
|---|---|
| Sequential ladder, including S/M/L shapes that are not on the grow ladder | `--seq-size S\|M\|L\|XL` and the hyperparameters in `glt/paper_shapes.py` |
| Sequential XL, seed 0 | `python launch.py --certified-00` |
| GLT at each parameter cap | `--size-tag S\|M\|L\|XL` |
| Recurrent-depth baseline | the `huginn` flags in `EXPERIMENTS.md` |
| GLT ablations and the appendix | `python launch.py --graph-arms --arms <name>` |
| Coordinate descent that selected the GLT and recurrent-depth hyperparameters | `scripts/search_graph.py`, `scripts/search_huginn.py` |

`EXPERIMENTS.md` is the list. `launch.py` names those runs and no others.

## Code map

| File | Role |
|---|---|
| `train.py` | 30M protocol, cosine, graph, recurrent-depth, and sequential flags |
| `launch.py` | Named recipes |
| `prepare_data.py` | FineWeb tokenization |
| `glt/model.py` | Llama block and the graph forward |
| `glt/graph_loop.py` | Wiring, parameter budget, visit order, edge moving average |
| `glt/huginn.py` | Recurrent-depth prelude, core, and coda |
| `glt/paper_shapes.py` | Sequential shapes and the kept hyperparameters |
| `glt/graph_cd_configs.py` | GLT shapes at the four caps, and the search grid |
| `glt/huginn_cd_configs.py` | Recurrent-depth shapes at the four caps |
| `glt/paths.py` | Data and run directories, and the hash lock |
| `glt/muon.py` | Muon on matrices, AdamW on embeddings, the head, and mix parameters |
| `glt/data.py` | Batching and the full 5M validation evaluation |
| `scripts/search_graph.py`, `scripts/search_huginn.py` | Coordinate descent over learning rate, epochs, and weight decay |
| `scripts/smoke_test.py` | CPU checks of shapes, expand, and the named arms |

## Optimizer

Attention and SwiGLU matrices use Muon at base learning rate 0.08. The token embedding uses AdamW at base rate 0.3, and the output projection uses AdamW at base rate 0.004. Every base rate is multiplied by the run's learning-rate multiplier. The schedule is a linear warmup over the first 1% of steps and a cosine decay to zero. The global batch is 65,536 tokens.

## License

MIT. See `LICENSE`.

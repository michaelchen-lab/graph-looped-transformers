# Experiments

Every number below is validation cross-entropy on the hash-locked 5M split, at seed 0, unless the row names another seed. The global batch is 65,536 tokens. `--trigger none` trains the shape you asked for and does not grow it. `--lr-schedule cosine_full` with `--cosine-epochs` equal to `--epochs` and `--full-val-stop-patience 0` runs the cosine out to zero and then records the full validation loss.

On one GPU use `--device-batch-size 2`. On four GPUs the search cells in `glt/graph_cd_configs.py` and `glt/huginn_cd_configs.py` use a larger microbatch. `world size × device batch × 2048` must divide 65,536. A different microbatch at the same global batch can move the loss by about the seed noise of 0.001.

`python launch.py --graph-arms --arms NAME` writes `runs/NAME/result.json`. Add `--dry-run` to print the command. Add `--force` to rerun an arm that already has a result.

## Sequential baseline

Shapes are in `glt/paper_shapes.py`. S and M are multi-head at head dimension 64. L is 24 layers at width 1024. XL is 16 layers at width 2048, the same shape as `python launch.py --certified-00`.

```bash
python -u train.py --seq-size S --trigger none \
  --lr-schedule cosine_full --epochs 16 --cosine-epochs 16 \
  --lr 0.25 --weight-decay 1.0 --full-val-stop-patience 0 \
  --device-batch-size 2 --gpu 0 \
  --save-result runs/seq_S/result.json
```

| Size | Command difference | Published val |
|---|---|---:|
| S, 74M | `--seq-size S --epochs 16 --cosine-epochs 16 --lr 0.25 --weight-decay 1.0` | 4.0845 |
| M, 180M | `--seq-size M --epochs 8 --cosine-epochs 8 --lr 0.25 --weight-decay 1.0` | 3.9920 |
| L, 443M | `--seq-size L --epochs 8 --cosine-epochs 8 --lr 0.25 --weight-decay 1.6` | 3.9479 |
| XL, 1.11B | `python launch.py --certified-00` | 3.9338 |

Five seeds of the XL run change only `--seed`. Seed 0 is the certified launch. Seeds 1 through 4:

```bash
python -u train.py --start-layers 16 --trigger none \
  --lr-schedule cosine_full --epochs 4 --cosine-epochs 4 \
  --lr 0.15 --weight-decay 1.0 --full-val-stop-patience 0 \
  --seed 1 --gpu 0 \
  --save-result runs/00_baseline_seed1/result.json
```

The five published validation losses are 3.9338, 3.9352, 3.9353, 3.9336, and 3.9331.

The sequential coordinate descent that chose these hyperparameters moved one axis at a time on this grid: learning-rate multiplier 0.1, 0.15, 0.25, 0.35, 0.5, 0.7; epochs 1, 2, 4, 8, 16, 32, 64; weight decay 0, 0.1, 0.25, 0.5, 1.0, 1.6, 3.2, 6.4; batch 32768, 65536, 131072, 262144. Batch 65,536 was kept at every size. The same grids, with the batch held fixed, are `LR_GRID`, `EP_GRID`, and `WD_GRID` in `glt/graph_cd_configs.py`.

## GLT at each cap

`--size-tag` locks the graph: feed-forward edges, scalar edge scale 0.05, mean readout, scaled attention-residual mix, query weight decay 1.0, eight cycles. Width, node count, and the feed-forward widths are in `glt.graph_cd_configs.GRAPH_CD_SIZES`. You still pass the learning rate, the epoch count, and the weight decay.

```bash
python -u train.py --size-tag XL --trigger none \
  --epochs 8 --lr 0.25 --weight-decay 1.6 \
  --device-batch-size 2 --seed 0 \
  --save-result runs/glt_XL/result.json
```

`--size-tag` sets the cosine length from `--epochs`.

| Size | Tag | Epochs | lr | WD | Published val |
|---|---|---:|---:|---:|---:|
| 74M | `S` | 16 | 0.25 | 1.0 | 3.9355 |
| 180M | `M` | 16 | 0.25 | 1.6 | 3.8526 |
| 443M | `L` | 8 | 0.15 | 1.6 | 3.8026 |
| 1.05B | `XL` | 8 | 0.25 | 1.6 | 3.7782 |

`scripts/search_graph.py` reruns the coordinate descent that selected those three hyperparameters. It packs four-GPU workers and writes under the run root.

```bash
python scripts/search_graph.py --sizes XL --dry-run
python scripts/search_graph.py --sizes S,M,L,XL --gpus 0,1,2,3
```

## Recurrent depth

Twelve recurrences at every size. Shapes, including the widened core feed-forward, are in `glt.huginn_cd_configs.HUGINN_SIZES`. Prelude and coda feed-forwards stay at 3.5 times the width. The injection is the concatenation adapter, the initial state is the truncated normal, and backpropagation runs through every recurrence.

```bash
python -u train.py --start-layers 4 --trigger none \
  --lr-schedule cosine_full --full-val-stop-patience 0 --no-compile \
  --huginn-prelude 1 --huginn-core 1 --huginn-coda 1 \
  --huginn-r 12 --huginn-core-ff 9388 \
  --epochs 32 --cosine-epochs 32 --lr 0.15 --weight-decay 1.6 \
  --device-batch-size 2 --seed 0 \
  --save-result runs/huginn_S/result.json
```

| Size | `--start-layers` | Prelude, core, coda | Core FF | Epochs | lr | WD | Published val |
|---|---:|---|---:|---:|---:|---:|---:|
| 74M | 4 | 1, 1, 1 | 9388 | 32 | 0.15 | 1.6 | 4.0150 |
| 180M | 6 | 1, 3, 1 | 11606 | 16 | 0.15 | 1.6 | 3.9119 |
| 443M | 10 | 2, 5, 2 | 10295 | 16 | 0.1 | 1.6 | 3.8736 |
| 1.11B | 16 | 4, 8, 3 | 8149 | 8 | 0.1 | 1.6 | 3.8600 |

`scripts/search_huginn.py` is the same three-axis search for these cells.

```bash
python scripts/search_huginn.py --sizes S,M,L,XL --dry-run
```

## Cycles

Parent: six XL nodes, attention-plus-MLP edges, scalar mix at 0.05, last-node readout, 4 epochs, multiplier 0.15, weight decay 1.0.

| Cycles | Arm | Role |
|---:|---|---|
| 1 | `graph6_c1_mlp_lam005` | one sweep |
| 2 | `graph6_c2_mlp_lam005` | parent, published 3.9015 |
| 4 | `graph6_c4_mlp_lam005` | |
| 8 | `graph6_c8_mlp_lam005` | |
| 10 | `graph7_c8_ffn_lam005_rdmean_lr018_mixsm_c10` | seven nodes, feed-forward edges, mean readout, softmax, multiplier 0.18. Ties eight cycles on that parent |

## Edges

Same six-node, two-cycle parent.

| Edge | Arm |
|---|---|
| Linear, scale 0 | `graph6_c2_linear` |
| Attention only | `graph6_c2_attn` |
| Mix only, no edge block | `graph6_c2_mlp_lam005_gates` |
| Attention plus MLP | `graph6_c2_mlp_lam005` |
| Feed-forward | `graph6_c2_ffn_lam005` |
| Feed-forward, 4 cycles | `graph6_c4_ffn_lam005` |
| Feed-forward, 8 cycles | `graph6_c8_ffn_lam005` |

The linear row in the paper is `graph6_c2_linear`. Its output matrix is initialized at zero and its edge scale is zero, so that matrix receives no gradient.

## Where the parameters sit

| Split | Arm or flags |
|---|---|
| Skinny nodes, fat edges | `graph6_c2_mlp_lam005_skfat` |
| Wider attention inside the node | `graph6_c2_ffn_lam005_nodeattn` |
| One shared edge, fat node feed-forward | `graph6_c2_share_ff` |
| Fourteen nodes, one shared XL edge | `graph14_c2_share_xl_lam005` |
| Eight nodes, attention edges, 2 cycles | `graph8_c2_attn_lam005` |
| Eight nodes, attention edges, 4 cycles | `graph8_c4_attn_lam005` |
| Wider feed-forward edges, 8 cycles, mean readout, multiplier 0.18 | `graph6_c8_ffn_lam005_rdmean_lr018_edgeff2559` |
| Wider node feed-forward, same setting | `graph6_c8_ffn_lam005_rdmean_lr018_nodeff13695` |
| Seven nodes, skinny feed-forward edges | `graph7_c8_ffn_lam005_rdmean_lr018` |

One shared XL edge, with the nodes left at XL width, is `graph6_c2_share_xl`.

## Topology and visit order

Parent: `graph6_c2_mlp_lam005`.

| Variant | Arm |
|---|---|
| No embedding gate | `graph6_c2_mlp_lam005_noembed` |
| No self-loops | `graph6_c2_mlp_lam005_noself` |
| No self-loops, edges at width 1984 | `graph6_c2_mlp_lam005_noself_restuff` |
| Forward only | `graph6_c2_mlp_lam005_fwd` |
| Learned permutation | `graph6_c2_mlp_lam005_perm` |
| Jacobi | `graph6_c2_mlp_lam005_sync` |
| Reverse order | `graph6_c2_mlp_lam005_rev` |

On the seven-node softmax model, dropping self-loops is `graph7_c8_ffn_lam005_rdmean_lr018_mixsm_noself`.

## Mixer

Rows on the seven-node, eight-cycle, mean-readout graph at multiplier 0.18.

| Mixer | Arm |
|---|---|
| Scalar gates | `graph7_c8_ffn_lam005_rdmean_lr018` |
| Softmax | `graph7_c8_ffn_lam005_rdmean_lr018_mixsm` |
| Softmax, RMSNorm on the messages | `graph7_c8_ffn_lam005_rdmean_lr018_mixsm_knorm` |
| Softmax, skip and embedding inside | `graph7_c8_ffn_lam005_rdmean_lr018_mixsm_inskip` |
| GAT | `graph7_c8_ffn_lam005_rdmean_lr018_mixattn` |
| Attention residual, unscaled | `graph7_c8_ffn_lam005_rdmean_lr018_mixattnres` |
| Attention residual, scaled, query weight decay 1.0 | `graph7_c8_ffn_lam005_rdmean_lr018_mixattnres_mixwd1` |
| Scaled, skip and embedding inside | `graph7_c8_ffn_lam005_rdmean_lr018_mixattnres_mixwd1_inskip` |

The six-node mean-of-messages row at eight cycles and mean readout is `graph6_c8_mlp_lam005_rdmean_mixmean`.

The softmax mixer trained for 8 epochs at weight decay 2.0 is `graph7_c8_ffn_lam005_rdmean_lr018_mixsm_ep8_wd20`.

## Readout

| Readout | 2 cycles | 8 cycles | multiplier 0.18 | seven nodes |
|---|---|---|---|---|
| Last node | `graph6_c2_mlp_lam005` | `graph6_c8_mlp_lam005` | `graph6_c8_mlp_lam005_lr018` | |
| Mean of the last cycle | `graph6_c2_mlp_lam005_rdmean` | `graph6_c8_mlp_lam005_rdmean` | `graph6_c8_mlp_lam005_rdmean_lr018` | `graph7_c8_ffn_lam005_rdmean_lr018` |
| Mean of all visits | `graph6_c2_mlp_lam005_rdcycmean` | | | |
| Softmax over nodes | `graph6_c2_mlp_lam005_rdmix` | `graph6_c8_mlp_lam005_rdmix` | | |
| Mean of logits | `graph6_c2_mlp_lam005_rdlogit` | | `graph6_c8_mlp_lam005_rdlogit_lr018` | |
| Block after the mean | `graph6_c2_mlp_lam005_rdblock` | | `graph6_c8_mlp_lam005_rdmean_lr018_rdblock` | `graph7_c8_ffn_lam005_rdmean_lr018_rdblock` |

Empty cells were not a separate named run.

## Per-cycle weights

Parent: `graph7_c8_ffn_lam005_rdmean_lr018_mixattnres_mixwd1` (3.8005).

| Row | Arm |
|---|---|
| Per-cycle query | `graph7_c8_ffn_lam005_rdmean_lr018_mixattnres_mixwd1_percyc` |
| FiLM, visit-binary | `graph7_c8_ffn_lam005_rdmean_lr018_mixattnres_mixwd1_cycfilm_bin` |
| FiLM, identity on cycle 0 | `graph7_c8_ffn_lam005_rdmean_lr018_mixattnres_mixwd1_cycfilm_rest` |
| LoRA, rank 16, one slot per cycle | `graph7_c8_ffn_lam005_rdmean_lr018_mixattnres_mixwd1_cyclora_mlp_r16` |
| LoRA, rank 32, visit-binary | `graph7_c8_ffn_lam005_rdmean_lr018_mixattnres_mixwd1_cyclora_mlp_r32_bin` |
| LoRA, rank 32, identity on cycle 0 | `graph7_c8_ffn_lam005_rdmean_lr018_mixattnres_mixwd1_cyclora_attn_r32_rest` |

## Consistency penalty

The second forward is Jacobi (`--graph-consist 0.1 --graph-consist-sched sync`) unless the row says reverse.

| Parent | Without | With |
|---|---|---|
| Six nodes, 2 cycles, mean readout | `graph6_c2_mlp_lam005_rdmean` | `graph6_c2_mlp_lam005_rdmean_consist_sync` |
| Softmax, 4 epochs | `graph7_c8_ffn_lam005_rdmean_lr018_mixsm` | `graph7_c8_ffn_lam005_rdmean_lr018_mixsm_consist_sync` |
| Softmax, 8 epochs, weight decay 2.0 | `graph7_c8_ffn_lam005_rdmean_lr018_mixsm_ep8_wd20` | `graph7_c8_ffn_lam005_rdmean_lr018_mixsm_ep8_wd20_consist_sync` |

Weight 0.3 on the 4-epoch softmax parent is `graph7_c8_ffn_lam005_rdmean_lr018_mixsm_consist_sync03`. A reverse second pass at weight 0.1 is `graph7_c8_ffn_lam005_rdmean_lr018_mixsm_consist_rev`.

## Dynamic visit order

Parent: `graph6_c2_mlp_lam005_rdmean` (3.8805).

| Order | Arm |
|---|---|
| Two paths, one per sequence, compact attention | `graph6_c2_mlp_lam005_rdmean_twopath_seq_compact` |
| Two paths, one per token, compact attention | `graph6_c2_mlp_lam005_rdmean_twopath_compact` |
| Two paths, one per token, packed keys and values | `graph6_c2_mlp_lam005_rdmean_twopath_pack` |
| Random permutation | `graph6_c2_mlp_lam005_rdmean_random` |
| Packed unique walk, one path per token, greedy | `graph6_c2_mlp_lam005_rdmean_walk_token_nogumbel` |
| Breadth-first | `graph6_c2_mlp_lam005_rdmean_walkbfs` |
| Greedy, repeats allowed | `graph6_c2_mlp_lam005_rdmean_walkfree` |
| Greedy, no repeats, one path per batch | `graph6_c2_mlp_lam005_rdmean_walk_nogumbel` |
| Greedy, no repeats, one path per sequence | `graph6_c2_mlp_lam005_rdmean_walk_seq` |

Soft firing on this mean-readout parent is `graph6_c2_mlp_lam005_rdmean_soft`. `graph6_c2_mlp_lam005_soft` is the same rule with the last node as the readout.

The breadth-first and greedy arms above scored the next node from a pool over the whole sequence. The code now pools the first token for a shared order. Those logged runs were not repeated after that change.

## Edge moving average

| Row | Arm |
|---|---|
| Six nodes, 2 cycles, last-node readout | `graph6_c2_mlp_lam005_ema` |
| Six nodes, 4 cycles | `graph6_c4_mlp_lam005_ema` |
| Seven nodes, 8 cycles, mean readout, multiplier 0.18 | `graph7_c8_ffn_lam005_rdmean_lr018_ema` |

At two cycles the decay is never applied: the average is a copy of the first message. The logged two-cycle run used `--graph-ema-decay 0.9`. The named arm leaves the default, 0.8. The four-cycle and seven-node arms set 0.8.

## Parameters released at halfway

Parent: `graph6_c2_mlp_lam005_rdmean`.

| Schedule | Arm |
|---|---|
| Frozen edges | `graph6_c2_mlp_lam005_rdmean_thawedges` |
| Frozen nodes 3 through N | `graph6_c2_mlp_lam005_rdmean_thawnodes` |
| One shared edge, then unique | `graph6_c2_mlp_lam005_rdmean_untie` |
| Half-tied, then unique | `graph6_c2_mlp_lam005_rdmean_halfuntie` |

## What a result file contains

`val_loss` is the full 5M mean token cross-entropy. `params` is the unique parameter count. `stop_reason` of the form `cosine done` means the schedule finished. Graph `train_loss` in that file is the last short training-curve evaluation, not a pass over all 30M training tokens. The sequential baseline's training loss of 2.928 is the full training split.

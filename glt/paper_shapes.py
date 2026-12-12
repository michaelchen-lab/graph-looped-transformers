"""Sequential shapes in the paper.

`configs.shape_for` ties width to depth (`d = 128 * layers`, grouped-query
attention). The paper's sequential ladder does not. S and M are multi-head
at head dimension 64. L is 24 layers at width 1024 with 16 query heads and
8 key-value heads. XL is the certified `00_baseline` shape.

Hyperparameters are the coordinate-descent points kept in the paper.
The batch is 65,536 tokens at every size.
"""

PAPER_SEQ = {
    "S": dict(
        n_layer=6, n_embd=512, n_head=8, n_kv_head=8,
        intermediate_size=1792, head_dim=64,
    ),
    "M": dict(
        n_layer=12, n_embd=768, n_head=12, n_kv_head=12,
        intermediate_size=2688, head_dim=64,
    ),
    "L": dict(
        n_layer=24, n_embd=1024, n_head=16, n_kv_head=8,
        intermediate_size=3584, head_dim=64,
    ),
    "XL": dict(
        n_layer=16, n_embd=2048, n_head=16, n_kv_head=8,
        intermediate_size=7168, head_dim=128,
    ),
}

PAPER_SEQ_HP = {
    "S": dict(epochs=16, lr=0.25, wd=1.0),
    "M": dict(epochs=8, lr=0.25, wd=1.0),
    "L": dict(epochs=8, lr=0.25, wd=1.6),
    "XL": dict(epochs=4, lr=0.15, wd=1.0),
}

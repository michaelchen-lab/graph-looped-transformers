"""XL-aspect size ladder and certified 00_baseline HPs.

XL is L=16, d=2048, 16q/8kv, SwiGLU 3.5× (conventional-30m-baseline).
The grow ladder keeps that aspect: head_dim=128, d/L=128, GQA 2:1, ff=3.5d.
Every rung has even L so n_kv_head = n_head/2 is an integer.

    L  d     q/kv   ff    stage
    2  256   2/1    896   start
    4  512   4/2    1792
    6  768   6/3    2688
    8  1024  8/4    3584
   10  1280  10/5   4480
   12  1536  12/6   5376
   14  1792  14/7   6272
   16  2048  16/8   7168  XL (00_baseline)

Each trigger expand walks one rung (width and depth together). 2× when the
layer count doubles (2→4, 4→8, 8→16); otherwise a 3/2 or 5/4-style pad.
"""
from __future__ import annotations

HEAD_DIM = 128
FFN_MULT = 3.5
LADDER = (2, 4, 6, 8, 10, 12, 14, 16)
XL_LAYERS = 16

# Certified XL cell from conventional-30m-baseline, except the cosine is
# replaced by warmup-then-constant and the epoch cap is 20 (early-stop).
CERTIFIED = dict(
    size="30M",
    lr=0.15,
    epochs=20,
    wd=1.0,
    bs=65536,
    seed=0,
    device_batch_size=2,
)


def shape_for(n_layer: int) -> dict:
    n_layer = int(n_layer)
    if n_layer not in LADDER:
        raise ValueError(f"n_layer={n_layer} not on ladder {LADDER}")
    n_embd = HEAD_DIM * n_layer
    n_head = n_layer
    n_kv_head = n_head // 2
    intermediate_size = int(FFN_MULT * n_embd)
    return dict(
        n_layer=n_layer,
        n_embd=n_embd,
        n_head=n_head,
        n_kv_head=n_kv_head,
        intermediate_size=intermediate_size,
        head_dim=HEAD_DIM,
    )


def parse_ladder(spec: str | None = None) -> tuple[int, ...]:
    """Subset of `LADDER`, strictly increasing. Empty/`None` → full ladder."""
    if spec is None or not str(spec).strip():
        return LADDER
    parts = tuple(int(x.strip()) for x in str(spec).split(",") if x.strip())
    if len(parts) < 2:
        raise ValueError(f"ladder needs at least 2 rungs, got {parts!r}")
    if parts != tuple(sorted(set(parts))):
        raise ValueError(f"ladder must be strictly increasing, got {parts}")
    for L in parts:
        if L not in LADDER:
            raise ValueError(f"n_layer={L} not on aspect ladder {LADDER}")
    return parts


def next_layer(n_layer: int, ladder: tuple[int, ...] | None = None) -> int | None:
    n_layer = int(n_layer)
    for L in (ladder or LADDER):
        if L > n_layer:
            return L
    return None


def is_xl(n_layer: int) -> bool:
    return int(n_layer) >= XL_LAYERS

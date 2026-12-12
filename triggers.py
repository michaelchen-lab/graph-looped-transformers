"""When to walk one rung on the aspect ladder.

Each trigger sees curve-val / curve-train every eval, and only when expand is
allowed (post-warmup, post-cooldown, not already XL). `reset()` runs after an
expand so the next legal eval re-baselines; a function-preserving step cannot
immediately re-fire.
"""
from __future__ import annotations


class Trigger:
    name = "base"

    def reset(self, rec: dict | None = None) -> None:
        del rec

    def observe(self, rec: dict) -> tuple[bool, str]:
        raise NotImplementedError


class NoneTrigger(Trigger):
    name = "none"

    def observe(self, rec: dict) -> tuple[bool, str]:
        del rec
        return False, ""


class FixedTrigger(Trigger):
    """Expand every `every_steps` optimizer steps (after cooldown)."""

    name = "fixed"

    def __init__(self, every_steps: int = 200):
        self.every_steps = int(every_steps)
        self._last = 0

    def reset(self, rec: dict | None = None) -> None:
        self._last = int(rec["step"]) if rec else 0

    def observe(self, rec: dict) -> tuple[bool, str]:
        step = int(rec["step"])
        if step - self._last >= self.every_steps:
            return True, f"fixed every {self.every_steps} steps ({step - self._last} since last)"
        return False, ""


class ValPlateauTrigger(Trigger):
    """No curve-val improvement at the *current* size for `patience` evals.

    `reset()` drops `best` so the first post-cooldown observe arms this size
    (does not count as stall). Copying the pre-expand val into `best` made
    L8–L12 metronome: a function-preserving bounce never beat the last size.
    """

    name = "val_plateau"

    def __init__(self, patience: int = 8, delta: float = 1e-4):
        self.patience = int(patience)
        self.delta = float(delta)
        self.best = None
        self.stall = 0

    def reset(self, rec: dict | None = None) -> None:
        del rec
        self.best = None
        self.stall = 0

    def observe(self, rec: dict) -> tuple[bool, str]:
        val = float(rec["val"])
        if self.best is None or val < self.best - self.delta:
            self.best = val
            self.stall = 0
            return False, ""
        self.stall += 1
        if self.stall >= self.patience:
            return True, f"val plateau {self.stall} evals (best {self.best:.4f})"
        return False, ""


class ValUpTrigger(Trigger):
    """Curve val increased vs the previous eval for `patience` consecutive evals.

    Not “val is slightly above its historical min.” That fired on the post-expand
    bounce as soon as cooldown expired (patience 4 == cooldown 4).
    """

    name = "val_up"

    def __init__(self, patience: int = 8, delta: float = 1e-4):
        self.patience = int(patience)
        self.delta = float(delta)
        self.prev = None
        self.best = None
        self.rise = 0

    def reset(self, rec: dict | None = None) -> None:
        self.prev = float(rec["val"]) if rec else None
        self.best = self.prev
        self.rise = 0

    def observe(self, rec: dict) -> tuple[bool, str]:
        val = float(rec["val"])
        if self.best is None or val < self.best:
            self.best = val
        if self.prev is None:
            self.prev = val
            return False, ""
        if val > self.prev + self.delta:
            self.rise += 1
        else:
            self.rise = 0
        self.prev = val
        if self.rise >= self.patience:
            return True, (
                f"val up {self.rise} evals ({val:.4f}, min {self.best:.4f})"
            )
        return False, ""


class GapWidenTrigger(Trigger):
    """Opening vs this size's baseline, optionally with an absolute floor.

    Fire when `gap ≥ gap0 + min_open` for `patience` evals. `gap0` is the first
    post-reset/cooldown eval; that eval does not count toward patience.
    If `abs_floor > 0`, also require `gap ≥ abs_floor`. Val may still be
    falling.

    `min_open=0.05` is ~2.5× p95 curve-eval |Δgap| ≈ 0.02 (not 1e-4 jitter).
    """

    name = "gap_widen"

    def __init__(self, patience: int = 8, min_open: float = 0.05,
                 abs_floor: float = 0.0):
        self.patience = int(patience)
        self.min_open = float(min_open)
        self.abs_floor = float(abs_floor)
        self.gap0 = None
        self.hold = 0
        self._armed = False

    def reset(self, rec: dict | None = None) -> None:
        del rec
        self.gap0 = None
        self.hold = 0
        self._armed = False

    def observe(self, rec: dict) -> tuple[bool, str]:
        gap = float(rec["gap"])
        if not self._armed:
            self.gap0 = gap
            self.hold = 0
            self._armed = True
            return False, ""
        opened = gap >= self.gap0 + self.min_open
        above = self.abs_floor <= 0 or gap >= self.abs_floor
        if opened and above:
            self.hold += 1
        else:
            self.hold = 0
        if self.hold >= self.patience:
            why = (
                f"gap {gap:.4f} ≥ gap0 {self.gap0:.4f}+{self.min_open:g} "
                f"for {self.hold} evals"
            )
            if self.abs_floor > 0:
                why = (
                    f"gap {gap:.4f} ≥ floor {self.abs_floor:g} and "
                    f"≥ gap0 {self.gap0:.4f}+{self.min_open:g} "
                    f"for {self.hold} evals"
                )
            return True, why
        return False, ""


class TrainFloorTrigger(Trigger):
    """Train CE stalled (capacity used) for `patience` evals."""

    name = "train_floor"

    def __init__(self, patience: int = 8, delta: float = 1e-4, abs_floor: float = 0.0):
        self.patience = int(patience)
        self.delta = float(delta)
        self.abs_floor = float(abs_floor)
        self.best = None
        self.stall = 0

    def reset(self, rec: dict | None = None) -> None:
        self.best = float(rec["train"]) if rec else None
        self.stall = 0

    def observe(self, rec: dict) -> tuple[bool, str]:
        tr = float(rec["train"])
        if self.abs_floor > 0 and tr <= self.abs_floor:
            return True, f"train CE {tr:.4f} ≤ floor {self.abs_floor:g}"
        if self.best is None or tr < self.best - self.delta:
            self.best = tr
            self.stall = 0
            return False, ""
        self.stall += 1
        if self.stall >= self.patience:
            return True, f"train plateau {self.stall} evals (best {self.best:.4f})"
        return False, ""


def build_trigger(name: str, *, every_steps=200, patience=8, delta=1e-4,
                  abs_floor=0.0, min_open=0.05, gap_floor=0.15) -> Trigger:
    name = (name or "none").strip().lower()
    if name in ("none", "off", ""):
        return NoneTrigger()
    if name in ("fixed", "fixed_mid"):
        return FixedTrigger(every_steps=every_steps)
    if name == "val_plateau":
        return ValPlateauTrigger(patience=patience, delta=delta)
    if name == "val_up":
        return ValUpTrigger(patience=patience, delta=delta)
    if name == "gap_widen":
        return GapWidenTrigger(
            patience=patience, min_open=min_open, abs_floor=gap_floor,
        )
    if name == "train_floor":
        return TrainFloorTrigger(patience=patience, delta=delta, abs_floor=abs_floor)
    raise ValueError(f"unknown trigger {name!r}")

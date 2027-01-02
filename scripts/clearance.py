"""Causal geometry shared by the chart cleaner, attention model and evaluator.

All coordinates are screen cells. Decisions are made in float64 *before*
downcasting features. A Hold blocks later events up to, but excluding, its tail.
"""

from dataclasses import dataclass
import zlib

import numpy as np

HOLD_CLEAR = 2.5
X_LIMIT = 7.9
PAIR_STACK = 0.5


@dataclass(frozen=True)
class Rules:
    hold_clear: float = HOLD_CLEAR
    sb_min: float = 3.0
    tick_tol: float = 0.02

    def __post_init__(self):
        if self.hold_clear <= 0:
            raise ValueError('hold_clear must be positive, use hard_hold=False for unmasked decoding')
        for value in (self.hold_clear, self.sb_min, self.tick_tol):
            if not np.isfinite(value) or value < 0:
                raise ValueError('clearance parameters must be finite and nonnegative')


DEFAULT_RULES = Rules()


def skeleton_order(b, t, tail, chart_id=''):
    """Hold heads first at the same beat, then type and tail, never x.

    Old CSVs were already sorted by x. Randomize indistinguishable slots
    reproducibly so even their input row order cannot encode left vs right.
    """
    tie = np.random.RandomState(zlib.crc32(chart_id.encode())).permutation(len(b))
    return np.lexsort((tie, np.nan_to_num(tail, nan=np.inf), t, np.asarray(t) != 2, b))


def beat_groups(beats, tolerance):
    """Half-open chord ranges, anchored at each chord's first event."""
    i = 0
    while i < len(beats):
        j = i + 1
        while j < len(beats) and beats[j] - beats[i] <= tolerance:
            j += 1
        yield i, j
        i = j


def active_indices(b, t, tail):
    """Yield prior live heads. Geometry depends on the skeleton alone."""
    active = []
    for i, beat in enumerate(b):
        active = [j for j in active if beat < tail[j] - 1e-9]
        yield tuple(active)
        if t[i] == 2 and tail is not None and np.isfinite(tail[i]) and tail[i] > beat:
            active.append(i)


def hold_distance(x, heads):
    x = np.asarray(x, dtype=float)
    if len(heads) == 0:
        return np.full(x.shape, np.inf)
    return np.abs(x[..., None] - np.asarray(heads, dtype=float)).min(axis=-1)


def in_hold(distance, width=HOLD_CLEAR):
    return np.asarray(distance) < width


def in_bounds(x):
    return np.isfinite(x) & (np.abs(x) <= X_LIMIT)


def actual_distances(x, b, t, tail, *, history=None):
    """Distance of each observed or target x to prior Hold heads in history."""
    x = np.asarray(x, dtype=float)
    history = x if history is None else np.asarray(history, dtype=float)
    distances = np.full(len(b), np.inf)
    for i, active in enumerate(active_indices(b, t, tail)):
        if active:
            distances[i] = hold_distance(x[i], history[list(active)])
    return distances

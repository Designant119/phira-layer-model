"""Token geometry and sampling support for both full sequences and KV decoding."""

from dataclasses import dataclass
from pathlib import Path
import sys

import numpy as np
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ar_core as ac
from clearance import DEFAULT_RULES, PAIR_STACK, active_indices, beat_groups, hold_distance, in_bounds, in_hold

GRID = ac.new_x(np.arange(ac.N_NEW))
FAMILIES = ('CTX', 'LAG', 'REF', 'REL', 'NEW')
FAMILY = ac.token_family(np.arange(ac.V))
LAGS = np.arange(1, ac.N_LAG + 1)
CTX = np.arange(-ac.C, 0)
OFFSETS = np.arange(-8, 9) * ac.NEW_W
REL = np.array([ac.rel_decode(i) for i in range(ac.N_REL)]) * ac.NEW_W
# Match the canonical encoder when several equally good repairs alias one x.
PRIORITY = np.r_[ac.LAG0:ac.REF0, np.arange(ac.C)[::-1], ac.REF0:ac.V]


def resolve(x, refs, rows=None):
    """[rows,V] positions and actual source lags, NaN position if unavailable."""
    x = np.asarray(x, dtype=float)
    i = np.arange(len(x)) if rows is None else np.atleast_1d(rows)
    offset = i[:, None] % ac.L
    ctx = i[:, None] - offset + CTX
    lag = np.where(offset >= LAGS, i[:, None] - LAGS, -1)
    ref = np.asarray(refs)[i]
    prev = np.where(offset > 0, i[:, None] - 1, -1)
    source = np.concatenate(
        (ctx, lag, np.repeat(ref, ac.N_OFF, axis=1), np.repeat(prev, ac.N_REL, axis=1)), axis=1
    )
    valid = (source >= 0) & (source < i[:, None])
    pos = np.empty((len(i), ac.V), dtype=float)
    pos[:, : ac.NEW0] = np.where(valid, x[source.clip(min=0, max=len(x) - 1)], np.nan)
    pos[:, ac.REF0 : ac.REL0] += np.tile(OFFSETS, ac.N_REF)
    pos[:, ac.REL0 : ac.NEW0] += REL
    pos[:, ac.NEW0 :] = GRID
    lags = np.zeros(pos.shape, dtype=np.float32)
    lags[:, : ac.NEW0] = np.where(valid, i[:, None] - source, 0)
    return pos, lags


@dataclass
class Candidates:
    pos: np.ndarray
    lag: np.ndarray
    distance: np.ndarray
    count: np.ndarray
    hold: np.ndarray
    same: np.ndarray
    same_distance: np.ndarray

    def support(self, *, hard_hold=False, same_beat=True):
        """Only relax spacing when impossible, maximizing minimum spacing.

        Hold safety and structural/boundary constraints are never relaxed.
        No-mask support makes no use of Hold positions or clearance.
        """
        base = in_bounds(self.pos)
        if hard_hold:
            base &= ~self.hold
        if not base.any(axis=1).all():
            raise ValueError('no in-bounds candidate satisfies hard Hold clearance')
        allowed = base & ~self.same if same_beat else base
        fallback = ~allowed.any(axis=1)
        if fallback.any():
            d = np.where(base[fallback], self.same_distance[fallback], -np.inf)
            allowed[fallback] = d == d.max(axis=1, keepdims=True)
        return allowed, fallback

    def grid(self):
        return self.hold[:, ac.NEW0 :] & in_bounds(GRID)

    def features(self, width):
        """Build only for a minibatch or a single step, never cache corpus-wide."""
        valid = np.isfinite(self.pos)
        distance = np.where(valid, self.distance, np.inf).clip(max=16)
        copy = FAMILY < 2
        near = np.maximum(width - distance, 0)
        return np.stack(
            np.broadcast_arrays(
                np.nan_to_num(self.pos) / 8,
                distance / 8,
                near,
                self.hold,
                np.log1p(self.count[:, None]),
                np.log1p(self.lag),
                copy * near,
                copy * self.hold,
                valid,
                *(FAMILY == k for k in range(len(FAMILIES))),
            ),
            axis=-1,
        ).astype(np.float32)


class CandidateScorer(nn.Module):
    """Shared learned residual. No token is deterministically excluded here."""

    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(9 + len(FAMILIES), 16), nn.SiLU(), nn.Linear(16, 1, bias=False))
        nn.init.zeros_(self.net[-1].weight)

    def forward(self, features):
        active = features[..., 4] > 0  # log1p(active count), column 8 is position validity
        return self.net(features).squeeze(-1) * active * features[..., 8]


class Skeleton:
    """Precomputed skeleton-only indices, shared between teacher and rollout."""

    def __init__(self, b, t, tail=None, rules=DEFAULT_RULES):
        self.b = np.asarray(b, float)
        self.t = np.asarray(t, int)
        self.rules = rules
        if not len(b) or len(b) != len(t) or (tail is not None and len(tail) != len(b)):
            raise ValueError('expected a nonempty aligned chart')
        if not np.isfinite(self.b).all() or np.any(np.diff(self.b) < 0):
            raise ValueError('beats must be finite and nondecreasing')
        self.refs = ac.rhythm_refs(self.b, self.t)
        self.active = list(active_indices(self.b, self.t, tail))
        self.same_start = np.arange(len(b))
        self.pair = np.zeros(len(b), bool)
        for i, j in beat_groups(self.b, rules.tick_tol):
            self.same_start[i:j] = i
            if j - i == 2 and set(self.t[i:j]) == {0, 1}:
                self.pair[i:j] = True

    def candidates(self, history, row=None):
        history = np.asarray(history, dtype=float)
        rows = range(len(self.b)) if row is None else [row]
        pos, lag = resolve(history, self.refs, row)
        dist = np.full_like(pos, np.inf)
        count = np.zeros(len(rows), dtype=int)
        same_dist = np.full_like(pos, np.inf)
        same = np.zeros(pos.shape, bool)
        for k, i in enumerate(rows):
            start = self.same_start[i]
            if start < i:
                d = hold_distance(pos[k], history[start:i])
                same_dist[k] = d
                same[k] = d < self.rules.sb_min
                if self.pair[i]:
                    same[k] &= d > PAIR_STACK
            if self.active[i]:
                count[k] = len(self.active[i])
                dist[k] = hold_distance(pos[k], history[list(self.active[i])])
        return Candidates(pos, lag, dist, count, in_hold(dist, self.rules.hold_clear), same, same_dist)


def targets(candidates, gold, preferred):
    """Repair quantization/copy hits against the *resolved* sampler support.

    When no safe label exists within that support, omit only the incompatible
    regression/CE target. Risk still includes every active row and token.
    """
    row = np.arange(len(gold))
    allowed, _ = candidates.support()
    legal = allowed & ~candidates.hold
    y = preferred.copy()
    bad = ~legal[row, preferred]
    if bad.any():
        error = np.abs(candidates.pos[bad] - np.asarray(gold)[bad, None])
        costs = np.where(legal[bad], error, np.inf)
        y[bad] = PRIORITY[costs[:, PRIORITY].argmin(axis=1)]
        y[~legal.any(axis=1)] = -1
    return y


def sampler_logits(logits, allowed, temperature=1.0, weights=None):
    """Shared CE and sampling support. Calibrate only the surviving tokens."""
    if not np.isfinite(temperature) or temperature <= 0:
        raise ValueError('temperature must be finite and positive')
    if weights is not None:
        if not torch.isfinite(weights).all() or (weights < 0).any():
            raise ValueError('invalid calibration weights')
        usable = (allowed & (weights > 0)).any(-1, keepdim=True)
        weights = torch.where(usable, weights, 1.0)
        # Exclude zero weights before centering. Otherwise the only finite
        # score at low temperature could itself have a zero weight.
        allowed = allowed & (weights > 0)
    scores = logits.masked_fill(~allowed, -torch.inf)
    if temperature != 1.0:
        scores = (scores - scores.amax(dim=-1, keepdim=True)) / temperature
    return scores if weights is None else scores + weights.log()


def distribution(logits, allowed, temperature=1.0, weights=None):
    """Stable normalization on support. Zero calibration cannot revive masks."""
    if not torch.isfinite(logits).all():
        raise ValueError('nonfinite model logits')
    if not allowed.any(-1).all():
        raise ValueError('empty sampling support')
    return sampler_logits(logits, allowed, temperature, weights).softmax(-1)

"""Offline, deterministic fingering estimates in screen cells and milliseconds.

Each beam state remembers the last event of each finger. Search assigns a whole
chord at once. Costs are hypotheses about effort, not ratings from players.
"""

from dataclasses import dataclass, fields
from heapq import heappop, heappush
from itertools import combinations, permutations
from math import isfinite
from statistics import median

import numpy as np

if __package__:
    from .clearance import beat_groups, DEFAULT_RULES
    from .feel_metrics import TNAMES, TYPES
else:
    from clearance import beat_groups, DEFAULT_RULES
    from feel_metrics import TNAMES, TYPES

TAP, DRAG, HOLD, FLICK = (TYPES[k] for k in ('Tap', 'Drag', 'Hold', 'Flick'))
FINGERS = {'two': ('L', 'R'), 'four': ('LM', 'LI', 'RI', 'RM')}
MISS_COST = 20.0


@dataclass(frozen=True)
class Config:
    mode: str = 'two'
    beam_width: int = 12
    tick_tol: float = DEFAULT_RULES.tick_tol
    rapid_ms: float = 150.0
    jack_cells: float = 0.5
    drag_ms: float = 220.0
    drag_cells: float = 3.25
    travel_cps: float = 25.0
    sweep_cps: float = 45.0
    span_cells: float = 4.0
    flick_recovery_ms: float = 65.0
    handoff_cost: float = 1.4
    cross_cost: float = 2.0

    def __post_init__(self):
        if self.mode not in FINGERS:
            raise ValueError('mode must be two or four')
        if type(self.beam_width) is not int or self.beam_width < 1:
            raise ValueError('beam_width must be a positive integer')
        for field in fields(self):
            if field.name in ('mode', 'beam_width'):
                continue
            value = getattr(self, field.name)
            positive = field.name in ('rapid_ms', 'travel_cps', 'sweep_cps')
            if not isfinite(value) or value < 0 or (positive and value == 0):
                raise ValueError(f'invalid {field.name}')


@dataclass(eq=False, slots=True)
class _Note:
    row: int
    beat: float
    ms: float
    x: float
    kind: int
    tail: float | None
    free: float
    link: int | None = None  # previous Drag row on the same candidate path


def _link_drags(previous, current, cfg):
    """Match neighboring samples by rank, or nearest first if lanes appear/disappear."""
    if not previous or not current or current[0].ms - previous[0].ms > cfg.drag_ms:
        return 0
    if len(previous) == len(current):
        pairs = zip(previous, current)
    else:
        pairs = sorted(((a, b) for a in previous for b in current), key=lambda p: abs(p[0].x - p[1].x))
    used = set()
    for a, b in pairs:
        if a not in used and b.link is None and abs(a.x - b.x) <= cfg.drag_cells:
            b.link = a.row
            used.add(a)
    # Keep a skeleton-only denominator. A generated leap should not erase a
    # missed opportunity for a sweep by making the link too long to match.
    return min(len(previous), len(current))


def _chords(x, b, t, tail, bpm, cfg):
    if not isfinite(bpm) or bpm <= 0:
        raise ValueError('bpm must be finite and positive')
    b, x, t = np.asarray(b, float), np.asarray(x, float), np.asarray(t)
    tail = np.full(b.shape, np.nan) if tail is None else np.asarray(tail, float)
    if b.ndim != 1 or not b.size or not (b.shape == x.shape == t.shape == tail.shape):
        raise ValueError('expected aligned nonempty event arrays')
    if not np.isfinite(x).all() or not np.isfinite(b).all() or not np.isin(t, range(4)).all():
        raise ValueError('invalid x, beat or event type')
    holds = t == HOLD
    if np.any(holds & (np.isinf(tail) | (tail < b))):
        raise ValueError('invalid Hold tail')
    ms_per_beat = 60000.0 / bpm
    order = np.argsort(b, kind='stable').tolist()
    chords, previous = [], []
    drag_pairs = 0
    for i, j in beat_groups(b[order], cfg.tick_tol):
        ms = float(b[order[i]]) * ms_per_beat
        chord = []
        for k in order[i:j]:
            end = float(tail[k]) if holds[k] and tail[k] > b[k] else None
            chord.append(_Note(k, float(b[k]), ms, float(x[k]), int(t[k]), end,
                               ms if end is None else end * ms_per_beat))
        chord.sort(key=lambda n: (n.x, n.kind, n.tail or 0.0))
        drags = [n for n in chord if n.kind == DRAG]
        if drags:
            drag_pairs += _link_drags(previous, drags, cfg)
            previous = drags
        chords.append(chord)
    return chords, drag_pairs


@dataclass(slots=True)
class _Move:
    distance: float = 0.0
    gap: float | None = None
    travel: float = 0.0
    recovery: float = 0.0
    repeat: float = 0.0
    handoff: float = 0.0
    rushed: bool = False
    jack: bool = False
    continued: bool = False

    @property
    def cost(self):
        return self.travel + self.recovery + self.repeat + self.handoff


def _move(old, note, cfg):
    """Free time starts at release. A continuous Drag needs no lift/restrike."""
    continued = old is not None and note.link == old.row
    handoff = cfg.handoff_cost if note.link is not None and not continued else 0.0
    if old is None:
        return _Move(handoff=handoff)
    gap = max(0.0, note.ms - old.free)
    dx = abs(note.x - old.x)
    rest = (30.0, 18.0, 25.0, cfg.flick_recovery_ms)[old.kind]
    prep = (0.0 if continued else rest) + (15.0 if note.kind == FLICK else 0.0)
    budget = (cfg.sweep_cps if continued else cfg.travel_cps) * max(30.0, gap - prep) / 1000
    load = dx / budget
    travel = 0.12 * load + max(0.0, load - 1.0) ** 2
    recovery = (max(0.0, prep - gap) / 35.0) ** 2
    attack = old.kind != DRAG and note.kind != DRAG and old.tail is None
    jack = attack and dx <= cfg.jack_cells and gap <= cfg.rapid_ms
    repeat = (3.0 if jack else 1.6) * max(0.0, 1 - gap / cfg.rapid_ms) ** 2 if attack else 0.0
    return _Move(dx, gap, travel, recovery, repeat, handoff, load > 1, jack, continued)


def _pose(last, now, fingers, cfg):
    """Check new contacts against each other, fixed anchors and recent arm positions."""
    cost = 0.0
    crossed = cramped = stretched = False
    for i, j in combinations(range(len(last)), 2):
        a, b = last[i], last[j]
        if a is None or b is None or (a.ms != now and b.ms != now):
            continue
        # A resting hand can get out of the way. A live anchor cannot.
        other = b if a.ms == now else a
        age = now - other.free
        if age >= cfg.rapid_ms:
            continue
        simultaneous = other.ms == now or age < -1e-7
        weight = 1.0 if simultaneous else 0.35 * (1 - age / cfg.rapid_ms)
        dx = b.x - a.x
        if fingers[i][0] == fingers[j][0]:
            excess = max(0.0, abs(dx) - cfg.span_cells)
            cost += weight * (0.55 * excess ** 2 + 0.6 * max(0.0, -dx))
            stretched |= simultaneous and excess > 0
        elif dx < -0.25:
            crossed = True
            cost += weight * (cfg.cross_cost + 0.2 * abs(dx))
        if simultaneous and abs(dx) < 1.0:
            cramped = True
            cost += 1.5 * (1.0 - abs(dx)) ** 2
    return cost, crossed, cramped, stretched


@dataclass(slots=True)
class _Path:
    cost: float
    last: tuple
    parent: '_Path | None'


def _subsets(chord, capacity):
    """Keep anchors, then attacks, then Drags. Resolve equal priorities by effort."""
    if len(chord) <= capacity:
        return [chord]
    fixed = []
    for kinds in ((HOLD,), (TAP, FLICK), (DRAG,)):
        pool = [n for n in chord if n.kind in kinds]
        left = capacity - len(fixed)
        if len(pool) > left:
            # Bound pathological inputs beyond the eight-note chords in this corpus.
            if len(pool) > 8:
                pool = [pool[round(i * (len(pool) - 1) / 7)] for i in range(8)]
            return [fixed + list(extra) for extra in combinations(pool, left)]
        fixed.extend(pool)


def _advance(path, chord, chosen, slots, fingers, cfg):
    last = list(path.last)
    score = path.cost + MISS_COST * (len(chord) - len(chosen))
    for k, n in zip(slots, chosen):
        move = _move(last[k], n, cfg)
        # Allow a sweep to carry a hand through the center.
        reach = max(0.0, n.x if fingers[k][0] == 'L' else -n.x)
        score += move.cost + (0.03 if move.continued else 0.13) * reach ** 1.5
        if fingers[k].endswith('M'):
            score += 0.08
        last[k] = n
    score += _pose(last, chord[0].ms, fingers, cfg)[0]
    return tuple(last), score


def _search(chords, cfg):
    fingers = FINGERS[cfg.mode]
    beam = [_Path(0.0, (None,) * len(fingers), None)]
    for chord in chords:
        now = chord[0].ms
        candidates = {}
        choices = {}
        for path in beam:
            free = [i for i, n in enumerate(path.last) if n is None or n.free <= now + 1e-7]
            if len(free) not in choices:
                choices[len(free)] = _subsets(chord, len(free))
            for slots in permutations(free, min(len(chord), len(free))):
                for chosen in choices[len(free)]:
                    state, score = _advance(path, chord, chosen, slots, fingers, cfg)
                    if state not in candidates or score < candidates[state].cost:
                        candidates[state] = _Path(score, state, path)
        beam = sorted(candidates.values(), key=lambda p: p.cost)[:cfg.beam_width]
    path = beam[0]
    frames = []
    while path.parent is not None:
        frames.append(path)
        path = path.parent
    return frames[::-1]


def _ratio(value, count):
    return value / count if count else None


def infer(x, b, t, tail=None, *, bpm, config=Config(), trace=False):
    """Score one chart. Input types use feel_metrics.TYPES, trace rows retain input indices."""
    chords, drag_pairs = _chords(x, b, t, tail, bpm, config)
    frames = _search(chords, config)
    fingers = FINGERS[config.mode]
    notes = len(x)
    missing = unresolved = anchored = split = doubles = crossed = cramped = stretched = 0
    overloaded = peak = 0
    tails = []
    rapid = alternations = chart_jacks = finger_jacks = rushed = links = left = 0
    travel = recovery = repeat = handoff = 0.0
    distances, steps, rows, rapid_order = [], [], [], []
    solo = None
    for group, (chord, frame) in enumerate(zip(chords, frames)):
        now = chord[0].ms
        # Demand includes every scheduled Hold, even ones the path could not take.
        while tails and tails[0] <= now + 1e-7:
            heappop(tails)
        demand = len(tails) + len(chord)
        overloaded += demand > len(fingers)
        peak = max(peak, demand)
        old = frame.parent.last
        active = [fingers[i] for i, n in enumerate(old) if n is not None and n.free > now + 1e-7]
        assigned = {n: k for k, n in enumerate(frame.last) if n is not None and n.ms == now}
        _, cross, close, stretch = _pose(frame.last, now, fingers, config)
        crossed += cross
        cramped += close
        stretched += stretch
        anchored += bool(active)
        if len(chord) == 2:
            doubles += 1
            split += len({fingers[k][0] for k in assigned.values()}) == 2
        # Solo attack pairs have a clear order. Never invent transitions inside chords.
        current = chord[0] if len(chord) == 1 and chord[0].kind != DRAG else None
        if current and solo and now - solo[0].ms <= config.rapid_ms:
            chart_jacks += abs(current.x - solo[0].x) <= config.jack_cells
            switch = None
            if current in assigned and solo[1] is not None:
                rapid += 1
                switch = fingers[assigned[current]][0] != fingers[solo[1]][0]
                alternations += switch
            rapid_order.append(switch)
        solo = (current, assigned.get(current)) if current else None
        for n in chord:
            k = assigned.get(n)
            if n.tail is not None:
                heappush(tails, n.free)
            missing += n.kind == HOLD and n.tail is None
            unresolved += k is None
            links += n.link is not None
            move = _move(old[k], n, config) if k is not None else None
            if move:
                left += fingers[k][0] == 'L'
                if move.gap is not None:
                    distances.append(move.distance)
                if move.continued:
                    steps.append(move.distance)
                rushed += move.rushed
                finger_jacks += move.jack
                travel += move.travel
                recovery += move.recovery
                repeat += move.repeat
                handoff += move.handoff
            if trace:
                rows.append(dict(
                    row=n.row, beat=n.beat, type=TNAMES[n.kind], x=n.x, tail_beat=n.tail,
                    group=group, required_contacts=demand,
                    finger=fingers[k] if k is not None else None, anchors=active,
                    gap_ms=move.gap if move else None,
                    distance=move.distance if move and move.gap is not None else None,
                    drag_from=n.link, continued=bool(move and move.continued),
                    rushed=bool(move and move.rushed), jack=bool(move and move.jack),
                    crossed=cross, chord_cost=frame.cost - frame.parent.cost,
                ))
    cost = frames[-1].cost
    missed = MISS_COST * unresolved
    posture = max(0.0, cost - missed - travel - recovery - repeat - handoff)
    metrics = dict(
        notes=notes, groups=len(chords), missing_tails=missing, unassigned=unresolved,
        overloaded_groups=overloaded, peak_contacts=peak,
        unassigned_rate=unresolved / notes, anchored_groups=anchored,
        left_share=_ratio(left, notes - unresolved),
        doubles=doubles, split_doubles=split, split_rate=_ratio(split, doubles),
        crossed_groups=crossed, cramped_groups=cramped, stretched_groups=stretched,
        rapid_pairs=rapid, alternations=alternations, alternation_rate=_ratio(alternations, rapid),
        chart_jacks=chart_jacks, finger_jacks=finger_jacks, rushes=rushed,
        rush_rate=_ratio(rushed, len(distances)), travel_cells=sum(distances),
        cells_per_move=_ratio(sum(distances), len(distances)),
        drag_pairs=drag_pairs, drag_links=links, drag_continued=len(steps),
        drag_continuity=_ratio(len(steps), drag_pairs),
        drag_step_median=median(steps) if steps else None,
        cost_per_note=cost / notes, travel_per_note=travel / notes,
        recovery_per_note=recovery / notes, repeat_per_note=repeat / notes,
        handoff_per_note=handoff / notes, posture_per_note=posture / notes,
        missed_per_note=missed / notes,
    )
    result = dict(metrics=metrics, rapid_order=rapid_order)
    if trace:
        result['trace'] = rows
    return result

"""Paired hand-order diagnostics for sampled and reference x on the same skeleton."""

import csv
from dataclasses import asdict, dataclass
from math import isfinite
from pathlib import Path
from statistics import fmean

if __package__:
    from .handfeel import Config, infer
else:
    from handfeel import Config, infer


DEFAULT_MAP = Path(__file__).resolve().parents[1] / 'tmp/handfeel_bpm.csv'


@dataclass(frozen=True)
class Options:
    config: Config = Config()
    bpm: float | None = None
    bpm_map: Path | None = None
    trace: bool = False

    def __post_init__(self):
        if self.bpm is not None:
            if not isfinite(self.bpm) or self.bpm <= 0 or self.bpm_map is not None:
                raise ValueError('supply a positive BPM or a tempo map')


def load_bpms(path):
    if not path.is_file():
        raise ValueError(f'missing {path}, run scripts/build_handfeel_bpms.py or supply --hand-bpm')
    bpms = {}
    with path.open(encoding='utf-8-sig', newline='') as fh:
        for row in csv.DictReader(fh):
            key = (row['file'], row['diff'])
            bpm = float(row['bpm']) if row['bpm'].strip() else None
            if key in bpms or (bpm is not None and (not isfinite(bpm) or bpm <= 0)):
                raise ValueError(f'duplicate or invalid tempo for {key}')
            bpms[key] = bpm
    return bpms


def _order_summary(possible, compared, switches, matched_switches, matched_stays):
    stays = compared - switches
    return dict(
        possible=possible, compared=compared, switches=switches, matched_switches=matched_switches,
        matched_stays=matched_stays, matched=matched_switches + matched_stays,
        agreement=(matched_switches + matched_stays) / compared if compared else None,
        always_switch_agreement=switches / compared if compared else None,
        balanced_agreement=(matched_switches / switches + matched_stays / stays) / 2
        if switches and stays else None,
    )


def _order(reference, generated):
    # Compare switching decisions, so a globally mirrored solution still matches.
    pairs = [(a, b) for a, b in zip(reference, generated, strict=True) if a is not None and b is not None]
    return _order_summary(len(reference), len(pairs), sum(a for a, _ in pairs),
                          sum(a and b for a, b in pairs), sum(not a and not b for a, b in pairs))


def _aggregate(charts):
    runs = [(chart['reference']['metrics'], sample) for chart in charts for sample in chart['samples']]
    if not runs:
        return {}
    metrics = {}
    for key in runs[0][0]:
        pairs = [(ref[key], run['metrics'][key]) for ref, run in runs
                 if ref[key] is not None and run['metrics'][key] is not None]
        metrics[key] = dict(
            pairs=len(pairs),
            reference=fmean(a for a, _ in pairs) if pairs else None,
            generated=fmean(b for _, b in pairs) if pairs else None,
            delta=fmean(b - a for a, b in pairs) if pairs else None,
            mae=fmean(abs(b - a) for a, b in pairs) if pairs else None,
        )
    counts = {k: sum(run['rapid_order'][k] for _, run in runs)
              for k in ('possible', 'compared', 'switches', 'matched_switches', 'matched_stays')}
    return dict(metrics=metrics, rapid_order=_order_summary(**counts))


_DIFFICULTY_ORDER = {'EZ': 0, 'HD': 1, 'IN': 2, 'AT': 3, 'SP': 4}


def _by_difficulty(charts):
    """Aggregate per difficulty; never pool IN/AT or other levels together."""
    groups = {}
    for chart in charts:
        groups.setdefault(str(chart['diff']), []).append(chart)
    order = sorted(groups, key=lambda diff: (_DIFFICULTY_ORDER.get(diff, 99), diff))
    result = {}
    for diff in order:
        rows = groups[diff]
        result[diff] = dict(
            charts=len(rows),
            runs=sum(len(row['samples']) for row in rows),
            **_aggregate(rows),
        )
    return result


class Comparison:
    """One reference solve per chart. No scores or assignments feed the sampler."""

    def __init__(self, songs, options):
        self.options = options
        self.entries = {}
        self.skipped = []
        self.orders = {}
        bpms = load_bpms(Path(options.bpm_map or DEFAULT_MAP)) if options.bpm is None else None
        for i, s in enumerate(songs):
            file, diff = s['file'], s['diff']
            if bpms is not None and (file, diff) not in bpms:
                raise ValueError(f'no tempo entry for {file} {diff}')
            bpm = bpms[file, diff] if bpms is not None else options.bpm
            if bpm is None:
                self.skipped.append(dict(file=file, diff=diff, reason='unknown or mixed tempo'))
            else:
                self.entries[i] = dict(file=file, diff=diff, bpm=bpm, samples=[])

    def add(self, i, song, seed, x):
        if i not in self.entries:
            return
        entry = self.entries[i]
        sk = song['sk']

        def solve(positions):
            return infer(positions, sk.b, sk.t, song['chart'].get('tail'), bpm=entry['bpm'],
                         config=self.options.config, trace=self.options.trace)

        if 'reference' not in entry:
            ref = solve(song['xg'])
            self.orders[i] = ref.pop('rapid_order')
            entry['reference'] = ref
        sample = solve(x)
        order = _order(self.orders[i], sample.pop('rapid_order'))
        entry['samples'].append(dict(seed=seed, rapid_order=order, **sample))

    def report(self):
        charts = list(self.entries.values())
        return dict(
            config=asdict(self.options.config),
            bpm_source='override' if self.options.bpm is not None else str(self.options.bpm_map or DEFAULT_MAP),
            charts=len(charts), runs=sum(len(c['samples']) for c in charts),
            skipped=self.skipped,
            by_difficulty=_by_difficulty(charts),
            per_chart=charts,
        )

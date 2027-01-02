#!/usr/bin/env python3
"""Read chart reference tempos, resolving legacy unaligned charts from the archive."""

import argparse
import csv
import json
from math import isfinite
from pathlib import Path, PurePosixPath
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]


def _valid_bpm(value):
    return value if type(value) in (int, float) and isfinite(value) and value > 0 else None


def tempos(info, archive):
    """Only legacy rows without reference_bpm require the original JSON."""
    result = {}
    legacy = {}
    for chart in info['charts']:
        key = (chart['file'], chart['diff'])
        if key in result:
            raise ValueError(f'duplicate chart {key}')
        result[key] = _valid_bpm(chart.get('reference_bpm'))
        if 'reference_bpm' not in chart:
            legacy[key] = (chart['chart_id'], chart['diff'])
    if not legacy:
        return result

    with ZipFile(archive) as source:
        paths = {}
        for name in source.namelist():
            path = PurePosixPath(name)
            if name.startswith('谱面_按曲名/') and path.suffix == '.json':
                key = (path.parent.name, path.stem)
                if key in paths:
                    raise ValueError(f'ambiguous archive member {key}')
                paths[key] = name
        for key, chart_id in legacy.items():
            with source.open(paths[chart_id]) as fh:
                lines = json.load(fh)['judgeLineList']
            values = {line.get('bpm') for line in lines}
            if len(values) == 1:
                result[key] = _valid_bpm(values.pop())
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--info', type=Path, default=ROOT / 'official_notes_info.json')
    parser.add_argument('--zip', type=Path, help='override source_zip recorded in the info file')
    parser.add_argument('--out', type=Path, default=ROOT / 'tmp/handfeel_bpm.csv')
    args = parser.parse_args()
    if args.out.exists():
        parser.error('output already exists, choose a new --out path')
    info = json.loads(args.info.read_text(encoding='utf-8'))
    result = tempos(info, args.zip or info.get('source_zip'))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open('x', encoding='utf-8', newline='') as fh:
        writer = csv.writer(fh)
        writer.writerow(('file', 'diff', 'bpm'))
        for (file, diff), bpm in sorted(result.items()):
            writer.writerow((file, diff, bpm))
    print(f'{args.out}: {len(result)} charts, {sum(v is None for v in result.values())} unknown/mixed')


if __name__ == '__main__':
    main()

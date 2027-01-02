"""Shared-beat regressions using small in-memory charts and a temporary archive."""

import csv
import json
import math
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
from zipfile import ZipFile

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import build_handfeel_bpms as handfeel
import build_official_notes as builder


def note(tick, x=0, hold=0):
    return dict(time=tick, positionX=x, type=3 if hold else 1, holdTime=hold)


def line(bpm, *notes, **events):
    return dict(bpm=bpm, notesAbove=list(notes), **events)


def parse(*lines):
    return builder.parse_rpe_with_timing(dict(judgeLineList=lines))


class TimingTests(unittest.TestCase):
    def test_same_tick_and_position_are_distinct(self):
        rows, meta = parse(line(120, note(64), note(96)), line(240, note(64)))
        self.assertEqual(meta['reference_bpm'], 120)
        self.assertEqual([(r['beat'], r['multi']) for r in rows], [(1, 0), (2, 0), (3, 0)])

    def test_vote_combines_lines_and_sides_and_breaks_ties(self):
        lines = [line(180, note(32), note(48)), line(180, notesBelow=[note(64)]),
                 line(120, note(32), note(64)), line(60), line(60, note(32, x=100))]
        _, meta = parse(*lines)
        self.assertEqual(meta['reference_bpm'], 180)
        self.assertEqual(meta['bpm_note_counts'], {'120.0': 2, '180.0': 3})
        lines.append(line(120, note(128)))
        for order in (lines, reversed(lines)):
            self.assertEqual(parse(*order)[1]['reference_bpm'], 120)

    def test_hold_head_and_tail_conserve_seconds(self):
        rows, meta = parse(line(150, note(32), note(96)), line(210, note(48, hold=28)))
        hold = next(r for r in rows if r['type'] == 'Hold')
        for field, tick in [('beat', 48), ('tail_beat', 76)]:
            self.assertAlmostEqual(hold[field] * 60 / meta['reference_bpm'], tick / 32 * 60 / 210)

    def test_aligned_duplicates_chords_and_distinct_tails(self):
        rows, _ = parse(line(120, note(32), note(64, hold=32), note(96, x=1)),
                        line(240, note(64), note(128, hold=64), note(128, hold=32)))
        self.assertEqual([(r['beat'], r['multi']) for r in rows], [(1, 0), (2, 1), (2, 1), (3, 0)])
        self.assertEqual(sorted(r['tail_beat'] for r in rows if r['type'] == 'Hold'), [2.5, 3])

    def test_motion_and_hold_filter_use_line_ticks(self):
        moving = line(240, note(64), note(64, hold=32),
                      judgeLineMoveEvents=[dict(startTime=0, endTime=64, start=.5, end=.75)],
                      judgeLineRotateEvents=[dict(startTime=64, endTime=96, start=0, end=45)])
        rows, _ = parse(line(120, note(96), note(128)), moving)
        self.assertEqual(len(rows), 3)
        self.assertEqual((rows[0]['type'], rows[0]['beat'], rows[0]['x']), ('Tap', 1, 4))

    def test_single_bpm_keeps_original_output(self):
        chart = dict(judgeLineList=[line(145, note(40, x=2), note(40, x=-2, hold=24))])
        hold, tap = builder.parse_rpe(chart)
        self.assertEqual(hold, dict(type='Hold', multi=1, x=-1.8, beat=1.25, tail_beat=2))
        self.assertEqual((tap['beat'], tap['x'], tap['multi']), (1.25, 1.8, 1))
        self.assertTrue(math.isnan(tap['tail_beat']))

    def test_missing_and_invalid_bpms_do_not_vote(self):
        lines = [dict(notesAbove=[note(32)])] + [
            line(b, note(i * 32)) for i, b in enumerate([0, -1, 'bad', math.nan, math.inf], 2)]
        rows, meta = parse(*lines)
        self.assertIsNone(meta['reference_bpm'])
        self.assertEqual(meta['notes_without_bpm'], 6)
        self.assertEqual([r['beat'] for r in rows], [1, 2, 3, 4, 5, 6])
        rows, meta = parse(*lines, line(160, note(224)))
        self.assertEqual(meta['reference_bpm'], 160)
        self.assertEqual([r['beat'] for r in rows], [1, 2, 3, 4, 5, 6, 7])

    def test_builder_metadata_drives_handfeel_without_archive(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            archive, old = root / 'charts.zip', root / 'old.csv'
            raw, info = root / 'raw.csv', root / 'info.json'
            old.write_text('file\ntest.png\n')
            chart = dict(judgeLineList=[line(145, note(8960, hold=16), note(32)), line(725, note(8960))])
            with ZipFile(archive, 'w') as z:
                z.writestr('谱面_按曲名/test/IN.json', json.dumps(chart))
            args = ['build', '--zip', str(archive), '--old-csv', str(old), '--out', str(raw), '--info', str(info)]
            with patch.object(sys, 'argv', args), patch('builtins.print'):
                builder.main()
            with raw.open(newline='') as f:
                reader = csv.DictReader(f)
                self.assertEqual(reader.fieldnames, ['diff', 'file', 'type', 'multi', 'x', 'beat', 'tail_beat'])
                self.assertEqual([float(row['beat']) for row in reader], [1, 56, 280])
            data = json.loads(info.read_text())
            self.assertIn('timing', data)
            self.assertEqual(data['charts'][0]['reference_bpm'], 145)
            self.assertEqual(handfeel.tempos(data, None), {('test.png', 'IN'): 145})

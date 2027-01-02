# Hand order and placement effort

This is an offline diagnostic for the x-placement model. The evaluator infers a plausible
fingering independently on each sampled placement and the original CSV positions, using
the same beats, types and Hold tails. Both paths are estimates. No human finger labels,
learned comfort weights or playtest scores are available here.

## Run from the repository root

Use the local official data described in [HOLD.md](HOLD.md). Generate the small tempo
map once if it is absent. The builder reads the archive recorded in the info JSON,
accepts an alternative `--zip` path and refuses to overwrite its output.

```sh
python3 scripts/build_handfeel_bpms.py
AR_DEVICE=cpu python3 scripts/eval_attn_v3.py models/ar_attn_v4_holdfeat_ft_holdbest.pt \
  --handfeel two --hand-beam 12 --limit 3 --seeds 3000 4000 --out tmp/hands.json
```

- Remove `--limit` for full frozen validation. A small limit selects the shortest charts,
  which can have no rapid attacks at all. Use `--csv` with a subset of frozen validation
  charts and an explicit limit to target particular difficulties. Keep the chart list
  and seeds identical across experiments because the sampling stream uses chart index.
- Switch to `--handfeel four` for index and middle fingers. Add `--hand-trace` on small
  comparisons for positions, assignments, live anchors and local movement diagnostics.
  Omit `--handfeel` for the original report and runtime. The feature requires rollouts.
- The default map is `tmp/handfeel_bpm.csv`. Supply another `file,diff,bpm` CSV with
  `--hand-bpm-map`. A blank BPM explicitly skips only this diagnostic. Missing keys or
  invalid values raise errors. The builder leaves mixed line tempos blank because the
  flattened CSV loses line identity. Use `--hand-bpm 180` only for a known constant
  tempo or a deliberately hypothetical comparison across **all** selected charts.
- The evaluator sees the actual draws after sampling. It never changes training,
  checkpoint selection, logits, the random stream or the optional `--hard-hold` mask.

For one CSV window, including training examples, call the solver directly. This works
with a generated single-chart CSV from `ar_attn.py` as well, omitting the file/difficulty
filter. A slice starts with free fingers. Solve the full chart and then select trace
rows if earlier anchors or later preparation matter.

```python
import pandas as pd
from scripts.handfeel import Config, TYPES, infer

df = pd.read_csv('official_notes.csv')
g = df[(df.file == 'FracturedAngel.DJRaisei.png') & (df['diff'] == 'IN')
       & df.beat.between(124, 127)]
result = infer(g.x, g.beat, g.type.map(TYPES), g.tail_beat, bpm=301,
               config=Config(mode='two', beam_width=12), trace=True)
print(result['metrics'])
for row in result['trace']:
    print(row['beat'], row['type'], row['finger'], row['anchors'], row['gap_ms'])
```

## Reading the JSON

`rollout.handfeel.per_chart` contains the file, difficulty, BPM, one reference and
one sample per seed. The original row index in a trace refers to the input arrays
after CSV loading. Chords print left to right and repeat the same `group` and
`chord_cost` on each row. Count each group once. A null finger marks an unassigned
contact. The trace can be large.

- `by_difficulty.<diff>.metrics` reports equal-weight chart/seed means, signed
  generated minus reference delta and mean absolute difference separately for each
  difficulty (for example `by_difficulty.IN` and `by_difficulty.AT`). IN and AT are
  never pooled together. Each metric includes only pairs with both values defined.
  Check `pairs` before comparing rates. Undefined ratios are null. Each difficulty
  group also includes its own `charts` and `runs` counts.
- `rapid_order` compares same-hand versus switch decisions on consecutive solo
  non-Drag attacks within 150 ms. Chords and Drags interrupt this sequence. Mirroring
  every hand preserves the decisions. `possible` includes all such transitions,
  `compared` requires both paths to have assigned both endpoints. Each difficulty
  group's summary pools transitions across runs only within that difficulty. Compare
  `agreement` against `always_switch_agreement`.
  `balanced_agreement` averages the match rates for reference switches and stays,
  and is null if either class is absent. Agreement measures resemblance to one
  inferred reference path. Other playable solutions can disagree.
- `chart_jacks` counts rapid solo pairs within 0.5 cells regardless of fingering.
  `finger_jacks` counts rapid nearby reattacks by the same finger, including returns
  during a two-lane trill or repeated chords. It excludes a return from a sustained
  Hold. `left_share` counts assigned events, without weighting by duration.
- `drag_pairs` counts possible links between successive Drag-bearing groups within
  220 ms, taking the smaller number of Drags. Equal-sized groups pair by horizontal
  rank, others by nearest available position. Links farther than 3.25 cells are
  rejected. `drag_continuity` divides uninterrupted same-finger links by all possible
  links, so jumps still lower it. `drag_step_median` uses continued links only.
- `peak_contacts` and `overloaded_groups` include all scheduled live Holds plus new
  contacts. These are properties of the input schedule and finger budget. Actual
  `unassigned` counts depend on which contacts survive overflow. A missed Hold never
  occupies a finger. Check these fields before interpreting any placement score.
- `rush_rate` is the fraction of finger moves exceeding a soft distance budget.
  `cells_per_move` measures actual travel per finger move. First contacts have no
  movement history. Inspect the cost breakdown and individual rushed passages.
  A low total cost can also mean an overly static chart.

## Assumptions and limits

`scripts/handfeel.py` groups onsets within 0.02 beats of the first event, then
enumerates joint chord assignments to free fingers. A beam retains the cheapest
distinct last-event states. More beam width can recover better paths. The default
two fingers are L and R. Four fingers are LM, LI, RI and RM in resting order,
with a small preference for index fingers. Soft penalties cover wrong-side reach,
crossing a live or recently used hand, contacts under one cell apart, and same-hand
span above four cells. The order of inactive fingers matters less as they recover.

A Hold locks one finger at its head x until the tail, exclusive. Missing or zero
duration tails count as `missing_tails` and act as single attacks. Each event needs a
separate finger, even stacked Drags. In overflow the solver prioritizes Holds, then
Taps/Flicks, then Drags, resolving ties by effort. For pools above eight tied notes it
samples eight positions by rank. Each missed event adds 20 arbitrary cost units.

Movement uses elapsed time since release minus recovery (Tap 30, Drag 18, Hold 25,
Flick 65 ms) and 15 ms preparation for a Flick. The distance budget uses at least
30 ms to avoid singularities. Normal speed is 25 cells/s. Continuous Drag motion
uses 45 cells/s without a lift. Excess speed, inadequate recovery, quick same-finger
attacks and broken Drag links add cost. These are adjustable assumptions in
`Config` and the cost functions. They have no clinical or player calibration.

The input lacks vertical movement, line rotation, moving Hold paths, actual touch
windows, device size, handedness, audio accents and reading difficulty. The official
builder also filters steep rotations. The parallel ERABYECONNEC10N AT test uses
`step3_notes_dedup.csv` for this reason. The Fractured Angel IN and Exoplanetary
Mirage AT tests use `official_notes.csv`. These five cold-start windows are training
examples for checking mechanics. Run `python3 -m pytest -q tests` for the suite.
Use blind player comparisons before tuning the weights or ranking checkpoints.

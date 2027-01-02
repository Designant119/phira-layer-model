# Hold clearance for attention charts

Run commands from the repository root. Set `AR_DEVICE=cpu` to force CPU use.
The checkpoint loader expects trusted local PyTorch files. The two legacy
Hold checkpoints and official CSVs are local inputs.

## Prepare the data

```sh
python scripts/build_official_notes.py --zip /path/to/charts_by_song.zip
python scripts/clean_hold_overlaps.py --in official_notes_raw.csv \
  --out official_notes.csv --stats tmp/clean_stats.json
```

Skip the first command if the raw CSV already exists. The builder requires
`--overwrite` to replace raw outputs
and rejects the cleaned CSV as a destination. Reclean older data because
simultaneous Hold heads now precede other note types. The cleaner checks every
note against all earlier live heads, including heads removed in the same pass.
The tail beat is free. Exactly 2.5 cells of separation is legal by default.
Match `--hold-clear` in cleaning to `--pen_hold` in training.

`models/split_frozen.json` assigns whole songs across difficulties. New names
join training. A full evaluation requires all frozen validation songs. The
loader orders notes by beat and skeleton fields and uses seeded permutations
for otherwise identical slots. Mirroring preserves that order.

## Compare checkpoints

```sh
python scripts/eval_attn_v3.py models/ar_attn_v4_holdfeat.pt \
  models/ar_attn_v4_holdfeat_ft_holdbest.pt --seeds 3000 4000 5000 \
  --out tmp/hold-validation.json
```

Use `--csv` for a separate dataset, `--teacher-only` for a fast pass or
`--limit N` for a smoke test on the shortest N charts. The default rollout
generates every validation chart for every seed. It applies structural,
boundary and same-beat filters with **no hard Hold exclusion**. The sampler
CLI defaults to hard Hold clearance. Use `--no-hold-mask` there to match
unmasked evaluation. When spacing is impossible the sampler maximizes the
remaining separation. Hard mode fails explicitly if every in-bounds token
violates Hold clearance.

- `ce` and `val_ce` are mean cross-entropy in nats on sampler support at
  temperature 1 without calibration. `raw_ce` uses the full vocabulary.
  Both use repaired labels. Quantized or copied targets inside a Hold band
  move to the nearest legal candidate. Rows without one retain risk
  supervision and are excluded from CE and regression.
- `teacher` uses observed prefixes. `rollout` uses generated prefixes.
  `raw_hold_mass` uses the full softmax and `sampler_hold_mass` applies the
  filters plus optional temperature and calibration. Both are averaged over
  every row with a live Hold, including illegal gold tokens. Family
  contributions add up to total mass. Undefined rates are null.
- `rollout.collisions` counts actual draws inside the configured band.
  `collision_rate` divides by `hold_rows` across all seeds. See `per_seed`,
  `by_type` and `by_family` for breakdowns. With `--hard-hold` the reported
  probability masses still measure pre-mask risk on the resulting prefixes.

## Fine-tuning and restart

For example, starting at step 8000 with an illustrative absolute CE ceiling
of 4.0 nats, use

```sh
python scripts/ar_attn.py train --resume models/ar_attn_v4_holdfeat.pt \
  --finetune --steps 8250 --lr 0.00003 --lr_min 0.000003 \
  --generated-prob 0.5 --prefix-steps 64 --hold_pen_lambda 1 \
  --rollout-ce-budget 4.0 --rollout-seeds 3000 4000 5000 \
  --out models/hold-generated.pt
```

For step 9750 use `models/ar_attn_v4_holdfeat_ft_holdbest.pt`, a higher
absolute step target such as 10000, and a separate output path. Choose a
ceiling from baseline measurements on the same data and ordering. Historical
CE values used different labels and denominators.

The shared candidate scorer starts with zero output. `--no-candidate-scorer`
disables it for an ablation. `--generated-prob` selects the fraction of
training charts with a generated window. Zero keeps teacher forcing and
`--prefix-steps 0` generates a whole chart. Generation uses the current model
in evaluation mode, without a hard Hold mask. All subsequent features, labels
and clearance targets are rebuilt from the mixed history.

The main file tracks best CE. `_holdbest.pt` tracks teacher sampler mass.
With a budget, `_rolloutbest.pt` minimizes unmasked collision rate among
eligible checkpoints, breaking ties by generated-prefix sampler mass then CE.
This runs full validation rollouts at each evaluation, including the initial
baseline on a warm start.

Resume from `<out>.last.pt` with the same training arguments, omitting
`--finetune`. New checkpoints restore optimizer, cosine schedule, EMA, random
states and best scores. Increasing the original horizon starts a new decay
from the saved learning rate. Legacy files only restore model and EMA weights
and their step. Warm starts remeasure the starting EMA and require a distinct
output path.

Run the focused suite with `python -m unittest discover -s tests -v`.

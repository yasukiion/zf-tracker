# Example outputs

The files in `output/` are the results of analysing the two bundled demonstration
recordings (`app/static/demo/`) with ZF-Tracker 1.0.0. They can be regenerated
from the repository root with:

```bash
python examples/generate_examples.py
```

The script posts the demo CSVs to the application in the same way as the
browser does. Only the creation timestamps change between runs.

## Settings

Each run uses the default settings, the demo tank size (**Use demo tank size**)
and an analysis window from 0 s to the end of the file. Each recording is
analysed twice, with smoothing on (window 1.0 s, σ = 1.0) and with smoothing off.

| Recording | Test | Tank | Scaling factor | Frames |
|-----------|------|------|----------------|--------|
| `NTT_Demo_vol.2.csv` | Novel tank diving test | Square | 0.1191 mm/px | 5,438 |
| `OF_Demo.csv` | Open field test | Circular, 140 mm | 0.1349 mm/px | 5,436 |

The full settings of each run are written at the head of its per-frame CSV.

## Files

| File | Contents |
|------|----------|
| `Output_List.csv` | One row per run, in the order below |
| `NTT_Demo_vol.2.csv` | Per-frame result, novel tank, smoothing on |
| `NTT_Demo_vol.2_smoothing_off.csv` | Per-frame result, novel tank, smoothing off |
| `OF_Demo.csv` | Per-frame result, open field, smoothing on |
| `OF_Demo_smoothing_off.csv` | Per-frame result, open field, smoothing off |

In `Output_List.csv` the application names a repeated analysis of the same file
with a `_(2)` suffix, so the rows are:

| Row name | Run |
|----------|-----|
| `NTT_Demo_vol_2` | Novel tank, smoothing on |
| `NTT_Demo_vol_2_(2)` | Novel tank, smoothing off |
| `OF_Demo` | Open field, smoothing on |
| `OF_Demo_(2)` | Open field, smoothing off |

# ZF-Tracker

Behavioral Analysis Platform for Small Laboratory Fish.

ZF-Tracker is a web application that computes behavioral endpoints from zebrafish
swimming trajectories recorded in the Novel Tank Diving Test (NTT) and the Open
Field Test (OFT).

- Hosted instance: <https://bio-fish-models.com>
- User manual: [Japanese](app/static/manual/ZF-Tracker_User_Manual_v3.9_JA.pdf) / [English](app/static/manual/ZF-Tracker_User_Manual_v3.9_EN.pdf)

## Features

- **Experiment types**: Square NTT, Square OFT and Circular OFT.
- **Input**: CSV or TXT trajectories in pixels.
  - `x,y` columns, optionally with a `frame` column.
  - idTracker.ai `trajectories.txt` (`X1 Y1 ProbId1 ...`). Files with several fish are split into one analysis per fish.
- **Preprocessing**: pixel-to-mm scaling, tank tilt correction, outlier removal,
  interpolation of short gaps, exclusion of long-term missing data, and optional
  Gaussian smoothing.
- **Endpoints**: distance, velocity, time in zone, zone entries (validated by a
  minimum stay), freezing (when smoothing is on), Active Phase Velocity and grid
  occupancy.
- **Output**: per-frame CSV, event timing, zone summary, grid heatmap, time-window
  summaries and an on-screen heatmap and trajectory viewer.

The definitions of every setting and endpoint are in the user manual.

## Requirements

- Python 3.11
- The packages in `requirements.txt`

## Installation

```bash
git clone https://github.com/yasukiion/zf-tracker.git
cd zf-tracker
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Usage

Start the server from the repository root:

```bash
uvicorn app.main:app --host 127.0.0.1 --port 8000
```

Then open <http://127.0.0.1:8000> in a browser.

To try it with the bundled demo data:

1. Choose an experiment type (for example **Square NTT**).
2. Click **Download demo CSV**, then **Use demo tank size**.
3. Upload the demo CSV and click **Run Analysis**.

Uploaded files and analysis results are written under `tmp/` in the repository
root. This folder is ignored by git.

The results of analysing both demo recordings are in [`examples/`](examples/),
together with the script that regenerates them.

## Running the tests

```bash
pytest
```

## Citation

A manuscript describing this application is in preparation. Until it is
published, please cite the software using the metadata in
[`CITATION.cff`](CITATION.cff).

## License

Copyright (c) 2026 Mie University.

- **Source code**: [MIT License](LICENSE).
- **Documentation** (the user manual PDFs in `app/static/manual/`):
  [Creative Commons Attribution 4.0 International (CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/).

## Acknowledgements

ZF-Tracker was developed by PERSOL TEMPSTAFF CO., LTD. (Programmer: Ion Yasuki)
for the Mie University Zebrafish Research Center. The hosted instance is
operated by Zebra Innovate LLC.

Contact: shimada.yasuhito@mie-u.ac.jp

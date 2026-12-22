# TennisLens: Video-Based Tennis Shot Analysis

**CMPE 492 Senior Project, Boğaziçi University, Fall 2026**
Battal Hazar · Advisor: Prof. Fikret Gürgen

TennisLens analyses an ordinary single-camera tennis broadcast on a CPU-only laptop. It:

1. **Tracks players** on the near and far sides with court and motion filters to reduce confusion with officials.
2. **Estimates shot times** from the racket sound, decides **who hit it** and classifies it as **serve, forehand or backhand**.
3. Rebuilds the **rally structure**.
4. Combines this with shot-by-shot match data into an **opponent-specific error profile** and **tactical recommendations**.
5. Shows everything in a local web app (Flask + SQLite).

![Pipeline](docs/figures/pipeline.png)

## Results (360p broadcast, scored against Match Charting Project ground truth)

| Metric | Barcelona 2024 F (development) | US Open 2026 R1 (independent test) |
|---|---|---|
| Shot detection recall | 72.5% | 89.7% |
| Shot detection precision | 69.0% | 59.8% |
| Hitter (who hit) | 87.4% | 95.1% |
| Serve recognition | 82.4% | 78.9% |
| Shot type (S/FH/BH) | 62.1% | 75.4% |

These are the original experiments on 10-minute segments. Hitter, serve and type scores apply to aligned shots. The alignment uses time constraints plus player and stroke agreement and can bias the scores upwards. The reference range is selected by the alignment. F1 is computed from aligned shot counts. These are estimates, not independent timestamp annotations. The full report is [docs/Hazar_Battal_FinalReport.pdf](docs/Hazar_Battal_FinalReport.pdf).

## Review edition

On Windows extract the ZIP, then double-click `Baslat.bat` with 64-bit Python 3.11 or 3.12 installed. The launcher prepares a virtual environment, installs dependencies on first use and opens a local browser. Internet is needed for the initial setup and model download. For manual setup use the instructions below.

* Click any event to seek to its estimated time in the original MP4. Choose a player, stroke or rally, or filter scores below 0.65. These model scores are heuristic. The amber threshold is a review aid, not a probability of error.
* Overlays use the final identity assignment in `shots_2p.py`. Missing boxes remain absent. The side-change list links to estimated timestamps and labels the new near player. Original media and run-specific artifacts must remain available for playback.
* Without a chart, the web page and HTML report use the observed non-serve mix (10+ samples), baseline positions (8+ valid samples) and rally length (5+ rallies per player). The rule thresholds are exploratory. No winner or error labels are inferred from video.
* With a matching chart, the additional full-match error profile is computed from chart data. Its time span can differ from the selected video segment.
* Run `python -m unittest discover -s tests -v` for local checks. Pose estimation and the stroke classifier are unchanged. Long audio is processed in overlapping FFT batches to limit memory usage.
* The bundled academic report describes the original release. No match footage, model weights, local database or private test results are distributed.

## Installation

```bash
# From the extracted folder containing app.py
python -m venv .venv
.venv\Scripts\activate          # macOS / Linux: source .venv/bin/activate
pip install -r requirements.txt
```

No GPU is needed. The YOLOv8-pose weights download automatically the first time you run the pipeline.

## Using the app

```bash
python app.py                   # then open http://127.0.0.1:5000
```

1. **New analysis:** choose a video in `data/raw/` (or upload one), enter the player **near** the camera and the player **far** from it at the start, their dominant hands, the time segment and, optionally, a match chart (`data/mcp_*.csv`).
2. **Court calibration:** click the four **outer (doubles) corners** in this order: far-left, far-right, near-right, near-left.
3. **Match page:** shows progress while the analysis runs. When it finishes you get accuracy cards (if a chart was selected), a summary, tactical recommendations, figures, a CSV download and the full HTML report.

## Command line

```bash
# 1) track both players (a calibration window opens the first time)
python track_players.py data/raw/match.mp4 --start 0.6 --dur 10 --p1 "Stefanos Tsitsipas" --p2 "Casper Ruud"
# 2) shots: audio hits, Viterbi hitter assignment, shot type, side changes
python shots_2p.py outputs/track/match_tracks.npz data/raw/match.mp4 --hand1 R --hand2 R --changeover 20
# 3) accuracy against the match chart
python eval_mcp.py outputs/shots/match_shots.csv data/mcp_reference.csv --first-point 1
# 4) figures, error profile, tactical recommendations, HTML report
python analyze.py --shots outputs/shots/match_shots.csv --ref data/mcp_reference.csv --eval outputs/shots/match_eval.txt
```

`--p1` is the player near the camera at the start of the segment. To build ground truth for any charted match:

```bash
python mcp_charting.py 20260901-W-US_Open-R128-Coco_Gauff-Zeynep_Sonmez charting-w-points-2020s.csv data/mcp_women.csv
```

## Repository layout

| Path | Purpose |
|---|---|
| `app.py` | TennisLens web interface (Flask + SQLite) |
| `track_players.py` | Court calibration, camera-motion alignment, near/far pose, person selection, side changes |
| `shots_2p.py` | Audio hit detection, rally segmentation, Viterbi hitter, serve and forehand/backhand rules |
| `eval_mcp.py` | Time-consistent alignment with the match chart and accuracy metrics |
| `analyze.py` | Error profile, tactical rules, figures, HTML report |
| `mcp_charting.py`, `mcp_reference.py` | Match Charting Project parsers (GitHub CSV / Tennis Abstract text) |
| `type_features.py`, `train_type.py` | Learned forehand/backhand experiment (a negative result, see report) |
| `stage_a/` | Stage A: labelling tool, pose extraction, CNN-BiLSTM training and demo on practice videos |
| `data/` | Ground-truth tables for the two evaluation matches |
| `docs/` | Final report and figures |

## Data and licences

- Match data: [Match Charting Project](https://github.com/JeffSackmann/tennis_MatchChartingProject), Jeff Sackmann and contributors, CC BY-NC-SA 4.0. The derived tables in `data/` are shared under the same licence.
- Broadcast videos were used only locally for non-commercial research and are **not** part of this repository. Analyse only videos you recorded yourself or have the right to use.
- Pose estimation: Ultralytics YOLOv8 (AGPL-3.0).

## Optional motion filter

After an analysis, select **Filter false hits** on the original result page. A separate record is created using the original pose and track files. The model and raw results remain unchanged. Equivalent command-line baseline predictions are unaffected. The filtered record includes a CSV audit, excluded timestamps and updated summaries. This filter cannot recover missed contacts, revise a player assignment or detect a true winner. It can discard valid strokes, especially on distant players with poor wrist visibility. It uses no match chart when selecting contacts.

The filter checks each assigned player's wrists relative to torso height, both players' court displacement, body box changes and overhead motion. A baseline position alone is insufficient to accept a serve. Zeroed joints are ignored. Confidence is not an event probability. Thresholds are exploratory, tested on short development examples. The academic report and prior benchmarks concern the baseline only.

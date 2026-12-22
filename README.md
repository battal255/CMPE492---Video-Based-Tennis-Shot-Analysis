# TennisLens: Video-Based Tennis Shot Analysis

**CMPE 492 Senior Project, Boğaziçi University, Fall 2026**
Battal Hazar · Advisor: Prof. Fikret Gürgen

TennisLens analyses an ordinary single-camera tennis broadcast on a CPU-only laptop. It:

1. **Tracks both players** (near and far) without confusing them with umpires, ball kids or spectators.
2. **Detects every shot** from the racket sound, decides **who hit it** and classifies it as **serve, forehand or backhand**.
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

Each number comes from the first 10 minutes of a full professional match. Our predictions are aligned to the chart with a time-consistent dynamic programme (`eval_mcp.py`), so the evaluation cannot quietly shuffle rallies to raise the score. The full report is [docs/Hazar_Battal_FinalReport.pdf](docs/Hazar_Battal_FinalReport.pdf).

## Installation

```bash
git clone https://github.com/battal255/CMPE492---Video-Based-Tennis-Shot-Analysis
cd CMPE492---Video-Based-Tennis-Shot-Analysis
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

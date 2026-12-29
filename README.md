# Smart Video Surveillance

Intelligent video surveillance system: **detection** (RT-DETR / YOLOv8), **multi-object tracking** (ByteTrack),
**line & zone counting**, **configurable alerts** (saturated zone, intrusion), **SQLite event log** and a
**Streamlit dashboard**.

> Work in progress — this README is completed at each step.

## Installation

Python 3.10+ (tested with 3.12).

```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# Linux / macOS
source .venv/bin/activate

# PyTorch CPU build (GPU build optional, see pytorch.org)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
```

Model weights (`rtdetr-l.pt`, `yolov8n.pt`, ...) are downloaded automatically by Ultralytics into `weights/`
on first run. They are **not** committed. For an offline demo, run once with internet beforehand.
`ffmpeg` is recommended (re-encodes the output video to H.264 so it plays in a browser / Streamlit).

## Data

Videos go into `data/` (not committed).

- **Test videos**: short royalty-free street clips from [Pexels](https://www.pexels.com/search/videos/street%20traffic/)
  saved as `data/pex1.mp4`, `data/pex2.mp4`, `data/pex3.mp4`.
- **MOT17** (sequences 02 and 04, with `gt.txt`, pedestrians only): download `MOT17.zip` from
  [motchallenge.net/data/MOT17](https://motchallenge.net/data/MOT17/), then
  `python scripts/prepare_mot17.py --zip data/raw/MOT17.zip --seqs 02 04 --delete-archive`
  (frames streamed from the zip -> H.264 `data/MOT17-02.mp4`, `data/gt/MOT17-02/gt.txt`; archive deleted).

## How it works

For every frame:

1. **Detect** — the model (RT-DETR or YOLOv8) finds persons and vehicles (boxes).
2. **Track** — ByteTrack links boxes from frame to frame and gives each object a stable ID (`#44 person`).
3. **Count** — thanks to the ID, each object is counted **once** (otherwise a car visible 2 s = 50 counts).
   The position of an object is the **bottom-center of its box** (feet of a person, ground under a vehicle).
   - *Line*: counts objects whose position crosses the line, per direction (`left->right`, `right->left`).
     A crossing is confirmed after `min_crossing_frames` (5) consecutive frames on the other side, so an
     object hesitating on the line is not counted several times.
   - *Zone*: `inside now` = objects in the polygon on this frame; `entered total` = number of different
     objects that entered since the start (leaving and coming back counts once).
4. **Alerts**
   - `zone_saturated`: a zone with `max_objects` holds more objects than allowed for at least
     `saturation_min_seconds` (1 s); then at most one alert every `cooldown_seconds` (10 s).
   - `intrusion`: an object of the zone's `classes` enters a zone marked `forbidden` (one alert per object).
5. **Log** — every line crossing, zone entry and alert is written to SQLite.

Lines, zones, classes and thresholds use normalized coordinates (0..1). Each video has its own rules in
`configs/<video name>.yaml`; without such a file, `config.yaml` is used. The pipeline and the dashboard pick
the right file automatically. The geometry of `config.yaml` is tuned for `pex1.mp4`: yellow line on the crosswalk, blue zone `crosswalk`
(saturation above 6 persons), red zone `restricted_sidewalk` (demo scenario: persons not allowed).

### On-screen panel (top-left)

```
Model yolov8n | 8.3 FPS | objects tracked now: 11          model, speed, objects followed on this frame
Line 'crossing_line' crossings: left->right 1 | right->left 2
Zone 'crosswalk' [max 6]: inside now 6 | entered total 10
Zone 'restricted_sidewalk' [FORBIDDEN]: inside now 0 | entered total 1
Alerts: zone_saturated 1, intrusion 1                       alerts raised since the start
```

New alerts are shown for 3 s in a red banner (bottom-left). A saturated zone turns orange.

## Run the pipeline

```bash
# YOLOv8n (fast on CPU, ~3 min for pex1)
python run_pipeline.py --source data/pex1.mp4 --model yolov8n.pt
# RT-DETR-L (default model in config.yaml, slow on CPU: limit frames)
python run_pipeline.py --source data/pex1.mp4 --max-frames 50
# options: --device auto|cpu|cuda:0  --imgsz 640  --resize-width 960  --max-frames N  --show
```

Outputs go to `outputs/<video>_<model>/`:

| File | Content |
|---|---|
| `annotated.mp4` | H.264 video: boxes + IDs, trajectories, line, zones, panel, alert banner |
| `events.db` | SQLite: `runs` (one row per run), `events` (line crossings, zone entries), `alerts` |
| `metrics.json` | speed (ms/frame, FPS) and final counts |

### Results on `pex1.mp4` (936 frames, 1920x1080, YOLOv8n, CPU)

| Metric | Value |
|---|---|
| Speed | 8.09 FPS on an idle machine, 2.26 FPS when other programs use the CPU (pipeline only) |
| Unique objects (track IDs) | 59 (52 person, 7 car) |
| `crossing_line` | left->right 3, right->left 3 (5 persons, one of them made a round trip) |
| `crosswalk` zone | 39 persons entered, max 9 inside at once |
| `restricted_sidewalk` zone (persons only) | 5 entered, max 2 inside at once |
| Alerts | 2 `zone_saturated` (5.76 s, 25.76 s), 5 `intrusion` |
| SQLite rows | 50 events (6 line crossings, 44 zone entries), 7 alerts |

## Demo: gate of the old medina of Fes (Bab Boujloud)

Goal: measure how many persons go to the gate, warn when the square is crowded, and warn when somebody stays
near the hole of the public works. The hand-held video is first stabilized so that lines and zones stay in place:

```bash
python scripts/stabilize_video.py --source data/medina4.mp4 --output data/medina4_stable.mp4
python run_pipeline.py --source data/medina4_stable.mp4 --model yolov8n.pt
```

| Rule (`configs/medina4_stable.yaml`) | System output (35 s, YOLOv8n) |
|---|---|
| `gate_line`: persons, `to gate` / `from gate` | 23 / 16 |
| `street_line`: vehicles, left->right / right->left | 2 / 1 |
| `plaza`: more than 15 persons for 1 s -> saturation alert | max 20 inside, 2 alerts |
| `works_hole`: a person stays 1 s near the hole -> intrusion alert | 19 alerts |

Comparison with a manual count (`results/medina4_manual_count.json`), made on a video that shows only the lines,
after the lines and settings were fixed:

| Crossings | Manual | YOLOv8n | RT-DETR-L |
|---|---|---|---|
| Persons to the gate | 24 | 23 | 27 |
| Persons from the gate | 21 | 16 | 23 |
| Vehicles left->right | 4 | 2 | 5 |
| Vehicles right->left | 1 | 1 | 2 |

YOLOv8n counts too few crossings and RT-DETR-L too many: it finds more hidden objects but loses their ID more often.

These are totals: a missed person and a wrong count can cancel out, so they do not prove that each crossing is
right (the one-by-one check is done on MOT17-04 below). The camera is at eye level: hidden persons can be
missed or get a new ID (one person can then raise two alerts). 35 s measure the flow; predicting crowded hours
would need recordings over several days.

## Validation against the MOT17 ground truth (persons)

MOT17-04 is a public benchmark video where every person is annotated on every frame. The annotated boxes and
our tracked boxes go through the **same counting code**, and each crossing is matched one by one (same line,
same direction, within 1 s and 100 px). Three lines were fixed before looking at any score.

```bash
python scripts/cache_detections.py --source data/mot17-04.mp4 --model yolov8n.pt   # slow: runs the model once
python scripts/evaluate_mot17.py --seq mot17-04 --gt data/gt/gt-04.txt --config configs/mot17-04.yaml
```

Result with YOLOv8n, imgsz 640, 1050 frames (`results/mot17-04_yolov8n_640.json`):

| Counting | Truth | Ours |
|---|---|---|
| Line crossings (3 lines) | 39 | 41, of which 36 correct (3 missed, 5 wrong) |
| `roadway` zone, persons inside (mean) | 1.5 | 1.5 (mean error 0.04) |
| `walkway` zone, persons inside (mean) | 7.5 | 4.3 (mean error 3.28) |

| Tracking (MOT17 protocol) | MOTA | IDF1 | HOTA | Recall | Precision | ID switches |
|---|---|---|---|---|---|---|
| YOLOv8n + ByteTrack | 34.8 | 48.7 | 40.5 | 36.8 % | 94.9 % | 36 |

Reading: what is detected is almost always a real person (precision), but the small YOLOv8n model misses many
distant or hidden persons (recall). Counting is reliable where people are close and visible, and
underestimates dense or partly hidden areas. MOT17 validates persons only: its vehicles here are all parked.

## GPU run and benchmark (Colab / Kaggle)

Open [`notebooks/colab_gpu.ipynb`](https://colab.research.google.com/github/Ouassimgithub/smart-video-surveillance/blob/main/notebooks/colab_gpu.ipynb),
choose a GPU runtime and run the cells in order. It compares RT-DETR and YOLOv8, renders the annotated videos and
downloads `resultats.zip`: unzip it at the project root to use the results offline in the dashboard.
`scripts/benchmark.py` writes `results/benchmark.md` and also runs on CPU.

Results on a Tesla T4, imgsz 640 (details and limits in [`results/benchmark.md`](results/benchmark.md)):

| Model | Detection FPS | mAP50-95 (coco128) | MOT17-04 recall | MOT17-04 IDF1 | Crossings found (of 39) / wrong |
|---|---|---|---|---|---|
| YOLOv8n | about 80-100 | 0.447 | 36.8 % | 48.7 | 36 / 5 |
| YOLOv8s | about 80-100 | 0.590 | 41.8 % | 49.2 | 37 / 4 |
| RT-DETR-L | 23.5 | 0.654 | 41.6 % | 44.4 | 38 / 6 |

Full pipeline on the medina video (2246x990): 24.4 FPS with YOLOv8n, 17.2 FPS with RT-DETR-L (video at 30 FPS).

## Tests

```bash
pip install pytest
python -m pytest tests      # counting and alert rules, no model or video needed
```

## Dashboard (Streamlit)

```bash
streamlit run app.py        # then open http://localhost:8501
```

The sidebar has a **Mode** selector that can be changed at any time, without restarting the app:

| Mode | What it does |
|---|---|
| **Direct** | Processes the selected video frame by frame with the chosen model (YOLOv8n by default) and updates the annotated frame, counters, a live chart (zone occupancy, line crossings) and the alert history in real time. Buttons: ▶ Démarrer, ⏸ Pause, ⟲ Recommencer. The header shows the active mode and the FPS (total and computation only). Events are logged to `outputs/live/<video>_<model>/events.db`. Switching to Pré-calculé and back resumes where it stopped. |
| **Pré-calculé** | Reads `outputs/<video>_<model>/` produced by `run_pipeline.py` (annotated video, `metrics.json`, `events.db`): video player, final counters, cumulative counts over time, alert history. No computation. If the folder is missing, the page shows the command to generate it (no automatic switch). |

The app opens in **Pré-calculé**. The detection model is loaded only when you press ▶ Démarrer in Direct mode
(once per model, then kept in memory). On a busy CPU this first load can take 1-2 minutes: before a demo,
close other programs and press ▶ Démarrer once in advance.

For the demo, use **Pré-calculé** (smooth video, works offline) and show **Direct** to prove the pipeline
runs live. Streamlit telemetry is disabled in `.streamlit/config.toml` (no internet needed).

Live speed on the development machine (pex1, 960 px wide, YOLOv8n, CPU shared with the browser and other
processes): 1.4–2.7 FPS computation, about 1.1 FPS displayed. The CLI pipeline reached 8.1 FPS at 1920 px
on the same machine when it was otherwise idle, so live speed mostly depends on CPU load.

### Detection speed

Measured on the development machine (CPU only, 2 physical cores / 4 threads, `pex1.mp4` 1920x1080,
first 100 frames, imgsz 640, detection only):

| Model | Mean inference | Model FPS |
|---|---|---|
| RT-DETR-L | 3989 ms | 0.25 |
| YOLOv8n | 187 ms | 5.35 |

RT-DETR-L is too heavy for real-time on this CPU: use YOLOv8n for live CPU demos, and RT-DETR on GPU
(Colab/Kaggle) for pre-computed results.

## Project structure

```
config.yaml              configuration (model, tracker, lines, zones, alerts)
run_pipeline.py          headless pipeline: video -> annotated video + SQLite + metrics JSON
app.py                   Streamlit dashboard
src/config.py            config loading, normalized -> pixel geometry
src/detector.py          RT-DETR / YOLOv8 detection (Ultralytics -> supervision)
src/tracker.py           ByteTrack (Roboflow `trackers` package)
src/counter.py           line and zone counting
src/alerts.py            saturation and intrusion alerts
src/database.py          SQLite event log
src/pipeline.py          per-frame pipeline: detect -> track -> count -> alerts -> annotate
scripts/prepare_mot17.py MOT17 sequences -> mp4 + gt.txt
scripts/cache_detections.py  run the model once on a video, save raw detections
scripts/evaluate_mot17.py    tracking and counting scores against the MOT17 ground truth
configs/                 rules per video (medina4_stable.yaml, mot17-04.yaml)
scripts/stabilize_video.py   align a hand-held video on one reference frame
tests/                   counting and alert rules
```

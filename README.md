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

## Data

Videos go into `data/` (not committed).

- **Test videos**: short royalty-free street clips from [Pexels](https://www.pexels.com/search/videos/street%20traffic/)
  saved as `data/pex1.mp4`, `data/pex2.mp4`, `data/pex3.mp4`.
- **MOT17** (sequences 04 and 08, with `gt.txt`): download `MOT17.zip` from
  [motchallenge.net/data/MOT17](https://motchallenge.net/data/MOT17/), then
  `python scripts/prepare_mot17.py --zip data/raw/MOT17.zip --seqs 04 08 --delete-archive`
  (frames streamed from the zip -> H.264 `data/MOT17-04.mp4`, `data/gt/MOT17-04/gt.txt`; archive deleted).

## Detection, tracking and counting on a video

```bash
# full pipeline: detection + ByteTrack + line/zone counting (YOLOv8n, fast on CPU)
python scripts/run_video.py --source data/pex1.mp4 --model yolov8n.pt
# RT-DETR-L (default model in config.yaml, slow on CPU: limit frames)
python scripts/run_video.py --source data/pex1.mp4 --max-frames 50
# detection only (no tracking / counting)
python scripts/run_video.py --source data/pex1.mp4 --model yolov8n.pt --no-track --max-frames 100
# options: --device auto|cpu|cuda:0  --imgsz 640  --resize-width 960  --show  --output path.mp4
```

The annotated video is written to `outputs/<video>_<model>_<track|det>.mp4` (open it with VLC). It shows
boxes with track IDs, trajectories, the counting line (in/out), the zones (blue = normal, red = forbidden)
and a live counter panel. The script prints a summary at the end.

**How counting works**
- *Line*: an object is counted when the bottom-center of its box (feet / wheels) crosses the line;
  direction gives `in` / `out`, per class.
- *Zone*: an object is inside when its bottom-center is in the polygon. The zone reports its current
  occupancy, its max simultaneous occupancy and the number of unique track IDs that entered it.
- Lines and zones are defined in `config.yaml` with normalized coordinates (0..1), so they work at any
  resolution. The provided geometry is tuned for `pex1.mp4`.

Result on `pex1.mp4` (936 frames, YOLOv8n, CPU):

| Metric | Value |
|---|---|
| Pipeline speed | 163.5 ms/frame (6.11 FPS), 4.89 FPS end-to-end |
| Unique track IDs | 59 (52 person, 7 car) |
| `crossing_line` | in 4, out 4 (person) |
| `crosswalk` zone | 40 unique entries (39 person, 1 car), max 9 simultaneous |
| `restricted_sidewalk` zone | 5 unique entries (person), max 2 simultaneous |

Sanity check: an independent trajectory-based count finds 5 tracks whose ground point lies on both sides
of the line, versus 8 LineZone crossings. A track jittering on the line can be counted in both directions.

### Detection speed

Measured on the development machine (CPU only, 2 physical cores / 4 threads, `pex1.mp4` 1920x1080, first 100 frames, imgsz 640, detection only):

| Model | Mean inference | Model FPS | End-to-end FPS |
|---|---|---|---|
| RT-DETR-L | 3989 ms | 0.25 | 0.24 |
| YOLOv8n | 187 ms | 5.35 | 3.97 |

RT-DETR-L is too heavy for real-time on this CPU: use YOLOv8n for live CPU demos, and RT-DETR on GPU
(Colab/Kaggle) for pre-computed results.

## Project structure

```
config.yaml           configuration (model, thresholds, lines, zones, alerts)
src/config.py         config loading, normalized -> pixel geometry
src/detector.py       RT-DETR / YOLOv8 detection (Ultralytics -> supervision)
src/tracker.py        ByteTrack (Roboflow `trackers` package)
src/counter.py        line and zone counting
src/pipeline.py       per-frame pipeline: detect -> track -> count -> annotate
src/alerts.py         alerts
src/database.py       SQLite event log
app.py                Streamlit dashboard
scripts/run_video.py  CLI pipeline: video -> annotated video
```

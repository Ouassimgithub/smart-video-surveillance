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

## Step 1 — detection on a video

```bash
# RT-DETR-L (default model in config.yaml)
python scripts/run_video.py --source data/pex1.mp4 --max-frames 100
# YOLOv8n for comparison
python scripts/run_video.py --source data/pex1.mp4 --max-frames 100 --model yolov8n.pt
# options: --device auto|cpu|cuda:0  --imgsz 640  --resize-width 960  --show  --output path.mp4
```

The annotated video is written to `outputs/annotated_<model>.mp4` and the script prints timing and
per-class detection counts.

Measured on the development machine (CPU only, 2 physical cores / 4 threads, `pex1.mp4` 1920x1080, first 100 frames, imgsz 640):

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
src/tracker.py        ByteTrack
src/counter.py        line and zone counting
src/alerts.py         alerts
src/database.py       SQLite event log
app.py                Streamlit dashboard
scripts/run_video.py  CLI pipeline: video -> annotated video
```

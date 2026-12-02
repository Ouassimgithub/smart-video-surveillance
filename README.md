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

Videos go into `data/` (not committed). See the "Test video" section below.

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

"""Streamlit dashboard: annotated video, live counters, alert history.

Two modes, switchable at any time from the sidebar:
- Direct      : processes the chosen video frame by frame with the configured
                model (YOLOv8n on CPU by default) and updates counters, alerts
                and the chart in real time. Events are logged to SQLite.
- Pré-calculé : reads outputs/<video>_<model>/ produced by run_pipeline.py
                (annotated video, metrics.json, events.db). No computation.

Run:  streamlit run app.py
"""
from __future__ import annotations

import copy
import json
import time
from collections import deque
from pathlib import Path

import cv2
import pandas as pd
import streamlit as st

from src.config import config_path_for, load_config, resolve_path
from src.database import EventDB, read_table

# src.detector and src.pipeline (PyTorch, Ultralytics) are slow to import: they are loaded
# only when the user starts Direct mode, so the page and Pré-calculé open quickly.

st.set_page_config(page_title="Smart Video Surveillance", page_icon="🎥", layout="wide")

CFG = load_config("config.yaml")
DATA_DIR = resolve_path("data")
OUT_DIR = resolve_path(CFG["video"].get("output_dir", "outputs"))
LIVE_DIR = OUT_DIR / "live"
DISPLAY_WIDTH = 960          # frames are downscaled for display only
UI_REFRESH_EVERY = 10        # update counters / chart / alerts every N frames (UI is costly on CPU)
CHART_EVERY = 5              # one chart point every N frames
LIVE_MODELS = ["yolov8n.pt", "yolov8s.pt", "rtdetr-l.pt"]


# --------------------------------------------------------------------------- helpers
@st.cache_resource(show_spinner=False)
def get_detector(name: str, device: str, imgsz: int):
    """Loaded once per (model, device, imgsz) and shared across reruns."""
    from src.detector import Detector

    cfg = copy.deepcopy(CFG)
    cfg["model"].update(name=name, device=device, imgsz=imgsz)
    det = Detector.from_config(cfg)
    det.warmup()
    return det


def render_counters(stats: dict, container) -> None:
    """Counters from pipeline.stats() or metrics.json (same structure)."""
    with container.container():
        cols = st.columns(2)
        cols[0].metric("Objets uniques suivis", stats.get("unique_tracks", 0))
        alerts = stats.get("alerts", {}) or {}
        cols[1].metric("Alertes", sum(alerts.values()),
                       help=", ".join(f"{k}: {v}" for k, v in alerts.items()) or "aucune")
        for name, s in (stats.get("lines") or {}).items():
            dirs = [k for k in s if k not in ("total", "by_class")]
            st.markdown(f"**Ligne `{name}`** — franchissements")
            c = st.columns(len(dirs) or 1)
            for i, d in enumerate(dirs):
                c[i].metric(d, s[d])
        for name, s in (stats.get("zones") or {}).items():
            tag = " 🔴 interdite" if s.get("forbidden") else (
                f" (max {s['max_objects']})" if s.get("max_objects") else "")
            st.markdown(f"**Zone `{name}`**{tag}")
            live = "tracked_now" in stats  # "inside now" only makes sense while playing
            c = st.columns(3 if live else 2)
            if live:
                c[0].metric("Dedans maintenant", s["inside_now"])
            c[-2].metric("Entrés au total", s["entered_total"])
            c[-1].metric("Max simultané", s["max_simultaneous"])


def alerts_frame(alerts: list[dict] | pd.DataFrame) -> pd.DataFrame:
    df = pd.DataFrame(alerts)
    if df.empty:
        return pd.DataFrame(columns=["temps (s)", "type", "zone", "message"])
    df = df.rename(columns={"time_s": "temps (s)"})
    return df[["temps (s)", "type", "zone", "message"]].iloc[::-1].reset_index(drop=True)


def close_live() -> None:
    live = st.session_state.get("live")
    if live:
        live["cap"].release()
        live["db"].close()
    st.session_state.live = None


def open_live(video: Path, model: str, resize_width: int | None) -> dict:
    """Load the model (first time only) and open the video. Called on Démarrer only."""
    from src.pipeline import SurveillancePipeline

    cap = cv2.VideoCapture(str(video))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    if resize_width and resize_width < w:
        h, w = int(h * resize_width / w), resize_width
    detector = get_detector(model, CFG["model"].get("device", "auto"), CFG["model"].get("imgsz", 640))
    pipeline = SurveillancePipeline(CFG, w, h, fps, detector=detector)
    # commit every frame: never keeps a write transaction open while the UI waits
    db = EventDB(LIVE_DIR / f"{video.stem}_{detector.name}" / "events.db", commit_every=1)
    db.start_run(video.name, detector.name, detector.device, w, h, fps, CFG)
    return {"key": (str(video), model, resize_width), "cap": cap, "fps": fps, "total": total,
            "w": w, "h": h, "pipeline": pipeline, "db": db, "alerts": [], "history": [],
            "loop_s": deque(maxlen=30), "proc_s": deque(maxlen=30), "last_frame": None, "stats": pipeline.stats(), "done": False}


# --------------------------------------------------------------------------- sidebar
st.session_state.setdefault("running", False)
st.session_state.setdefault("live", None)

st.sidebar.title("🎥 Surveillance")
mode = st.sidebar.radio("Mode", ["Direct", "Pré-calculé"], index=1, key="mode")

videos = sorted(DATA_DIR.glob("*.mp4"))
if not videos:
    st.error(f"Aucune vidéo .mp4 dans `{DATA_DIR}`. Place une vidéo dans `data/` (voir README).")
    st.stop()
default_video = next((v for v in (resolve_path(CFG["video"].get("demo") or ""),
                                  resolve_path(CFG["video"]["source"])) if v in videos), videos[0])
video = st.sidebar.selectbox("Vidéo", videos, format_func=lambda p: p.name,
                             index=videos.index(default_video))
CFG = load_config(config_path_for(video))  # rules of the selected video

st.sidebar.caption(f"Règles ({config_path_for(video)})")
for z in CFG.get("zones", []) or []:
    rule = "interdite → alerte intrusion" if z.get("forbidden") else (
        f"alerte si > {z['max_objects']} objets" if z.get("max_objects") else "comptage seul")
    st.sidebar.markdown(f"- zone `{z['name']}` : {rule}")
for l in CFG.get("lines", []) or []:
    st.sidebar.markdown(f"- ligne `{l['name']}` : comptage des franchissements")


# --------------------------------------------------------------------------- Pré-calculé
def precomputed_mode() -> None:
    runs = sorted(p.parent for p in OUT_DIR.glob(f"{video.stem}_*/metrics.json"))
    st.title("Mode actif : Pré-calculé")
    if not runs:
        st.warning(
            f"Aucun résultat pré-calculé pour **{video.name}** (dossier `outputs/{video.stem}_<modèle>/` absent).\n\n"
            "Pour le générer, lance dans un terminal (venv activé), puis recharge cette page :"
        )
        st.code(f"python run_pipeline.py --source data/{video.name} --model yolov8n.pt", language="powershell")
        if resolve_path("notebooks/colab_gpu.ipynb").exists():
            st.caption("Ou sur GPU avec `notebooks/colab_gpu.ipynb` (Colab/Kaggle), puis copie le dossier "
                       "de résultats dans `outputs/`.")
        return

    run = st.sidebar.selectbox("Résultat", runs, format_func=lambda p: p.name)
    metrics = json.loads((run / "metrics.json").read_text(encoding="utf-8"))
    st.caption(f"Dossier `{run.relative_to(OUT_DIR.parent)}` — modèle **{metrics['model']}** sur "
               f"{metrics['device']}, {metrics['frames']} images, {metrics['pipeline_fps']} FPS au calcul")

    left, right = st.columns([3, 2])
    with left:
        video_file = run / "annotated.mp4"
        if video_file.exists():
            st.video(str(video_file))
        else:
            st.error("annotated.mp4 manquant dans ce dossier.")
    with right:
        st.subheader("Compteurs (fin de vidéo)")
        render_counters(metrics, st.empty())

    db = run / "events.db"
    if not db.exists():
        st.error("events.db manquant dans ce dossier.")
        return
    events, alerts = read_table(db, "events"), read_table(db, "alerts")
    c1, c2 = st.columns(2)
    with c1:
        st.subheader("Comptages cumulés dans le temps")
        if events.empty:
            st.info("Aucun événement.")
        else:
            events["série"] = events["source"] + events["direction"].fillna("").map(
                lambda d: f" ({d})" if d else " (entrées)")
            curve = (events.assign(n=1).pivot_table(index="time_s", columns="série", values="n",
                                                    aggfunc="sum").fillna(0).cumsum())
            st.line_chart(curve, x_label="temps (s)", y_label="cumul")
    with c2:
        st.subheader(f"Historique des alertes ({len(alerts)})")
        st.dataframe(alerts_frame(alerts), hide_index=True, height=320)


# --------------------------------------------------------------------------- Direct
def direct_mode() -> None:
    model = st.sidebar.selectbox("Modèle", LIVE_MODELS, index=0,
                                 help="YOLOv8n conseillé sur CPU ; RT-DETR est très lent sans GPU.")
    resize = st.sidebar.select_slider("Largeur de traitement", options=[640, 960, 1280, "originale"],
                                      value=960, help="Plus petit = plus rapide.")
    resize_width = None if resize == "originale" else int(resize)

    live = st.session_state.live
    if live is not None and live["key"] != (str(video), model, resize_width):
        close_live()
        st.session_state.running = False
        live = None

    b1, b2 = st.sidebar.columns(2)
    if b1.button("▶ Démarrer", help="Démarrer / reprendre", width="stretch",
                 disabled=live is not None and live["done"]):
        if live is None:
            with st.spinner(f"Chargement du modèle {model} (une seule fois, plus long si le PC est chargé)…"):
                live = st.session_state.live = open_live(video, model, resize_width)
        st.session_state.running = True
    if b2.button("⏸ Pause", width="stretch"):
        st.session_state.running = False
    if st.sidebar.button("⟲ Recommencer", help="Remet la vidéo et les compteurs à zéro", width="stretch"):
        close_live()
        st.session_state.running = False
        st.rerun()  # redraw the buttons (Démarrer is disabled at the end of a video)

    if live is None:  # nothing started yet: no model loaded
        st.title("Mode actif : Direct")
        st.info("Appuie sur « ▶ Démarrer » (barre latérale) pour charger le modèle et lancer le traitement.")
        return

    title = st.empty()
    progress = st.progress(0.0)
    left, right = st.columns([3, 2])
    frame_ph = left.empty()
    with right:
        st.subheader("Compteurs en direct")
        counters_ph = st.empty()
    c1, c2 = st.columns(2)
    with c1:
        st.subheader("Courbe en direct")
        chart_ph = st.empty()
    with c2:
        alerts_title = st.empty()
        alerts_ph = st.empty()

    def refresh(full: bool = True) -> None:
        p = live["pipeline"]
        fps = len(live["loop_s"]) / sum(live["loop_s"]) if live["loop_s"] else 0.0
        fps_proc = len(live["proc_s"]) / sum(live["proc_s"]) if live["proc_s"] else 0.0
        state = "▶ en cours" if st.session_state.running else ("✔ terminé" if live["done"] else "⏸ en pause")
        title.markdown(f"# Mode actif : Direct — {fps:.1f} FPS\n"
                       f"{state} · modèle **{p.detector.name}** sur {p.detector.device} · "
                       f"image {p.frame_idx}/{live['total']} · {live['w']}x{live['h']} · "
                       f"calcul seul {fps_proc:.1f} FPS (le reste = affichage)")
        progress.progress(min(1.0, p.frame_idx / max(1, live["total"])))
        if live["last_frame"] is not None:
            frame_ph.image(live["last_frame"], channels="RGB", width="stretch", output_format="JPEG")
        else:
            frame_ph.info("Appuie sur « ▶ Démarrer » (barre latérale) pour lancer le traitement de la vidéo.")
        if full:
            render_counters(live["stats"], counters_ph)
            if live["history"]:
                chart_ph.line_chart(pd.DataFrame(live["history"]).set_index("temps (s)"),
                                    x_label="temps (s)", y_label="objets")
            else:
                chart_ph.info("La courbe apparaît au démarrage.")
            alerts_title.subheader(f"Historique des alertes ({len(live['alerts'])})")
            alerts_ph.dataframe(alerts_frame(live["alerts"]), hide_index=True, height=320)

    refresh()
    # Processing loop. Any sidebar interaction (mode switch, pause, ...) makes Streamlit
    # rerun the script, which stops this loop; the state lives in session_state so
    # coming back to Direct resumes where it was.
    while st.session_state.running:
        t0 = time.perf_counter()
        ok, frame = live["cap"].read()
        if not ok:
            st.session_state.running = False
            live["done"] = True
            live["db"].end_run(live["pipeline"].frame_idx,
                               round(len(live["loop_s"]) / max(1e-6, sum(live["loop_s"])), 2))
            refresh()
            st.success("Fin de la vidéo. Les événements sont enregistrés dans "
                       f"`{live['db'].path.relative_to(OUT_DIR.parent)}`.")
            break
        if frame.shape[1] != live["w"]:
            frame = cv2.resize(frame, (live["w"], live["h"]))
        res = live["pipeline"].process(frame)
        live["proc_s"].append(time.perf_counter() - t0)
        live["db"].log(res.events, res.alerts)
        live["alerts"].extend(res.alerts)
        live["stats"] = res.stats
        if live["pipeline"].frame_idx % CHART_EVERY == 0:
            row = {"temps (s)": res.stats["time_s"]}
            for name, z in res.stats["zones"].items():
                row[f"{name} (dedans)"] = z["inside_now"]
            for name, l in res.stats["lines"].items():
                row[f"{name} (franchissements)"] = l["total"]
            live["history"].append(row)

        disp = res.frame
        if disp.shape[1] > DISPLAY_WIDTH:
            disp = cv2.resize(disp, (DISPLAY_WIDTH, int(disp.shape[0] * DISPLAY_WIDTH / disp.shape[1])))
        live["last_frame"] = cv2.cvtColor(disp, cv2.COLOR_BGR2RGB)
        refresh(full=res.alerts != [] or live["pipeline"].frame_idx % UI_REFRESH_EVERY == 0)
        live["loop_s"].append(time.perf_counter() - t0)  # FPS includes display time


if mode == "Direct":
    direct_mode()
else:
    precomputed_mode()

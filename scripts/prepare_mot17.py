"""Convert MOT17 sequences to .mp4 directly from the official archive.

Frames are streamed out of MOT17.zip (no full extraction), encoded to H.264
with ffmpeg (browser-playable, needed later by Streamlit), and gt.txt +
seqinfo.ini are kept. Use --delete-archive to remove the zip afterwards.

Usage:
    python scripts/prepare_mot17.py --zip data/raw/MOT17.zip --seqs 04 08 --delete-archive
"""
from __future__ import annotations

import argparse
import configparser
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent


def find_seq_prefix(names: list[str], seq: str, detector: str) -> str:
    tag = f"MOT17-{seq}-{detector}/"
    for n in names:
        if "/train/" in n and tag in n:
            return n[: n.index(tag) + len(tag)]
    raise SystemExit(f"Sequence {tag} not found in archive")


def encode(zf: zipfile.ZipFile, frames: list[str], fps: float, out: Path) -> None:
    if shutil.which("ffmpeg"):
        cmd = ["ffmpeg", "-y", "-loglevel", "error", "-f", "image2pipe", "-framerate", str(fps),
               "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "23", str(out)]
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
        for f in frames:
            proc.stdin.write(zf.read(f))
        proc.stdin.close()
        if proc.wait() != 0:
            raise SystemExit("ffmpeg failed")
    else:  # fallback: OpenCV mp4v (not playable in browsers)
        writer = None
        for f in frames:
            img = cv2.imdecode(np.frombuffer(zf.read(f), np.uint8), cv2.IMREAD_COLOR)
            if writer is None:
                h, w = img.shape[:2]
                writer = cv2.VideoWriter(str(out), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
            writer.write(img)
        writer.release()


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--zip", default="data/raw/MOT17.zip")
    p.add_argument("--seqs", nargs="+", default=["04", "08"])
    p.add_argument("--detector", default="FRCNN", help="variant folder (images are identical)")
    p.add_argument("--out-dir", default="data")
    p.add_argument("--delete-archive", action="store_true")
    args = p.parse_args()

    zip_path = ROOT / args.zip
    out_dir = ROOT / args.out_dir
    if not zip_path.exists():
        sys.exit(f"Archive not found: {zip_path}")

    with zipfile.ZipFile(zip_path) as zf:
        names = zf.namelist()
        for seq in args.seqs:
            prefix = find_seq_prefix(names, seq, args.detector)
            ini = configparser.ConfigParser()
            ini.read_string(zf.read(prefix + "seqinfo.ini").decode())
            fps = float(ini["Sequence"]["frameRate"])
            frames = sorted(n for n in names if n.startswith(prefix + "img1/") and n.endswith(".jpg"))

            name = f"MOT17-{seq}"
            video = out_dir / f"{name}.mp4"
            gt_dir = out_dir / "gt" / name
            gt_dir.mkdir(parents=True, exist_ok=True)
            print(f"{name}: {len(frames)} frames @ {fps} fps -> {video}")
            encode(zf, frames, fps, video)
            (gt_dir / "gt.txt").write_bytes(zf.read(prefix + "gt/gt.txt"))
            (gt_dir / "seqinfo.ini").write_bytes(zf.read(prefix + "seqinfo.ini"))
            print(f"  ok: {video.stat().st_size / 1e6:.1f} MB, gt -> {gt_dir}")

    if args.delete_archive:
        zip_path.unlink()
        print(f"Deleted archive {zip_path}")


if __name__ == "__main__":
    main()

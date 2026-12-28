"""Stabilize a hand-held video so that fixed lines and zones stay on the same place of the scene.

Every frame is aligned on one reference frame (the middle one) with ORB background matches and a
RANSAC homography, then all frames are cropped to the area that is always visible.

    python scripts/stabilize_video.py --source data/medina4.mp4 --output data/medina4_stable.mp4
"""
import argparse
import subprocess
from pathlib import Path

import cv2
import numpy as np

SCALE = 0.5  # motion is estimated at half resolution


def frames(path):
    cap = cv2.VideoCapture(str(path))
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        yield frame
    cap.release()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()
    if args.output.resolve() == args.source.resolve():
        ap.error("--output must differ from --source")

    cap = cv2.VideoCapture(str(args.source))
    fps, w, h = cap.get(cv2.CAP_PROP_FPS), int(cap.get(3)), int(cap.get(4))
    cap.release()
    orb, matcher = cv2.ORB_create(1500), cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)

    feats = []
    for f in frames(args.source):
        small = cv2.cvtColor(cv2.resize(f, None, fx=SCALE, fy=SCALE), cv2.COLOR_BGR2GRAY)
        kp, desc = orb.detectAndCompute(small, None)
        feats.append((np.float32([k.pt for k in kp]) / SCALE, desc))
    n = len(feats)
    ref_pts, ref_desc = feats[n // 2]

    # Frame corners expressed in the reference frame, then lightly smoothed over time
    corners = np.float32([[0, 0], [w, 0], [w, h], [0, h]]).reshape(-1, 1, 2)
    moved, inliers = [], []
    for pts, desc in feats:
        m = matcher.match(desc, ref_desc)
        H, mask = cv2.findHomography(pts[[x.queryIdx for x in m]], ref_pts[[x.trainIdx for x in m]],
                                     cv2.RANSAC, 4.0)
        good = 0 if mask is None else int(mask.sum())
        inliers.append(good)
        moved.append(cv2.perspectiveTransform(corners, H)[:, 0] if good >= 40 else moved[-1])
    moved = np.array(moved)
    pad = np.pad(moved, ((3, 3), (0, 0), (0, 0)), mode="edge")
    kernel = np.exp(-0.5 * (np.arange(-3, 4) / 1.2) ** 2)
    smooth = sum(k * pad[i:i + n] for i, k in enumerate(kernel / kernel.sum()))

    x0 = int(np.ceil(max(0, smooth[:, [0, 3], 0].max())))
    x1 = int(np.floor(min(w, smooth[:, [1, 2], 0].min())))
    y0 = int(np.ceil(max(0, smooth[:, [0, 1], 1].max())))
    y1 = int(np.floor(min(h, smooth[:, [2, 3], 1].min())))
    cw, ch = (x1 - x0) // 2 * 2, (y1 - y0) // 2 * 2
    print(f"{n} frames | matches min {min(inliers)} median {int(np.median(inliers))} | "
          f"frames without reliable match {sum(i < 40 for i in inliers)} | {w}x{h} -> {cw}x{ch}", flush=True)

    enc = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24",
                            "-s", f"{cw}x{ch}", "-r", f"{fps:.5f}", "-i", "-", "-c:v", "libx264",
                            "-preset", "veryfast", "-crf", "18", "-pix_fmt", "yuv420p", str(args.output)],
                           stdin=subprocess.PIPE)
    shift = np.array([[1, 0, -x0], [0, 1, -y0], [0, 0, 1]], float)
    for f, quad in zip(frames(args.source), smooth):
        H = shift @ cv2.getPerspectiveTransform(corners[:, 0], quad.astype(np.float32))
        enc.stdin.write(cv2.warpPerspective(f, H, (cw, ch)).tobytes())
    enc.stdin.close()
    if enc.wait() != 0:
        raise SystemExit("ffmpeg failed")
    print(f"Saved {args.output}")


if __name__ == "__main__":
    main()

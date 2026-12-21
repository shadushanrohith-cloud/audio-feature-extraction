import subprocess
import shutil
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

# ============================================================
# Audio visualizer: frame CSV -> video frames -> mp4 (with mp3)
# Usage:  python src\make_video.py "Alan Walker - Faded" 20
#         (the 20 = preview length in seconds, optional)
# ============================================================

BASE_DIR = Path(__file__).resolve().parent.parent
AUDIO_DIR = BASE_DIR / "audio"
DATASET_DIR = BASE_DIR / "dataset"
VIDEO_DIR = BASE_DIR / "videos"

W, H, FPS = 1280, 720, 30


def norm(x, lo=5, hi=95):
    """Scale to 0..1 using percentiles (ignores extreme spikes)."""
    a, b = np.percentile(x, [lo, hi])
    return np.clip((x - a) / (b - a + 1e-12), 0, 1)


def smooth(x, n):
    return np.convolve(x, np.ones(n) / n, mode="same")


def envelope(x, release=0.85):
    """Fast attack, slow release: bounces up instantly, falls gently."""
    out = np.zeros_like(x)
    prev = 0.0
    for i, v in enumerate(x):
        prev = max(v, prev * release)
        out[i] = prev
    return out


def main():
    if len(sys.argv) < 2:
        print('Usage: python src\\make_video.py "SONG NAME" [seconds]')
        print("\nAvailable songs:")
        for f in sorted(DATASET_DIR.glob("audio_features_*.csv")):
            print("  ", f.stem.replace("audio_features_", "", 1))
        return

    song = sys.argv[1]
    limit = float(sys.argv[2]) if len(sys.argv) > 2 else None

    csv_path = DATASET_DIR / f"audio_features_{song}.csv"
    mp3_path = AUDIO_DIR / f"{song}.mp3"
    for p in (csv_path, mp3_path):
        if not p.exists():
            print(f"Missing file: {p}")
            return

    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        print("ffmpeg not found.")
        return

    df = pd.read_csv(csv_path)
    t_feat = ((df["time_start"] + df["time_end"]) / 2).to_numpy()

    duration = float(df["time_end"].max())
    if limit:
        duration = min(duration, limit)
    n_frames = int(duration * FPS)
    t_vid = np.arange(n_frames) / FPS

    def resample(col):
        return np.interp(t_vid, t_feat, df[col].to_numpy())

    # 20 audio rows/second -> 30 video frames/second (interpolated)
    rms = envelope(norm(resample("rms")))
    bass = envelope(norm(np.log10(resample("bass_energy") + 1e-12)))
    cent = smooth(norm(resample("spectral_centroid")), 15)
    mfcc = np.stack(
        [smooth(norm(resample(f"mfcc_{k}")), 5) for k in range(1, 14)], axis=1
    )

    VIDEO_DIR.mkdir(exist_ok=True)
    out_path = VIDEO_DIR / f"{song}.mp4"

    cmd = [
        ffmpeg, "-y", "-loglevel", "error",
        "-f", "rawvideo", "-pix_fmt", "bgr24",
        "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-",
        "-i", str(mp3_path),
        "-t", f"{duration:.3f}",
        "-c:v", "libx264", "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-shortest",
        str(out_path),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)

    cx, cy = W // 2, H // 2
    print(f"Rendering {n_frames} frames ({duration:.1f} s) ...")

    try:
        for i in range(n_frames):
            # background gets a little brighter on bass hits
            g = int(10 + 30 * bass[i])
            frame = np.full((H, W, 3), (g + 10, g, g), np.uint8)

            # colour follows spectral centroid (brighter sound -> different hue)
            hue = int(100 + 70 * cent[i])
            hsv = np.uint8([[[hue % 180, 220, 255]]])
            color = tuple(int(c) for c in cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)[0, 0])

            radius = int(80 + 120 * rms[i])
            ring = radius + 25 + int(70 * bass[i])

            # 26 spokes driven by the 13 MFCCs (mirrored), slowly rotating
            for k in range(26):
                idx = k if k < 13 else 25 - k
                length = 20 + 140 * mfcc[i, idx]
                ang = 2 * np.pi * k / 26 + i * 0.004
                x1 = int(cx + (ring + 8) * np.cos(ang))
                y1 = int(cy + (ring + 8) * np.sin(ang))
                x2 = int(cx + (ring + 8 + length) * np.cos(ang))
                y2 = int(cy + (ring + 8 + length) * np.sin(ang))
                cv2.line(frame, (x1, y1), (x2, y2), color, 6, cv2.LINE_AA)

            cv2.circle(frame, (cx, cy), ring, color, 3, cv2.LINE_AA)
            cv2.circle(frame, (cx, cy), radius, color, -1, cv2.LINE_AA)

            proc.stdin.write(frame.tobytes())

            if i % 150 == 0:
                print(f"  frame {i}/{n_frames}")
    except BrokenPipeError:
        print("ffmpeg stopped early. Check the error above.")

    proc.stdin.close()
    proc.wait()
    print(f"\nSaved: {out_path}")


main()

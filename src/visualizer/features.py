from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parents[2]
AUDIO_DIR = BASE_DIR / "audio"
DATASET_DIR = BASE_DIR / "dataset"
TRACK_FILE = BASE_DIR / "track_id" / "track_id.csv"


def norm(x, lo=5, hi=95):
    a, b = np.percentile(x, [lo, hi])
    return np.clip((x - a) / (b - a + 1e-12), 0, 1)


def smooth(x, n):
    return np.convolve(x, np.ones(n) / n, mode="same")


def envelope(x, release=0.85):
    """Fast attack, slow release."""
    out = np.zeros_like(x)
    prev = 0.0
    for i, v in enumerate(x):
        prev = max(v, prev * release)
        out[i] = prev
    return out


@dataclass
class Features:
    """Everything a style needs. All arrays have one value per VIDEO frame."""
    song: str
    fps: int
    n_frames: int
    duration: float
    rms: np.ndarray          # loudness, 0..1
    bass: np.ndarray         # bass level, 0..1
    mid: np.ndarray          # mid level, 0..1
    treble: np.ndarray       # treble level, 0..1
    centroid: np.ndarray     # brightness of sound, 0..1
    mfcc: np.ndarray         # shape (n_frames, 13), each 0..1
    track: dict              # song-level info: tempo, key, mode, ... (may be empty)


def _track_info(song):
    if not TRACK_FILE.exists():
        return {}
    table = pd.read_csv(TRACK_FILE)
    row = table[table["song_name"] == song]
    return row.iloc[0].to_dict() if len(row) else {}


def _read_dataset(song):
    """Returns the song's feature table and the middle time of each row."""
    df = pd.read_csv(DATASET_DIR / f"audio_features_{song}.csv")
    t_feat = ((df["time_start"] + df["time_end"]) / 2).to_numpy()
    return df, t_feat


def load_features(song, fps=30, limit=None, start=0.0):
    df, t_feat = _read_dataset(song)

    total = float(df["time_end"].max())
    start = min(max(0.0, float(start)), total)
    duration = total - start
    if limit:
        duration = min(duration, float(limit))
    n_frames = int(duration * fps)
    t_vid = start + np.arange(n_frames) / fps

    def col(name):
        return np.interp(t_vid, t_feat, df[name].to_numpy())

    def level(name):
        return envelope(norm(np.log10(col(name) + 1e-12)))

    mfcc = np.stack([smooth(norm(col(f"mfcc_{k}")), 5) for k in range(1, 14)], axis=1)

    return Features(
        song=song, fps=fps, n_frames=n_frames, duration=duration,
        rms=envelope(norm(col("rms"))),
        bass=level("bass_energy"),
        mid=level("mid_energy"),
        treble=level("treble_energy"),
        centroid=smooth(norm(col("spectral_centroid")), 15),
        mfcc=mfcc,
        track=_track_info(song),
    )


def find_best_start(song, seconds=30):
    """Start time (in seconds) of the loudest section of the given length."""
    df, t_feat = _read_dataset(song)
    duration = float(df["time_end"].max())
    if seconds >= duration:
        return 0.0

    step = 0.1
    t = np.arange(0, duration, step)
    rms = np.interp(t, t_feat, df["rms"].to_numpy())

    window = max(1, int(seconds / step))
    total = np.concatenate([[0.0], np.cumsum(rms)])
    sums = total[window:] - total[:-window]
    return float(np.argmax(sums) * step)


def song_table():
    """{track_id: song_name} from track_id.csv (empty if it doesn't exist)."""
    if not TRACK_FILE.exists():
        return {}
    t = pd.read_csv(TRACK_FILE, usecols=["track_id", "song_name"])
    return dict(zip(t["track_id"], t["song_name"]))


def resolve_song(key):
    """Accepts a track id (T0001, t1 or just 1) or a song name. Returns the song name."""
    k = str(key).strip()
    ids = song_table()
    if k.isdigit():
        k = f"T{int(k):04d}"
    for tid, name in ids.items():
        if tid.upper() == k.upper():
            return name
    return key          # not an id, so treat it as the song name
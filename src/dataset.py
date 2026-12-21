import numpy as np
import pandas as pd
from scipy.signal import find_peaks

from track_store import DATASET_DIR, update_tracks, TRACK_FILE

# Reads every frame CSV (audio_features_*.csv)
# -> writes frame statistics into dataset/track_id.csv

HOP_SECONDS = 0.050
MFCC_COLS = [f"mfcc_{i}" for i in range(1, 14)]


def summarise(df: pd.DataFrame) -> dict:
    features = df.drop(columns=["time_start", "time_end"])
    row = {}

    for col in features.columns:
        s = features[col]
        row[f"{col}_mean"] = s.mean()
        row[f"{col}_std"] = s.std()
        row[f"{col}_min"] = s.min()
        row[f"{col}_max"] = s.max()
        row[f"{col}_median"] = s.median()
        row[f"{col}_p10"] = s.quantile(0.10)
        row[f"{col}_p90"] = s.quantile(0.90)

    rms = features["rms"].to_numpy()
    bass = features["bass_energy"].mean()
    mid = features["mid_energy"].mean()
    treble = features["treble_energy"].mean()
    total = bass + mid + treble + 1e-12

    row["energy_variability"] = rms.std() / (rms.mean() + 1e-12)
    row["bass_ratio"] = bass / total
    row["mid_ratio"] = mid / total
    row["treble_ratio"] = treble / total
    row["brightness"] = features["spectral_centroid"].mean()
    row["noisiness"] = features["zero_crossing_rate"].mean()
    row["spectral_spread"] = features["spectral_bandwidth"].mean()

    t = np.arange(len(rms)) * HOP_SECONDS
    row["rms_slope"] = np.polyfit(t, rms, 1)[0]

    mfcc = features[MFCC_COLS].to_numpy()
    row["mfcc_flux_mean"] = np.linalg.norm(np.diff(mfcc, axis=0), axis=1).mean()

    median_rms = np.median(rms)
    row["loud_fraction"] = float(np.mean(rms > median_rms * 1.5))
    row["quiet_fraction"] = float(np.mean(rms < median_rms * 0.5))

    peaks, _ = find_peaks(rms, prominence=rms.std())
    row["peak_count"] = len(peaks)
    row["peak_position"] = float(np.argmax(rms) / len(rms))

    return row


csv_files = sorted(DATASET_DIR.glob("audio_features_*.csv"))
print(f"\nFrame CSV files found : {len(csv_files)}")

rows = []
for number, csv_file in enumerate(csv_files, start=1):
    song_name = csv_file.stem.replace("audio_features_", "", 1)
    print(f"[{number}/{len(csv_files)}] {song_name}")
    try:
        row = {"song_name": song_name}
        row.update(summarise(pd.read_csv(csv_file)))
        rows.append(row)
    except Exception as error:
        print(f"   FAILED: {error}")

update_tracks(rows)
print(f"\nSongs updated : {len(rows)}")
print(f"Saved         : {TRACK_FILE}")
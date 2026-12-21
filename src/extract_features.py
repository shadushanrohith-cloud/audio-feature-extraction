from pathlib import Path
import shutil
import subprocess

import librosa
import numpy as np
import pandas as pd

# ============================================================
# VOXY AUDIO PIPELINE
# 1. Convert any audio/video file in audio/ to MP3
# 2. Delete the original file if conversion succeeded
# 3. Analyse every MP3 (skip if already analysed)
# ============================================================

BASE_DIR = Path(__file__).resolve().parent.parent
AUDIO_DIR = BASE_DIR / "audio"
DATASET_DIR = BASE_DIR / "dataset"

for folder in (AUDIO_DIR, DATASET_DIR):
    folder.mkdir(parents=True, exist_ok=True)

# Everything in this list gets converted to mp3
CONVERT_EXTENSIONS = {
    ".m4a", ".wav", ".flac", ".ogg", ".aac", ".wma",
    ".opus", ".mp4", ".webm", ".mkv", ".mov", ".aiff", ".amr",
}

SAMPLE_RATE = 44100
FRAME_DURATION = 0.100   # 100 ms window
HOP_DURATION = 0.050     # 50 ms hop


# ============================================================
# STEP 1 + 2: CONVERT TO MP3 AND DELETE ORIGINALS
# ============================================================

def convert_all_to_mp3():
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        print("\nERROR: ffmpeg not found. Restart VS Code and try again.")
        return

    files = sorted(
        f for f in AUDIO_DIR.iterdir()
        if f.is_file() and f.suffix.lower() in CONVERT_EXTENSIONS
    )

    print(f"\nFiles to convert : {len(files)}")

    for f in files:
        mp3_path = f.with_suffix(".mp3")
        print(f"  Converting: {f.name}")

        if mp3_path.exists():
            print("    MP3 already exists -> skipping conversion")
        else:
            result = subprocess.run(
                [ffmpeg, "-n", "-loglevel", "error",
                 "-i", str(f), "-vn", "-q:a", "2", str(mp3_path)],
                capture_output=True, text=True
            )
            if result.returncode != 0 or not mp3_path.exists():
                print(f"    FAILED: {result.stderr.strip()}")
                if mp3_path.exists():
                    mp3_path.unlink()   # remove half-written file
                continue                # keep the original file

        # Conversion succeeded -> delete the original
        f.unlink()
        print("    Done -> original deleted")


# ============================================================
# STEP 3: FEATURE EXTRACTION
# ============================================================

def extract_features(audio_path: Path) -> pd.DataFrame:
    audio, sr = librosa.load(audio_path, sr=SAMPLE_RATE, mono=True)

    frame_length = int(FRAME_DURATION * sr)
    hop_length = int(HOP_DURATION * sr)
    window = np.hanning(frame_length)

    print(f"  Duration      : {len(audio) / sr:.2f} s")

    frequencies = np.fft.rfftfreq(frame_length, d=1 / sr)
    bass_mask = (frequencies >= 20) & (frequencies < 250)
    mid_mask = (frequencies >= 250) & (frequencies < 4000)
    treble_mask = (frequencies >= 4000) & (frequencies <= 20000)

    features = []

    for start in range(0, len(audio) - frame_length + 1, hop_length):
        frame = audio[start:start + frame_length]

        rms = np.sqrt(np.mean(frame ** 2))
        zcr = np.sum(np.abs(np.diff(np.sign(frame)))) / (2 * len(frame))

        spectrum = np.abs(np.fft.rfft(frame * window))
        spectrum_sum = np.sum(spectrum) + 1e-10

        centroid = np.sum(frequencies * spectrum) / spectrum_sum
        bandwidth = np.sqrt(
            np.sum(((frequencies - centroid) ** 2) * spectrum) / spectrum_sum
        )

        cumulative = np.cumsum(spectrum)
        rolloff_idx = np.searchsorted(cumulative, 0.85 * cumulative[-1])
        rolloff = frequencies[min(rolloff_idx, len(frequencies) - 1)]

        bass_energy = np.mean(spectrum[bass_mask] ** 2)
        mid_energy = np.mean(spectrum[mid_mask] ** 2)
        treble_energy = np.mean(spectrum[treble_mask] ** 2)

        mfcc = librosa.feature.mfcc(
            y=frame, sr=sr, n_mfcc=13,
            n_fft=frame_length, hop_length=frame_length
        )
        mfcc_values = mfcc[:, 0]

        row = {
            "time_start": start / sr,
            "time_end": (start + frame_length) / sr,
            "rms": rms,
            "zero_crossing_rate": zcr,
            "spectral_centroid": centroid,
            "spectral_bandwidth": bandwidth,
            "spectral_rolloff": rolloff,
            "bass_energy": bass_energy,
            "mid_energy": mid_energy,
            "treble_energy": treble_energy,
        }
        for i in range(13):
            row[f"mfcc_{i + 1}"] = mfcc_values[i]

        features.append(row)

    return pd.DataFrame(features)


def analyse_all_mp3():
    mp3_files = sorted(
        f for f in AUDIO_DIR.iterdir()
        if f.is_file() and f.suffix.lower() == ".mp3"
    )

    print(f"\nMP3 files found  : {len(mp3_files)}")

    analysed, skipped, failed = 0, 0, 0

    for number, mp3 in enumerate(mp3_files, start=1):
        output_file = DATASET_DIR / f"audio_features_{mp3.stem}.csv"
        print(f"\n[{number}/{len(mp3_files)}] {mp3.name}")

        if output_file.exists():
            print("  Already analysed -> skipped")
            skipped += 1
            continue

        try:
            df = extract_features(mp3)
            df.to_csv(output_file, index=False)
            print(f"  Frames        : {len(df)}")
            print(f"  Saved to      : {output_file.name}")
            analysed += 1
        except Exception as error:
            print(f"  FAILED: {error}")
            failed += 1

    print("\n==========================================")
    print(f"Analysed : {analysed}")
    print(f"Skipped  : {skipped}")
    print(f"Failed   : {failed}")
    print("==========================================")


# ============================================================
# RUN
# ============================================================

print("\n========== VOXY PIPELINE ==========")
convert_all_to_mp3()
analyse_all_mp3()
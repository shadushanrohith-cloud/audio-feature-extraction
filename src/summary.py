from pathlib import Path

import librosa
import numpy as np

from track_store import load_table, update_tracks, TRACK_FILE

# tempo, key, mode, dynamic_range, onset_rate, beat_regularity
# -> written into dataset/track_id.csv

BASE_DIR = Path(__file__).resolve().parent.parent
AUDIO_DIR = BASE_DIR / "audio"
SR = 22050

NOTE_NAMES = ["C", "C#", "D", "D#", "E", "F",
              "F#", "G", "G#", "A", "A#", "B"]
MAJOR_PROFILE = np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09,
                          2.52, 5.19, 2.39, 3.66, 2.29, 2.88])
MINOR_PROFILE = np.array([6.33, 2.68, 3.52, 5.38, 2.60, 3.53,
                          2.54, 4.75, 3.98, 2.69, 3.34, 3.17])


def detect_key(y, sr):
    chroma_mean = librosa.feature.chroma_cqt(y=y, sr=sr).mean(axis=1)
    best_score, best_key, best_mode = -2.0, 0, "major"
    for shift in range(12):
        rotated = np.roll(chroma_mean, -shift)
        for mode, profile in (("major", MAJOR_PROFILE), ("minor", MINOR_PROFILE)):
            score = np.corrcoef(rotated, profile)[0, 1]
            if score > best_score:
                best_score, best_key, best_mode = score, shift, mode
    return NOTE_NAMES[best_key], best_mode, float(best_score)


def song_features(audio_path: Path) -> dict:
    y, sr = librosa.load(audio_path, sr=SR, mono=True)
    duration = len(y) / sr

    tempo, beat_frames = librosa.beat.beat_track(y=y, sr=sr)
    tempo = float(np.atleast_1d(tempo)[0])
    beat_times = librosa.frames_to_time(beat_frames, sr=sr)

    if len(beat_times) > 2:
        intervals = np.diff(beat_times)
        beat_regularity = float(np.std(intervals) / np.mean(intervals))
    else:
        beat_regularity = float("nan")

    onsets = librosa.onset.onset_detect(y=y, sr=sr, units="time")
    onset_rate = len(onsets) / duration

    rms = librosa.feature.rms(y=y)[0]
    rms_db = librosa.amplitude_to_db(rms + 1e-10, ref=np.max)
    dynamic_range = float(np.percentile(rms_db, 95) - np.percentile(rms_db, 5))

    key, mode, key_confidence = detect_key(y, sr)

    return {
        "duration": round(duration, 2),
        "tempo": round(tempo, 1),
        "key": key,
        "mode": mode,
        "key_confidence": round(key_confidence, 3),
        "dynamic_range": round(dynamic_range, 2),
        "onset_rate": round(onset_rate, 3),
        "beat_regularity": round(beat_regularity, 4),
    }


table = load_table()
done = set(table["song_name"][table["tempo"].notna()]) if "tempo" in table.columns else set()

mp3_files = sorted(AUDIO_DIR.glob("*.mp3"))
print(f"\nMP3 files found : {len(mp3_files)}")

rows = []
for number, mp3 in enumerate(mp3_files, start=1):
    print(f"[{number}/{len(mp3_files)}] {mp3.name}")
    if mp3.stem in done:
        print("   Already analysed -> skipped")
        continue
    try:
        row = {"song_name": mp3.stem}
        row.update(song_features(mp3))
        rows.append(row)
        print(f"   tempo={row['tempo']}  key={row['key']} {row['mode']}")
    except Exception as error:
        print(f"   FAILED: {error}")

update_tracks(rows)
print(f"\nSongs updated : {len(rows)}")
print(f"Saved         : {TRACK_FILE}")
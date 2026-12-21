import subprocess
import sys
import time
from pathlib import Path

# ============================================================
# Run the whole pipeline with one command:  python src\main.py
# ============================================================

SRC_DIR = Path(__file__).resolve().parent

STEPS = [
    "extract_features.py",   # frame CSV per song  -> dataset/audio_features_<song>.csv
    "summary.py",            # tempo, key...       -> track_id/track_id.csv
    "dataset.py",            # frame statistics    -> track_id/track_id.csv
]

start_all = time.time()

for number, script in enumerate(STEPS, start=1):
    print("\n" + "=" * 60)
    print(f"STEP {number}/{len(STEPS)}: {script}")
    print("=" * 60)

    start = time.time()
    result = subprocess.run([sys.executable, str(SRC_DIR / script)])

    if result.returncode != 0:
        print(f"\nSTOPPED: {script} failed (exit code {result.returncode}).")
        print("Fix the error above, then run main.py again.")
        sys.exit(result.returncode)

    print(f"\n{script} finished in {time.time() - start:.1f} s")

print("\n" + "=" * 60)
print(f"ALL DONE in {time.time() - start_all:.1f} s")
print("Final table: track_id\\track_id.csv")
print("=" * 60)
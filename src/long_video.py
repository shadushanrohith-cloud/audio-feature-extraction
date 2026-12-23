import json
import shutil
import subprocess
import time
import urllib.request
from pathlib import Path

from send_prompt import URL, send
from visualizer.features import AUDIO_DIR, BASE_DIR, load_features

# CHANGE THESE
COMFY = Path(r"C:\path\to\ComfyUI")   # folder containing input and output
SONG = "Hawasaka Ma - Lahiru ft. Abesheka"
SUBJECT = "a shark swimming in blue water"
FIRST_IMAGE = BASE_DIR / "shark.png"
LIMIT = 3            # test with 3 clips; use None for the full song
RESET_EVERY = 6      # go back to the original image to limit drift

WORK = BASE_DIR / "clips"
WORK.mkdir(exist_ok=True)


def ffmpeg(*args):
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", *map(str, args)], check=True)


def wait(job):
    while True:
        with urllib.request.urlopen(f"{URL}/history/{job}") as res:
            history = json.load(res)
        if job in history:
            for node in history[job]["outputs"].values():
                for items in node.values():
                    for item in items:
                        if isinstance(item, dict) and item.get("filename", "").endswith(".mp4"):
                            return COMFY / "output" / item["subfolder"] / item["filename"]
            raise RuntimeError("Job finished without a video. Check ComfyUI.")
        time.sleep(10)


f = load_features(SONG)
step = 5 * f.fps
starts = list(range(0, f.n_frames, step))[:LIMIT]
image = FIRST_IMAGE
parts = []

for n, a in enumerate(starts):
    clip = WORK / f"clip_{n:03d}.mp4"
    if not clip.exists():              # lets you resume after a stop
        if n % RESET_EVERY == 0:
            image = FIRST_IMAGE
        name = f"chain_{n:03d}.png"
        shutil.copy(image, COMFY / "input" / name)
        loud = f.rms[a:a + step].mean()
        mood = "calm" if loud < 0.4 else "energetic" if loud < 0.7 else "intense"
        print(f"Clip {n + 1}/{len(starts)}: {mood}")
        result = wait(send(SUBJECT, mood, name))
        # drop the repeated first frame
        ffmpeg("-i", result, "-vf", "trim=start_frame=1,setpts=PTS-STARTPTS",
               "-an", "-c:v", "libx264", "-pix_fmt", "yuv420p", clip)
    image = WORK / f"last_{n:03d}.png"
    ffmpeg("-sseof", "-0.5", "-i", clip, "-update", "1", image)
    parts.append(f"file '{clip.name}'")

(WORK / "list.txt").write_text("\n".join(parts))
(BASE_DIR / "videos").mkdir(exist_ok=True)
ffmpeg("-f", "concat", "-safe", "0", "-i", WORK / "list.txt",
       "-i", AUDIO_DIR / f"{SONG}.mp3", "-c:v", "copy", "-c:a", "aac",
       "-shortest", BASE_DIR / "videos" / "long_video.mp4")
print("Saved videos\\long_video.mp4")
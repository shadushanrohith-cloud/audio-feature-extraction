import shutil
import subprocess

from . import get_styles
from .features import AUDIO_DIR, BASE_DIR, DATASET_DIR, load_features

VIDEO_DIR = BASE_DIR / "videos"


def list_songs():
    return sorted(
        f.stem.replace("audio_features_", "", 1)
        for f in DATASET_DIR.glob("audio_features_*.csv")
    )


def preview_frame(song, style_name, params=None, second=10.0,
                  size=(1280, 720), fps=30):
    """One image for the GUI preview (no video is written)."""
    feats = load_features(song, fps)
    style = get_styles()[style_name](size[0], size[1], fps, feats, params)
    i = min(int(second * fps), feats.n_frames - 1)
    return style.render(i)


def render_video(song, style_name, params=None, limit=None, start=0.0,
                 size=(1280, 720), fps=30, progress=None, should_cancel=None):
    """
    start / limit      -> render only that part of the song (seconds)
    progress(i, n)     -> called while rendering (for a GUI progress bar)
    should_cancel()    -> return True to stop (for a GUI cancel button)
    Returns the path of the mp4, or None if cancelled / failed.
    """
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        raise RuntimeError("ffmpeg not found")

    mp3 = AUDIO_DIR / f"{song}.mp3"
    if not mp3.exists():
        raise FileNotFoundError(mp3)

    styles = get_styles()
    if style_name not in styles:
        raise KeyError(f"Unknown style '{style_name}'. Available: {list(styles)}")

    feats = load_features(song, fps, limit, start)
    style = styles[style_name](size[0], size[1], fps, feats, params)

    VIDEO_DIR.mkdir(exist_ok=True)
    tag = f" [from {int(start)}s]" if start > 0 else ""
    out = VIDEO_DIR / f"{song} - {style_name}{tag}.mp4"

    cmd = [
        ffmpeg, "-y", "-loglevel", "error",
        "-f", "rawvideo", "-pix_fmt", "bgr24",
        "-s", f"{size[0]}x{size[1]}", "-r", str(fps), "-i", "-",
        "-ss", f"{start:.3f}", "-i", str(mp3),     # audio starts at the same point
        "-t", f"{feats.duration:.3f}",
        "-c:v", "libx264", "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-shortest", str(out),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)

    cancelled = False
    try:
        for i in range(feats.n_frames):
            if should_cancel and should_cancel():
                cancelled = True
                break
            proc.stdin.write(style.render(i).tobytes())
            if progress and i % 10 == 0:
                progress(i, feats.n_frames)
    except BrokenPipeError:
        cancelled = True

    proc.stdin.close()
    proc.wait()
    if progress:
        progress(feats.n_frames, feats.n_frames)
    return None if cancelled else out
import argparse

from visualizer import get_styles
from visualizer.features import find_best_start, resolve_song, song_table
from visualizer.renderer import list_songs, render_video

parser = argparse.ArgumentParser()
parser.add_argument("song", nargs="?", help="track id (T0001 or 1) or song name")
parser.add_argument("--style", default="circle_pulse")
parser.add_argument("--start", type=float, default=0.0, help="start time (seconds)")
parser.add_argument("--seconds", type=float, default=None, help="length (seconds)")
parser.add_argument("--best", action="store_true", help="use the loudest part")
args = parser.parse_args()

styles = get_styles()

if not args.song:
    ids = {name: tid for tid, name in song_table().items()}
    print("Songs :")
    for name in list_songs():
        print(f"  {ids.get(name, '-----'):<6} {name}")
    print("Styles:", *styles, sep="\n  ")
else:
    song = resolve_song(args.song)
    print(f"Song  : {song}")

    start, length = args.start, args.seconds
    if args.best:
        length = length or 30
        start = find_best_start(song, length)
        print(f"Loudest {length:.0f} s starts at {start:.1f} s")

    out = render_video(
        song, args.style, limit=length, start=start,
        progress=lambda i, n: print(f"  {i}/{n}") if i % 150 == 0 else None,
    )
    print("Saved:", out)
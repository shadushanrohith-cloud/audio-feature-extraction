import sys
from pathlib import Path

import cv2

sys.path.append(str(Path(__file__).resolve().parents[1]))

from visualizer import get_styles
from visualizer.features import BASE_DIR, load_features
from visualizer.renderer import list_songs

OUT = BASE_DIR / "gan_images"
OUT.mkdir(exist_ok=True)
W, H, FPS = 1280, 720, 30

for s, song in enumerate(list_songs()):
    feats = load_features(song, FPS)
    for name, cls in get_styles().items():
        style = cls(W, H, FPS, feats, None)
        for i in range(feats.n_frames):
            frame = style.render(i)
            if i % 10 == 0:
                x = (W - H) // 2
                square = cv2.resize(frame[:, x:x + H], (128, 128),
                                    interpolation=cv2.INTER_AREA)
                cv2.imwrite(str(OUT / f"{s}_{name}_{i:05d}.png"), square)
        print("Done:", song, "-", name)
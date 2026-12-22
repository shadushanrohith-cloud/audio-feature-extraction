import cv2
import numpy as np

from .base import Style


class Bars(Style):
    name = "bars"
    label = "Equalizer bars"
    description = "13 bars (one per MFCC) with a loudness-driven baseline."
    params = {
        "gap": {"default": 12, "min": 0, "max": 40},
    }

    def render(self, i):
        f, w, h = self.f, self.w, self.h
        frame = np.full((h, w, 3), (20, 15, 15), np.uint8)

        n = 13
        gap = int(self.p["gap"])
        bar_w = (w - gap * (n + 1)) // n
        base_y = int(h * 0.85)

        for k in range(n):
            height = int((0.15 + 0.7 * f.mfcc[i, k]) * (0.4 + 0.6 * f.rms[i]) * h * 0.7)
            x = gap + k * (bar_w + gap)
            color = self.hsv(100 + 70 * f.centroid[i] + k * 3)
            cv2.rectangle(frame, (x, base_y - height), (x + bar_w, base_y), color, -1)
        return frame
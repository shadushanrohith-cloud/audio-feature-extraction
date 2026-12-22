import cv2
import numpy as np

from .base import Style


class Heartbeat(Style):
    name = "heartbeat"
    label = "Heartbeat"
    description = "A heart that pulses with the bass and glows with the loudness."
    params = {
        "size": {"default": 12, "min": 6, "max": 24},
    }

    def setup(self):
        # heart outline (computed once)
        t = np.linspace(0, 2 * np.pi, 200)
        x = 16 * np.sin(t) ** 3
        y = -(13 * np.cos(t) - 5 * np.cos(2 * t) - 2 * np.cos(3 * t) - np.cos(4 * t))
        self.heart = np.stack([x, y], axis=1)

    def render(self, i):
        f, w, h = self.f, self.w, self.h
        frame = np.full((h, w, 3), (18, 12, 22), np.uint8)

        scale = self.p["size"] * (1.0 + 0.35 * f.bass[i] + 0.15 * f.rms[i])
        pts = (self.heart * scale + [w // 2, h // 2]).astype(np.int32)

        color = self.hsv(170 + 10 * f.centroid[i])      # red / pink tones
        cv2.fillPoly(frame, [pts], color, cv2.LINE_AA)
        cv2.polylines(frame, [pts], True, (255, 255, 255), 3, cv2.LINE_AA)
        return frame
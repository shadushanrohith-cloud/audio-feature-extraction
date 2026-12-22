import cv2
import numpy as np

from .base import Style


class CirclePulse(Style):
    name = "circle_pulse"
    label = "Circle pulse"
    description = "A pulsing circle with spokes that follow the timbre."
    params = {
        "spokes": {"default": 26, "min": 8, "max": 64},
        "line_width": {"default": 6, "min": 1, "max": 20},
    }

    def render(self, i):
        f, w, h = self.f, self.w, self.h
        cx, cy = w // 2, h // 2
        g = int(10 + 30 * f.bass[i])
        frame = np.full((h, w, 3), (g + 10, g, g), np.uint8)

        color = self.hsv(100 + 70 * f.centroid[i])
        radius = int(80 + 120 * f.rms[i])
        ring = radius + 25 + int(70 * f.bass[i])

        n = int(self.p["spokes"])
        half = max(n // 2, 1)
        for k in range(n):
            idx = k if k < half else n - 1 - k
            m = min(12, int(idx * 13 / half))
            length = 20 + 140 * f.mfcc[i, m]
            ang = 2 * np.pi * k / n + i * 0.004
            x1 = int(cx + (ring + 8) * np.cos(ang))
            y1 = int(cy + (ring + 8) * np.sin(ang))
            x2 = int(cx + (ring + 8 + length) * np.cos(ang))
            y2 = int(cy + (ring + 8 + length) * np.sin(ang))
            cv2.line(frame, (x1, y1), (x2, y2), color,
                     int(self.p["line_width"]), cv2.LINE_AA)

        cv2.circle(frame, (cx, cy), ring, color, 3, cv2.LINE_AA)
        cv2.circle(frame, (cx, cy), radius, color, -1, cv2.LINE_AA)
        return frame
import cv2
import numpy as np


class Style:
    """
    Subclass this to make a new look. Put the subclass in its own file
    inside the styles/ folder. It will appear in the GUI automatically.
    """
    name = "base"              # unique id (no spaces)
    label = "Base style"       # name shown in the GUI
    description = ""

    # Settings the GUI can turn into sliders:
    #   "param_name": {"default": 5, "min": 1, "max": 20}
    params = {}

    def __init__(self, width, height, fps, features, params=None):
        self.w, self.h, self.fps = width, height, fps
        self.f = features
        self.p = {k: v["default"] for k, v in self.params.items()}
        if params:
            self.p.update(params)
        self.setup()

    def setup(self):
        """Optional: load models / precompute stuff (runs once)."""

    def render(self, i):
        """Return frame number i as a (height, width, 3) uint8 BGR image."""
        raise NotImplementedError

    @staticmethod
    def hsv(h, s=220, v=255):
        """Colour helper. h: 0..179 (OpenCV hue). Returns a BGR tuple."""
        px = cv2.cvtColor(np.uint8([[[int(h) % 180, s, v]]]), cv2.COLOR_HSV2BGR)
        return tuple(int(c) for c in px[0, 0])

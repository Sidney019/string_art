import cv2
import numpy as np


def draw_line(canvas, p1, p2, thickness=1, strength=20):
    mask = np.zeros_like(canvas)

    cv2.line(
        mask,
        p1,
        p2,
        255,
        thickness
    )

    canvas[mask == 255] = np.clip(
        canvas[mask == 255] - strength,
        0,
        255
    )
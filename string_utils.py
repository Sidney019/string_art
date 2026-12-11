import cv2
import numpy as np


def get_line_pixels(shape, p1, p2):
    """Retorna arrays (ys, xs) com os pixels que compõem o segmento entre p1 e p2."""
    h, w = shape[:2]
    mask = np.zeros((h, w), dtype=np.uint8)
    cv2.line(mask, p1, p2, 255, 1)
    ys, xs = np.where(mask == 255)
    return ys, xs


def draw_line(canvas, p1, p2, thickness=1, strength=20):
    """Escurece o canvas ao longo da linha entre p1 e p2."""
    mask = np.zeros_like(canvas, dtype=np.uint8)
    cv2.line(mask, p1, p2, 255, thickness)

    updated = canvas.astype(np.int16)
    updated[mask == 255] -= int(strength)
    np.clip(updated, 0, 255, out=updated)
    canvas[:] = updated.astype(np.uint8)
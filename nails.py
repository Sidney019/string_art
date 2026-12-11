import cv2
import numpy as np


def generate_circular_nails(width, height, num_nails=240, margin=10):
    center_x = width // 2
    center_y = height // 2
    radius = max(1, min(width, height) // 2 - margin)

    nails = []
    for i in range(num_nails):
        angle = 2.0 * np.pi * i / num_nails
        x = int(round(center_x + radius * np.cos(angle)))
        y = int(round(center_y + radius * np.sin(angle)))
        x = np.clip(x, 0, width - 1)
        y = np.clip(y, 0, height - 1)
        nails.append((int(x), int(y)))

    return nails


def format_nail_label(index, prefix="N", width=3):
    return f"{prefix}{index + 1:0{width}d}"


def visualize_nails(img, nails, save_path="03_pregos_numerados.png"):
    if len(img.shape) == 2:
        vis = cv2.cvtColor(img.copy(), cv2.COLOR_GRAY2BGR)
    else:
        vis = img.copy()

    for i, (x, y) in enumerate(nails):
        cv2.circle(vis, (x, y), 3, (0, 255, 255), -1)
        label = format_nail_label(i)
        cv2.putText(
            vis,
            label,
            (x + 4, y - 4),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.3,
            (255, 255, 0),
            1,
        )

    cv2.imwrite(save_path, vis)
    return vis
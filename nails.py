import cv2
import numpy as np


def generate_circular_nails(
    width,
    height,
    num_nails=240
):
    center_x = width // 2
    center_y = height // 2

    radius = min(
        width,
        height
    ) // 2 - 10

    nails = []

    for i in range(num_nails):
        angle = (
            2 * np.pi * i / num_nails
        )

        x = int(
            center_x + radius * np.cos(angle)
        )

        y = int(
            center_y + radius * np.sin(angle)
        )

        nails.append((x, y))

    return nails, nails


def visualize_nails(
    img,
    nails,
    save_path="03_pregos_numerados.png"
):
    if len(img.shape) == 2:
        vis = cv2.cvtColor(
            img.copy(),
            cv2.COLOR_GRAY2BGR
        )
    else:
        vis = img.copy()

    for i, (x, y) in enumerate(nails):
        cv2.circle(
            vis,
            (x, y),
            3,
            (0, 255, 255),
            -1
        )

        label = str(i + 1)

        cv2.putText(
            vis,
            label,
            (x + 4, y - 4),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.3,
            (255, 255, 0),
            1
        )

    cv2.imwrite(
        save_path,
        vis
    )

    return vis
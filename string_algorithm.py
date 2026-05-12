import numpy as np
import cv2
import json
from nails import generate_circular_nails
from string_utils import draw_line


def string_art(image, n_lines=4000, strength=20, min_dist=20):
    h, w = image.shape

    # gerar pregos
    points, _ = generate_circular_nails(
        w,
        h,
        num_nails=240
    )

    # inverter imagem para alvo
    target = 255 - image.astype(np.uint8)

    # resultado final branco
    result = np.ones((h, w), dtype=np.uint8) * 255

    # imagem usada para cálculo
    working_img = target.copy()

    current = 0
    line_sequence = [current]

    print(f"Gerando {n_lines} linhas...")

    for step in range(n_lines):
        best_score = -1
        best_next = -1

        for j in range(len(points)):

            if j == current:
                continue

            # agora controlado por min_dist
            if abs(j - current) < min_dist:
                continue

            mask = np.zeros((h, w), dtype=np.uint8)

            cv2.line(
                mask,
                points[current],
                points[j],
                255,
                1
            )

            pixels = working_img[mask == 255]

            if len(pixels) == 0:
                continue

            score = np.sum(pixels)

            if score > best_score:
                best_score = score
                best_next = j

        if best_next == -1:
            print("Sem mais linhas úteis.")
            break

        # desenha no resultado final
        cv2.line(
            result,
            points[current],
            points[best_next],
            0,
            1
        )

        # atualiza imagem de trabalho
        draw_line(
            working_img,
            points[current],
            points[best_next],
            thickness=1,
            strength=strength
        )

        current = best_next
        line_sequence.append(current)

        if step % 200 == 0:
            print(f"Linha {step}/{n_lines}")

    data = {
        "total_linhas": len(line_sequence) - 1,
        "sequencia": line_sequence
    }

    with open("sequencia_atualizada.json", "w") as f:
        json.dump(data, f, indent=2)

    print(f"Finalizado: {data['total_linhas']} fios")

    return result, data
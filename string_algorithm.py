import json
import numpy as np
import cv2
from nails import generate_circular_nails, format_nail_label
from string_utils import get_line_pixels


def circular_distance(a, b, num_nails):
    diff = abs(a - b)
    return min(diff, num_nails - diff)


def precompute_segments(shape, points, min_dist):
    """Pré-calcula os índices de pixels (ys, xs) para pares válidos de pregos."""
    num_nails = len(points)
    segments = {}

    for i in range(num_nails):
        segments[i] = {}
        for j in range(num_nails):
            if i == j:
                continue
            if circular_distance(i, j, num_nails) < min_dist:
                continue
            ys, xs = get_line_pixels(shape, points[i], points[j])
            if len(ys) > 0:
                segments[i][j] = (ys, xs)

    return segments


def string_art(
    image,
    n_lines=4000,
    strength=20,
    min_dist=20,
    num_nails=240,
    output_json="sequencia_fios.json",
):
    if len(image.shape) != 2:
        raise ValueError("A imagem de entrada para string_art deve estar em escala de cinzentos (2D).")

    h, w = image.shape
    points = generate_circular_nails(w, h, num_nails=num_nails)

    # Em `image`, áreas escuras têm valores baixos; em `target`, áreas escuras têm valores altos
    target = 255 - image.astype(np.uint8)
    working_img = target.astype(np.int16)

    # Resultado final: fundo branco (255) e fios escuros
    result = np.ones((h, w), dtype=np.uint8) * 255

    segments = precompute_segments((h, w), points, min_dist=min_dist)

    current = 0
    line_indices = [current]
    line_labels = [format_nail_label(current)]

    print(f"Gerando até {n_lines} linhas com {num_nails} pregos...")

    for step in range(n_lines):
        candidates = segments.get(current, {})
        if not candidates:
            print("Sem mais linhas válidas a partir do prego atual.")
            break

        best_score = -1
        best_next = -1
        best_coords = None

        for j, (ys, xs) in candidates.items():
            score = int(np.sum(working_img[ys, xs]))
            if score > best_score:
                best_score = score
                best_next = j
                best_coords = (ys, xs)

        if best_next == -1 or best_score <= 0 or best_coords is None:
            print("Sem mais linhas úteis.")
            break

        ys, xs = best_coords

        # Atualiza imagem de trabalho subtraindo a contribuição do fio
        working_img[ys, xs] = np.clip(working_img[ys, xs] - int(strength), 0, 255)

        # Desenha fio no resultado final (escurecimento gradual para não saturar rápido demais)
        updated_result = result.astype(np.int16)
        updated_result[ys, xs] = np.clip(updated_result[ys, xs] - int(strength), 0, 255)
        result = updated_result.astype(np.uint8)

        current = best_next
        line_indices.append(current)
        line_labels.append(format_nail_label(current))

        if (step + 1) % 200 == 0:
            print(f"Linha {step + 1}/{n_lines}")

    data = {
        "total_linhas": len(line_indices) - 1,
        "num_nails": num_nails,
        "min_dist": min_dist,
        "strength": strength,
        "sequencia_indices": line_indices,
        "sequencia": line_labels,
    }

    with open(output_json, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)

    print(f"Finalizado: {data['total_linhas']} fios")
    return result, data
import cv2
import numpy as np
from rembg import remove


def process_image(path, width, height):
    try:
        with open(path, "rb") as f:
            input_data = f.read()

        output = remove(input_data)

        img_array = np.frombuffer(
            output,
            np.uint8
        )

        img = cv2.imdecode(
            img_array,
            cv2.IMREAD_UNCHANGED
        )

        if img is None:
            raise ValueError(
                "Falha ao carregar imagem"
            )

        if len(img.shape) == 3 and img.shape[2] == 4:
            img = cv2.cvtColor(
                img,
                cv2.COLOR_BGRA2BGR
            )

        img = cv2.resize(
            img,
            (width, height)
        )

        gray = cv2.cvtColor(
            img,
            cv2.COLOR_BGR2GRAY
        )

        clahe = cv2.createCLAHE(
            clipLimit=2.0,
            tileGridSize=(8, 8)
        )

        final = clahe.apply(gray)

        final = cv2.GaussianBlur(
            final,
            (3, 3),
            0
        )

        final = 255 - final

        return final

    except Exception as e:
        raise RuntimeError(
            f"Erro no processamento: {e}"
        )
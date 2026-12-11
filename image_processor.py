import cv2
import numpy as np
from rembg import remove


def process_image(path, width=500, height=500, remove_bg=True):
    try:
        with open(path, "rb") as f:
            input_data = f.read()

        if remove_bg:
            output = remove(input_data)
            img_array = np.frombuffer(output, np.uint8)
            img = cv2.imdecode(img_array, cv2.IMREAD_UNCHANGED)
        else:
            img_array = np.frombuffer(input_data, np.uint8)
            img = cv2.imdecode(img_array, cv2.IMREAD_COLOR)

        if img is None:
            raise ValueError("Falha ao carregar imagem")

        # Se tiver canal alfa, compõe sobre fundo branco para manter contraste natural
        if len(img.shape) == 3 and img.shape[2] == 4:
            alpha = img[:, :, 3:4].astype(np.float32) / 255.0
            bgr = img[:, :, :3].astype(np.float32)
            white = np.ones_like(bgr) * 255.0
            img = (bgr * alpha + white * (1.0 - alpha)).astype(np.uint8)

        img = cv2.resize(img, (width, height), interpolation=cv2.INTER_AREA)
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        enhanced = clahe.apply(gray)

        smoothed = cv2.GaussianBlur(enhanced, (3, 3), 0)
        return smoothed

    except Exception as e:
        raise RuntimeError(f"Erro no processamento: {e}")
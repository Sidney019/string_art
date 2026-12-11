
import os
import json
import zipfile
import tempfile
from pathlib import Path
from io import BytesIO

import cv2
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.responses import StreamingResponse

from image_processor import process_image
from string_algorithm import string_art

app = FastAPI(title="String Art Studio API")


@app.get("/")
def home():
    return {"status": "online", "message": "String Art Studio API"}


@app.post("/process")
async def process_photo(file: UploadFile = File(...)):
    if not file.content_type or not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="Envie um arquivo de imagem.")

    try:
        image_data = await file.read()

        if not image_data:
            raise HTTPException(status_code=400, detail="Arquivo vazio.")

        with tempfile.TemporaryDirectory() as temp_dir:
            input_path = os.path.join(temp_dir, "foto_entrada")
            output_image = os.path.join(temp_dir, "resultado_final.png")
            output_json = os.path.join(temp_dir, "sequencia_fios.json")

            with open(input_path, "wb") as f:
                f.write(image_data)

            params = {
                "n_lines": 3000,
                "strength": 25,
                "min_dist": 25,
                "num_nails": 240,
            }

            try:
                from ai_engine import get_ai_parameters
                ai_params = get_ai_parameters(input_path)
                if isinstance(ai_params, dict):
                    for key in params:
                        if key in ai_params:
                            params[key] = int(ai_params[key])
            except Exception as e:
                print(f"IA indisponível. Usando padrões: {e}")

            image = process_image(
                input_path,
                width=500,
                height=500,
                remove_bg=True
            )

            result, sequence_data = string_art(
                image,
                n_lines=params["n_lines"],
                strength=params["strength"],
                min_dist=params["min_dist"],
                num_nails=params["num_nails"],
                output_json=output_json,
            )

            if not cv2.imwrite(output_image, result):
                raise RuntimeError("Não foi possível salvar a imagem.")

            zip_buffer = BytesIO()

            with zipfile.ZipFile(zip_buffer, "w") as archive:
                archive.write(output_image, "resultado_final.png")
                archive.write(output_json, "sequencia_fios.json")

            zip_buffer.seek(0)

            return StreamingResponse(
                zip_buffer,
                media_type="application/zip",
                headers={
                    "Content-Disposition": "attachment; filename=string_art_resultado.zip"
                }
            )

    except HTTPException:
        raise
    except Exception as e:
        print(f"Erro no processamento: {e}")
        raise HTTPException(
            status_code=500,
            detail="Erro ao processar a imagem."
        )

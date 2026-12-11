import os
import re
import json
import PIL.Image
import google.generativeai as genai


def get_ai_parameters(image_path):
    api_key = os.getenv(
        "GEMINI_API_KEY"
    )

    if not api_key:
        print(
            "⚠️ GEMINI_API_KEY não encontrada. Usando fallback."
        )
        return default_values()

    try:
        genai.configure(
            api_key=api_key
        )

        model = genai.GenerativeModel(
            "gemini-1.5-flash"
        )

        img = PIL.Image.open(
            image_path
        )

        prompt = """
Analyze this image for String Art.

Return ONLY pure JSON:

{
  "n_lines": 3500,
  "strength": 10,
  "min_dist": 15,
  "explanation": "short explanation"
}
"""

        response = model.generate_content(
            [prompt, img]
        )

        match = re.search(
            r"\{.*\}",
            response.text,
            re.DOTALL
        )

        if match:
            return json.loads(
                match.group()
            )

    except Exception as e:
        print(
            f"⚠️ IA indisponível: {e}"
        )

    return default_values()


def default_values():
    return {
        "n_lines": 3000,
        "strength": 10,
        "min_dist": 15,
        "explanation": "fallback local"
    }
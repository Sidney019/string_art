import cv2
from image_processor import process_image
from string_algorithm import string_art


def load_ai_parameters(image_path):
    default_params = {
        "n_lines": 3000,
        "strength": 25,
        "min_dist": 25,
        "num_nails": 240,
    }
    try:
        from ai_engine import get_ai_parameters
        params = get_ai_parameters(image_path)
        if isinstance(params, dict):
            return {**default_params, **params}
    except ImportError:
        print("Aviso: módulo 'ai_engine' não encontrado. Usando parâmetros padrão.")
    except Exception as e:
        print(f"Aviso: falha ao obter parâmetros da IA ({e}). Usando parâmetros padrão.")

    return default_params


def main():
    image_path = "foto_mulher.jpg"
    output_image = "resultado_final.png"
    output_json = "sequencia_fios.json"

    print("🎨 String Art IA")

    params = load_ai_parameters(image_path)
    print("Configuração:", params)

    print("🖼️ Processando imagem...")
    img = process_image(image_path, width=500, height=500, remove_bg=True)

    print("🎨 Gerando String Art...")
    result, sequence_data = string_art(
        img,
        n_lines=params["n_lines"],
        strength=params["strength"],
        min_dist=params["min_dist"],
        num_nails=params["num_nails"],
        output_json=output_json,
    )

    cv2.imwrite(output_image, result)

    print(f"✅ Finalizado com {sequence_data['total_linhas']} fios")
    print("Arquivos gerados:")
    print(f"• {output_image}")
    print(f"• {output_json}")

    cv2.imshow("Resultado Final", result)
    cv2.waitKey(0)
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
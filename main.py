import cv2
from ai_engine import get_ai_parameters
from image_processor import process_image
from string_algorithm import string_art

print("🎨 String Art IA")

# =========================
# IA ANALISA A FOTO
# =========================

params = get_ai_parameters("foto_mulher.jpg")

n_lines = params.get("n_lines", 3000)
strength = params.get("strength", 35)
min_dist = params.get("min_dist", 60)

print("Configuração IA:")
print(params)

# =========================
# PROCESSAR IMAGEM
# =========================

print("🖼️ Processando imagem...")

img = process_image("foto_mulher.jpg", 500, 500)

# =========================
# GERAR STRING ART
# =========================

print("🎨 Gerando String Art...")

result, sequence_data = string_art(
    img,
    n_lines=n_lines,
    strength=strength,
    min_dist=min_dist
)

# =========================
# SALVAR SOMENTE O FINAL
# =========================

cv2.imwrite("resultado_final.png", result)

print(f"✅ Finalizado com {sequence_data['total_linhas']} fios")
print("Arquivos gerados:")
print("• resultado_final.png")
print("• sequencia_fios.json")

cv2.imshow("Resultado Final", result)
cv2.waitKey(0)
cv2.destroyAllWindows()
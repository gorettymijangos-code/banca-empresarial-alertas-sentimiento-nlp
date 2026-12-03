import os
import time
import torch
import pandas as pd
from huggingface_hub import login
from datasets import load_dataset
from transformers import pipeline
from sklearn.metrics import accuracy_score, precision_recall_fscore_support

# Verificación de hardware disponible (GPU vs CPU)
device = 0 if torch.cuda.is_available() else -1
if device == 0:
    print(f"GPU activa: {torch.cuda.get_device_name(0)}")
else:
    print("Advertencia: Ejecutando en CPU. Se recomienda activar GPU en Entorno de ejecución.")

# Autenticación en Hugging Face Hub (usa token si está configurado en secretos de Colab)
hf_token = os.environ.get("HF_TOKEN")
if hf_token:
    login(token=hf_token)
    print("Autenticado correctamente en Hugging Face Hub mediante token.")
else:
    print("Conectado en modo público a Hugging Face Hub (sin token privado requerido para estos modelos).")

print("Descargando dataset financiero desde Hugging Face...")
dataset = load_dataset("FinanceInc/auditor_sentiment", split="test")

dataset_muestra = dataset.shuffle(seed=42).select(range(300))

textos = list(dataset_muestra["sentence"])
etiquetas_reales = list(dataset_muestra["label"])

df_dataset = pd.DataFrame({
    "id_noticia": range(1, len(textos) + 1),
    "sentence": textos,
    "label": etiquetas_reales,
    "sentimiento_real": [{0: "negativo", 1: "neutral", 2: "positivo"}[x] for x in etiquetas_reales]
})
df_dataset.to_csv("dataset_soporte_financiero.csv", index=False)

print(f"Muestra lista con {len(df_dataset)} registros. Distribución de clases:")
print(df_dataset["sentimiento_real"].value_counts())
df_dataset.head(3)

modelos_a_evaluar = {
    "FinBERT (ProsusAI)": "ProsusAI/finbert",
    "FinancialBERT (AhmedRachid)": "ahmedrachid/FinancialBERT-Sentiment-Analysis",
    "DistilRoBERTa-Financial": "mrm8488/distilroberta-finetuned-financial-news-sentiment-analysis"
}

def normalizar_etiqueta(etiqueta_str):
    texto = etiqueta_str.lower()
    if "neg" in texto or texto == "label_0":
        return 0
    if "neu" in texto or texto == "label_1":
        return 1
    if "pos" in texto or texto == "label_2":
        return 2
    return 1

resultados = []

for nombre, repo in modelos_a_evaluar.items():
    print(f"Evaluando modelo: {nombre}...")

    # Carga del pipeline de inferencia
    clasificador = pipeline(
        "sentiment-analysis",
        model=repo,
        device=device,
        truncation=True,
        max_length=512
    )

    # Medición de latencia sobre las 300 noticias
    inicio = time.time()
    salidas = clasificador(textos, batch_size=16)
    fin = time.time()

    tiempo_total = fin - inicio
    latencia_ms = (tiempo_total / len(textos)) * 1000

    # Normalización de predicciones y cálculo de métricas
    predicciones = [normalizar_etiqueta(s["label"]) for s in salidas]
    acc = accuracy_score(etiquetas_reales, predicciones)
    prec, rec, f1, _ = precision_recall_fscore_support(
        etiquetas_reales, predicciones, average="weighted", zero_division=0
    )

    resultados.append({
        "Modelo": nombre,
        "Accuracy": round(acc, 4),
        "Precision": round(prec, 4),
        "Recall": round(rec, 4),
        "F1-Score": round(f1, 4),
        "Tiempo Lote (s)": round(tiempo_total, 2),
        "Latencia/Noticia (ms)": round(latencia_ms, 2)
    })

    # Limpieza de memoria GPU entre iteraciones
    del clasificador
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

df_comparativa = pd.DataFrame(resultados)
df_comparativa.to_csv("resultados_comparativa_modelos.csv", index=False)
print("\nResultados consolidados:")
print(df_comparativa)

requirements_contenido = """transformers>=4.40.0
datasets>=2.18.0
huggingface_hub>=0.22.0
scikit-learn>=1.4.0
torch>=2.2.0
pandas>=2.2.0
"""

with open("requirements.txt", "w") as f:
    f.write(requirements_contenido)

print("Archivo 'requirements.txt' generado con éxito.")

"""### Conclusiones parciales del experimento

1. **Mejor desempeño global:** El modelo **`FinancialBERT (AhmedRachid)`** obtuvo las métricas más altas en todas las categorías (**Accuracy: 0.9533**, **Precision: 0.9555**, **Recall: 0.9533** y **F1-Score: 0.9538**), superando por casi 5 puntos porcentuales a `FinBERT (ProsusAI)` (0.9033) y por más de 8 puntos a `DistilRoBERTa-Financial` (0.8700).
2. **Balance entre eficiencia y precisión:** Aunque `DistilRoBERTa-Financial` fue el modelo más rápido con **0.71 segundos** en el lote de 300 noticias (2.38 ms por noticia), la pérdida de exactitud resulta demasiado alta para alertas de riesgo bancario. Por su parte, `FinancialBERT` logró una latencia sumamente competitiva de **1.31 segundos** (4.37 ms por noticia), siendo casi el doble de rápido que `FinBERT` (2.34 s).
3. **Selección preliminar:** Se selecciona **`ahmedrachid/FinancialBERT-Sentiment-Analysis`** como el modelo idóneo para el caso de uso en Banca de Empresas de BBVA, al ofrecer la mayor confiabilidad para evitar falsas alarmas sin sacrificar velocidad operativa.

"""
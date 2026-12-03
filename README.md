# Alertas Tempranas con NLP para Banca de Empresas (BBVA)

## Descripción del proyecto
Prototipo de Procesamiento de Lenguaje Natural (NLP) diseñado para clasificar automáticamente el sentimiento (positivo, neutral o negativo) en noticias financieras corporativas. El objetivo es apoyar al staff de Banca de Empresas en la detección temprana de riesgos crediticios y reputacionales evaluando tres modelos preentrenados de Hugging Face: `ProsusAI/finbert`, `ahmedrachid/FinancialBERT-Sentiment-Analysis` y `mrm8488/distilroberta-finetuned-financial-news-sentiment-analysis`.

## Entorno de ejecución
* **Plataforma:** Google Colab con aceleración por hardware (GPU NVIDIA T4)
* **Lenguaje:** Python 3.10+
* **Librerías principales:** `transformers`, `datasets`, `huggingface_hub`, `scikit-learn`, `torch`, `pandas`

## Estructura del repositorio
* `notebooks/`: Cuaderno ejecutable de Google Colab (`.ipynb`).
* `data/`: Muestra reproducible de 300 noticias financieras (`dataset_soporte_financiero.csv`).
* `results/`: Tabla consolidada de métricas y tiempos de inferencia (`resultados_comparativa_modelos.csv`).
* `src/`: Script modular reproducible en Python (`evaluar_modelos.py`).
* `requirements.txt`: Dependencias del proyecto.

## Pasos de ejecución
1. Clonar el repositorio o abrir `notebooks/prototipo_sentimiento_bbva.ipynb` directamente en Google Colab.
2. En Google Colab, activar GPU en `Entorno de ejecución > Cambiar tipo de entorno de ejecución > T4 GPU`.
3. Instalar las dependencias ejecutando `pip install -r requirements.txt` (o correr la Celda 1 del notebook).
4. Ejecutar las celdas en orden secuencial para descargar el dataset, correr los pipelines de inferencia y generar los archivos de resultados.

## Conclusiones
Tras evaluar precisión y latencia sobre 300 noticias financieras reales, se seleccionó **`ahmedrachid/FinancialBERT-Sentiment-Analysis`** como el modelo óptimo para operación. Alcanzó el mayor desempeño analítico (**Accuracy: 95.33%**, **F1-Score: 0.9538**) con una latencia sumamente baja (**1.31 segundos** por lote / **4.37 ms** por noticia), superando en exactitud tanto a `FinBERT` (90.33%) como a `DistilRoBERTa` (87.00%) sin comprometer la velocidad operativa.

Guarde el siguiente contenido en el archivo `README.md` ubicado en la raíz de su repositorio:

```markdown
# Evaluación Comparativa de Modelos de Lenguaje Abiertos para la Detección de Discurso de Odio

**Autor:** Beltrán Hernández Nathan  
**Curso:** Procesamiento de Lenguaje Natural con Aprendizaje Profundo  
**Institución:** Facultad de Ingeniería, UNAM  

---

## Descripción del Proyecto

Este repositorio contiene la implementación experimental para evaluar y comparar tres paradigmas de clasificación de texto tóxico sobre el benchmark **HateXplain**:
1. **Modelo supervisado tradicional:** DistilBERT con ajuste fino completo.
2. **Aprendizaje en contexto (In-Context Learning):** Modelos de lenguaje de gran escala (LLMs) abiertos en modalidades Zero-Shot y Few-Shot.
3. **Ajuste fino eficiente de parámetros (PEFT):** Adaptación de bajo rango (LoRA / QLoRA) sobre un LLM abierto en 4 bits.

El objetivo central es medir el balance entre rendimiento estadístico (Macro-F1, Recall y Precisión en odio) y viabilidad computacional.

---

## Estructura del Repositorio

```text
pln-hate-speech/
├── data/
│   ├── raw/                 # Archivos originales descargados de HateXplain
│   └── processed/           # Particiones estratificadas (train.csv, val.csv, test.csv)
├── notebooks/
│   ├── 01_data_prep.ipynb          # Descarga, limpieza por mayoría y particionado
│   ├── 02_distilbert_baseline.ipynb# Entrenamiento y evaluación de DistilBERT
│   ├── 03_in_context_learning.ipynb# Evaluación Zero-Shot y Few-Shot con LLM
│   └── 04_peft_lora.ipynb          # Entrenamiento y evaluación con LoRA (PEFT)
├── src/
│   ├── prepare_data.py      # Script de preprocesamiento local
│   ├── evaluation.py        # Funciones de métricas y gráficos
│   └── analysis.py          # Generador de tabla consolidada y análisis de error
├── results/
│   ├── figures/             # Matrices de confusión en formato PNG
│   └── *.json, *.csv        # Métricas, predicciones y casos de error cualitativo
├── report.pdf               # Informe final en formato preprint
├── template.tex             # Código fuente en LaTeX del informe
├── references.bib           # Bibliografía en formato BibTeX
├── requirements.txt         # Dependencias del entorno
└── README.md
```

---

## Requisitos e Instalación

### 1. Clonar el repositorio y configurar el entorno virtual
```bash
git clone <URL_DE_SU_REPOSITORIO>
cd pln-hate-speech
python -m venv venv
```

Activar el entorno:
* **Linux / macOS:** `source venv/bin/activate`
* **Windows (PowerShell):** `.\venv\Scripts\Activate.ps1`

### 2. Instalar dependencias
```bash
pip install --upgrade pip
pip install -r requirements.txt
```

---

## Reproducción de Experimentos

### Paso 1: Preparación de datos
Ejecute el script de procesamiento para descargar y crear las particiones estratificadas:
```bash
python src/prepare_data.py
```
Salida generada: `data/processed/train.csv`, `val.csv` y `test.csv`.

### Paso 2: Modelo Base (DistilBERT)
Ejecute el notebook `notebooks/02_distilbert_baseline.ipynb` en Google Colab con acelerador **T4 GPU** o de forma local:
* Entrena durante 3 épocas con optimizador AdamW.
* Guarda métricas en `results/distilbert_metrics.json` y predicciones en `results/distilbert_predictions.csv`.

### Paso 3: Aprendizaje en Contexto (LLM Zero-Shot y Few-Shot)
Ejecute el notebook `notebooks/03_in_context_learning.ipynb` en Google Colab con **T4 GPU**:
* Carga el LLM en 4 bits (NF4).
* Ejecuta inferencia por lotes para Zero-Shot y Few-Shot (3 demostraciones balanceadas).
* Guarda predicciones en `results/llm_icl_predictions.csv`.

### Paso 4: Ajuste Fino Eficiente (PEFT con LoRA)
Ejecute el notebook `notebooks/04_peft_lora.ipynb` en Google Colab con **T4 GPU**:
* Acopla adaptadores LoRA ($r=16, \alpha=32$) a las capas de atención del LLM.
* Entrena por 2 épocas con precisión mixta (FP16).
* Guarda métricas en `results/lora_metrics.json`.

### Paso 5: Consolidación y Análisis de Errores
Ejecute en su entorno local:
```bash
python src/analysis.py
```
Salida generada:
* `results/comparative_metrics_table.csv`
* `results/figures/all_models_confusion_matrices.png`
* `results/false_positives_hate.csv` y `results/false_negatives_hate.csv`

---

## Resultados Obtenidos

Evaluación sobre la misma partición de prueba (15% del corpus HateXplain, 3 clases: *hate speech*, *normal*, *offensive*):

| Modelo | Macro-F1 | Hate Recall | Hate Precision | Hate F1 | Normal F1 | Offensive F1 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **DistilBERT (Baseline)** | 0.6858 | 0.7834 | **0.7654** | 0.7743 | 0.7476 | 0.5356 |
| **LLM Zero-Shot** | 0.3942 | 0.6734 | 0.4854 | 0.5642 | 0.1930 | 0.4254 |
| **LLM Few-Shot** | 0.3920 | **0.8260** | 0.4798 | 0.6070 | 0.1548 | 0.4143 |
| **LLM PEFT (LoRA)** | **0.6941** | 0.7991 | 0.7607 | **0.7794** | **0.7598** | **0.5431** |

---

## Conclusiones Clave

1. **Superioridad de PEFT:** LoRA supera al aprendizaje en contexto puro por más de 30 puntos de Macro-F1, corrigiendo el colapso que sufre el LLM sin ajustar sobre texto normal.
2. **Eficiencia de DistilBERT:** DistilBERT alcanza el 98.8% del rendimiento de LoRA con un costo de cómputo y latencia significativamente inferiores.
3. **Análisis de Error:** La principal limitación de todos los sistemas radica en discriminar groserías impersonales (*offensive*) de ataques dirigidos a colectivos protegidos (*hate speech*).
```

---

### Registro en Git

Ejecute en PowerShell:

```powershell
git add README.md
git commit -m "Actualizar README con instrucciones de reproduccion y tabla de resultados"
```
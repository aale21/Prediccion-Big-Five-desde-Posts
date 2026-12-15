# Big Five desde texto

![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.6%2B-F7931E?logo=scikitlearn&logoColor=white)
![Hugging Face](https://img.shields.io/badge/Hugging%20Face-transformers-FFD21E?logo=huggingface&logoColor=black)
![Jupyter](https://img.shields.io/badge/Jupyter-notebooks-F37626?logo=jupyter&logoColor=white)
![NLP](https://img.shields.io/badge/NLP-personality%20computing-6A5ACD)
![Ollama](https://img.shields.io/badge/LLM%20local-Ollama-000000?logo=ollama&logoColor=white)

Predecir la personalidad de una persona solo a partir de lo que escribe en Reddit. El modelo estima los cinco rasgos del modelo **Big Five** (amabilidad, apertura, responsabilidad, extraversión y neuroticismo, en escala 0-100) a partir del historial de posts de cada usuario.

El conjunto de datos tiene 1288 usuarios con etiquetas para entrenar, 323 sin etiquetas para test y unos 3,1 millones de posts. La métrica es el **RMSE medio de los cinco rasgos**.

## Resultados

Partiendo de un TF-IDF + Ridge clásico, el error en validación cruzada (5 folds repetidos con 3 semillas) baja de **29.17 a 27.20**. Como referencia, predecir siempre la media da **30.38**. El mayor salto de la segunda fase viene de pedir a varios LLM locales que valoren la personalidad de cada usuario a partir de sus posts, sin ver ninguna etiqueta.

| Paso | Qué añade | RMSE CV | Cambio |
|---|---|---|---|
| 01 | TF-IDF de palabras (1-2 gramas) y caracteres (2-5) sobre todos los posts, Ridge | 29.172 | |
| 02 | + 85 features de estilo (pronombres, emociones, signos, longitud...) | 29.070 | -0.102 |
| 03 | + selección balanceada de posts por rasgo | 29.067 | -0.003 |
| 04 | + MBTI autodeclarado ("I'm an INFP") | **28.378** | **-0.689** |
| 05 | + MBTI contando todas las menciones de tipos | **28.148** | **-0.230** |
| 06 | Selección balanceada con 1000 posts en vez de 2000 | 28.131 | -0.017 |
| 07 | + estilo no lineal (kernel RBF sobre features transformadas por cuantiles) | **28.034** | **-0.097** |
| 08 | + mezcla 90 % Ridge y 10 % HistGradientBoosting | 28.018 | -0.016 |
| 09 | + MBTI predicho desde el texto para quien no lo declara | 28.003 | -0.015 |
| 10 | + TF-IDF de los posts donde el usuario habla de sí mismo | 27.970 | -0.033 |
| 11 | + embeddings bge-base (media y desviación de hasta 2000 posts) | 27.947 | -0.023 |
| 12 | + autodescripciones en primera persona ("my anxiety", "I'm shy") | 27.929 | -0.018 |
| 13 | + 28 emociones por post (clasificador GoEmotions), kernel RBF | 27.915 | -0.014 |
| 14 | + embeddings bge de los posts autodescriptivos | 27.909 | -0.006 |
| 15 | + árboles más fuertes: media de 5 HistGradientBoosting sobre estilo, MBTI, emociones y embeddings | 27.857 | -0.052 |
| 16 | + valoración zero-shot de LLM locales (qwen3 4B, Llama 3.1 8B y Mistral 7B; media de 14 pasadas) | **27.281** | **-0.577** |
| 17 | + señales propias de cada rasgo: su eje MBTI y su columna de la valoración del LLM | 27.255 | -0.026 |
| 18 | Alpha de la kernel ridge elegido por rasgo | **27.203** | -0.052 |

RMSE por rasgo del modelo final (paso 18): amabilidad 28.14, apertura 26.38, responsabilidad 27.24, extraversión 25.32, neuroticismo 28.94.

Los pasos 07 a 18 eligen algún peso con la misma CV, así que su cifra podría ser algo optimista. Para comprobarlo, el modelo final se evalúa también con **holdout anidado**: los pesos se eligen en una mitad de los usuarios y el error se mide en la otra (10 particiones). Da **27.204**, frente a 27.927 del paso 12, así que la mejora no es sobreajuste.

En el conjunto de test oculto, el modelo del paso 02 obtuvo 29.18 (unas décimas peor que su CV). Con 323 usuarios de test, el ruido del propio test es de unos ±0.37, así que diferencias pequeñas entre modelos son en buena parte suerte.

La tabla completa, con el detalle por rasgo y las ideas descartadas, está en [`variantes_finales/README.md`](variantes_finales/README.md).

## Cómo funciona

1. **Texto.** Se construye un documento por usuario con sus posts y se vectoriza con TF-IDF de palabras y de caracteres. Ridge sobre estas features equivale a una kernel ridge sobre `K = X X^T`, así que todo se trabaja con matrices de similitud entre usuarios (1611 x 1611) y cada variante se evalúa en segundos.
2. **Selección balanceada de posts.** A los usuarios con muchos posts se les dejan los más relevantes para cada rasgo, en partes iguales (`seleccion.py`). Da el mismo resultado con mucho menos texto.
3. **Estilo.** `estilo.py` calcula 85 features de estilo: categorías de palabras, pronombres en primera persona, emociones, signos de puntuación, mayúsculas, longitud de los posts... Se usan de forma lineal y también con un kernel RBF tras una transformación por cuantiles.
4. **MBTI autodeclarado.** Mucha gente en Reddit dice su tipo ("INTJ here", "fellow INFPs"). Cada eje del MBTI está relacionado con un rasgo Big Five (I/E con extraversión r = -0.70, T/F con amabilidad, J/P con responsabilidad, N/S con apertura). Para quien no lo declara, un modelo auxiliar predice las letras desde el texto.
5. **Señales extra.** Posts donde el usuario habla de sí mismo, autodescripciones ("I'm lazy", "my anxiety") y embeddings semánticos `BAAI/bge-base-en-v1.5`.
6. **Emociones.** Un clasificador GoEmotions (`SamLowe/roberta-base-go_emotions`) puntúa 28 emociones en hasta 500 posts por usuario; la media y la dispersión por usuario entran como kernel RBF y en los árboles.
7. **LLM locales zero-shot.** Varios LLM pequeños servidos con Ollama (`qwen3:4b-instruct`, `llama3.1:8b` y `mistral:7b`) leen una muestra de posts de cada usuario (sobre todo los autodescriptivos) y devuelven una puntuación de 0 a 100 por rasgo. No ven ninguna etiqueta: es una feature más. Cada pasada usa otra muestra de posts y se promedian las 14 pasadas, estandarizadas. Siete de ellas usan una muestra "emocional": sin posts repetidos y con prioridad para los posts con palabras de carga emocional, que resultó más informativa. Es la pieza que más aporta desde el MBTI.
8. **Señales por rasgo.** Para cada rasgo se añade un kernel con su eje MBTI relacionado y otro con su propia columna de la valoración del LLM, de modo que cada modelo da más peso a la señal que le corresponde.
9. **Mezcla.** Las piezas se combinan como suma ponderada de kernels (kernel ridge) y se mezclan con la media de 5 HistGradientBoosting.

Por qué no se puede bajar mucho más: el modelo tiene una correlación de alrededor de 0.4 con las etiquetas, el nivel habitual en la literatura de predicción de personalidad desde redes sociales. En [`solucion_autodeclarada/`](solucion_autodeclarada/README.md) se comprueba además que casi nadie publica sus puntuaciones Big Five en los posts.

## Estructura

```
.
├── estilo.py                     # 85 features de estilo y extracción del MBTI autodeclarado
├── seleccion.py                  # selección balanceada de posts por rasgo
├── modelo_final.ipynb            # notebook con selección balanceada + MBTI autodeclarado
├── variantes_finales/
│   ├── 1_kernels.py              # TF-IDF, estilo y MBTI -> matrices de similitud
│   ├── 2_variantes.py            # evalúa los 12 pasos y escribe evolucion.csv
│   ├── 3_embeddings.py           # embeddings bge-base (opcional, GPU recomendada)
│   ├── 4_autodescripciones.py
│   ├── 5_menciones_y_autodescriptivos.py
│   ├── 6_emociones.py            # GoEmotions por post (GPU recomendada)
│   ├── 7_embeddings_autodescriptivos.py
│   ├── 8_llm.py                  # valoración zero-shot con un LLM local (Ollama)
│   ├── 9_mejoras.py              # evalúa los pasos 13 a 18 y el holdout anidado
│   ├── evolucion.csv             # resultados de cada paso
│   └── notebooks/                # un notebook por paso (01 a 12) y un resumen de los pasos 13 a 18
└── solucion_autodeclarada/       # búsqueda de puntuaciones escritas en los posts
```

## Instalación

Requisitos: Python 3.11 o superior y unos 16 GB de RAM (el fichero de posts ocupa 724 MB). Para los pasos 3, 6, 7 y 8 se recomienda una GPU (probado en una RTX 4060 de 8 GB). El paso 8 necesita [Ollama](https://ollama.com) instalado.

```bash
git clone https://github.com/aale21/Prediccion-Big-Five-desde-Posts.git
cd Prediccion-Big-Five-desde-Posts
python -m venv .venv
# Windows
.venv\Scripts\activate
# Linux / macOS
source .venv/bin/activate
pip install -r requirements.txt
```

Para usar la GPU, instala la versión de `torch` con CUDA que corresponda a tu equipo desde [pytorch.org](https://pytorch.org/get-started/locally/).

### Datos

Los datos no están en el repositorio: contienen posts y nombres de usuarios reales de Reddit. Hay que copiar a la raíz del proyecto:

- `posts_v2.csv` (columnas `username`, `body`)
- `authors_train.csv` (columnas `username` y los cinco rasgos)
- `authors_test.csv`

El paso 1 necesita también `posts_counts_orig.csv`, con el número de posts por usuario. Se genera asi:

```bash
python -c "import pandas as pd; pd.read_csv('posts_v2.csv', usecols=['username']).username.value_counts().rename('n_orig').to_csv('posts_counts_orig.csv')"
```

### Ejecución

Desde la raíz, en este orden:

```bash
python variantes_finales/1_kernels.py                       # ~1 h
python variantes_finales/3_embeddings.py                    # opcional, ~1,5 h con GPU
python variantes_finales/4_autodescripciones.py             # ~3 min
python variantes_finales/5_menciones_y_autodescriptivos.py  # ~6 min
python variantes_finales/2_variantes.py                     # ~30 min
python variantes_finales/6_emociones.py                     # ~6 min con GPU
python variantes_finales/7_embeddings_autodescriptivos.py   # ~15 min con GPU
ollama pull qwen3:4b-instruct-2507-q4_K_M
python variantes_finales/8_llm.py qwen3:4b-instruct-2507-q4_K_M 0   # ~1,5 h por pasada; ver variantes_finales/README.md para las 10 pasadas
python variantes_finales/9_mejoras.py                       # ~1,5 h
```

`2_variantes.py` y `9_mejoras.py` escriben `variantes_finales/evolucion.csv` y un CSV de predicciones de test por paso. Después, los notebooks de `variantes_finales/notebooks/` leen las matrices de `variantes_finales/cache/` y se ejecutan en segundos.

## Privacidad

Los nombres de usuario que aparecían en las salidas de los notebooks se han sustituido por identificadores anónimos (`usuario_0001`, ...). Las predicciones por usuario no se suben.

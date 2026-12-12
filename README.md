# Big Five desde texto

![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.6%2B-F7931E?logo=scikitlearn&logoColor=white)
![Hugging Face](https://img.shields.io/badge/Hugging%20Face-transformers-FFD21E?logo=huggingface&logoColor=black)
![Jupyter](https://img.shields.io/badge/Jupyter-notebooks-F37626?logo=jupyter&logoColor=white)
![NLP](https://img.shields.io/badge/NLP-personality%20computing-6A5ACD)

Predecir la personalidad de una persona solo a partir de lo que escribe en Reddit. El modelo estima los cinco rasgos del modelo **Big Five** (amabilidad, apertura, responsabilidad, extraversión y neuroticismo, en escala 0-100) a partir del historial de posts de cada usuario.

El conjunto de datos tiene 1288 usuarios con etiquetas para entrenar, 323 sin etiquetas para test y unos 3,1 millones de posts. La métrica es el **RMSE medio de los cinco rasgos**.

## Resultados

Partiendo de un TF-IDF + Ridge clásico, el error en validación cruzada (5 folds repetidos con 3 semillas) baja de **29.17 a 27.93**. Como referencia, predecir siempre la media da **30.38**.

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
| 12 | + autodescripciones en primera persona ("my anxiety", "I'm shy") | **27.929** | -0.018 |

RMSE por rasgo del modelo final (paso 12): amabilidad 28.76, apertura 26.57, responsabilidad 28.08, extraversión 26.00, neuroticismo 30.23.

En el conjunto de test oculto, el modelo del paso 02 obtuvo 29.18 (unas décimas peor que su CV), por lo que el modelo final debería quedar en torno a 28.0-28.2. Con 323 usuarios de test, el ruido del propio test es de unos ±0.37, así que diferencias pequeñas entre modelos son en buena parte suerte.

La tabla completa, con el detalle por rasgo y las ideas descartadas, está en [`variantes_finales/README.md`](variantes_finales/README.md).

## Cómo funciona

1. **Texto.** Se construye un documento por usuario con sus posts y se vectoriza con TF-IDF de palabras y de caracteres. Ridge sobre estas features equivale a una kernel ridge sobre `K = X X^T`, así que todo se trabaja con matrices de similitud entre usuarios (1611 x 1611) y cada variante se evalúa en segundos.
2. **Selección balanceada de posts.** A los usuarios con muchos posts se les dejan los más relevantes para cada rasgo, en partes iguales (`seleccion.py`). Da el mismo resultado con mucho menos texto.
3. **Estilo.** `estilo.py` calcula 85 features de estilo: categorías de palabras, pronombres en primera persona, emociones, signos de puntuación, mayúsculas, longitud de los posts... Se usan de forma lineal y también con un kernel RBF tras una transformación por cuantiles.
4. **MBTI autodeclarado.** Mucha gente en Reddit dice su tipo ("INTJ here", "fellow INFPs"). Cada eje del MBTI está relacionado con un rasgo Big Five (I/E con extraversión r = -0.70, T/F con amabilidad, J/P con responsabilidad, N/S con apertura). Para quien no lo declara, un modelo auxiliar predice las letras desde el texto.
5. **Señales extra.** Posts donde el usuario habla de sí mismo, autodescripciones ("I'm lazy", "my anxiety") y embeddings semánticos `BAAI/bge-base-en-v1.5`.
6. **Mezcla.** Las piezas se combinan como suma ponderada de kernels y se mezclan con un HistGradientBoosting sobre estilo y MBTI.

Por qué no se puede bajar mucho más: el modelo final tiene una correlación de alrededor de 0.38 con las etiquetas, el nivel habitual en la literatura de predicción de personalidad desde redes sociales. En [`solucion_autodeclarada/`](solucion_autodeclarada/README.md) se comprueba además que casi nadie publica sus puntuaciones Big Five en los posts.

## Estructura

```
.
├── estilo.py                     # 85 features de estilo y extracción del MBTI autodeclarado
├── seleccion.py                  # selección balanceada de posts por rasgo
├── reto_modelo_final.ipynb       # notebook con selección balanceada + MBTI autodeclarado
├── variantes_finales/
│   ├── 1_kernels.py              # TF-IDF, estilo y MBTI -> matrices de similitud
│   ├── 2_variantes.py            # evalúa los 12 pasos y escribe evolucion.csv
│   ├── 3_embeddings.py           # embeddings bge-base (opcional, GPU recomendada)
│   ├── 4_autodescripciones.py
│   ├── 5_menciones_y_autodescriptivos.py
│   ├── evolucion.csv             # resultados de cada paso
│   └── notebooks/                # un notebook ejecutado por paso, de 01 a 12
└── solucion_autodeclarada/       # búsqueda de puntuaciones escritas en los posts
```

## Instalación

Requisitos: Python 3.11 o superior y unos 16 GB de RAM (el fichero de posts ocupa 724 MB). Una GPU solo hace falta para el paso de embeddings.

```bash
git clone https://github.com/aale21/Prediccion-Big-Five-desde-Texto.git
cd Prediccion-Big-Five-desde-Texto
python -m venv .venv
# Windows
.venv\Scripts\activate
# Linux / macOS
source .venv/bin/activate
pip install -r requirements.txt
```

Para usar la GPU en el paso 11, instala la versión de `torch` con CUDA que corresponda a tu equipo desde [pytorch.org](https://pytorch.org/get-started/locally/).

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
```

El último script escribe `variantes_finales/evolucion.csv` y un CSV de predicciónes de test por paso. Después, los notebooks de `variantes_finales/notebooks/` leen las matrices de `variantes_finales/cache/` y se ejecutan en segundos.

## Privacidad

Los nombres de usuario que aparecían en las salidas de los notebooks se han sustituido por identificadores anónimos (`usuario_0001`, ...). Las predicciónes por usuario no se suben.

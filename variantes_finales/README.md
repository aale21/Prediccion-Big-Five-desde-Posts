# Variantes finales: evolución del modelo

Cada paso añade **una sola cosa** al anterior. Todos se validan igual: CV de 5 folds repetida con 3 semillas (42, 7, 123), y la cifra es la media. Un paso solo se conserva si baja el error.
Cada paso conservado tiene su CSV de test (`username` y los 5 rasgos predichos). Esos CSV no se incluyen en el repositorio porque contienen nombres de usuario reales; se generan al ejecutar el paso 5 de "Reproducir".

Referencia: predecir siempre la media da **30.38**.

| Paso | CSV | Qué añade | RMSE CV | Cambio | agree | open | consc | extra | neuro |
|---|---|---|---|---|---|---|---|---|---|
| 01 | `01_tfidf.csv` | TF-IDF de palabras (1-2 gramas) + caracteres (2-5), todos los posts, Ridge | 29.172 | | 29.83 | 26.86 | 29.59 | 28.57 | 31.01 |
| 02 | `02_tfidf_estilo.csv` | + 85 features de estilo (categorías de palabras, signos, longitud…) | 29.070 | −0.102 | 29.71 | 26.91 | 29.52 | 28.35 | 30.87 |
| 03 | `03_seleccion_balanceada.csv` | + selección balanceada: 2000 posts por usuario, 400 relevantes para cada rasgo | 29.067 | −0.003 | 29.70 | 26.93 | 29.51 | 28.37 | 30.83 |
| 04 | `04_mbti.csv` | + MBTI autodeclarado ("I'm an INFP"), 4 ejes | **28.378** | **−0.689** | 29.14 | 26.69 | 28.62 | 26.88 | 30.56 |
| 05 | `05_mbti_menciones.csv` | + MBTI contando **todas** las menciones de tipos ("infp", "intjs"…) y "I'm an introvert/extrovert" | **28.148** | **−0.230** | 28.85 | 26.60 | 28.29 | 26.44 | 30.56 |
| 06a | — | *Idea nueva:* cada rasgo usa sus propios 2000 posts | 28.158 | +0.010 ✗ | 28.83 | 26.60 | 28.28 | 26.49 | 30.59 |
| 06 | `06_seleccion_1000.csv` | *Idea nueva:* selección balanceada con 1000 posts (200 por rasgo) en vez de 2000 | 28.131 | −0.017 | 28.85 | 26.60 | 28.24 | 26.44 | 30.52 |
| 06b | — | *Idea nueva:* selección balanceada con 3000 posts | 28.147 | +0.016 ✗ | 28.87 | 26.57 | 28.29 | 26.45 | 30.56 |
| 07 | `07_estilo_no_lineal.csv` | + estilo no lineal: kernel RBF sobre las 85 features transformadas por cuantiles | **28.034** | **−0.097** | 28.80 | 26.58 | 28.20 | 26.21 | 30.39 |
| 08 | `08_mezcla_arboles.csv` | + mezcla 90 % Ridge + 10 % HistGradientBoosting (estilo + MBTI) | 28.018 | −0.016 | 28.78 | 26.55 | 28.19 | 26.20 | 30.38 |
| 09 | `09_mbti_predicho.csv` | + MBTI predicho desde el texto para quien no lo declara | 28.003 | −0.015 | 28.77 | 26.55 | 28.19 | 26.13 | 30.37 |
| 10 | `10_posts_autodescriptivos.csv` | + TF-IDF extra de los posts donde el usuario habla de sí mismo ("I am", "I feel", "my personality"…) | 27.970 | −0.033 | 28.74 | 26.54 | 28.18 | 26.06 | 30.33 |
| 11 | `11_embeddings_bge.csv` | + embeddings bge-base (significado de las frases, media y desviación de hasta 2000 posts) | 27.947 | −0.023 | 28.75 | 26.56 | 28.15 | 26.00 | 30.27 |
| 12 | `12_autodescripciones.csv` | + autodescripciones en primera persona ("my anxiety", "I'm shy", "I'm lazy"…) | **27.929** | −0.018 | 28.76 | 26.57 | 28.08 | 26.00 | 30.23 |

✗ = descartado (no mejora, sin CSV).

## Segunda fase: pasos 13 a 18 (`9_mejoras.py`)

| Paso | CSV | Qué añade | RMSE CV | agree | open | consc | extra | neuro |
|---|---|---|---|---|---|---|---|---|
| 13 | — | + 28 emociones por post (GoEmotions), kernel RBF (peso 0.03) | 27.915 | 28.73 | 26.57 | 28.06 | 26.01 | 30.20 |
| 14 | — | + embeddings bge de los posts autodescriptivos (peso 0.05) | 27.909 | 28.72 | 26.61 | 28.08 | 25.96 | 30.18 |
| 15 | `15_arboles_fuertes.csv` | mezcla 75% kernel + 25% media de 5 HistGB sobre estilo, MBTI, emociones y embeddings | 27.856 | 28.68 | 26.57 | 28.06 | 25.93 | 30.03 |
| 16 | `16_llm_zero_shot.csv` | + valoracion zero-shot de LLM locales (media de 19 pasadas estandarizadas de 3 modelos) en el kernel (peso 0.1) y en los arboles; mezcla 75% | **27.240** | 28.23 | 26.29 | 27.30 | 25.38 | 29.00 |
| 17 | `17_senales_por_rasgo.csv` | + para cada rasgo, kernel con su eje MBTI (peso 1.0) y con su columna del LLM (peso 0.1) | 27.213 | 28.21 | 26.27 | 27.26 | 25.34 | 28.98 |
| 18 | `18_alpha_por_rasgo.csv` | alpha de la kernel ridge por rasgo [0.8, 0.8, 0.8, 0.1, 0.8] | **27.165** | 28.13 | 26.22 | 27.20 | 25.34 | 28.94 |

- **Emociones (13):** un clasificador GoEmotions (`SamLowe/roberta-base-go_emotions`) puntúa 28 emociones en hasta 500 posts por usuario (`6_emociones.py`). Las correlaciones son modestas (amor/enfado con amabilidad, tristeza con neuroticismo, r ≈ 0.13-0.15), pero suman como kernel RBF y en los árboles.
- **Embeddings autodescriptivos (14):** bge-base solo sobre los posts donde el usuario habla de sí mismo (`7_embeddings_autodescriptivos.py`).
- **Árboles más fuertes (15):** media de 5 HistGradientBoosting con submuestreo de features, sobre estilo, MBTI, emociones, autodescripciones y PCA de los embeddings.
- **LLM locales zero-shot (16):** un LLM en Ollama lee una muestra de posts de cada usuario (hasta 30 autodescriptivos y 15 más) y devuelve una puntuación 0-100 por rasgo (`8_llm.py`). No ve etiquetas. Cada pasada usa otra muestra; las pasadas se estandarizan y se promedian. Se usan 19 pasadas: 5 de `qwen3:4b-instruct` (semillas 0-4), 1 de `llama3.1:8b`, 1 de `mistral:7b` y 12 en modo `emocional` (qwen semillas 5, 6 y 7; llama semillas 1 y 2; mistral semillas 1 a 7). El modo emocional quita los posts repetidos y prioriza los que tienen palabras con carga emocional (idea del filtrado de frases neutras de Majumder et al., 2017), y cada pasada así aporta más que una normal. Es la mayor mejora desde el MBTI.
- **Señales por rasgo (17):** para cada rasgo, un kernel con su eje MBTI (I/E para extraversión, T/F amabilidad, J/P responsabilidad, N/S apertura) y otro con su propia columna de la valoración del LLM, con un peso común. Holdout anidado 27.215 frente a 27.242.
- **Alpha por rasgo (18):** se elige entre 0.1 y 0.8 para cada rasgo; gana también en holdout anidado (27.165 frente a 27.210), así que se conserva.

Cada modelo de LLM se añadió a la media solo si bajaba el holdout anidado. Se quedaron fuera `qwen2.5:7b` (27.361 frente a 27.355) y `qwen3:8b` (27.315 frente a 27.296), y dos pasadas emocionales más (qwen semilla 8 y llama semilla 3) que empeoraban. Dar más peso a las pasadas emocionales que a las normales tampoco mejora si el peso se elige dentro del holdout anidado (27.207 frente a 27.208). Con tantas pasadas la ganancia de cada una nueva ya es del orden del ruido.

**Validación sin optimismo:** como varios pasos eligen pesos con la misma CV, el modelo final se mide también con holdout anidado (pesos elegidos en una mitad de los usuarios, error medido en la otra, 10 particiones): **27.165**, frente a 27.927 del paso 12.

**Probado sin ganancia:** reescalar las predicciones (27.931), stacking entre rasgos (28.05), afinar todos los pesos de los kernels a la vez (mejora en la mitad donde se ajusta y empeora en la otra: sobreajuste), una red neuronal con atención sobre los embeddings de los posts (29.81 sola, no suma a la mezcla), ExtraTrees, clasificadores de sentimiento, ironía, lenguaje ofensivo y un BERT de personalidad (+0.001) `gemma3:12b` (no cabe en 8 GB de VRAM: 12 h por pasada) una pasada del LLM en formato cuestionario TIPI (más débil que la directa y no mejora la media), promediar primero por modelo en vez de por pasada, kernels por rasgo con las categorías léxicas y emociones que la literatura asocia a cada rasgo, mezcla kernel/árboles distinta por rasgo, encoger las predicciones hacia la media según el número de posts del usuario, alpha mayor que 0.8, las menciones del test usado (understandmyself, truity, ipip...) como feature (-0.004, despreciable) y dar a los árboles la media de cada LLM por separado. Otros LLM probados: `deepseek-r1:8b` (demasiado lento), `gemma3:4b` (devuelve JSON vacío a menudo) y `salamandra-7b` (responde siempre 50).

## Las mejoras importantes
- **MBTI autodeclarado (04, −0.69):** frases en primera persona como "I'm an INFP". Cada eje del MBTI está relacionado con un rasgo del Big Five (I-E con extraversión, T-F con amabilidad, J-P con responsabilidad, N-S con apertura).
- **MBTI con todas las menciones (05, −0.23):** además de las frases en primera persona, cuenta cuántas veces menciona el usuario tipos de cada letra, en cualquier contexto. Quien habla mucho de "INFP" e "INFJ" suele ser I, N y F. Sube la cobertura del 33 % al 42 % de los usuarios de train.
- **Estilo no lineal (07, −0.10):** el modelo compara el perfil de estilo completo entre usuarios, así que capta curvas y combinaciones (unas pocas exclamaciones no significan lo mismo que muchísimas).
- **Estilo (02, −0.10).**
- El resto de pasos aporta entre 0.015 y 0.035 cada uno; sumados, unas 0.2 décimas.

## Ideas nuevas sobre la selección de posts
- **Una selección distinta para cada rasgo** (el modelo de neuroticismo con los 2000 posts más emocionales, etc.): **empeora** un poco (+0.010). Al especializar tanto el texto, cada modelo pierde información útil de los demás temas.
- **Tamaño de la selección:** 1000 posts balanceados es algo mejor que 2000 (−0.017), y 3000 no mejora. Elegir menos posts, pero más concentrados en los rasgos, ayuda un poco.

## Cómo leer las cifras
- **Referencia en el test oculto:** el modelo equivalente al paso 02 da 29.07 en esta CV y sacó **29.18** en el conjunto de test (cuyas etiquetas no se conocen). El test sale unas 0.1 décimas peor que la CV.
- **Ruido del test:** con 323 usuarios, el RMSE del modelo final cambia **±0.37** (desviación típica) según qué usuarios toquen. Las diferencias pequeñas entre modelos en el test son en buena parte suerte.
- Los pasos 07 a 12 eligen su peso con esta misma validación, así que su cifra es algo optimista.
- Con todo esto, el paso 12 debería quedar en torno a **28.0–28.2** en el test.

## Qué variante usar
Las tres más interesantes: **12** (la mejor), **07** (casi igual de buena con un modelo mucho más sencillo) y **05** (solo TF-IDF + estilo + MBTI, fácil de explicar).

## Notebooks
En `notebooks/` hay un notebook por variante (`01_tfidf.ipynb` … `12_autodescripciones.ipynb`), ya ejecutados. Cada uno explica qué añade su paso, muestra el modelo completo con la pieza nueva marcada como `# NUEVO`, la tabla de RMSE por rasgo frente al paso anterior y guarda su CSV. Las funciones comunes están en `notebooks/comun.py`. Leen las matrices de `cache/`, así que cada uno tarda de segundos a un par de minutos.

## Reproducir
Desde la carpeta del proyecto, en este orden (los pasos 6 a 9 son de la segunda fase):
1. `python variantes_finales/1_kernels.py`: TF-IDF de cada selección de posts, features de estilo y MBTI (~1 h).
2. `python variantes_finales/3_embeddings.py` (opcional, para el paso 11): descarga `BAAI/bge-base-en-v1.5` (~440 MB) de Hugging Face y codifica los posts (~1,5 h en una RTX 4060; en CPU, muchas más).
3. `python variantes_finales/4_autodescripciones.py`: autodescripciones en primera persona (~3 min).
4. `python variantes_finales/5_menciones_y_autodescriptivos.py`: MBTI con todas las menciones y TF-IDF de los posts autodescriptivos (~6 min).
5. `python variantes_finales/2_variantes.py`: evalúa todos los pasos y escribe los CSV y `evolucion.csv` (~30 min).
6. `python variantes_finales/6_emociones.py`: emociones GoEmotions por post (~6 min en GPU).
7. `python variantes_finales/7_embeddings_autodescriptivos.py`: embeddings de los posts autodescriptivos (~15 min en GPU).
8. `python variantes_finales/8_llm.py qwen3:4b-instruct-2507-q4_K_M <semilla>`: valoración del LLM con [Ollama](https://ollama.com) (`ollama pull qwen3:4b-instruct-2507-q4_K_M` antes). ~1,5 h por pasada en una RTX 4060; para el modelo final: `qwen3:4b-instruct-2507-q4_K_M` con semillas 0 a 4, `llama3.1:8b 0`, `mistral:7b 0`, y en modo emocional `qwen3:4b-instruct-2507-q4_K_M` con semillas 5, 6 y 7, `llama3.1:8b` con semillas 1 y 2 y `mistral:7b` con semillas 1 a 7 (por ejemplo `qwen3:4b-instruct-2507-q4_K_M 5 emocional`). Con el tercer argumento `tipi` pide el cuestionario TIPI en vez de los rasgos. `9_mejoras.py` promedia todos los ficheros `cache/llm_*.jsonl` que encuentre.
9. `python variantes_finales/9_mejoras.py`: evalúa los pasos 13 a 18, añade sus filas a `evolucion.csv`, escribe sus CSV y `resumen_final.json` (~1,5 h).

Todo se calcula desde `posts_v2.csv`, `authors_train.csv` y `authors_test.csv`, sin usar nada de `exp/`.
Una Ridge sobre las features es matemáticamente igual a una kernel ridge sobre `K = X·Xᵀ`. Por eso se trabaja con matrices de similitud y cada variante tarda segundos. Esto se ha comprobado: el paso 02 da exactamente lo mismo que el notebook (29.055 con la semilla 42).
`cache/` (~400 MB) guarda esas matrices, los registros y versiones anteriores de los CSV; se puede borrar y se regenera con los pasos 1 a 4.

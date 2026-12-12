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
Desde la carpeta del proyecto, en este orden:
1. `python variantes_finales/1_kernels.py`: TF-IDF de cada selección de posts, features de estilo y MBTI (~1 h).
2. `python variantes_finales/3_embeddings.py` (opcional, para el paso 11): descarga `BAAI/bge-base-en-v1.5` (~440 MB) de Hugging Face y codifica los posts (~1,5 h en una RTX 4060; en CPU, muchas más).
3. `python variantes_finales/4_autodescripciones.py`: autodescripciones en primera persona (~3 min).
4. `python variantes_finales/5_menciones_y_autodescriptivos.py`: MBTI con todas las menciones y TF-IDF de los posts autodescriptivos (~6 min).
5. `python variantes_finales/2_variantes.py`: evalúa todos los pasos y escribe los CSV y `evolucion.csv` (~30 min).

Todo se calcula desde `posts_v2.csv`, `authors_train.csv` y `authors_test.csv`, sin usar nada de `exp/`.
Una Ridge sobre las features es matemáticamente igual a una kernel ridge sobre `K = X·Xᵀ`. Por eso se trabaja con matrices de similitud y cada variante tarda segundos. Esto se ha comprobado: el paso 02 da exactamente lo mismo que el notebook (29.055 con la semilla 42).
`cache/` (~400 MB) guarda esas matrices, los registros y versiones anteriores de los CSV; se puede borrar y se regenera con los pasos 1 a 4.

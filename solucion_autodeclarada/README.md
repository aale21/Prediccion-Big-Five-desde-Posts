# Investigación: ¿se puede llegar a RMSE ≈ 10?

## La única vía con un salto enorme: puntuaciones escritas en los posts
En datasets como este (Reddit + Big Five), las etiquetas suelen salir de usuarios que publican sus resultados del test ("Openness: 85th percentile"). Si esos comentarios siguieran en `posts_v2.csv`, se podría leer la puntuación directamente del texto.

`buscar.py` lo comprueba sobre los 3,1 millones de posts:
- 3471 posts nombran algún rasgo.
- Solo **18 posts** tienen un número al lado del rasgo, de **15 usuarios** (10 de train).
- Ningún post tiene 3 o más rasgos con su puntuación.

**Conclusión:** los organizadores quitaron esos comentarios. No es una vía.

## Por qué RMSE 10 no es alcanzable con el texto
- Predecir la media da 30.4: es la desviación típica de las etiquetas.
- RMSE = 30.4 · √(1 − R²). Para RMSE 10 haría falta R² ≈ 0.89, es decir, una correlación de **≈ 0.94** entre predicción y realidad.
- El mejor modelo actual (28.15) tiene una correlación de ≈ 0.38, el nivel habitual en la literatura sobre predicción de personalidad desde texto de redes sociales (r ≈ 0.3–0.4).
- Ni siquiera el propio test es tan estable: si una persona repite el cuestionario Big Five, la correlación entre sus dos resultados ronda 0.8–0.9. Un RMSE de 10 sería predecir mejor que repetir el test.

## Qué podría mejorar de verdad (del orden de décimas, no de decenas)
- Afinar un modelo de lenguaje (RoBERTa/BERT) sobre los posts. Con ~1300 usuarios de train, la ganancia esperada es pequeña y el coste alto.
- Encontrar más señales autodeclaradas como el MBTI (eneagrama, signo, "I'm shy"…). Se probaron la noche del 25 de noviembre sin ganancia clara.

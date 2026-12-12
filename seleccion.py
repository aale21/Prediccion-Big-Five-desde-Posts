"""Selección balanceada de posts: para cada usuario con muchos posts se eligen 2000,
repartidos a partes iguales entre los 5 rasgos (400 posts que hablan de temas de cada rasgo)."""
import re
import numpy as np
import pandas as pd
from estilo import LEX2

RASGOS = ['agreeableness', 'openness', 'conscientiousness', 'extraversion', 'neuroticism']

# Categorías de estilo.py que, según la literatura (LIWC y Big Five), se relacionan con cada rasgo
LEX_RASGO = {
    'agreeableness': ['thank', 'sorry', 'polite', 'love', 'agree', 'disagree', 'swear', 'anger'],
    'openness': ['arts', 'phil', 'science', 'religion', 'politics', 'mb_N', 'mb_S'],
    'conscientiousness': ['work', 'plan', 'school', 'lazy', 'money', 'mb_J', 'mb_P'],
    'extraversion': ['friends', 'party', 'romance', 'sport', 'family', 'we', 'lonely', 'mb_I', 'mb_E'],
    'neuroticism': ['mh', 'fear', 'sad', 'tired', 'health', 'body', 'lonely'],
}
PATRON_RASGO = {r: '|'.join(LEX2[c] for c in cats) for r, cats in LEX_RASGO.items()}


def puntuar_posts(textos):
    """Devuelve una tabla (n_posts x 5): cuántas palabras de cada rasgo tiene cada post."""
    low = textos.str.lower()
    return pd.DataFrame({r: low.str.count(p) for r, p in PATRON_RASGO.items()}, index=textos.index)[RASGOS]


def elegir_balanceado(puntos, k=2000, seed=0):
    """puntos: tabla (posts de UN usuario x 5 rasgos). Devuelve el índice de los k posts elegidos.
    Por turnos, cada rasgo coge su post más relevante que aún no esté elegido, hasta 400 por rasgo.
    Si a algún rasgo no le quedan posts relevantes, se rellena al azar."""
    rng = np.random.default_rng(seed)
    sc = puntos.values
    n, m = sc.shape
    cuota = k // m
    orden = [np.lexsort((rng.random(n), -sc[:, j])) for j in range(m)]  # mejor primero, empates al azar
    usados = np.zeros(n, bool)
    elegidos, punt, cuenta = [], [0] * m, [0] * m
    hay_mas = True
    while hay_mas and len(elegidos) < k:
        hay_mas = False
        for j in range(m):
            if cuenta[j] >= cuota:
                continue
            o = orden[j]
            while punt[j] < n and (usados[o[punt[j]]] or sc[o[punt[j]], j] == 0):
                punt[j] += 1
            if punt[j] < n:
                p = o[punt[j]]
                usados[p] = True; elegidos.append(p); cuenta[j] += 1; hay_mas = True
    falta = k - len(elegidos)
    if falta > 0:
        elegidos += list(rng.choice(np.flatnonzero(~usados), falta, replace=False))
    return puntos.index[np.array(elegidos)]

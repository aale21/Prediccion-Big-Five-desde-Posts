"""Paso 5: dos fuentes más, calculadas desde los posts:
1. MBTI contando TODAS las menciones de tipos ("infp", "intjs"...), no solo en primera persona, más las frases
   "I'm an introvert / extrovert". Por eje: (a − b) / (a + b + 1). Guarda cache/mbti_menciones.npy (1611 x 5).
2. Posts autodescriptivos ("I am", "I feel", "my personality", "I like"...): TF-IDF de palabras y caracteres solo
   con esos posts. Guarda cache/Kp_self.npy y cache/Kc_self.npy.
    python variantes_finales/5_menciones_y_autodescriptivos.py
"""
import os, sys, re, time, collections
os.environ.setdefault('OMP_NUM_THREADS', '4'); os.environ.setdefault('MKL_NUM_THREADS', '4')
sys.path.insert(0, os.getcwd())
import numpy as np, pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from estilo import _R_INTRO, _R_EXTRO

C = 'variantes_finales/cache'
t0 = time.time()
def log(*a): print(f'[{time.time() - t0:6.0f}s]', *a, flush=True)

train = pd.read_csv('authors_train.csv'); test = pd.read_csv('authors_test.csv')
usuarios = pd.concat([train.username, test.username]).reset_index(drop=True)
ix = {u: i for i, u in enumerate(usuarios)}
TIPOS = [a + b + c + d for a in 'ie' for b in 'ns' for c in 'tf' for d in 'jp']
R_TIPO = re.compile(r"\b([ie][ns][tf][jp])s?\b")
R_SELF = re.compile(r"\b(i am|i'm|im|i feel|i felt|i tend|i usually|i always|i never|my personality|introvert\w*|extrovert\w*|"
                    r"personality|anxiety|i hate|i love|i like|myself)\b", re.I)

cuenta = np.zeros((len(usuarios), 16)); intro = np.zeros(len(usuarios)); extro = np.zeros(len(usuarios))
propios = collections.defaultdict(list)
for ch in pd.read_csv('posts_v2.csv', usecols=['username', 'body'], chunksize=300_000):
    ch = ch[ch.username.isin(ix)]
    for u, b in zip(ch.username, ch.body.fillna('').astype(str)):
        i = ix[u]; low = b.lower()
        for t in R_TIPO.findall(low): cuenta[i, TIPOS.index(t)] += 1
        if 'vert' in low:
            intro[i] += len(_R_INTRO.findall(low)); extro[i] += len(_R_EXTRO.findall(low))
        if b.strip() and R_SELF.search(b): propios[i].append(b)
    log('posts leídos; usuarios con posts autodescriptivos:', len(propios))

cols = []
for pos, (x, y) in enumerate(['ie', 'ns', 'tf', 'jp']):
    a = sum(cuenta[:, k] for k, t in enumerate(TIPOS) if t[pos] == x)
    b = sum(cuenta[:, k] for k, t in enumerate(TIPOS) if t[pos] == y)
    cols.append(np.where(a + b > 0, (a - b) / (a + b + 1), 0))
cols.append(np.where(intro + extro > 0, (intro - extro) / np.maximum(intro + extro, 1), 0))
L = np.column_stack(cols)
np.save(f'{C}/mbti_menciones.npy', L)
log('MBTI menciones: cobertura en train', round(float((np.abs(L[:len(train), :4]).sum(1) > 0).mean()), 3))

docs = pd.Series([' \n '.join(propios.get(i, [])) for i in range(len(usuarios))])
log('posts autodescriptivos: cobertura', round(float((docs.str.len() > 0).mean()), 3), 'mediana caracteres', int(docs.str.len().median()))
Xp = TfidfVectorizer(ngram_range=(1, 2), max_features=200_000, min_df=3, sublinear_tf=True, dtype=np.float32).fit_transform(docs)
np.save(f'{C}/Kp_self.npy', (Xp @ Xp.T).toarray().astype(np.float64))
Xc = TfidfVectorizer(analyzer='char_wb', ngram_range=(2, 5), max_features=200_000, min_df=3, sublinear_tf=True,
                     dtype=np.float32).fit_transform(docs.str.slice(0, 3_000_000))
np.save(f'{C}/Kc_self.npy', (Xc @ Xc.T).toarray().astype(np.float64))
log('fin')

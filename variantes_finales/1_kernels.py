"""Paso 1: TF-IDF de palabras y caracteres para cada forma de elegir posts, guardado como matriz de similitud
(K = X·Xᵀ, 1611x1611). Una Ridge sobre X es equivalente a una kernel ridge sobre K, así que con K
las variantes se evalúan en segundos.  Ejecutar desde la carpeta del proyecto:
    python variantes_finales/1_kernels.py
"""
import os, sys, time
os.environ.setdefault('OMP_NUM_THREADS', '4'); os.environ.setdefault('MKL_NUM_THREADS', '4')
sys.path.insert(0, os.getcwd())
import numpy as np, pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import StandardScaler
from estilo import features, mbti_autodeclarado
from seleccion import RASGOS, puntuar_posts, elegir_balanceado

CACHE = 'variantes_finales/cache'; os.makedirs(CACHE, exist_ok=True)
t0 = time.time()
def log(*a): print(f'[{time.time() - t0:6.0f}s]', *a, flush=True)

train = pd.read_csv('authors_train.csv'); test = pd.read_csv('authors_test.csv')
usuarios = pd.concat([train.username, test.username]).reset_index(drop=True)
posts = pd.read_csv('posts_v2.csv', usecols=['username', 'body'])
posts['body'] = posts['body'].fillna('').astype(str)
posts = posts[posts['body'].str.strip() != ''].reset_index(drop=True)
n_posts = posts.groupby('username').size()
log('posts', len(posts))

es_pesado1000 = posts.username.isin(n_posts[n_posts > 1000].index)
puntos = puntuar_posts(posts.loc[es_pesado1000, 'body'])      # puntuaciones de todos los posts de usuarios con >1000
grupos = puntos.groupby(posts.loc[es_pesado1000, 'username']).groups
log('puntuados', len(puntos))

def unir(idx):
    df = posts.loc[np.sort(idx)]
    return usuarios.map(df.groupby('username')['body'].apply(' \n '.join)).fillna('')

def con_ligeros(k, elegidos):
    ligeros = posts.index[~posts.username.isin(n_posts[n_posts > k].index)].values
    return np.concatenate([ligeros] + elegidos)

def balanceada(k):
    return con_ligeros(k, [np.asarray(elegir_balanceado(puntos.loc[idx], k=k)) for u, idx in grupos.items() if len(idx) > k])

def por_rasgo(r, k=2000):
    """Los k posts con más palabras del rasgo r (empates al azar); si no hay bastantes, se rellena al azar."""
    rng = np.random.default_rng(0); el = []
    for u, idx in grupos.items():
        if len(idx) <= k: continue
        s = puntos.loc[idx, r].values
        orden = np.lexsort((rng.random(len(idx)), -s))
        el.append(np.asarray(idx)[orden[:k]])
    return con_ligeros(k, el)

def guardar(nombre, textos):
    if os.path.exists(f'{CACHE}/Kp_{nombre}.npy'):
        log('ya existe', nombre); return
    Xp = TfidfVectorizer(ngram_range=(1, 2), max_features=200_000, min_df=3, sublinear_tf=True).fit_transform(textos)
    Xc = TfidfVectorizer(analyzer='char_wb', ngram_range=(2, 5), max_features=200_000, min_df=3,
                         sublinear_tf=True).fit_transform(textos.str.slice(0, 3_000_000))
    np.save(f'{CACHE}/Kp_{nombre}.npy', (Xp @ Xp.T).toarray()); np.save(f'{CACHE}/Kc_{nombre}.npy', (Xc @ Xc.T).toarray())
    log('kernel', nombre, f'{textos.str.len().sum() / 1e6:.0f} M caracteres')

todos = unir(posts.index.values)
if not os.path.exists(f'{CACHE}/estilo.npy'):
    n_orig = pd.read_csv('posts_counts_orig.csv', index_col=0)['n_orig']
    est = pd.DataFrame([features(t, n_orig.get(u, 0)) for u, t in zip(usuarios, todos)])
    np.save(f'{CACHE}/estilo_raw.npy', est.values)
    np.save(f'{CACHE}/estilo.npy', StandardScaler().fit_transform(np.log1p(est.clip(lower=0) * 100)))
    np.save(f'{CACHE}/mbti.npy', np.array([mbti_autodeclarado(t) for t in todos]))
    log('estilo y mbti')
guardar('todos', todos); del todos
guardar('bal2000', unir(balanceada(2000)))
guardar('bal1000', unir(balanceada(1000)))
guardar('bal3000', unir(balanceada(3000)))
for r in RASGOS:
    guardar(f'rasgo_{r}', unir(por_rasgo(r)))
log('fin')

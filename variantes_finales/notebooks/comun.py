"""Funciones comunes de los notebooks de variantes.

Idea clave: una Ridge sobre una matriz de features X es equivalente a una "kernel ridge" sobre K = X·Xᵀ
(una matriz usuarios x usuarios que dice cuánto se parecen dos usuarios). Sumar bloques de features con un
peso equivale a sumar sus matrices K con ese peso. Las K ya están calculadas en ../cache (scripts 1, 3, 4, 5),
así que cada variante se entrena y valida en segundos.
"""
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.model_selection import KFold
from sklearn.preprocessing import QuantileTransformer, StandardScaler
from sklearn.metrics.pairwise import euclidean_distances
from sklearn.ensemble import HistGradientBoostingRegressor

RAIZ = Path(__file__).resolve().parents[2]          # carpeta del proyecto
CACHE = RAIZ / 'variantes_finales' / 'cache'
RASGOS = ['agreeableness', 'openness', 'conscientiousness', 'extraversion', 'neuroticism']
train = pd.read_csv(RAIZ / 'authors_train.csv'); test = pd.read_csv(RAIZ / 'authors_test.csv')
Y = train[RASGOS].values; NTR = len(train); N = NTR + len(test); TE = np.arange(NTR, N)
SEEDS = (42, 7, 123)

def _splits(j, s):
    ok = np.flatnonzero(~np.isnan(Y[:, j]))       # usuarios con etiqueta en ese rasgo
    return [(ok[a], ok[b]) for a, b in KFold(5, shuffle=True, random_state=s).split(ok)]
SPL = {(j, s): _splits(j, s) for j in range(5) for s in SEEDS}

# ---------------- carga de matrices ----------------
ld = lambda n: np.load(CACHE / f'{n}.npy')
def norm(K): return K / np.diag(K)[:NTR].mean()

def texto(seleccion):
    """TF-IDF de palabras + caracteres (50 % cada uno) para una selección de posts: 'todos', 'bal2000', 'bal1000', 'self'..."""
    return 0.5 * ld(f'Kp_{seleccion}') + 0.5 * ld(f'Kc_{seleccion}')

def lineal(X): return X @ X.T
E = ld('estilo')                  # 85 features de estilo (log + estandarizadas)
M = ld('mbti')                    # MBTI autodeclarado, 4 ejes
L = ld('mbti_menciones')          # MBTI con todas las menciones, 4 ejes + introvert/extrovert

def kernel_rbf_estilo(gamma=2):
    """Similitud no lineal entre perfiles de estilo: features a percentiles (cuantiles) y kernel RBF."""
    Zq = StandardScaler().fit_transform(QuantileTransformer(n_quantiles=200, output_distribution='normal').fit_transform(E))
    D2 = euclidean_distances(Zq, squared=True)
    return np.exp(-gamma * D2 / np.median(D2))

def kernel_bge():
    U = StandardScaler().fit_transform(ld('emb_bge')); return norm(U @ U.T)

def kernel_autodescripciones():
    Cn = np.load(CACHE / 'autodesc.npz', allow_pickle=True)['C']
    A = StandardScaler().fit_transform(np.hstack([np.log1p(Cn), (Cn > 0).astype(float)])); return norm(A @ A.T)

# ---------------- modelo ----------------
def kfit(K, tri, y):
    """Ridge con intercepto en forma de kernel: centra K e y con los usuarios de entrenamiento."""
    m = tri[~np.isnan(y[tri])]
    Kt = K[np.ix_(m, m)]; cm = Kt.mean(0); gm = cm.mean()
    w, V = np.linalg.eigh(Kt - cm[None, :] - cm[:, None] + gm)
    yb = y[m].mean(); Vy = V.T @ (y[m] - yb)
    def pred(idx, a):
        Kv = K[np.ix_(idx, m)]; Kv = Kv - Kv.mean(1, keepdims=True) - cm[None, :] + gm
        return Kv @ (V @ (Vy / (w + a))) + yb
    return pred

def oof_ridge(K, alpha):
    """Predicciones fuera de fold [semilla, rasgo, usuario] con CV 5 folds x 3 semillas."""
    O = np.zeros((len(SEEDS), 5, NTR))
    for j in range(5):
        for si, s in enumerate(SEEDS):
            for tri, vai in SPL[(j, s)]:
                O[si, j, vai] = np.clip(kfit(K, tri, Y[:, j])(vai, alpha), 0, 100)
    return O

def test_ridge(K, alpha):
    return np.column_stack([np.clip(kfit(K, np.flatnonzero(~np.isnan(Y[:, j])), Y[:, j])(TE, alpha), 0, 100) for j in range(5)])

def arboles():
    return HistGradientBoostingRegressor(max_iter=300, learning_rate=0.04, max_leaf_nodes=15, min_samples_leaf=20,
                                         l2_regularization=1.0, random_state=0)

def oof_arboles(F):
    O = np.zeros((len(SEEDS), 5, NTR))
    for j in range(5):
        for si, s in enumerate(SEEDS):
            for tri, vai in SPL[(j, s)]:
                O[si, j, vai] = np.clip(arboles().fit(F[tri], Y[tri, j]).predict(F[vai]), 0, 100)
    return O

def test_arboles(F):
    P = []
    for j in range(5):
        ok = ~np.isnan(Y[:, j])
        P.append(np.clip(arboles().fit(F[:NTR][ok], Y[ok, j]).predict(F[NTR:]), 0, 100))
    return np.column_stack(P)

def mbti_predicho(Kt, a=0.1):
    """Ridge texto -> ejes MBTI, entrenada con quien declara su tipo (sin etiquetas Big Five).
    Para quien lo declara se usa una predicción hecha sin verle (10 folds)."""
    P = np.zeros_like(M)
    for j in range(4):
        y = np.where(M[:, j] != 0, M[:, j], np.nan); lab = np.flatnonzero(~np.isnan(y)); unl = np.flatnonzero(np.isnan(y))
        for tr_, va_ in KFold(10, shuffle=True, random_state=0).split(lab):
            P[lab[va_], j] = kfit(Kt, lab[tr_], y)(lab[va_], a)
        P[unl, j] = kfit(Kt, lab, y)(unl, a)
    return P

# ---------------- resultados ----------------
def _rmse(p, y): ok = ~np.isnan(y); return np.sqrt(np.mean((p[ok] - y[ok]) ** 2))

def tabla_cv(O, paso_anterior=None):
    """Tabla de RMSE por rasgo (media de las 3 semillas) y diferencia con el paso anterior."""
    R = np.array([[_rmse(O[si, j], Y[:, j]) for j in range(5)] for si in range(len(SEEDS))])
    t = pd.DataFrame({'RMSE CV': list(R.mean(0)) + [R.mean()]}, index=RASGOS + ['MEDIA'])
    if paso_anterior:
        ev = pd.read_csv(RAIZ / 'variantes_finales' / 'evolucion.csv', dtype={'paso': str}).set_index('paso')
        prev = ev.loc[paso_anterior, RASGOS + ['CV']].astype(float).values
        t[f'paso {paso_anterior}'] = prev; t['cambio'] = t['RMSE CV'] - t[f'paso {paso_anterior}']
    return t.round(3)

def guardar(P, nombre):
    """Guarda el CSV de test en formato de entrega y lo compara con el de la evolución (si existe)."""
    sub = pd.DataFrame(P, columns=RASGOS)
    sub.insert(0, 'username', test.username.values); sub.insert(0, 'variant_name', nombre); sub.insert(0, 'team_name', 'mi_equipo')
    ruta = RAIZ / 'variantes_finales' / f'{nombre}.csv'
    if ruta.exists():
        dif = np.abs(pd.read_csv(ruta)[RASGOS].values - P).max()
        print(f'Diferencia máxima con {ruta.name}: {dif:.6f}')
    sub.to_csv(ruta, index=False)
    print('Guardado', ruta.name, sub.shape)
    return sub.head()

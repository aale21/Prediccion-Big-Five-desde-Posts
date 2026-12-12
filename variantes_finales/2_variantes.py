"""Paso 2: evolución del modelo, paso a paso. Cada paso se valida con CV de 5 folds repetida con 3 semillas
(42, 7, 123) y se guarda su CSV de test. Un paso nuevo solo se conserva si mejora la media.
    python variantes_finales/2_variantes.py
"""
import os, sys, json
os.environ.setdefault('OMP_NUM_THREADS', '4'); os.environ.setdefault('MKL_NUM_THREADS', '4')
import numpy as np, pandas as pd
from sklearn.model_selection import KFold
from sklearn.preprocessing import QuantileTransformer, StandardScaler
from sklearn.ensemble import HistGradientBoostingRegressor

D = 'variantes_finales'; C = f'{D}/cache'
RASGOS = ['agreeableness', 'openness', 'conscientiousness', 'extraversion', 'neuroticism']
train = pd.read_csv('authors_train.csv'); test = pd.read_csv('authors_test.csv')
Y = train[RASGOS].values; NTR = len(train); N = NTR + len(test); TE = np.arange(NTR, N)
SEEDS = (42, 7, 123)
ALPHA = 0.1

def splits(j, s):
    ok = np.flatnonzero(~np.isnan(Y[:, j]))
    return [(ok[a], ok[b]) for a, b in KFold(5, shuffle=True, random_state=s).split(ok)]
SPL = {(j, s): splits(j, s) for j in range(5) for s in SEEDS}

def kfit(K, tri, y):
    """Ridge con intercepto en forma de kernel: centra K y y con la parte de entrenamiento."""
    m = tri[~np.isnan(y[tri])]
    Kt = K[np.ix_(m, m)]; cm = Kt.mean(0); gm = cm.mean()
    w, V = np.linalg.eigh(Kt - cm[None, :] - cm[:, None] + gm)
    yb = y[m].mean(); Vy = V.T @ (y[m] - yb)
    def pred(idx, a):
        Kv = K[np.ix_(idx, m)]; Kv = Kv - Kv.mean(1, keepdims=True) - cm[None, :] + gm
        return Kv @ (V @ (Vy / (w + a))) + yb
    return pred

def rmse(p, y): ok = ~np.isnan(y); return np.sqrt(np.mean((p[ok] - y[ok]) ** 2))

def cv(Kf, alphas=None):
    """Kf(j) -> kernel para el rasgo j. Devuelve R [alpha, semilla, rasgo] y predicciones fuera de fold O.
    Sin alphas usa el ALPHA global vigente en el momento de la llamada."""
    alphas = (ALPHA,) if alphas is None else alphas
    R = np.zeros((len(alphas), len(SEEDS), 5)); O = np.zeros((len(alphas), len(SEEDS), 5, NTR))
    for j in range(5):
        K = Kf(j)
        for si, s in enumerate(SEEDS):
            for tri, vai in SPL[(j, s)]:
                p = kfit(K, tri, Y[:, j])
                for ai, a in enumerate(alphas): O[ai, si, j, vai] = np.clip(p(vai, a), 0, 100)
            for ai in range(len(alphas)): R[ai, si, j] = rmse(O[ai, si, j], Y[:, j])
    return R, O

def test_pred(Kf, alpha=None):
    alpha = ALPHA if alpha is None else alpha
    P = np.zeros((len(TE), 5))
    for j in range(5):
        P[:, j] = np.clip(kfit(Kf(j), np.flatnonzero(~np.isnan(Y[:, j])), Y[:, j])(TE, alpha), 0, 100)
    return P

ld = lambda n: np.load(f'{C}/{n}.npy')
E = ld('estilo'); M = ld('mbti')
K_est, K_mbti = E @ E.T, M @ M.T
texto = lambda sel: 0.5 * ld(f'Kp_{sel}') + 0.5 * ld(f'Kc_{sel}')

filas, guardados = [], []
def registrar(num, nombre, desc, R, P, se_queda=True, nota=''):
    r = R.mean(0)  # media de semillas, por rasgo
    filas.append(dict(paso=num, variante=nombre, descripcion=desc, CV=round(r.mean(), 3),
                      **{k: round(v, 2) for k, v in zip(RASGOS, r)}, se_queda='sí' if se_queda else 'no', nota=nota))
    print(f'{num:>4} {nombre:32s} CV {r.mean():.3f}  {np.round(r, 2)}  {"" if se_queda else "(descartado)"} {nota}', flush=True)
    if P is not None:
        sub = pd.DataFrame(P, columns=RASGOS)
        sub.insert(0, 'username', test.username.values); sub.insert(0, 'variant_name', f'{num}_{nombre}'); sub.insert(0, 'team_name', 'mi_equipo')
        sub.to_csv(f'{D}/{num}_{nombre}.csv', index=False)
    return r.mean()

# ---- 01: solo TF-IDF de palabras y caracteres (todos los posts) ----
Kt_todos = texto('todos')
R, _ = cv(lambda j: Kt_todos); best = registrar('01', 'tfidf', 'TF-IDF palabras (1-2 gramas) + caracteres (2-5), todos los posts, Ridge', R[0], test_pred(lambda j: Kt_todos))

# ---- 02: + 85 features de estilo ----
K = Kt_todos + 0.0005 * K_est
R, _ = cv(lambda j: K); best = registrar('02', 'tfidf_estilo', '+ 85 features de estilo (categorías de palabras, signos, longitud...)', R[0], test_pred(lambda j: K))

# ---- 03: selección balanceada de 2000 posts (idea del profesor) ----
Kt_bal = texto('bal2000'); K = Kt_bal + 0.0005 * K_est
R, _ = cv(lambda j: K); best = registrar('03', 'seleccion_balanceada', '+ TF-IDF con 2000 posts por usuario, 400 relevantes para cada rasgo', R[0], test_pred(lambda j: K))

# ---- 04: + MBTI autodeclarado ----
base = lambda Kt: Kt + 0.0005 * K_est + 0.03 * K_mbti
K = base(Kt_bal)
R, _ = cv(lambda j: K); best = registrar('04', 'mbti', '+ MBTI autodeclarado ("I\'m an INFP"), 4 ejes', R[0], test_pred(lambda j: K))

# ---- 05: + MBTI contando todas las menciones del tipo (5_menciones_y_autodescriptivos.py) ----
L = ld('mbti_menciones'); K_L = L @ L.T
res = {w: cv(lambda j: base(Kt_bal) + w * K_L)[0][0] for w in (0.01, 0.03, 0.1, 0.3)}
wL = min(res, key=lambda k: res[k].mean())
if res[wL].mean() < best:
    base = lambda Kt, b0=base, w_=wL: b0(Kt) + w_ * K_L
    best = registrar('05', 'mbti_menciones', f'+ MBTI contando todas las menciones de tipos ("infp", "intjs"...) y "I\'m an introvert/extrovert" (peso {wL})',
                     res[wL], test_pred(lambda j: base(Kt_bal)))
else:
    registrar('05', 'mbti_menciones', 'MBTI contando todas las menciones', res[wL], None, se_queda=False, nota='no mejora')
Kt_actual, Kf_actual = Kt_bal, (lambda j, K_=base(Kt_bal): K_)

# ---- 06: ideas nuevas sobre la selección de posts ----
Kr = [base(texto(f'rasgo_{r}')) for r in RASGOS]
R, _ = cv(lambda j: Kr[j]); s = R[0].mean()
if s < best:
    best = registrar('06a', 'seleccion_por_rasgo', '+ cada rasgo usa sus propios 2000 posts', R[0], test_pred(lambda j: Kr[j]))
    Kf_actual = lambda j: Kr[j]
else:
    registrar('06a', 'seleccion_por_rasgo', 'cada rasgo usa sus propios 2000 posts (los más relevantes para ese rasgo)', R[0], None,
              se_queda=False, nota=f'{s - best:+.3f} frente a la balanceada, no mejora')
cands = {}
for k in ('bal1000', 'bal3000'):
    Kk = base(texto(k)); R, _ = cv(lambda j: Kk); cands[k] = R[0]
kbest = min(cands, key=lambda k: cands[k].mean())
for k, R0 in cands.items():
    n = k[3:]
    if k == kbest and R0.mean() < best:
        Kt_actual = texto(k); Kbase = base(Kt_actual)
        best = registrar('06', f'seleccion_{n}', f'+ selección balanceada con {n} posts por usuario en vez de 2000 ({int(n) // 5} por rasgo)', R0, test_pred(lambda j: Kbase))
        Kf_actual = lambda j, K_=Kbase: K_
    else:
        registrar('06b', f'seleccion_{n}', f'selección balanceada con {n} posts en vez de 2000', R0, None, se_queda=False, nota=f'{R0.mean() - best:+.3f}, no mejora')

# ---- 07: estilo no lineal (RBF sobre estilo transformado por cuantiles) ----
from sklearn.metrics.pairwise import euclidean_distances
Zq = StandardScaler().fit_transform(QuantileTransformer(n_quantiles=200, output_distribution='normal').fit_transform(E))
D2 = euclidean_distances(Zq, squared=True); med = np.median(D2)
res = {}
for g in (0.5, 1, 2):
    Krbf = np.exp(-g * D2 / med)
    for w in (0.05, 0.1, 0.2, 0.4):
        R, _ = cv(lambda j: Kf_actual(j) + w * Krbf, alphas=(0.1, 0.3))
        for ai, a in enumerate((0.1, 0.3)): res[(g, w, a)] = R[ai]
(g, w, a) = min(res, key=lambda k: res[k].mean())
Krbf = np.exp(-g * D2 / med)
if res[(g, w, a)].mean() < best:
    Kf_actual = (lambda j, f=Kf_actual, w_=w, Kr_=Krbf: f(j) + w_ * Kr_); ALPHA = a
    best = registrar('07', 'estilo_no_lineal', f'+ kernel RBF sobre el estilo transformado por cuantiles (gamma={g}, peso={w}, alpha={a})', res[(g, w, a)], test_pred(Kf_actual, a))
else:
    registrar('07', 'estilo_no_lineal', 'kernel RBF sobre el estilo', res[(g, w, a)], None, se_queda=False)

# ---- 08: mezcla con árboles (HistGradientBoosting sobre estilo + MBTI) ----
F = np.hstack([E, M, L])
def hgb(): return HistGradientBoostingRegressor(max_iter=300, learning_rate=0.04, max_leaf_nodes=15, min_samples_leaf=20, l2_regularization=1.0, random_state=0)
_, O_k = cv(Kf_actual); O_k = O_k[0]
O_h = np.zeros_like(O_k)
for j in range(5):
    for si, s_ in enumerate(SEEDS):
        for tri, vai in SPL[(j, s_)]:
            O_h[si, j, vai] = np.clip(hgb().fit(F[tri], Y[tri, j]).predict(F[vai]), 0, 100)
def mezcla_R(O, b): Ob = b * O + (1 - b) * O_h; return np.array([[rmse(Ob[si, j], Y[:, j]) for j in range(5)] for si in range(len(SEEDS))])
res = {b: mezcla_R(O_k, b) for b in (0.9, 0.8, 0.7)}
b = min(res, key=lambda k: res[k].mean())
MEZCLA = None
if res[b].mean() < best:
    Ph = np.column_stack([np.clip(hgb().fit(F[:NTR][~np.isnan(Y[:, j])], Y[~np.isnan(Y[:, j]), j]).predict(F[NTR:]), 0, 100) for j in range(5)])
    MEZCLA = (b, Ph)
    best = registrar('08', 'mezcla_arboles', f'mezcla {b:.0%} Ridge + {1 - b:.0%} HistGradientBoosting (estilo + MBTI)', res[b], b * test_pred(Kf_actual, ALPHA) + (1 - b) * Ph)
else:
    registrar('08', 'mezcla_arboles', 'mezcla con HistGradientBoosting', res[b], None, se_queda=False)

def evalua(Kf):
    R, O = cv(Kf)
    return mezcla_R(O[0], MEZCLA[0]) if MEZCLA else R[0]
def predice(Kf):
    P = test_pred(Kf, ALPHA)
    return MEZCLA[0] * P + (1 - MEZCLA[0]) * MEZCLA[1] if MEZCLA else P

# ---- 09-12: más fuentes de información, cada una como un kernel extra ----
def mbti_predicho(Kt, a=0.1):
    P = np.zeros_like(M)
    for j in range(4):
        y = np.where(M[:, j] != 0, M[:, j], np.nan); lab = np.flatnonzero(~np.isnan(y)); unl = np.flatnonzero(np.isnan(y))
        for tr_, va_ in KFold(10, shuffle=True, random_state=0).split(lab):
            P[lab[va_], j] = kfit(Kt, lab[tr_], y)(lab[va_], a)
        P[unl, j] = kfit(Kt, lab, y)(unl, a)
    return P
Pm = mbti_predicho(Kt_actual)
K_self = texto('self')                                     # 5_menciones_y_autodescriptivos.py
extras = [
    ('09', 'mbti_predicho', 'MBTI predicho desde el texto para quien no lo declara', Pm @ Pm.T, (0.03, 0.1, 0.3)),
    ('10', 'posts_autodescriptivos', 'TF-IDF extra solo de los posts donde el usuario habla de sí mismo ("I am", "I feel", "my personality"...)', K_self, (0.05, 0.1, 0.2, 0.4)),
]
if os.path.exists(f'{C}/emb_bge.npy'):              # generado por 3_embeddings.py
    U = ld('emb_bge'); U = StandardScaler().fit_transform(U); K_bge = U @ U.T; K_bge /= np.diag(K_bge)[:NTR].mean()
    extras.append(('11', 'embeddings_bge', 'embeddings bge-base (media y desviación de hasta 2000 posts por usuario)', K_bge, (0.02, 0.05, 0.1, 0.2, 0.4)))
if os.path.exists(f'{C}/autodesc.npz'):            # generado por 4_autodescripciones.py
    Cn = np.load(f'{C}/autodesc.npz', allow_pickle=True)['C']
    A_ = StandardScaler().fit_transform(np.hstack([np.log1p(Cn), (Cn > 0).astype(float)])); K_auto = A_ @ A_.T; K_auto /= np.diag(K_auto)[:NTR].mean()
    extras.append(('12', 'autodescripciones', 'autodescripciones en primera persona ("my anxiety", "I\'m shy", "I\'m lazy"...)', K_auto, (0.003, 0.01, 0.03, 0.1)))
for num, nombre, desc, Kx, ws in extras:
    res = {w: evalua(lambda j, f=Kf_actual, w=w, Kx=Kx: f(j) + w * Kx) for w in ws}
    w = min(res, key=lambda k: res[k].mean())
    if res[w].mean() < best:
        Kf_actual = (lambda j, f=Kf_actual, w=w, Kx=Kx: f(j) + w * Kx)
        best = registrar(num, nombre, f'+ {desc} (peso {w})', res[w], predice(Kf_actual))
    else:
        registrar(num, nombre, desc, res[w], None, se_queda=False, nota=f'{res[w].mean() - best:+.3f}, no mejora')

pd.DataFrame(filas).to_csv(f'{D}/evolucion.csv', index=False)

# ---- ruido de un test de 323 usuarios (como el del leaderboard), con las predicciones fuera de fold ----
_, O_fin = cv(Kf_actual); O_fin = O_fin[0]
if MEZCLA: O_fin = MEZCLA[0] * O_fin + (1 - MEZCLA[0]) * O_h
rng = np.random.default_rng(0); nivel = []
for _ in range(2000):
    idx = rng.choice(NTR, 323, replace=False)
    nivel.append(np.mean([rmse(O_fin[0, j, idx], Y[idx, j]) for j in range(5)]))
print(f'ruido: con 323 usuarios al azar, el RMSE del modelo final varía {np.mean(nivel):.2f} ± {np.std(nivel):.2f} (desv. típica)', flush=True)
np.savez(f'{C}/final_estado.npz', alpha=ALPHA, b=(MEZCLA[0] if MEZCLA else 1.0), O=O_fin, P=predice(Kf_actual))
print('fin', flush=True)

"""Paso 9: mejoras sobre el modelo del paso 12, con el mismo esquema de validacion (CV de 5 folds repetida con 3 semillas).
Cada paso anade una fuente y solo se conserva si baja el error. Al final se mide con holdout anidado (elegir pesos en
una mitad de los usuarios y medir en la otra), que no es optimista.
Necesita la cache de los pasos 1-8 (el LLM del paso 8 al menos con una pasada).
    python variantes_finales/9_mejoras.py
"""
import os, re, glob, json
os.environ.setdefault('OMP_NUM_THREADS', '8'); os.environ.setdefault('MKL_NUM_THREADS', '8')
import numpy as np, pandas as pd
from sklearn.model_selection import KFold
from sklearn.preprocessing import QuantileTransformer, StandardScaler
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.decomposition import PCA
from sklearn.metrics.pairwise import euclidean_distances

D = 'variantes_finales'; C = f'{D}/cache'
RASGOS = ['agreeableness', 'openness', 'conscientiousness', 'extraversion', 'neuroticism']
train = pd.read_csv('authors_train.csv'); test = pd.read_csv('authors_test.csv')
Y = train[RASGOS].values; NTR = len(train); N = NTR + len(test); TE = np.arange(NTR, N)
SEEDS = (42, 7, 123); ALPHA = 0.3
def splits(j, s):
    ok = np.flatnonzero(~np.isnan(Y[:, j]))
    return [(ok[a], ok[b]) for a, b in KFold(5, shuffle=True, random_state=s).split(ok)]
SPL = {(j, s): splits(j, s) for j in range(5) for s in SEEDS}

def kfit(K, tri, y):
    m = tri[~np.isnan(y[tri])]
    Kt = K[np.ix_(m, m)]; cm = Kt.mean(0); gm = cm.mean()
    w, V = np.linalg.eigh(Kt - cm[None, :] - cm[:, None] + gm)
    yb = y[m].mean(); Vy = V.T @ (y[m] - yb)
    def pred(idx, a):
        Kv = K[np.ix_(idx, m)]; Kv = Kv - Kv.mean(1, keepdims=True) - cm[None, :] + gm
        return Kv @ (V @ (Vy / (w + a))) + yb
    return pred
def rmse(p, y): ok = ~np.isnan(y); return np.sqrt(np.mean((p[ok] - y[ok]) ** 2))
def cv_k(K, alphas=None):
    """K: matriz comun o funcion j -> matriz del rasgo j. OOF [semilla, rasgo, usuario];
    con alphas (lista) devuelve [alpha, semilla, rasgo, usuario]."""
    al = (ALPHA,) if alphas is None else alphas
    O = np.zeros((len(al), len(SEEDS), 5, NTR))
    for j in range(5):
        Kj = K(j) if callable(K) else K
        for si, s in enumerate(SEEDS):
            for tri, vai in SPL[(j, s)]:
                p = kfit(Kj, tri, Y[:, j])
                for ai, a in enumerate(al): O[ai, si, j, vai] = np.clip(p(vai, a), 0, 100)
    return O[0] if alphas is None else O
def test_k(K, alpha_rasgo=None):
    al = alpha_rasgo or [ALPHA] * 5
    return np.column_stack([np.clip(kfit(K(j) if callable(K) else K, np.flatnonzero(~np.isnan(Y[:, j])), Y[:, j])(TE, al[j]), 0, 100) for j in range(5)])
def arbol(rs): return HistGradientBoostingRegressor(max_iter=500, learning_rate=0.03, max_leaf_nodes=15, min_samples_leaf=30,
                                                    l2_regularization=2.0, max_features=0.5, random_state=rs)
def cv_t(F, n=5):
    O = np.zeros((len(SEEDS), 5, NTR))
    for rs in range(n):
        for j in range(5):
            for si, s in enumerate(SEEDS):
                for tri, vai in SPL[(j, s)]: O[si, j, vai] += np.clip(arbol(rs).fit(F[tri], Y[tri, j]).predict(F[vai]), 0, 100) / n
    return O
def test_t(F, n=5):
    P = np.zeros((len(TE), 5))
    for rs in range(n):
        for j in range(5):
            ok = ~np.isnan(Y[:, j]); P[:, j] += np.clip(arbol(rs).fit(F[:NTR][ok], Y[ok, j]).predict(F[NTR:]), 0, 100) / n
    return P
def sc(O): return np.array([[rmse(O[si, j], Y[:, j]) for j in range(5)] for si in range(len(SEEDS))]).mean(0)
def nested(Os, grid, reps=10):
    rng = np.random.default_rng(0); res = []
    for _ in range(reps):
        perm = rng.permutation(NTR); A, B = perm[:NTR // 2], perm[NTR // 2:]
        f = lambda w, idx: np.mean([[rmse(sum(wi * Oi for wi, Oi in zip(w, Os))[si, j, idx], Y[idx, j]) for j in range(5)] for si in range(len(SEEDS))])
        for a, b in ((A, B), (B, A)): res.append(f(min(grid, key=lambda w: f(w, a)), b))
    return np.mean(res)
ld = lambda n: np.load(f'{C}/{n}.npy')
def norm(K): return K / np.diag(K)[:NTR].mean()
def rbf(Z, g=1.0):
    Zq = StandardScaler().fit_transform(QuantileTransformer(n_quantiles=200, output_distribution='normal').fit_transform(Z))
    D2 = euclidean_distances(Zq, squared=True); return np.exp(-g * D2 / np.median(D2))
def lineal(Z): Z = StandardScaler().fit_transform(Z); return norm(Z @ Z.T)

# ---- modelo del paso 12 (pesos de 2_variantes.py) ----
E, M, L = ld('estilo'), ld('mbti'), ld('mbti_menciones')
Kt = 0.5 * ld('Kp_bal1000') + 0.5 * ld('Kc_bal1000')
Pm = np.zeros_like(M)
for j in range(4):
    y = np.where(M[:, j] != 0, M[:, j], np.nan); lab = np.flatnonzero(~np.isnan(y)); unl = np.flatnonzero(np.isnan(y))
    for tr_, va_ in KFold(10, shuffle=True, random_state=0).split(lab): Pm[lab[va_], j] = kfit(Kt, lab[tr_], y)(lab[va_], 0.1)
    Pm[unl, j] = kfit(Kt, lab, y)(unl, 0.1)
Cn = np.load(f'{C}/autodesc.npz', allow_pickle=True)['C']
A_ = StandardScaler().fit_transform(np.hstack([np.log1p(Cn), (Cn > 0).astype(float)]))
Ubge = StandardScaler().fit_transform(ld('emb_bge'))
K = (Kt + 0.0005 * E @ E.T + 0.03 * M @ M.T + 0.03 * L @ L.T + 0.1 * rbf(E, 2) + 0.1 * Pm @ Pm.T
     + 0.4 * (0.5 * ld('Kp_self') + 0.5 * ld('Kc_self')) + 0.05 * norm(Ubge @ Ubge.T) + 0.01 * norm(A_ @ A_.T))
F = np.hstack([E, M, L])
def arbol_viejo(): return HistGradientBoostingRegressor(max_iter=300, learning_rate=0.04, max_leaf_nodes=15, min_samples_leaf=20, l2_regularization=1.0, random_state=0)
O_viejo = np.zeros((len(SEEDS), 5, NTR))
for j in range(5):
    for si, s in enumerate(SEEDS):
        for tri, vai in SPL[(j, s)]: O_viejo[si, j, vai] = np.clip(arbol_viejo().fit(F[tri], Y[tri, j]).predict(F[vai]), 0, 100)
Ok = cv_k(K); O12 = 0.9 * Ok + 0.1 * O_viejo
best = sc(O12).mean(); print(f'12 modelo anterior CV {best:.3f}', flush=True)

filas = []
def registrar(num, nombre, desc, r, P):
    filas.append(dict(paso=num, variante=nombre, descripcion=desc, CV=round(r.mean(), 3), **{k: round(v, 2) for k, v in zip(RASGOS, r)}, se_queda='sí', nota=''))
    print(f'{num} {nombre:28s} CV {r.mean():.3f} {np.round(r, 2)}', flush=True)
    if P is not None:
        sub = pd.DataFrame(P, columns=RASGOS); sub.insert(0, 'username', test.username.values); sub.insert(0, 'variant_name', f'{num}_{nombre}')
        sub.to_csv(f'{D}/{num}_{nombre}.csv', index=False)

# ---- 13: emociones por post (6_emociones.py), kernel RBF ----
Aemo = ld('emo_user'); K_emo = rbf(Aemo)
res = {w: cv_k(K + w * K_emo) for w in (0.01, 0.03, 0.1)}
w = min(res, key=lambda k: sc(0.9 * res[k] + 0.1 * O_viejo).mean())
if sc(0.9 * res[w] + 0.1 * O_viejo).mean() < best:
    K = K + w * K_emo; Ok = res[w]; best = sc(0.9 * Ok + 0.1 * O_viejo).mean()
    registrar('13', 'emociones', f'+ 28 emociones por post (GoEmotions), kernel RBF (peso {w})', sc(0.9 * Ok + 0.1 * O_viejo), None)

# ---- 14: embeddings de los posts autodescriptivos (7_embeddings_autodescriptivos.py) ----
Sself = ld('emb_self_bge'); K_s = lineal(Sself)
res = {w: cv_k(K + w * K_s) for w in (0.02, 0.05, 0.1)}
w = min(res, key=lambda k: sc(0.9 * res[k] + 0.1 * O_viejo).mean())
if sc(0.9 * res[w] + 0.1 * O_viejo).mean() < best:
    K = K + w * K_s; Ok = res[w]; best = sc(0.9 * Ok + 0.1 * O_viejo).mean()
    registrar('14', 'embeddings_autodescriptivos', f'+ embeddings bge de los posts autodescriptivos (peso {w})', sc(0.9 * Ok + 0.1 * O_viejo), None)

# ---- 15: arboles mas fuertes con todas las features (5 HistGB promediados) ----
Ft = np.hstack([E, M, L, Aemo, Pm, np.log1p(Cn), PCA(30, random_state=0).fit_transform(Ubge),
                PCA(30, random_state=0).fit_transform(StandardScaler().fit_transform(Sself))])
Ot = cv_t(Ft); res = {b: sc(b * Ok + (1 - b) * Ot) for b in (0.9, 0.85, 0.8, 0.75, 0.7)}
b = min(res, key=lambda k: res[k].mean())
if res[b].mean() < best:
    best = res[b].mean(); Pk = test_k(K); Pt = test_t(Ft)
    registrar('15', 'arboles_fuertes', f'mezcla {b:.0%} kernel + {1 - b:.0%} media de 5 HistGB sobre estilo, MBTI, emociones y embeddings', res[b], b * Pk + (1 - b) * Pt)

# ---- 16: valoracion zero-shot de un LLM local (8_llm.py), media de todas las pasadas ----
pasadas, modelos = [], set()
for f in sorted(glob.glob(f'{C}/llm_*.jsonl')):
    modelos.add(re.sub(r'(_s\d+)?(_emo|_tipi)?\.jsonl$', '', os.path.basename(f))[4:])
    d = pd.DataFrame([json.loads(l) for l in open(f)]).drop_duplicates('i').set_index('i').reindex(range(N))
    v = d[RASGOS].values; pasadas.append((v - np.nanmean(v, 0)) / np.nanstd(v, 0))   # cada pasada en unidades tipicas
Lm = np.nanmean(np.stack(pasadas), 0); cob = ~np.isnan(Lm).any(1); Lm = np.where(np.isnan(Lm), np.nanmean(Lm, 0), Lm)
print('pasadas del LLM:', len(pasadas), ' modelos', sorted(modelos), ' cobertura', round(cob.mean(), 3), flush=True)
K_llm = lineal(np.column_stack([Lm, cob]))
resk = {w: cv_k(K + w * K_llm) for w in (0.03, 0.05, 0.1, 0.2)}
w = min(resk, key=lambda k: sc(resk[k]).mean())
Ft2 = np.hstack([Ft, Lm, cob[:, None]]); Ot2 = cv_t(Ft2)
res = {bb: sc(bb * resk[w] + (1 - bb) * Ot2) for bb in (0.9, 0.85, 0.8, 0.75, 0.7)}
bb = min(res, key=lambda k: res[k].mean())
if res[bb].mean() < best:
    K = K + w * K_llm; best = res[bb].mean(); Pk = test_k(K); Pt = test_t(Ft2); b, Ok, Ot = bb, resk[w], Ot2
    registrar('16', 'llm_zero_shot', f'+ valoracion zero-shot de LLM locales (media de {len(pasadas)} pasadas estandarizadas de {len(modelos)} modelos) en el kernel (peso {w}) y en los arboles; mezcla {bb:.0%}', res[bb], bb * Pk + (1 - bb) * Pt)

grid = [(x, 1 - x) for x in (0.95, 0.9, 0.85, 0.8, 0.75, 0.7, 0.65)]
n12 = nested([O12], [(1.0,)]); nfin = nested([Ok, Ot], grid)

# ---- 17: senales especificas de cada rasgo, con un peso compartido por todos los rasgos ----
# Para el rasgo j se anade un kernel con su eje MBTI (I/E -> extraversion, T/F -> amabilidad, J/P -> responsabilidad,
# N/S -> apertura; neuroticismo no tiene eje) y otro con la columna j de la valoracion del LLM.
EJE = {3: 0, 0: 2, 2: 3, 1: 1}
Kmb = [np.outer(M[:, EJE[j]] + L[:, EJE[j]], M[:, EJE[j]] + L[:, EJE[j]]) if j in EJE else np.zeros((N, N)) for j in range(5)]
Lz = (Lm - Lm[:NTR].mean(0)) / Lm[:NTR].std(0); Kll = [np.outer(Lz[:, j], Lz[:, j]) for j in range(5)]
res = {(wm, wl): cv_k(lambda j, wm=wm, wl=wl: K + wm * Kmb[j] + wl * Kll[j]) for wm in (0.1, 0.3, 1.0) for wl in (0, 0.05, 0.1)}
wm, wl = min(res, key=lambda k: sc(b * res[k] + (1 - b) * Ot).mean())
n17 = nested([res[(wm, wl)], Ot], grid)
print(f'senales por rasgo (MBTI {wm}, LLM {wl}): holdout anidado {n17:.3f} frente a {nfin:.3f}', flush=True)
if n17 < nfin - 0.005:
    K_base = K; K = lambda j, wm=wm, wl=wl: K_base + wm * Kmb[j] + wl * Kll[j]
    Ok = res[(wm, wl)]; best = sc(b * Ok + (1 - b) * Ot).mean(); nfin = n17
    registrar('17', 'senales_por_rasgo', f'+ para cada rasgo, kernel con su eje MBTI (peso {wm}) y con su columna del LLM (peso {wl})',
              sc(b * Ok + (1 - b) * Ot), b * test_k(K) + (1 - b) * Pt)

# ---- 18: alpha de la kernel ridge elegido por rasgo (5 parametros; se comprueba con holdout anidado) ----
AL = (0.1, 0.2, 0.3, 0.5, 0.8); Oa = cv_k(K, AL)
def mezcla_alpha(sel): return np.stack([b * Oa[sel[j], :, j] + (1 - b) * Ot[:, j] for j in range(5)], 1)
sel = [min(range(len(AL)), key=lambda ai: np.mean([rmse(b * Oa[ai, si, j] + (1 - b) * Ot[si, j], Y[:, j]) for si in range(len(SEEDS))])) for j in range(5)]
rng = np.random.default_rng(0); na = []
for _ in range(10):
    perm = rng.permutation(NTR); H = (perm[:NTR // 2], perm[NTR // 2:])
    for a_, b_ in (H, H[::-1]):
        tot = []
        for j in range(5):
            f = lambda ai, idx: np.mean([rmse(b * Oa[ai, si, j, idx] + (1 - b) * Ot[si, j, idx], Y[idx, j]) for si in range(len(SEEDS))])
            tot.append(f(min(range(len(AL)), key=lambda ai: f(ai, a_)), b_))
        na.append(np.mean(tot))
na = np.mean(na); nfin_b = nested([Ok, Ot], [(b, 1 - b)])   # misma b fija, para comparar solo el efecto del alpha
print(f'alpha por rasgo {[AL[s] for s in sel]}: holdout anidado {na:.3f} frente a {nfin_b:.3f} con alpha {ALPHA}', flush=True)
if na < nfin_b - 0.005:
    r18 = sc(mezcla_alpha(sel)); best = r18.mean(); nfin = na
    registrar('18', 'alpha_por_rasgo', f'alpha de la kernel ridge por rasgo {[AL[s] for s in sel]}', r18, b * test_k(K, [AL[s] for s in sel]) + (1 - b) * Pt)
print(f'holdout anidado: paso 12 {n12:.3f}  final {nfin:.3f}', flush=True)
ev = pd.read_csv(f'{D}/evolucion.csv', dtype={'paso': str}); ev = ev[~ev.paso.isin([f['paso'] for f in filas])]
pd.concat([ev, pd.DataFrame(filas)]).to_csv(f'{D}/evolucion.csv', index=False)
json.dump(dict(cv_final=round(best, 3), holdout_anidado_12=round(n12, 3), holdout_anidado_final=round(nfin, 3), pasadas_llm=len(pasadas), modelos_llm=sorted(modelos)),
          open(f'{D}/resumen_final.json', 'w'), indent=1)
print('fin', flush=True)

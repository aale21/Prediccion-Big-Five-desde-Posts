"""Busca posts donde el usuario escribe sus propias puntuaciones Big Five (p. ej. 'Openness: 85%')."""
import re, numpy as np, pandas as pd
RASGOS = ['agreeableness', 'openness', 'conscientiousness', 'extraversion', 'neuroticism']
ALIAS = {'agreeableness': r'agreeableness', 'openness': r'openness(?: to experience)?', 'conscientiousness': r'conscientiousness',
         'extraversion': r'extr[ao]version', 'neuroticism': r'neuroticism|emotional stability'}
NUM = r'[\s:=\-–|*]{0,6}(\d{1,3})(?:\.\d+)?\s*(%|th|/100| percentile)?'
R = {r: re.compile(r'\b(?:' + a + r')\b' + NUM) for r, a in ALIAS.items()}
filas = []
for ch in pd.read_csv('posts_v2.csv', usecols=['username', 'body'], chunksize=300000):
    b = ch.body.fillna('').astype(str); low = b.str.lower()
    m = low.str.contains('openness|conscientiousness|neuroticism|agreeableness|extr[ao]version', regex=True)
    for u, t in zip(ch.username[m], low[m]):
        enc = {}
        for r, rg in R.items():
            x = rg.search(t)
            if x and 0 <= int(x.group(1)) <= 100: enc[r] = int(x.group(1))
        if len(enc) >= 3:                       # al menos 3 rasgos con número en el mismo post
            filas.append(dict(username=u, n=len(enc), texto=t[:300], **enc))
df = pd.DataFrame(filas); df.to_pickle('solucion_autodeclarada/posts_con_puntuaciones.pkl')
print('posts con >=3 puntuaciones:', len(df), 'usuarios:', df.username.nunique())
tr = pd.read_csv('authors_train.csv'); te = pd.read_csv('authors_test.csv')
print('usuarios train con puntuaciones:', tr.username.isin(df.username).sum(), '/', len(tr), ' test:', te.username.isin(df.username).sum(), '/', len(te))
g = df.groupby('username')[RASGOS].median()
x = tr.set_index('username').join(g, rsuffix='_txt', how='inner')
for r in RASGOS:
    ok = x[[r, r + '_txt']].dropna()
    if len(ok) > 5:
        print(f'{r:18s} n={len(ok):4d} corr={ok[r].corr(ok[r+"_txt"]):.3f}  |dif|<=5: {(abs(ok[r]-ok[r+"_txt"])<=5).mean():.0%}')
print(df.texto.head(5).tolist())

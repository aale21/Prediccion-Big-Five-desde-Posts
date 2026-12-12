"""Paso 3 (opcional): embeddings de cada post con BAAI/bge-base-en-v1.5 (en GPU si hay) y, por usuario,
media y desviación de los vectores de hasta 2000 posts al azar. Guarda cache/emb_bge.npy (1611 x 1536).
    python variantes_finales/3_embeddings.py
"""
import os, time
import numpy as np, pandas as pd, torch
from transformers import AutoTokenizer, AutoModel

MODELO = 'BAAI/bge-base-en-v1.5'; MAX_POSTS = 2000; MAX_TOK = 256
dev = 'cuda' if torch.cuda.is_available() else 'cpu'
t0 = time.time()
def log(*a): print(f'[{time.time() - t0:6.0f}s]', *a, flush=True)

train = pd.read_csv('authors_train.csv'); test = pd.read_csv('authors_test.csv')
usuarios = pd.concat([train.username, test.username]).reset_index(drop=True)
posts = pd.read_csv('posts_v2.csv', usecols=['username', 'body'])
posts['body'] = posts['body'].fillna('').astype(str)
posts = posts[posts['body'].str.strip() != ''].reset_index(drop=True)
rng = np.random.default_rng(0)
orden_azar = rng.permutation(len(posts))                 # barajar y quedarse con los primeros MAX_POSTS de cada usuario
posts = posts.iloc[orden_azar]
posts = posts[posts.groupby('username').cumcount() < MAX_POSTS].reset_index(drop=True)
textos = posts['body'].str.slice(0, 2000).tolist()
log('posts a codificar', len(textos), 'en', dev)

tok = AutoTokenizer.from_pretrained(MODELO)
model = AutoModel.from_pretrained(MODELO).to(dev).eval()
if dev == 'cuda': model = model.half()
orden = np.argsort([len(t) for t in textos])          # agrupar por longitud = menos relleno
E = np.zeros((len(textos), model.config.hidden_size), np.float32)
B = 256
with torch.inference_mode():
    for k, i in enumerate(range(0, len(orden), B)):
        idx = orden[i:i + B]
        enc = tok([textos[j] for j in idx], padding=True, truncation=True, max_length=MAX_TOK, return_tensors='pt').to(dev)
        cls = model(**enc).last_hidden_state[:, 0]                       # bge usa el token CLS
        E[idx] = torch.nn.functional.normalize(cls.float(), dim=-1).cpu().numpy()
        if k % 500 == 0: log(i, '/', len(orden))

df = pd.DataFrame(E); df['username'] = posts['username'].values
g = df.groupby('username')
media, desv = g.mean(), g.std().fillna(0)
U = np.zeros((len(usuarios), 2 * E.shape[1]), np.float32)
for i, u in enumerate(usuarios):
    if u in media.index: U[i] = np.concatenate([media.loc[u].values, desv.loc[u].values])
os.makedirs('variantes_finales/cache', exist_ok=True)
np.save('variantes_finales/cache/emb_bge.npy', U)
log('fin', U.shape)

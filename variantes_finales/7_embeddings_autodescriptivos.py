"""Paso 7 (GPU recomendada): embeddings bge-base solo de los posts autodescriptivos ("I am", "I feel", "my personality"...),
hasta 1000 al azar por usuario; media y desviacion por usuario. Guarda cache/emb_self_bge.npy (1611 x 1536).
    python variantes_finales/7_embeddings_autodescriptivos.py
"""
import re, time, numpy as np, pandas as pd, torch
from transformers import AutoTokenizer, AutoModel
t0 = time.time()
def log(*a): print(f'[{time.time() - t0:6.0f}s]', *a, flush=True)
R_SELF = re.compile(r"\b(i am|i'm|im|i feel|i felt|i tend|i usually|i always|i never|my personality|introvert\w*|extrovert\w*|"
                    r"personality|anxiety|i hate|i love|i like|myself)\b", re.I)
train = pd.read_csv('authors_train.csv'); test = pd.read_csv('authors_test.csv')
usuarios = pd.concat([train.username, test.username]).reset_index(drop=True)
posts = pd.read_csv('posts_v2.csv', usecols=['username', 'body'])
posts = posts[posts.username.isin(set(usuarios))]; posts['body'] = posts['body'].fillna('').astype(str)
posts = posts[posts.body.str.contains(R_SELF)].reset_index(drop=True)
posts = posts.iloc[np.random.default_rng(0).permutation(len(posts))]
posts = posts[posts.groupby('username').cumcount() < 1000].reset_index(drop=True)
textos = posts.body.str.slice(0, 2000).tolist(); log('posts', len(textos))
M = 'BAAI/bge-base-en-v1.5'; tok = AutoTokenizer.from_pretrained(M); model = AutoModel.from_pretrained(M).cuda().half().eval()
orden = np.argsort([len(t) for t in textos]); E = np.zeros((len(textos), 768), np.float32); B = 256
with torch.inference_mode():
    for k, i in enumerate(range(0, len(orden), B)):
        idx = orden[i:i + B]
        enc = tok([textos[j] for j in idx], padding=True, truncation=True, max_length=256, return_tensors='pt').to('cuda')
        E[idx] = torch.nn.functional.normalize(model(**enc).last_hidden_state[:, 0].float(), dim=-1).cpu().numpy()
        if k % 500 == 0: log(i, '/', len(orden))
df = pd.DataFrame(E); df['u'] = posts.username.values; g = df.groupby('u')
U = pd.concat([g.mean(), g.std().fillna(0)], axis=1).reindex(usuarios).fillna(0).values
np.save('variantes_finales/cache/emb_self_bge.npy', U); log('fin')

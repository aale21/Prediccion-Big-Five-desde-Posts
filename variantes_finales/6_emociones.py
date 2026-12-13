"""Paso 6 (GPU recomendada): 28 emociones por post con el clasificador GoEmotions (SamLowe/roberta-base-go_emotions),
para hasta 500 posts al azar por usuario. Guarda cache/emo_posts.npz (logits por post) y cache/emo_user.npy
(media y desviacion por usuario de la probabilidad de cada emocion y de la fraccion de posts con probabilidad > 0.3).
    python variantes_finales/6_emociones.py
"""
import os, time, sys
import numpy as np, pandas as pd, torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification
MODELO = sys.argv[1] if len(sys.argv) > 1 else 'SamLowe/roberta-base-go_emotions'
SALIDA = sys.argv[2] if len(sys.argv) > 2 else 'variantes_finales/cache/emo_posts.npz'
MAX_POSTS, MAX_TOK = 500, 128
t0 = time.time()
def log(*a): print(f'[{time.time() - t0:6.0f}s]', *a, flush=True)
train = pd.read_csv('authors_train.csv'); test = pd.read_csv('authors_test.csv')
usuarios = set(train.username) | set(test.username)
posts = pd.read_csv('posts_v2.csv', usecols=['username', 'body'])
posts = posts[posts.username.isin(usuarios)]
posts['body'] = posts['body'].fillna('').astype(str)
posts = posts[posts['body'].str.strip() != ''].reset_index(drop=True)
posts = posts.iloc[np.random.default_rng(0).permutation(len(posts))]
posts = posts[posts.groupby('username').cumcount() < MAX_POSTS].reset_index(drop=True)
textos = posts['body'].str.slice(0, 1000).tolist(); log('posts', len(textos))
tok = AutoTokenizer.from_pretrained(MODELO)
model = AutoModelForSequenceClassification.from_pretrained(MODELO).cuda().half().eval()
orden = np.argsort([len(t) for t in textos]); B = 512
out = np.zeros((len(textos), model.config.num_labels), np.float16)
with torch.inference_mode():
    for k, i in enumerate(range(0, len(orden), B)):
        idx = orden[i:i + B]
        enc = tok([textos[j] for j in idx], padding=True, truncation=True, max_length=MAX_TOK, return_tensors='pt').to('cuda')
        out[idx] = model(**enc).logits.float().cpu().numpy()
        if k % 200 == 0: log(i, '/', len(orden))
np.savez(SALIDA, logits=out, username=posts.username.values, labels=np.array([model.config.id2label[i] for i in range(model.config.num_labels)]))
usuarios = pd.concat([train.username, test.username]).reset_index(drop=True)
pr = 1 / (1 + np.exp(-out.astype(np.float32)))
df = pd.DataFrame(np.hstack([pr, (pr > 0.3).astype(np.float32)])); df['u'] = posts.username.values
g = df.groupby('u')
A = pd.concat([g.mean(), g.std().fillna(0)], axis=1).reindex(usuarios).fillna(0).values
np.save('variantes_finales/cache/emo_user.npy', A)
log('fin')

"""Paso 8 (GPU recomendada): valoracion zero-shot de los Big Five por un LLM local servido con Ollama, a partir de una muestra
de posts de cada usuario (hasta 30 autodescriptivos y 15 mas, recortados). No usa ninguna etiqueta: es una feature mas.
Reanudable: guarda una linea JSON por usuario en cache/llm_<modelo>[_s<semilla>].jsonl.
Requiere Ollama en marcha y el modelo descargado (ollama pull qwen3:4b-instruct-2507-q4_K_M). ~1,5 h por pasada en una RTX 4060.
    python variantes_finales/8_llm.py [modelo] [semilla] [directo|tipi|emocional]
Modo tipi: en vez de pedir los rasgos, pide las 10 respuestas del cuestionario TIPI (1-7) y las puntua.
Modo emocional: quita los posts repetidos y, dentro de cada grupo, pone primero los que tienen palabras con carga emocional.
"""
import re, sys, json, time, urllib.request, numpy as np, pandas as pd
MODELO = sys.argv[1] if len(sys.argv) > 1 else 'qwen3:4b-instruct-2507-q4_K_M'
SEMILLA = int(sys.argv[2]) if len(sys.argv) > 2 else 0
MODO = sys.argv[3] if len(sys.argv) > 3 else 'directo'
# los modelos con razonamiento (qwen3 sin sufijo instruct, deepseek-r1) responden directamente, sin pensar antes
SIN_RAZONAR = {"think": False} if MODELO.startswith(('qwen3:', 'deepseek-r1')) and 'instruct' not in MODELO else {}
SAL = (f"variantes_finales/cache/llm_{re.sub(r'[^a-z0-9]+', '_', MODELO.lower())}" + (f'_s{SEMILLA}' if SEMILLA else '')
       + {'tipi': '_tipi', 'emocional': '_emo'}.get(MODO, '') + '.jsonl')
R_SELF = re.compile(r"\b(i am|i'm|im|i feel|i felt|i tend|i usually|i always|i never|my personality|introvert\w*|extrovert\w*|"
                    r"personality|anxiety|i hate|i love|i like|myself)\b", re.I)
train = pd.read_csv('authors_train.csv'); test = pd.read_csv('authors_test.csv')
usuarios = pd.concat([train.username, test.username]).reset_index(drop=True)
hechos = set()
try:
    for l in open(SAL, encoding='utf-8'): hechos.add(json.loads(l)['i'])
except FileNotFoundError: pass
posts = pd.read_csv('posts_v2.csv', usecols=['username', 'body'])
posts = posts[posts.username.isin(set(usuarios))]; posts['body'] = posts['body'].fillna('').astype(str)
posts = posts[posts.body.str.strip().str.len() > 30]
posts['self'] = posts.body.str.contains(R_SELF.pattern.replace('(', '(?:'), flags=re.I)
posts = posts.iloc[np.random.default_rng(SEMILLA).permutation(len(posts))]
if MODO == 'emocional':
    R_EMO = (r"\b(?:love|loved|hate|hated|happy|sad|angry|mad|afraid|scared|fear|worried|worry|anxious|anxiety|nervous|lonely|"
             r"depressed|upset|excited|glad|proud|ashamed|guilty|jealous|annoyed|furious|cry|cried|crying|hurt|grateful|thankful|"
             r"sorry|enjoy|fun|awesome|amazing|terrible|awful|miserable|stressed|stress|bored|calm|relaxed|embarrassed)\b")
    posts = posts.drop_duplicates(['username', 'body'])
    posts['emo'] = posts.body.str.contains(R_EMO, flags=re.I)
    posts = posts.sort_values('emo', ascending=False, kind='stable')   # dentro del orden aleatorio, primero los emocionales
grupos = {u: g for u, g in posts.groupby('username')}
SCHEMA = {"type": "object", "properties": {k: {"type": "integer"} for k in
          ["openness", "conscientiousness", "extraversion", "agreeableness", "neuroticism"]},
          "required": ["openness", "conscientiousness", "extraversion", "agreeableness", "neuroticism"]}
def muestra(g, n_self=30, n_otros=15, lim=350, total=9000):
    s = pd.concat([g[g.self].head(n_self), g[~g.self].head(n_otros)])
    out, n = [], 0
    for b in s.body:
        b = re.sub(r'\s+', ' ', b)[:lim]; n += len(b)
        if n > total: break
        out.append('- ' + b)
    return '\n'.join(out)
def pide(texto):
    msg = ("Below are comments written by one Reddit user. Based only on how they write and what they say about themselves, "
           "estimate this person's Big Five personality traits as percentiles from 0 to 100 (50 = average person). "
           "Use the full range when the evidence is strong. Reply only with JSON with integer keys openness, conscientiousness, extraversion, agreeableness, neuroticism.\n\nComments:\n" + texto)
    body = json.dumps({"model": MODELO, "messages": [{"role": "user", "content": msg}], "stream": False, "format": "json",
                       "options": {"temperature": 0, "num_ctx": 6144}, "keep_alive": "30m", **SIN_RAZONAR}).encode()
    r = urllib.request.urlopen(urllib.request.Request('http://localhost:11434/api/chat', body, {'Content-Type': 'application/json'}), timeout=300)
    d = json.loads(json.loads(r.read())['message']['content'])
    return {k: int(d[k]) for k in SCHEMA['required']}
TIPI = ["Extraverted, enthusiastic", "Critical, quarrelsome", "Dependable, self-disciplined", "Anxious, easily upset",
        "Open to new experiences, complex", "Reserved, quiet", "Sympathetic, warm", "Disorganized, careless",
        "Calm, emotionally stable", "Conventional, uncreative"]
def pide_tipi(texto):
    items = '\n'.join(f'item{k + 1}: "I see myself as: {s}"' for k, s in enumerate(TIPI))
    msg = ("Below are comments written by one Reddit user. Imagine this person filling in the Ten-Item Personality Inventory honestly. "
           "Based only on the comments, give the answer they would most likely choose for each item, from 1 (disagree strongly) to "
           "7 (agree strongly).\n" + items + "\nReply only with JSON with integer keys item1 ... item10.\n\nComments:\n" + texto)
    body = json.dumps({"model": MODELO, "messages": [{"role": "user", "content": msg}], "stream": False, "format": "json",
                       "options": {"temperature": 0, "num_ctx": 6144}, "keep_alive": "30m", **SIN_RAZONAR}).encode()
    r = urllib.request.urlopen(urllib.request.Request('http://localhost:11434/api/chat', body, {'Content-Type': 'application/json'}), timeout=300)
    d = json.loads(json.loads(r.read())['message']['content']); v = {k: float(d[f'item{k}']) for k in range(1, 11)}
    par = lambda a, b: round(((v[a] + 8 - v[b]) / 2 - 1) / 6 * 100, 1)   # b invertido; escala 0-100
    return dict(extraversion=par(1, 6), agreeableness=par(7, 2), conscientiousness=par(3, 8), neuroticism=par(4, 9), openness=par(5, 10))
if MODO == 'tipi': pide = pide_tipi
t0 = time.time(); k = 0
with open(SAL, 'a', encoding='utf-8') as f:
    for i, u in enumerate(usuarios):
        if i in hechos or u not in grupos: continue
        try: res = pide(muestra(grupos[u]))
        except Exception as e: print('error', i, e, flush=True); continue
        f.write(json.dumps({'i': i, **res}) + '\n'); f.flush(); k += 1
        if k % 50 == 0: print(f'{k} usuarios, {time.time() - t0:.0f}s', flush=True)
print('fin', flush=True)

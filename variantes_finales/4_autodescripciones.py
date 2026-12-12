"""Paso 4: autodescripciones en primera persona, sobre todo de salud mental (para neuroticismo, el rasgo que el
MBTI no cubre). Cuenta, por usuario, cuántos posts contienen cada patrón. Guarda cache/autodesc.npz.
    python variantes_finales/4_autodescripciones.py
"""
import time
import numpy as np, pandas as pd

I_AM = r"\bi(?:'m| am)(?: so| very| really| pretty| quite| extremely| a bit| kinda| super)?"
PATRONES = {
    # salud mental / inestabilidad emocional
    'ansiedad': r"\bmy (?:social )?anxiety\b|\bi (?:have|had|get|suffer from) (?:social |severe |bad |crippling |generalized )?anxiety\b" + "|" + I_AM + r" anxious\b|\bmy panic attacks?\b|\bi (?:get|have|had) panic attacks\b",
    'depresion': r"\bmy depression\b|\bi (?:have|had|suffer from|struggle with) (?:severe |major |clinical )?depression\b" + "|" + I_AM + r" (?:clinically )?depressed\b|\bi was depressed\b",
    'diagnostico': r"\bi (?:was|got|have been|'ve been|am) diagnosed\b|\bmy diagnosis\b",
    'terapia': r"\bmy (?:therapist|psychiatrist|psychologist|counsel+or|meds|medication|antidepressants?)\b|\bi(?:'m| am) (?:in|on) (?:therapy|meds|medication|antidepressants|ssris?)\b",
    'trastorno': r"\bi have (?:adhd|add|ocd|bpd|ptsd|bipolar|autism|asperger'?s|an eating disorder|gad|social anxiety)\b|\bi(?:'m| am) (?:bipolar|autistic|on the spectrum)\b",
    'emocion_neg': I_AM + r" (?:stressed|overwhelmed|insecure|lonely|sad|scared|nervous|worried|miserable|unhappy|moody|sensitive|emotional)\b",
    'emocion_pos': I_AM + r" (?:calm|relaxed|chill|happy|confident|content|laid back|easygoing|stable)\b",
    # otros rasgos
    'extro_si': I_AM + r" (?:outgoing|social|talkative|loud|extroverted|extraverted|a people person)\b",
    'extro_no': I_AM + r" (?:shy|quiet|reserved|introverted|antisocial|awkward|socially awkward)\b",
    'resp_si': I_AM + r" (?:organized|organised|disciplined|punctual|responsible|productive|hardworking|a perfectionist|neat)\b",
    'resp_no': I_AM + r" (?:lazy|messy|disorganized|disorganised|a procrastinator|unorganized|forgetful|impulsive)\b|\bi procrastinate\b",
    'amab_si': I_AM + r" (?:nice|kind|empathetic|caring|compassionate|friendly|polite|a nice person|too nice)\b",
    'amab_no': I_AM + r" (?:rude|mean|blunt|arrogant|cold|selfish|an asshole|a jerk|cynical)\b",
    'apert_si': I_AM + r" (?:curious|creative|open minded|open-minded|artistic|imaginative|weird)\b",
    'apert_no': I_AM + r" (?:traditional|conventional|conservative|practical|down to earth|boring)\b",
}

t0 = time.time()
train = pd.read_csv('authors_train.csv'); test = pd.read_csv('authors_test.csv')
usuarios = pd.concat([train.username, test.username]).reset_index(drop=True)
partes = []
for ch in pd.read_csv('posts_v2.csv', usecols=['username', 'body'], chunksize=400_000):
    low = ch['body'].fillna('').astype(str).str.lower()
    cuenta = pd.DataFrame({k: low.str.contains(p, regex=True) for k, p in PATRONES.items()})
    cuenta['n_posts'] = 1
    cuenta['username'] = ch['username'].values
    partes.append(cuenta.groupby('username').sum())
    print(f'[{time.time() - t0:5.0f}s] {sum(len(p) for p in partes)} filas', flush=True)
tot = pd.concat(partes).groupby(level=0).sum().reindex(usuarios).fillna(0)
np.savez('variantes_finales/cache/autodesc.npz', C=tot[list(PATRONES)].values, n=tot['n_posts'].values, nombres=np.array(list(PATRONES)))

# Resumen: cobertura y correlación (usuarios de train que lo dicen al menos una vez)
RASGOS = ['agreeableness', 'openness', 'conscientiousness', 'extraversion', 'neuroticism']
Ct = tot.iloc[:len(train)]
filas = {}
for k in PATRONES:
    dice = (Ct[k].values > 0).astype(float)
    filas[k] = [dice.mean()] + [pd.Series(dice).corr(train[r]) for r in RASGOS]
print(pd.DataFrame(filas, index=['cobertura'] + RASGOS).T.round(3).to_string())
print(f'fin {time.time() - t0:.0f}s')

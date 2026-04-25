# -*- coding: utf-8 -*-
import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression
import os, json

os.makedirs('analysis_outputs', exist_ok=True)

# Cargar matrix (usa el archivo que generas con build_massive_dataset.py)
df = pd.read_csv('all_organisms_aa_frequency.csv')
pivot = df.pivot_table(index='organism', columns='aa', values='freq').fillna(0)

# X: compositional matrix (org x 20)
X = pivot.values

# Predictor 1: dominio (dummy)
# detecta dominios desde archivo 'organism' si los tienes; si no, usa heurística similar
def infer_domain(name):
    n = name.lower()
    if any(x in n for x in ['homo','mus','danio','drosophila','caenor','arabidopsis','oryza','zea','saccharomyces','rat','mouse','human']):
        return 'Eukarya'
    elif any(x in n for x in ['methano','pyro','sulfolobus','nano','thermococcus','halobacterium','halo','archae']):
        return 'Archaea'
    else:
        return 'Bacteria'

orgs = pivot.index.tolist()
domains = [infer_domain(x) for x in orgs]
D = pd.get_dummies(domains, drop_first=False).values  # columns: Bacteria, Archaea, Eukarya

# Predictor 2: GC proxy (sum G,A,P)
gc_proxy = pivot[['G','A','P']].sum(axis=1).values.reshape(-1,1)

# Fit models
def R2(Y, X):
    model = LinearRegression().fit(X, Y)
    return model.score(X, Y)

r2_domain = R2(X, D)
r2_gc = R2(X, gc_proxy)
r2_both = R2(X, np.hstack([D, gc_proxy]))
shared = r2_domain + r2_gc - r2_both

out = {
    'R2_domain': float(r2_domain),
    'R2_gc': float(r2_gc),
    'R2_both': float(r2_both),
    'shared_variance': float(shared)
}

with open('analysis_outputs/rda_results.json','w') as f:
    json.dump(out, f, indent=2)

print('OK -> analysis_outputs/rda_results.json')
print(out)

# -*- coding: utf-8 -*-
import pandas as pd
import numpy as np
from sklearn.metrics import pairwise_distances
from sklearn.manifold import MDS
import matplotlib.pyplot as plt
import os, json

# Archivo corregido: usar la ruta correcta (carpeta superior)
DATA_PATH = '../analysis_outputs/expanded_dataset.csv'

if not os.path.exists(DATA_PATH):
    raise SystemExit(f'ERROR: no encontrado {DATA_PATH}. Asegúrate de haber ejecutado build_massive_dataset.py')

df = pd.read_csv(DATA_PATH)
print('Columnas detectadas:', list(df.columns))

# Detectar columnas relevantes
col_sample = None
for c in df.columns:
    low = c.lower()
    if 'source' in low or 'organism' in low or 'file' in low or 'sample' in low:
        col_sample = c
        break
if col_sample is None:
    raise SystemExit('No se pudo detectar la columna de organismo/source_file en el CSV.')

col_aa = None
for c in df.columns:
    if c.lower() in ['aa', 'amino_acid', 'aminoacid']:
        col_aa = c
        break
if col_aa is None:
    # intentar detectar por longitud 1 columna con AAs
    for c in df.columns:
        if df[c].dropna().astype(str).str.len().le(1).all():
            col_aa = c
            break
if col_aa is None:
    raise SystemExit('No se pudo detectar la columna de aminoácido (aa).')

col_freq = None
for c in df.columns:
    if 'freq' in c.lower() or 'frequency' in c.lower():
        col_freq = c
        break
if col_freq is None:
    # intentar detectar columna numérica con valores en (0,1)
    for c in df.columns:
        if pd.api.types.is_numeric_dtype(df[c]):
            vals = df[c].dropna()
            if ((vals >= 0).all() and (vals <= 1).all()):
                col_freq = c
                break
if col_freq is None:
    raise SystemExit('No se pudo detectar la columna de frecuencia (freq).')

print(f'Usando columnas -> sample: {col_sample}, aa: {col_aa}, freq: {col_freq}')

# Pivot: organisms x aminoacids
pivot = df.pivot_table(index=col_sample, columns=col_aa, values=col_freq, aggfunc='mean').fillna(0.0)
# Añadir pseudocuenta mínima para evitar ceros en log
pivot = pivot + 1e-9
# Asegurar filas sumen 1 (composiciones)
pivot = pivot.div(pivot.sum(axis=1), axis=0)

# CLR transform (fila por fila)
def clr_transform(mat):
    # mat: numpy 2D (rows organisms, cols AA)
    with np.errstate(divide='ignore'):
        log_mat = np.log(mat)
    gm = np.exp(np.mean(log_mat, axis=1))
    return (log_mat.T - np.log(gm)).T

clr = clr_transform(pivot.values)

# Distancia Aitchison (euclidiana en CLR)
D = pairwise_distances(clr, metric='euclidean')

# PERMANOVA simplificado (permutaciones sobre labels de grupo)
# Aquí agrupamos por dominio si hay metadata, si no agrupamos por organism (cada uno su grupo)
# Para test global de si hay estructura entre organismos, usamos un ANOVA sobre distancias:
groups = pivot.index.astype(str).tolist()

def permanova_dist(D, groups, n_perm=999):
    groups = np.array(groups)
    unique = np.unique(groups)
    n = D.shape[0]
    # compute observed SS between (using distances-to-centroids in CLR space)
    coords = MDS(n_components=3, dissimilarity='precomputed', random_state=0).fit_transform(D)
    overall = coords.mean(axis=0)
    ss_total = ((coords - overall)**2).sum()
    ss_between = 0.0
    for g in unique:
        idx = np.where(groups == g)[0]
        if len(idx) == 0: continue
        gm = coords[idx].mean(axis=0)
        ss_between += len(idx) * ((gm - overall)**2).sum()
    ss_within = ss_total - ss_between
    df_between = max(1, len(unique)-1)
    df_within = max(1, n - len(unique))
    ms_between = ss_between / df_between
    ms_within = ss_within / df_within
    F = ms_between / (ms_within + 1e-12)
    # permutations: shuffle group labels
    permFs = []
    rng = np.random.RandomState(42)
    for i in range(n_perm):
        perm = rng.permutation(groups)
        ss_b_p = 0.0
        for g in np.unique(perm):
            idx = np.where(perm == g)[0]
            if len(idx) == 0: continue
            gm = coords[idx].mean(axis=0)
            ss_b_p += len(idx) * ((gm - overall)**2).sum()
        msb_p = ss_b_p / df_between
        msw_p = (ss_total - ss_b_p) / df_within if df_within>0 else 1e-12
        permFs.append(msb_p / (msw_p + 1e-12))
    permFs = np.array(permFs)
    pval = (np.sum(permFs >= F) + 1) / (len(permFs) + 1)
    return float(F), float(pval), float(ss_between), float(ss_within)

F, pval, ss_between, ss_within = permanova_dist(D, np.array(groups), n_perm=999)

# Save outputs
os.makedirs('../analysis_outputs', exist_ok=True)
out = {
    'F': F,
    'p_value': pval,
    'ss_between': ss_between,
    'ss_within': ss_within,
    'n_groups': len(groups)
}
with open('../analysis_outputs/permanova_aitchison_results.json', 'w', encoding='utf8') as f:
    json.dump(out, f, indent=2)

# MDS plot - save
mds = MDS(n_components=2, dissimilarity='precomputed', random_state=0)
coords2 = mds.fit_transform(D)
import matplotlib.pyplot as plt
plt.figure(figsize=(6,5))
plt.scatter(coords2[:,0], coords2[:,1])
for i, name in enumerate(pivot.index):
    plt.text(coords2[i,0], coords2[i,1], str(name), fontsize=7)
plt.title('MDS (Aitchison distance)')
plt.tight_layout()
plt.savefig('../analysis_outputs/mds_aitchison.png', dpi=300)

print('OK -> analysis_outputs/permanova_aitchison_results.json and mds_aitchison.png')
print(f'F = {F}')
print(f'p = {pval}')

# -*- coding: utf-8 -*-
import pandas as pd
import numpy as np
from scipy.spatial.distance import pdist, squareform
import json

# =========================
# CARGA DATOS
# =========================
df = pd.read_csv("../analysis_outputs/expanded_dataset.csv")

# Detectar columnas automáticamente
print("Columnas detectadas:", df.columns.tolist())

sample_col = "organism"
aa_col = "aa"
freq_col = "freq"

# Pivot (matriz composicional)
pivot = df.pivot_table(index=sample_col, columns=aa_col, values=freq_col, aggfunc="mean").fillna(0)

# Evitar ceros
pivot = pivot + 1e-9

# CLR transform
log_p = np.log(pivot)
clr = log_p.sub(log_p.mean(axis=1), axis=0)

# Distancias Aitchison
D = squareform(pdist(clr.values, metric='euclidean'))

# =========================
# PERMDISP
# =========================
groups = pivot.index

# Centro global
centroid = clr.mean(axis=0).values

# Distancias al centro
distances = np.sqrt(((clr.values - centroid) ** 2).sum(axis=1))

# ANOVA simple entre grupos (dominio aproximado)
labels = []
for g in groups:
    if "bacter" in g.lower():
        labels.append("Bacteria")
    elif "archaea" in g.lower():
        labels.append("Archaea")
    elif "homo" in g.lower() or "mus" in g.lower() or "drosophila" in g.lower():
        labels.append("Eukarya")
    else:
        labels.append("Other")

labels = np.array(labels)

# medias por grupo
group_means = {k: distances[labels == k].mean() for k in np.unique(labels)}

# F simple (varianza entre / dentro)
overall_mean = distances.mean()
ss_between = sum(len(distances[labels == k]) * (group_means[k] - overall_mean) ** 2 for k in group_means)
ss_within = sum(((distances[labels == k] - group_means[k]) ** 2).sum() for k in group_means)

F = ss_between / ss_within

# Permutaciones
n_perm = 999
perm_F = []

for _ in range(n_perm):
    perm_labels = np.random.permutation(labels)
    perm_means = {k: distances[perm_labels == k].mean() for k in np.unique(perm_labels)}
    ss_b = sum(len(distances[perm_labels == k]) * (perm_means[k] - overall_mean) ** 2 for k in perm_means)
    ss_w = sum(((distances[perm_labels == k] - perm_means[k]) ** 2).sum() for k in perm_means)
    perm_F.append(ss_b / ss_w)

perm_F = np.array(perm_F)
p_value = (perm_F >= F).mean()

# Guardar
out = {
    "group_means": group_means,
    "F": float(F),
    "perm_p": float(p_value)
}

import os
os.makedirs("../analysis_outputs", exist_ok=True)

with open("../analysis_outputs/permdisp_results.json", "w") as f:
    json.dump(out, f, indent=4)

print("OK -> analysis_outputs/permdisp_results.json")
print("F =", F)
print("perm_p =", p_value)

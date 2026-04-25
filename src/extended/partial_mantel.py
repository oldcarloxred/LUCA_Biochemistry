# -*- coding: utf-8 -*-
import pandas as pd
import numpy as np
from scipy.spatial.distance import pdist, squareform
import json
import os
from sklearn.preprocessing import LabelEncoder

os.makedirs("analysis_outputs", exist_ok=True)

# =========================
# CARGAR DATOS REALES
# =========================
df = pd.read_csv("../analysis_outputs/expanded_dataset.csv")

# Matriz de frecuencias medias por organismo (pivot)
pivot = df.pivot_table(index="organism", columns="aa", values="freq", aggfunc="mean").fillna(0)

# =========================
# TRANSFORMACIÓN CLR
# =========================
def clr(X):
    X = X + 1e-9          # evitar ceros
    logX = np.log(X)
    return logX - logX.mean(axis=1, keepdims=True)

X = clr(pivot.values)

# Distancia composicional (Euclidiana entre organismos en espacio CLR)
dist_comp = squareform(pdist(X, metric="euclidean"))

# =========================
# PROXY DE GC
# =========================
gc = pivot[["G","A","P"]].sum(axis=1).values.reshape(-1,1)
dist_gc = squareform(pdist(gc, metric="euclidean"))

# =========================
# DOMINIO (según función usada anteriormente)
# =========================
def domain_of(n):
    n = n.lower()
    if any(x in n for x in ['homo','mus','danio','drosophila','caenor','arabidopsis','oryza','zea','saccharomyces']):
        return 'Eukarya'
    elif any(x in n for x in ['methano','pyro','sulfolobus','nano','thermococcus','halobacterium']):
        return 'Archaea'
    else:
        return 'Bacteria'

organisms = pivot.index.tolist()
labels = [domain_of(org) for org in organisms]

le = LabelEncoder()
domain = le.fit_transform(labels).reshape(-1,1)   # 0,1,2

# Distancia de dominio (0 si mismo dominio, 1 si diferente)
# Usamos una matriz binaria: distancia 0 si mismo dominio, 1 si distinto
# Es más apropiado para una variable categórica.
from sklearn.metrics import pairwise_distances
dist_domain = pairwise_distances(domain, metric="euclidean")  # 0 o sqrt(2) etc, pero mejor usar:
# Distancia simple: 0 si mismo dominio, 1 si diferente
n = len(domain)
dist_domain = np.zeros((n,n))
for i in range(n):
    for j in range(n):
        dist_domain[i,j] = 0 if domain[i]==domain[j] else 1

# =========================
# MANTEL PARCIAL (controlando por GC)
# =========================
def mantel_partial(A, B, C):
    """Correlación parcial de Mantel: correlación entre A y B eliminando el efecto de C."""
    # Extraer triangular superior (sin diagonal)
    tri = np.triu_indices_from(A, k=1)
    a = A[tri]
    b = B[tri]
    c = C[tri]

    # Regresar a y b sobre c (residuos)
    from scipy import stats
    # Ajuste lineal: a ~ c
    slope_a, intercept_a, _, _, _ = stats.linregress(c, a)
    a_res = a - (slope_a * c + intercept_a)
    # Ajuste lineal: b ~ c
    slope_b, intercept_b, _, _, _ = stats.linregress(c, b)
    b_res = b - (slope_b * c + intercept_b)

    # Correlación de Pearson entre residuos
    r, p = stats.pearsonr(a_res, b_res)
    return r, p

r_partial, p_partial = mantel_partial(dist_comp, dist_domain, dist_gc)

# =========================
# GUARDAR RESULTADOS
# =========================
result = {
    "partial_mantel_r": r_partial,
    "partial_mantel_p": p_partial,
    "note": "Correlación entre distancia composicional y diferencia de dominio, controlando por distancia en GC"
}
with open("analysis_outputs/partial_mantel_gc.json", "w") as f:
    json.dump(result, f, indent=2)

print("OK -> analysis_outputs/partial_mantel_gc.json")
print(f"r = {r_partial:.4f}, p = {p_partial:.4f}")

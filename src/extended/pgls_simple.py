# -*- coding: utf-8 -*-
import pandas as pd
import numpy as np
import statsmodels.api as sm
import json
import os

os.makedirs("analysis_outputs", exist_ok=True)

# =========================
# CARGAR DATOS REALES
# =========================
df = pd.read_csv("../analysis_outputs/expanded_dataset.csv")

# Matriz de frecuencias medias por organismo
pivot = df.pivot_table(index="organism", columns="aa", values="freq", aggfunc="mean").fillna(0)

# =========================
# ASIGNAR DOMINIO (misma función usada antes)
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

# Codificación numérica (0,1,2) como en el script original
domain_map = {"Bacteria": 0, "Archaea": 1, "Eukarya": 2}
domain_num = np.array([domain_map[x] for x in labels])

# =========================
# REGRESIÓN LINEAL SIMPLE PARA CADDA AMINOÁCIDO
# =========================
results = {}

for aa in pivot.columns:
    y = pivot[aa].values
    X = sm.add_constant(domain_num)   # modelo: frecuencia ~ dominio

    model = sm.OLS(y, X).fit()

    results[aa] = {
        "coef_domain": float(model.params[1]),   # pendiente asociada al dominio numérico
        "p_value": float(model.pvalues[1]),
        "r_squared": float(model.rsquared)
    }

# =========================
# GUARDAR RESULTADOS
# =========================
with open("analysis_outputs/pgls_results.json", "w") as f:
    json.dump(results, f, indent=2)

print("OK -> analysis_outputs/pgls_results.json")

# Mostrar un resumen de los aminoácidos más significativos
df_res = pd.DataFrame(results).T.sort_values("p_value")
print("\nTop 5 aminoácidos con menor p-valor:")
print(df_res.head(5).to_string())

# -*- coding: utf-8 -*-
import pandas as pd
import numpy as np
from scipy.stats import spearmanr
import os
import json
import matplotlib.pyplot as plt

os.makedirs("analysis_outputs", exist_ok=True)

# =========================
# CARGAR DATOS
# =========================
df = pd.read_csv("../analysis_outputs/expanded_dataset.csv")

# Matriz de frecuencias medias por organismo
pivot = df.pivot_table(index="organism", columns="aa", values="freq", aggfunc="mean").fillna(0)

# =========================
# PROXY DE GC (aminoácidos de codones GC-rich)
# =========================
gc_aas = ["G", "A", "P"]
pivot["gc_proxy"] = pivot[gc_aas].sum(axis=1)

# =========================
# CORRELACIONES CON GC PROXY (Spearman)
# =========================
results = {}
aa_list = [aa for aa in pivot.columns if aa not in ["gc_proxy"]]

for aa in aa_list:
    rho_gc, p_gc = spearmanr(pivot[aa], pivot["gc_proxy"])
    results[aa] = {
        "rho_gc": float(rho_gc),
        "p_gc": float(p_gc)
    }

# Guardar JSON
with open("analysis_outputs/gc_correlations.json", "w") as f:
    json.dump(results, f, indent=2)

# =========================
# GRÁFICO DE BARRAS (correlaciones ordenadas)
# =========================
df_res = pd.DataFrame(results).T.sort_values("rho_gc", ascending=False)

plt.figure(figsize=(10, 6))
colors = ['red' if x < 0 else 'blue' for x in df_res['rho_gc']]
plt.bar(df_res.index, df_res['rho_gc'], color=colors)
plt.axhline(0, color='black', linewidth=0.8)
plt.xlabel('Aminoácido')
plt.ylabel('Correlación de Spearman con proxy GC')
plt.title('Correlación entre frecuencia de aminoácidos y contenido GC (proxy)')
plt.tight_layout()
plt.savefig('analysis_outputs/gc_correlations_barplot.png', dpi=300)
plt.close()

print("OK -> analysis_outputs/gc_correlations.json and gc_correlations_barplot.png")

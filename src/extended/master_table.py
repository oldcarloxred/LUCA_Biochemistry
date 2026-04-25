import pandas as pd
import json
import os

os.makedirs("analysis_outputs", exist_ok=True)

# =========================
# CARGAR ARCHIVOS
# =========================
effect = pd.read_csv("analysis_outputs/effect_sizes_per_AA.csv")
pgls = json.load(open("analysis_outputs/pgls_results.json"))
gc = json.load(open("analysis_outputs/gc_correlations.json"))

# Convertir PGLS a DataFrame
pgls_df = pd.DataFrame(pgls).T.reset_index().rename(columns={"index":"aa"})

# Convertir correlaciones GC a DataFrame
gc_df = pd.DataFrame(gc).T.reset_index().rename(columns={"index":"aa"})

# Cargar loadings del PCA desde el CSV
loadings = pd.read_csv("analysis_outputs/pca_clr_loadings.csv")
# Renombrar primera columna a 'aa' (asumiendo que contiene los aminoácidos)
loadings = loadings.rename(columns={loadings.columns[0]: 'aa'})
pc = loadings[['aa', 'PC1', 'PC2']].copy()
pc = pc.rename(columns={'PC1': 'pc1_loading', 'PC2': 'pc2_loading'})

# =========================
# COMBINAR
# =========================
df = effect.merge(gc_df, on="aa", how="left")
df = df.merge(pgls_df, on="aa", how="left")
df = df.merge(pc, on="aa", how="left")

# =========================
# GUARDAR
# =========================
df.to_csv("analysis_outputs/master_table.csv", index=False)

print("OK -> analysis_outputs/master_table.csv")
print(df.head())

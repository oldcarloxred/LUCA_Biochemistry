# -*- coding: utf-8 -*-
import pandas as pd
import numpy as np
from sklearn.utils import resample
import statsmodels.api as sm
import json
import os

# ======= ARCHIVOS (usar los que ya generaste) =======
REAL_LONG = "../analysis_outputs/real_long.csv"
AMINO    = "../analysis_inputs/amino_stats.csv"

for p in [REAL_LONG, AMINO]:
    if not os.path.exists(p):
        raise SystemExit(f"ERROR: falta el archivo {p}. Ejecuta make_real_long.py antes.")

# CARGAR Y MERGE (fila = aminoacido x proteoma)
df = pd.read_csv(REAL_LONG)
am = pd.read_csv(AMINO)
df = df.merge(am, on="aa", how="left")
df["dGf_abs"] = df["dGf"].abs()

# PREDICTORS Y OBJETIVO
preds = ["dGf_abs", "biosyn_cost", "codon_deg"]
y_col = "freq"

# ESTANDARIZAR (para coeficientes comparables)
for c in preds:
    mu = df[c].mean()
    sd = df[c].std(ddof=0) if df[c].std(ddof=0) != 0 else 1.0
    df[c + "_s"] = (df[c] - mu) / sd

# Preparar X,y base
X_cols = [c + "_s" for c in preds]
X_base = sm.add_constant(df[X_cols])
y_base = df[y_col].values

# BOOTSTRAP
N = 500
coefs = []
rng = np.random.RandomState(42)

for i in range(N):
    # remuestreo con reemplazo
    idx = rng.choice(len(df), size=len(df), replace=True)
    sample = df.iloc[idx]

    Xs = sm.add_constant(sample[X_cols])
    ys = sample[y_col].values

    try:
        model = sm.OLS(ys, Xs).fit()
        params = model.params.to_dict()
    except Exception:
        # en caso de fallo, guardar NaNs para mantener longitud
        params = {k: float("nan") for k in ["const"] + X_cols}
    coefs.append(params)

coefs_df = pd.DataFrame(coefs)

# RESUMEN
mean_series = coefs_df.mean()
std_series = coefs_df.std()

print("\n=== MEDIA DE COEFICIENTES ===")
print(mean_series.to_string())

print("\n=== DESVIACIÓN ESTÁNDAR ===")
print(std_series.to_string())

# GUARDAR JSON resumido
out = {
    "coef_names": mean_series.index.tolist(),
    "mean": mean_series.fillna(np.nan).tolist(),
    "std": std_series.fillna(np.nan).tolist(),
    "n_bootstrap": int(N),
    "n_obs": int(len(df)),
    "n_proteomes": int(df["source_file"].nunique()) if "source_file" in df.columns else None
}
os.makedirs("../analysis_outputs", exist_ok=True)
with open("../analysis_outputs/bootstrap_coeffs_summary.json", "w", encoding="utf8") as f:
    json.dump(out, f, indent=2)

print(f"\nGuardado: ../analysis_outputs/bootstrap_coeffs_summary.json (N={N})")

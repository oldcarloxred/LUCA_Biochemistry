import pandas as pd
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.model_selection import LeaveOneOut
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import r2_score, mean_absolute_error
import statsmodels.formula.api as smf
import json
import os
import sys

os.makedirs("analysis_outputs", exist_ok=True)

# Cargar datos
amino = pd.read_csv("analysis_inputs/amino_stats.csv")   # aa,freq_luca,dGf,mw,biosyn_cost,codon_deg
freqs = pd.read_csv("analysis_outputs/real_freqs.csv")  # A,R,...,V,organism

# Convertir a formato largo: aa, freq, organism
id_vars = ["organism"]
value_vars = [c for c in freqs.columns if c not in id_vars]
df_long = freqs.melt(id_vars=id_vars, value_vars=value_vars, var_name="aa", value_name="freq")

# Normalizar aa name (por si vienen en mayúscula/minus)
df_long["aa"] = df_long["aa"].str.strip()

# Merge con dGf y demás
df = pd.merge(df_long, amino, how="left", on="aa")
if df['dGf'].isnull().any():
    missing = df[df['dGf'].isnull()]["aa"].unique().tolist()
    print(f"ERROR: faltan datos de dGf para estos aa: {missing}")
    sys.exit(1)

# Feature engineering
df["dGf_abs"] = df["dGf"].abs()
predictors = ["dGf_abs", "mw", "biosyn_cost", "codon_deg"]

# Prepare X (incluye dummies de proteoma para controlar efectos fijos de proteoma)
X_base = df[predictors].copy()
organism_dummies = pd.get_dummies(df["organism"], prefix="org", drop_first=True)
X = pd.concat([X_base.reset_index(drop=True), organism_dummies.reset_index(drop=True)], axis=1)
y = df["freq"].values

# Standardize predictors
scaler = StandardScaler().fit(X)
Xs = scaler.transform(X)

# LOOCV + Ridge
loo = LeaveOneOut()
preds = np.zeros_like(y)

for train_idx, test_idx in loo.split(Xs):
    model = Ridge(alpha=1.0)
    model.fit(Xs[train_idx], y[train_idx])
    preds[test_idx] = model.predict(Xs[test_idx])

r2 = r2_score(y, preds)
mae = mean_absolute_error(y, preds)

# Permutation test (Nperm = 2000)
Nperm = 2000
rng = np.random.RandomState(42)
null_r2 = []
for i in range(Nperm):
    y_perm = rng.permutation(y)
    preds_p = np.zeros_like(y)
    for train_idx, test_idx in loo.split(Xs):
        model = Ridge(alpha=1.0)
        model.fit(Xs[train_idx], y_perm[train_idx])
        preds_p[test_idx] = model.predict(Xs[test_idx])
    null_r2.append(r2_score(y_perm, preds_p))

p_perm = float(np.mean([1 if r >= r2 else 0 for r in null_r2]))

# Mixed effects model: freq ~ dGf_abs + mw + biosyn_cost + codon_deg  (random intercept por proteoma)
df_mixed = df.copy()
# statsmodels formula: usar nombres de columnas válidos
# Quitamos dummies, mixedlm manejará grupos
formula = "freq ~ dGf_abs + mw + biosyn_cost + codon_deg"
try:
    md = smf.mixedlm(formula, df_mixed, groups=df_mixed["organism"])
    mdf = md.fit(reml=False)
    mixed_summary = mdf.summary().as_text()
    mixed_params = {k: float(v) for k,v in mdf.params.items()}
except Exception as e:
    mixed_summary = f"ERROR en MixedLM: {e}"
    mixed_params = {}

# Guardar resultados y tablas
out = {
    "n_obs": int(len(df)),
    "n_proteomes": int(df["organism"].nunique()),
    "r2_loocv": float(r2),
    "mae": float(mae),
    "perm_p": float(p_perm),
    "null_mean": float(np.mean(null_r2)),
    "null_std": float(np.std(null_r2)),
    "ridge_feature_names": X.columns.tolist(),
    "mixed_params": mixed_params
}

with open("analysis_outputs/real_analysis_results.json", "w") as f:
    json.dump(out, f, indent=2)

with open("analysis_outputs/mixedlm_summary.txt", "w", encoding="utf8") as f:
    f.write(mixed_summary)

df.to_csv("analysis_outputs/real_long.csv", index=False)

# Guardar también la distribución nula resumen
with open("analysis_outputs/null_r2_samples.json", "w") as f:
    json.dump({"null_r2": [float(x) for x in null_r2]}, f)

print("OK → analysis_outputs/real_analysis_results.json")
print("OK → analysis_outputs/mixedlm_summary.txt")
print("OK → analysis_outputs/real_long.csv")

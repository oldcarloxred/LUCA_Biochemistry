import pandas as pd
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.model_selection import LeaveOneOut
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import r2_score, mean_absolute_error
import json
import os

os.makedirs("analysis_outputs", exist_ok=True)

df = pd.read_csv("analysis_inputs/amino_stats.csv")

X = df[["dGf"]].abs().values.reshape(-1,1)
y = df["freq_luca"].values

# Escalado
scaler = StandardScaler()
Xs = scaler.fit_transform(X)

# LOOCV
loo = LeaveOneOut()
preds = np.zeros_like(y)

for train_idx, test_idx in loo.split(Xs):
    model = Ridge(alpha=1.0)
    model.fit(Xs[train_idx], y[train_idx])
    preds[test_idx] = model.predict(Xs[test_idx])

# Métricas reales
r2 = r2_score(y, preds)
mae = mean_absolute_error(y, preds)

# Permutation test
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

# p-valor empírico
p_perm = float(np.mean([1 if r >= r2 else 0 for r in null_r2]))

# Guardar
res = {
    "r2_loocv": float(r2),
    "mae": float(mae),
    "perm_p": float(p_perm),
    "null_mean": float(np.mean(null_r2)),
    "null_std": float(np.std(null_r2))
}

with open("analysis_outputs/ridge_results.json", "w") as f:
    json.dump(res, f, indent=2)

print("OK → analysis_outputs/ridge_results.json")

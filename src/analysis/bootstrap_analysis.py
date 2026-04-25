import pandas as pd
import numpy as np
from scipy.stats import pearsonr, spearmanr
import statsmodels.api as sm
import json
import os

os.makedirs("analysis_outputs", exist_ok=True)

df = pd.read_csv("analysis_inputs/amino_stats.csv")
np.random.seed(42)

def pearson(x,y):
    r,p = pearsonr(x,y)
    return r,p

def partial_corr(x, y, z):
    rx = sm.OLS(x, sm.add_constant(z)).fit().resid
    ry = sm.OLS(y, sm.add_constant(z)).fit().resid
    r,p = pearsonr(rx, ry)
    return r,p

NBOOT = 20000

res = {
    "pearson": {},
    "spearman": {},
    "partial": {}
}

# Correlaciones base
r_p, p_p = pearson(df["dGf"].abs(), df["freq_luca"])
r_s, p_s = spearmanr(df["dGf"].abs(), df["freq_luca"])

res["pearson"]["obs"] = [float(r_p), float(p_p)]
res["spearman"]["obs"] = [float(r_s), float(p_s)]

# Bootstrap
boot_r = []
boot_rs = []

for i in range(NBOOT):
    idx = np.random.choice(len(df), size=len(df), replace=True)
    d = df.iloc[idx]

    boot_r.append(pearson(d["dGf"].abs(), d["freq_luca"])[0])
    boot_rs.append(spearmanr(d["dGf"].abs(), d["freq_luca"])[0])

res["pearson"]["boot_ci"] = [
    float(np.percentile(boot_r, 2.5)),
    float(np.percentile(boot_r, 97.5))
]

res["spearman"]["boot_ci"] = [
    float(np.percentile(boot_rs, 2.5)),
    float(np.percentile(boot_rs, 97.5))
]

# Correlaciones parciales
r_mw, p_mw = partial_corr(df["dGf"].abs(), df["freq_luca"], df[["mw"]])
r_cost, p_cost = partial_corr(df["dGf"].abs(), df["freq_luca"], df[["biosyn_cost"]])

res["partial"]["ctrl_mw"] = [float(r_mw), float(p_mw)]
res["partial"]["ctrl_cost"] = [float(r_cost), float(p_cost)]

# Guardar resultados
with open("analysis_outputs/bootstrap_results.json", "w") as f:
    json.dump(res, f, indent=2)

print("OK → analysis_outputs/bootstrap_results.json")

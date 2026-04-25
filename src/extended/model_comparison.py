# model_comparison.py
import pandas as pd, numpy as np, json, os
from sklearn.linear_model import Ridge
from sklearn.model_selection import LeaveOneOut
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import r2_score
import statsmodels.formula.api as smf

# Cargamos datos (asegúrate de haber corrido make_real_long.py)
df = pd.read_csv("../analysis_outputs/real_long.csv")   # aa,freq,source_file
amino = pd.read_csv("../analysis_inputs/amino_stats.csv")  # aa,freq_luca,dGf,mw,biosyn_cost,codon_deg

df = df.merge(amino, on="aa", how="left")
if df['dGf'].isnull().any():
    missing = df[df['dGf'].isnull()]['aa'].unique().tolist()
    raise SystemExit("Faltan dGf para: " + ",".join(missing))

# feature
df["dGf_abs"] = df["dGf"].abs()

# Predictor sets
setA = ["dGf_abs"]
setB = ["biosyn_cost","codon_deg"]
setC = ["dGf_abs","biosyn_cost","codon_deg","mw"]

y = df["freq"].values

def loo_ridge_r2(X, y, alpha=1.0):
    scaler = StandardScaler().fit(X)
    Xs = scaler.transform(X)
    loo = LeaveOneOut()
    preds = np.zeros(len(y))
    for tr, te in loo.split(Xs):
        m = Ridge(alpha=alpha).fit(Xs[tr], y[tr])
        preds[te] = m.predict(Xs[te])
    return r2_score(y, preds)

results = {}
for name, cols in [("A",setA),("B",setB),("C",setC)]:
    X = df[cols].values
    r2 = loo_ridge_r2(X, y)
    # permutation test (500 perm)
    N=500
    rng = np.random.RandomState(42)
    null=[]
    for i in range(N):
        yperm = rng.permutation(y)
        null.append(loo_ridge_r2(X, yperm))
    p = float(np.mean([1 if v >= r2 else 0 for v in null]))
    results[name] = {"predictors": cols, "r2_loocv": float(r2), "perm_p": float(p), "n": int(len(y))}

# Mixed effects model (random intercept by proteome)
try:
    m = smf.mixedlm("freq ~ dGf_abs + biosyn_cost + codon_deg + mw", df, groups=df["source_file"])
    mf = m.fit(reml=False)
    mm_summary = mf.summary().as_text()
    mm_params = {k:float(v) for k,v in mf.params.items()}
except Exception as e:
    mm_summary = f"ERROR in MixedLM: {e}"
    mm_params = {}

out = {
    "n_obs": int(len(df)),
    "n_proteomes": int(df["source_file"].nunique()),
    "model_comparison": results,
    "mixed_params": mm_params
}

os.makedirs("../analysis_outputs", exist_ok=True)
with open("../analysis_outputs/model_comparison_results.json","w") as f:
    json.dump(out, f, indent=2)

with open("../analysis_outputs/mixedlm_summary.txt","w", encoding="utf8") as f:
    f.write(mm_summary)

print("OK -> analysis_outputs/model_comparison_results.json")
print("OK -> analysis_outputs/mixedlm_summary.txt")

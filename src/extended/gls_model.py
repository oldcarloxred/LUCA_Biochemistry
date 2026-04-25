import pandas as pd
import statsmodels.api as sm

df = pd.read_csv("../analysis_outputs/real_long.csv")
aa = pd.read_csv("../analysis_inputs/amino_stats.csv")
df = df.merge(aa, on="aa", how="left")

df["dGf_abs"] = df["dGf"].abs()

# Variables
X = df[["dGf_abs","biosyn_cost","codon_deg"]]
X = (X - X.mean()) / X.std()

X = sm.add_constant(X)
y = df["freq"]

# Modelo GLS con clusters (proteoma)
model = sm.GLS(y, X)
res = model.fit()

print(res.summary())

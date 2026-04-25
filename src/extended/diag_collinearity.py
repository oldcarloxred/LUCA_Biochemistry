import pandas as pd
from statsmodels.stats.outliers_influence import variance_inflation_factor

df = pd.read_csv("../analysis_outputs/real_long.csv")
aa = pd.read_csv("../analysis_inputs/amino_stats.csv")
df = df.merge(aa, on="aa", how="left")

df["dGf_abs"] = df["dGf"].abs()

X = df[["dGf_abs","mw","biosyn_cost","codon_deg"]]
X = (X - X.mean()) / X.std()

vif = {col: variance_inflation_factor(X.values, i) for i, col in enumerate(X.columns)}
print("VIF:", vif)

print("\nCORR:\n", X.corr())

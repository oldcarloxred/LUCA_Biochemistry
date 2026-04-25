import pandas as pd
import statsmodels.formula.api as smf
from sklearn.preprocessing import StandardScaler

# Cargar dataset
df = pd.read_csv("../analysis_outputs/expanded_dataset.csv")

# ---- PROPIEDADES (igual que antes) ----
aa_props = {
    "A": (1.8,  1.0, 1), "C": (2.5,  1.5, 1), "D": (-3.5, 2.0, 2),
    "E": (-3.5, 2.0, 2), "F": (2.8,  3.0, 1), "G": (-0.4, 0.5, 4),
    "H": (-3.2, 2.5, 2), "I": (4.5,  3.0, 1), "K": (-3.9, 2.5, 2),
    "L": (3.8,  3.0, 1), "M": (1.9,  2.5, 1), "N": (-3.5, 2.0, 2),
    "P": (-1.6, 1.5, 3), "Q": (-3.5, 2.0, 2), "R": (-4.5, 2.5, 2),
    "S": (-0.8, 1.0, 3), "T": (-0.7, 1.0, 3), "V": (4.2,  3.0, 1),
    "W": (-0.9, 3.5, 1), "Y": (-1.3, 3.0, 1)
}

df["dGf_abs"] = df["aa"].map(lambda x: abs(aa_props[x][0]))
df["biosyn_cost"] = df["aa"].map(lambda x: aa_props[x][1])
df["codon_deg"] = df["aa"].map(lambda x: aa_props[x][2])

# ---- Escalado ----
scaler = StandardScaler()
df[["dGf_abs_s","biosyn_cost_s","codon_deg_s"]] = scaler.fit_transform(
    df[["dGf_abs","biosyn_cost","codon_deg"]]
)

# ---- MixedLM ----
model = smf.mixedlm(
    "freq ~ dGf_abs_s + biosyn_cost_s + codon_deg_s",
    df,
    groups=df["organism"]
)

res = model.fit(method="lbfgs", maxiter=2000)

print(res.summary())

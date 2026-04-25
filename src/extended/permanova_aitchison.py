import pandas as pd
import numpy as np
from sklearn.metrics import pairwise_distances
from sklearn.manifold import MDS
import json
import os

# =========================
# CARGA DATOS
# =========================
df = pd.read_csv("../analysis_outputs/expanded_dataset.csv")

# Pivot a formato composicional (organismos x aminoácidos)
pivot = df.pivot_table(index="source_file", columns="aa", values="freq", aggfunc="mean")
pivot = pivot.fillna(1e-9)

# Normalizar composiciones
comp = pivot.div(pivot.sum(axis=1), axis=0)

# =========================
# CLR (Centered log-ratio)
# =========================
log_comp = np.log(comp)
clr = log_comp.sub(log_comp.mean(axis=1), axis=0)

# =========================
# DISTANCIA AITCHISON
# =========================
D = pairwise_distances(clr, metric="euclidean")

# =========================
# PERMANOVA SIMPLE
# =========================
def permanova(D, groups, n_perm=999):
    n = len(groups)
    unique_groups = np.unique(groups)

    def compute_ss(D, groups):
        grand_mean = D.mean()
        ss_between = 0
        for g in unique_groups:
            idx = np.where(groups == g)[0]
            if len(idx) > 1:
                ss_between += len(idx) * (D[np.ix_(idx, idx)].mean() - grand_mean) ** 2
        return ss_between

    ss_obs = compute_ss(D, groups)

    count = 0
    for _ in range(n_perm):
        perm_groups = np.random.permutation(groups)
        ss_perm = compute_ss(D, perm_groups)
        if ss_perm >= ss_obs:
            count += 1

    p_value = (count + 1) / (n_perm + 1)
    return ss_obs, p_value

groups = pivot.index.values

ss, pval = permanova(D, groups)

# =========================
# MDS (visualización)
# =========================
mds = MDS(n_components=2, dissimilarity='precomputed', random_state=0)
coords = mds.fit_transform(D)

# =========================
# GUARDADO
# =========================
os.makedirs("../analysis_outputs", exist_ok=True)

out = {
    "ss_between": float(ss),
    "p_value": float(pval),
    "n_groups": int(len(groups))
}

with open("../analysis_outputs/permanova_aitchison_results.json", "w") as f:
    json.dump(out, f, indent=4)

print("OK -> analysis_outputs/permanova_aitchison_results.json")
print("SS:", ss)
print("p-value:", pval)

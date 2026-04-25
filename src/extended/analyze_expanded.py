import pandas as pd
import numpy as np
from scipy.stats import pearsonr, spearmanr
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
import json
import os

# INPUTS
freqs_file = "../analysis_outputs/expanded_freqs.csv"
luca_file = "../analysis_inputs/amino_stats.csv"

# LOAD
df = pd.read_csv(freqs_file)
luca = pd.read_csv(luca_file)

AMINO_ACIDS = list("ARNDCEQGHILKMFPSTWYV")

# =========================
# 1. MEDIA GLOBAL
# =========================
mean_freqs = df[AMINO_ACIDS].mean()

# =========================
# 2. CORRELACIONES CON LUCA
# =========================
luca_freqs = luca.set_index("aa").loc[AMINO_ACIDS]["freq_luca"]

pearson_corr = pearsonr(mean_freqs, luca_freqs)
spearman_corr = spearmanr(mean_freqs, luca_freqs)

# =========================
# 3. PCA
# =========================
X = df[AMINO_ACIDS].values

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

pca = PCA(n_components=3)
X_pca = pca.fit_transform(X_scaled)

explained_var = pca.explained_variance_ratio_

# =========================
# 4. DISTANCIA A LUCA
# =========================
distances = np.linalg.norm(df[AMINO_ACIDS] - luca_freqs.values, axis=1)
mean_distance = distances.mean()

# =========================
# OUTPUT
# =========================
results = {
    "pearson_corr": pearson_corr[0],
    "pearson_p": pearson_corr[1],
    "spearman_corr": spearman_corr[0],
    "spearman_p": spearman_corr[1],
    "pca_explained_variance": explained_var.tolist(),
    "mean_distance_to_luca": float(mean_distance),
    "n_samples": int(len(df))
}

os.makedirs("../analysis_outputs", exist_ok=True)

with open("../analysis_outputs/expanded_analysis.json", "w") as f:
    json.dump(results, f, indent=2)

print("\nRESULTADOS:")
print(json.dumps(results, indent=2))

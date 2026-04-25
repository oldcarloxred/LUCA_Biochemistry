import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression

# Cargar datos
luca = pd.read_csv("../analysis_inputs/amino_stats.csv").set_index("aa")
freqs = pd.read_csv("../analysis_outputs/expanded_freqs.csv")

AMINO = list("ARNDCEQGHILKMFPSTWYV")

# Media por aminoácido en proteomas
mean_freqs = freqs[AMINO].mean()

x = luca.loc[AMINO, "freq_luca"].values
y = mean_freqs.values

# Regresión lineal
lr = LinearRegression().fit(x.reshape(-1,1), y)
yhat = lr.predict(x.reshape(-1,1))
r2 = lr.score(x.reshape(-1,1), y)

plt.figure(figsize=(5.5,5))
plt.scatter(x, y)
plt.plot(x, yhat)
plt.xlabel("Freq LUCA")
plt.ylabel("Mean freq (proteomas)")
plt.title(f"Mean proteome freq vs LUCA (R2={r2:.2f})")

for i, aa in enumerate(AMINO):
    plt.text(x[i], y[i], aa, fontsize=8)

plt.tight_layout()
plt.savefig("../analysis_outputs/mean_vs_luca.png", dpi=300)

print("OK -> analysis_outputs/mean_vs_luca.png")

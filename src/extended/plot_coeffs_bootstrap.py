import json
import numpy as np
import matplotlib.pyplot as plt

# Cargar resumen bootstrap
with open("../analysis_outputs/bootstrap_coeffs_summary.json") as f:
    s = json.load(f)

names = s["coef_names"]
means = np.array(s["mean"])
stds = np.array(s["std"])
N = s["n_bootstrap"]

# Excluir constante
eff_names = names[1:]
eff_means = means[1:]
eff_stds = stds[1:]
ci = 1.96 * eff_stds

x = np.arange(len(eff_names))

plt.figure(figsize=(6,4))
plt.bar(x, eff_means, yerr=ci)
plt.xticks(x, eff_names)
plt.axhline(0)
plt.ylabel("Coeficiente estandarizado")
plt.title(f"Bootstrap (N={N})")

plt.tight_layout()
plt.savefig("../analysis_outputs/coeffs_bootstrap.png", dpi=300)

print("OK -> analysis_outputs/coeffs_bootstrap.png")

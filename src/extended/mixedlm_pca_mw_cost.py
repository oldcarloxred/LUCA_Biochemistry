# -*- coding: utf-8 -*-
import pandas as pd, json, os
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
import statsmodels.formula.api as smf

# Cargar y merge
df = pd.read_csv("../analysis_outputs/real_long.csv")
aa = pd.read_csv("../analysis_inputs/amino_stats.csv")
df = df.merge(aa, on="aa", how="left")
df["dGf_abs"] = df["dGf"].abs()

# merge proteome_meta si existe
meta_path = "../analysis_outputs/proteome_meta.csv"
if os.path.exists(meta_path):
    meta = pd.read_csv(meta_path)
    df = df.merge(meta, on="source_file", how="left")

# PCA sobre mw y biosyn_cost (estandarizar primero)
X = df[["mw","biosyn_cost"]].values
Xs = StandardScaler().fit_transform(X)
pca = PCA(n_components=1)
pc1 = pca.fit_transform(Xs)[:,0]
df["pc_mw_cost"] = (pc1 - pc1.mean()) / pc1.std()

# Estandarizar otras variables
for col in ["dGf_abs","codon_deg"]:
    df[col] = (df[col] - df[col].mean()) / df[col].std()

# Fórmula
formula = "freq ~ dGf_abs + pc_mw_cost + codon_deg"
if "gc" in df.columns:
    formula += " + gc"
if "prot_len" in df.columns:
    formula += " + prot_len"

# Ajuste MixedLM
model = smf.mixedlm(formula, df, groups=df["source_file"])
res = model.fit(method='lbfgs', maxiter=2000)

# Guardar salidas
os.makedirs("../analysis_outputs", exist_ok=True)
with open("../analysis_outputs/mixedlm_pca_mw_cost.txt","w",encoding="utf8") as f:
    f.write(res.summary().as_text())

params = {k: float(v) for k,v in res.params.items()}
with open("../analysis_outputs/mixedlm_pca_mw_cost_params.json","w",encoding="utf8") as f:
    json.dump(params, f, indent=2)

print('OK -> analysis_outputs/mixedlm_pca_mw_cost.txt')

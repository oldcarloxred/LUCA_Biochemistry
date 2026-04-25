# -*- coding: utf-8 -*-

import pandas as pd
import statsmodels.formula.api as smf
import os
import json

df = pd.read_csv("../analysis_outputs/real_long.csv")
aa = pd.read_csv("../analysis_inputs/amino_stats.csv")

df = df.merge(aa, on="aa", how="left")
df["dGf_abs"] = df["dGf"].abs()

meta_path = "../analysis_outputs/proteome_meta.csv"
if os.path.exists(meta_path):
    meta = pd.read_csv(meta_path)
    df = df.merge(meta, on="source_file", how="left")

for col in ["dGf_abs","biosyn_cost","codon_deg"]:
    df[col] = (df[col] - df[col].mean()) / df[col].std()

formula = "freq ~ dGf_abs + biosyn_cost + codon_deg"

if "gc" in df.columns:
    formula += " + gc"
if "prot_len" in df.columns:
    formula += " + prot_len"

model = smf.mixedlm(formula, df, groups=df["source_file"])
res = model.fit(method="lbfgs", maxiter=2000)

os.makedirs("../analysis_outputs", exist_ok=True)

with open("../analysis_outputs/mixedlm_drop_mw.txt","w") as f:
    f.write(res.summary().as_text())

params = {k: float(v) for k,v in res.params.items()}
with open("../analysis_outputs/mixedlm_drop_mw_params.json","w") as f:
    json.dump(params, f, indent=2)

print("DONE")

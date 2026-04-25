# -*- coding: utf-8 -*-
import pandas as pd
import statsmodels.formula.api as smf
import os, sys

# cargar datos
df = pd.read_csv("../analysis_outputs/real_long.csv")
aa = pd.read_csv("../analysis_inputs/amino_stats.csv")
df = df.merge(aa, on="aa", how="left")
df["dGf_abs"] = df["dGf"].abs()

# si existe meta, añádela
meta_path = "../analysis_outputs/proteome_meta.csv"
if os.path.exists(meta_path):
    meta = pd.read_csv(meta_path)
    df = df.merge(meta, on="source_file", how="left")

# estandarizar predictores (mejor interpretación)
for col in ["dGf_abs","biosyn_cost","codon_deg","mw"]:
    if col in df.columns:
        df[col] = (df[col] - df[col].mean()) / df[col].std()

# fórmula: efectos fijos de proteoma (C(source_file))
formula = "freq ~ dGf_abs + biosyn_cost + codon_deg"
if 'gc' in df.columns:
    formula += " + gc"
if 'prot_len' in df.columns:
    formula += " + prot_len"
formula += " + C(source_file)"

model = smf.ols(formula, data=df)
res = model.fit(cov_type='cluster', cov_kwds={'groups': df['source_file']})

out = res.summary().as_text()
with open("../analysis_outputs/ols_fixed_effects_summary.txt","w",encoding="utf8") as f:
    f.write(out)

print(out)

# make_real_long.py
import pandas as pd
import os
AMINO_ACIDS = list("ARNDCEQGHILKMFPSTWYV")

df = pd.read_csv("../analysis_outputs/expanded_freqs.csv")  # filas = proteomas
# convertir a formato largo: una fila por (aa, freq, source_file)
rows = []
for _, r in df.iterrows():
    src = r["source_file"]
    for aa in AMINO_ACIDS:
        rows.append({"aa": aa, "freq": float(r[aa]), "source_file": src})

out = pd.DataFrame(rows)
os.makedirs("../analysis_outputs", exist_ok=True)
out.to_csv("../analysis_outputs/real_long.csv", index=False)
print("OK -> analysis_outputs/real_long.csv (n_rows = {})".format(len(out)))

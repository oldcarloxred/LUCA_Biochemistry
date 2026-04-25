# verify_expanded.py
import pandas as pd
df = pd.read_csv("../analysis_outputs/expanded_freqs.csv")
print("n_samples:", len(df))
print("\nPrimeros 20 source_file:")
print(df['source_file'].head(20).to_list())

# tamaño total de aa por archivo (aprox; si generaste freqs a partir de concat de secuencias
# no hay conteo directo aquí; pero si quieres, mira el tamaño del fasta original)
import os
IN_DIR = "../data/raw_fasta_expanded"
for f in df['source_file'].head(20):
    path = os.path.join(IN_DIR, f)
    if os.path.exists(path):
        size = os.path.getsize(path)
        print(f, "size_bytes:", size)
    else:
        print(f, "=> file not found in", IN_DIR)

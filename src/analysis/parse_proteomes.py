from collections import Counter
import pandas as pd
import os
import json

AMINO_ACIDS = list("ARNDCEQGHILKMFPSTWYV")

def parse_fasta(file_path):
    counts = Counter()
    total = 0

    with open(file_path, "r") as f:
        for line in f:
            if line.startswith(">"):
                continue
            seq = line.strip()
            for aa in seq:
                if aa in AMINO_ACIDS:
                    counts[aa] += 1
                    total += 1

    freqs = {aa: counts[aa] / total if total > 0 else 0 for aa in AMINO_ACIDS}
    return freqs

# Procesar todos los FASTA en la carpeta
data = []

for file in os.listdir("real_data"):
    if file.endswith(".fasta") or file.endswith(".fa"):
        freqs = parse_fasta(os.path.join("real_data", file))
        freqs["organism"] = file
        data.append(freqs)

df = pd.DataFrame(data)

df.to_csv("analysis_outputs/real_freqs.csv", index=False)

print("OK → analysis_outputs/real_freqs.csv")

import os
import pandas as pd

AA_LIST = list("ACDEFGHIKLMNPQRSTVWY")

def parse_fasta(filepath):
    counts = dict.fromkeys(AA_LIST, 0)
    total = 0

    with open(filepath, "r", encoding="utf-8") as f:
        for line in f:
            if line.startswith(">"):
                continue
            seq = line.strip()
            for aa in seq:
                if aa in counts:
                    counts[aa] += 1
                    total += 1

    if total == 0:
        return None

    freqs = {aa: counts[aa] / total for aa in AA_LIST}
    return freqs


DATA = []

INPUT_DIR = "proteomes"

for file in os.listdir(INPUT_DIR):
    if file.endswith(".fasta"):
        path = os.path.join(INPUT_DIR, file)
        org = file.replace(".fasta", "")

        print(f"Procesando {org}...")

        freqs = parse_fasta(path)

        if freqs is None:
            print(f"⚠️ vacío: {org}")
            continue

        for aa, f in freqs.items():
            DATA.append({
                "organism": org,
                "aa": aa,
                "freq": f
            })

df = pd.DataFrame(DATA)

os.makedirs("../analysis_outputs", exist_ok=True)
df.to_csv("../analysis_outputs/expanded_dataset.csv", index=False)

print("\nOK -> analysis_outputs/expanded_dataset.csv")
print(f"Filas totales: {len(df)}")
print(f"Organismos únicos: {df['organism'].nunique()}")

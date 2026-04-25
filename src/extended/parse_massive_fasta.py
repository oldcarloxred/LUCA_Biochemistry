import os
import pandas as pd
from collections import Counter

INPUT_DIR = "../data/proteomes_full"
OUTPUT_FILE = "../analysis_outputs/expanded_freqs.csv"

AMINO_ACIDS = list("ARNDCEQGHILKMFPSTWYV")

def parse_fasta(file_path):
    with open(file_path, "r", encoding="utf-8") as f:
        sequence = ""
        for line in f:
            if line.startswith(">"):
                continue
            sequence += line.strip()

    return sequence


def compute_frequencies(sequence):
    total = len(sequence)
    counter = Counter(sequence)

    freqs = []
    for aa in AMINO_ACIDS:
        freqs.append(counter.get(aa, 0) / total if total > 0 else 0)

    return freqs


def main():
    rows = []

    for file in os.listdir(INPUT_DIR):
        if not file.endswith(".fasta"):
            continue

        path = os.path.join(INPUT_DIR, file)

        print(f"[+] Procesando {file}")

        seq = parse_fasta(path)
        freqs = compute_frequencies(seq)

        rows.append(freqs + [file])

    df = pd.DataFrame(rows, columns=AMINO_ACIDS + ["source_file"])

    os.makedirs("../analysis_outputs", exist_ok=True)
    df.to_csv(OUTPUT_FILE, index=False)

    print(f"\nOK → {OUTPUT_FILE}")


if __name__ == "__main__":
    main()

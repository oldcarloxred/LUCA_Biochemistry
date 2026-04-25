import requests
import time
import os

OUT_DIR = "../data/raw_fasta_expanded"
os.makedirs(OUT_DIR, exist_ok=True)

QUERIES = [
    "enzyme AND reviewed:true",
    "ribosomal protein",
    "ATP synthase",
    "DNA polymerase",
    "RNA polymerase"
]

BASE_URL = "https://rest.uniprot.org/uniprotkb/search"

def download_batch(query, batch_size=500, max_batches=5):
    for batch in range(max_batches):
        params = {
            "query": query,
            "format": "fasta",
            "size": batch_size,
            "offset": batch * batch_size
        }

        print(f"[+] {query} | batch {batch}")

        r = requests.get(BASE_URL, params=params)

        if r.status_code != 200:
            print("Error:", r.status_code)
            break

        filename = f"{OUT_DIR}/{query.replace(' ', '_')}_{batch}.fasta"

        with open(filename, "w", encoding="utf-8") as f:
            f.write(r.text)

        time.sleep(1)


if __name__ == "__main__":
    for q in QUERIES:
        download_batch(q)

    print("Descarga completada 🚀")

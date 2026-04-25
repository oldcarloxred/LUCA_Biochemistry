
import requests
import os
import time

OUT_DIR = "../data/proteomes_full"
os.makedirs(OUT_DIR, exist_ok=True)

# Lista representativa inicial (añade/quita IDs si quieres)
PROTEOMES = {
    "ecoli": "UP000000625",
    "bacillus_subtilis": "UP000001570",
    "saccharomyces_cerevisiae": "UP000002311",
    "homo_sapiens": "UP000005640",
    "arabidopsis_thaliana": "UP000006548",
    "methanococcus_jannaschii": "UP000000805",
    "halobacterium_sp": "UP000000554",
    "mycoplasma_pneumoniae": "UP000000807",
    "synechocystis": "UP000001425",
    "drosophila_melanogaster": "UP000000803"
}

BASE_URL = "https://rest.uniprot.org/uniprotkb/stream"

def download_proteome(name, proteome_id):
    url = f"{BASE_URL}?format=fasta&query=proteome:{proteome_id}"
    print(f"[+] Descargando {name} ({proteome_id})")
    r = requests.get(url)
    if r.status_code == 200:
        path = os.path.join(OUT_DIR, f"{name}.fasta")
        with open(path, "w", encoding="utf-8") as f:
            f.write(r.text)
    else:
        print(f"ERROR {r.status_code} para {name}: {url}")
    time.sleep(1)  # respeto básico de la API

if __name__ == "__main__":
    for name, pid in PROTEOMES.items():
        download_proteome(name, pid)
    print("Descarga completa 🚀")

import os
import requests

os.makedirs("real_data", exist_ok=True)

proteomes = {
    "ecoli": "UP000000625",
    "bacillus": "UP000001570",
    "methanococcus": "UP000000805",
    "yeast": "UP000002311",
    "human": "UP000005640"
}

BASE_URL = "https://rest.uniprot.org/uniprotkb/stream"

for name, proteome_id in proteomes.items():
    url = f"{BASE_URL}?format=fasta&query=proteome:{proteome_id}"
    print(f"Descargando {name}...")

    response = requests.get(url)

    if response.status_code == 200:
        with open(f"real_data/{name}.fasta", "w") as f:
            f.write(response.text)
        print(f"OK → {name}.fasta")
    else:
        print(f"Error con {name}: {response.status_code}")

print("Descarga completa")

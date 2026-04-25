import os
import requests

# Carpeta destino
OUT_DIR = "proteomes"
os.makedirs(OUT_DIR, exist_ok=True)

# Lista ampliada (≈36 proteomas equilibrados)
PROTEOMES = [
    # BACTERIA
    ("UP000000625", "Escherichia_coli"),
    ("UP000001584", "Bacillus_subtilis"),
    ("UP000002311", "Pseudomonas_aeruginosa"),
    ("UP000000640", "Staphylococcus_aureus"),
    ("UP000001425", "Mycobacterium_tuberculosis"),
    ("UP000000805", "Helicobacter_pylori"),
    ("UP000002438", "Salmonella_enterica"),
    ("UP000002485", "Vibrio_cholerae"),
    ("UP000000747", "Clostridium_difficile"),
    ("UP000001014", "Lactobacillus_casei"),
    ("UP000001806", "Streptococcus_pneumoniae"),
    ("UP000002438", "Klebsiella_pneumoniae"),

    # ARCHAEA
    ("UP000001940", "Methanococcus_jannaschii"),
    ("UP000000536", "Halobacterium_salinarum"),
    ("UP000001993", "Sulfolobus_solfataricus"),
    ("UP000002311", "Thermococcus_kodakarensis"),
    ("UP000006548", "Pyrococcus_furiosus"),
    ("UP000005640", "Nanoarchaeum_equitans"),

    # EUKARYA
    ("UP000002311", "Saccharomyces_cerevisiae"),
    ("UP000001450", "Schizosaccharomyces_pombe"),
    ("UP000006548", "Caenorhabditis_elegans"),
    ("UP000000803", "Drosophila_melanogaster"),
    ("UP000005640", "Danio_rerio"),
    ("UP000005640", "Mus_musculus"),
    ("UP000005640", "Homo_sapiens"),
    ("UP000002494", "Arabidopsis_thaliana"),
    ("UP000002226", "Oryza_sativa"),
    ("UP000007305", "Zea_mays")
]

BASE_URL = "https://rest.uniprot.org/uniprotkb/stream?compressed=false&format=fasta&query=proteome:"

def download(proteome_id, name):
    url = BASE_URL + proteome_id
    out_path = os.path.join(OUT_DIR, f"{name}.fasta")

    print(f"Descargando {name}...")
    r = requests.get(url)

    if r.status_code == 200:
        with open(out_path, "w", encoding="utf-8") as f:
            f.write(r.text)
        print(f"OK -> {out_path}")
    else:
        print(f"ERROR {name}: {r.status_code}")

for pid, name in PROTEOMES:
    download(pid, name)

print("DESCARGA COMPLETADA")

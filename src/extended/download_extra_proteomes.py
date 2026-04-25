# -*- coding: utf-8 -*-
import os, requests, time, sys

OUT_DIR = "proteomes"
os.makedirs(OUT_DIR, exist_ok=True)

ORGS = [
"Acinetobacter baumannii",
"Bordetella pertussis",
"Campylobacter jejuni",
"Chlamydia trachomatis",
"Corynebacterium glutamicum",
"Deinococcus radiodurans",
"Enterococcus faecalis",
"Francisella tularensis",
"Legionella pneumophila",
"Listeria monocytogenes",
"Mycobacterium tuberculosis",
"Neisseria gonorrhoeae",
"Prochlorococcus marinus",
"Rickettsia rickettsii",
"Streptomyces coelicolor",
"Vibrio vulnificus",
"Thermoplasma acidophilum",
"Haloferax volcanii",
"Nitrosopumilus maritimus",
"Plasmodium falciparum",
"Trypanosoma brucei",
"Aspergillus fumigatus",
"Neurospora crassa",
"Glycine max",
"Populus trichocarpa",
"Rattus norvegicus"
]

BASE = "https://rest.uniprot.org/uniprotkb/search"

headers = {"User-Agent":"LUCA-pipeline/1.0 (+https://example)"}

for org in ORGS:
    fname = org.replace(" ","_") + ".fasta"
    outpath = os.path.join(OUT_DIR, fname)
    if os.path.exists(outpath) and os.path.getsize(outpath) > 100:
        print(f"SKIP -> {fname} (exists)")
        continue
    # CAMBIO: 'organism' -> 'organism_name' (campo válido en UniProt)
    q = f'organism_name:"{org}" AND reviewed:true'
    params = {"query": q, "format":"fasta", "size": 500}
    print(f"Downloading {org}...")
    try:
        r = requests.get(BASE, params=params, headers=headers, timeout=60)
        if r.status_code == 200 and r.text.strip():
            with open(outpath, "w", encoding="utf8") as f:
                f.write(r.text)
            print(f"OK -> {outpath}")
        else:
            # DEPURACIÓN: muestra URL y respuesta del servidor
            print(f"ERROR {r.status_code} for {org}")
            print("URL:", r.url)
            print("Response:", r.text[:500])
            # Si falla, podrías intentar con taxonomy_id (buscar el ID en NCBI)
            # Por ejemplo: q = 'taxonomy_id:470 AND reviewed:true' para A. baumannii
            with open(outpath, "w", encoding="utf8") as f:
                f.write("")   # archivo vacío para depurar
    except Exception as e:
        print("EXCEPTION:", e)
    time.sleep(1.0)
print("DOWNLOAD COMPLETE")

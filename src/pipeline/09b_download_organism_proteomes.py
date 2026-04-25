#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
================================================================================
CHAPTER 9 - PASO 2: PROTEOME DOWNLOAD (SSL FIXED)
================================================================================
Project: The Universal Biochemical Code
Author: Carlos Rodríguez
Date: 30 November 2025

OBJETIVO:
    Descargar proteomes completos de organisms primitivos desde NCBI
    para usar como validation externa del model.

VERSIÓN: Fixed SSL certificate error

ORGANISMOS:
    - Methanopyrus kandleri (hyperthermophile archaea)
    - Pyrococcus furiosus (hyperthermophile archaea)
    - Thermococcus gammatolerans (radioresistant archaea)
    - Escherichia coli K12 (mesophile bacteria - control)

OUTPUT:
    - data/organism_proteomes/*.fasta
    - data/organism_aa_frequencies.json
    - data/organism_download_log.json
================================================================================
"""

import json
import os
import ssl
import certifi
from pathlib import Path
from datetime import datetime
from collections import Counter
from tqdm import tqdm
import time

# Biopython para downloadss de NCBI
try:
    from Bio import Entrez, SeqIO
    BIOPYTHON_AVAILABLE = True
except ImportError:
    BIOPYTHON_AVAILABLE = False
    print("⚠️  Biopython no disponible. Instalar con: pip install biopython")

# =============================================================================
# FIX SSL CERTIFICATE PROBLEM
# =============================================================================

# Crear contexto SSL personalizado usando certifi
try:
    import certifi
    ssl_context = ssl.createste_default_context(cafile=certifi.where())
    # Aplicar globalmente
    ssl._createste_default_https_context = lambda: ssl_context
    print("✅ SSL context configurado con certifi")
except ImportError:
    print("⚠️  Certifi no disponible. Instalando...")
    import subprocess
    subprocess.check_call([sys.executable, "-m", "pip", "install", "certifi", "--break-system-packages"])
    import certifi
    ssl_context = ssl.createste_default_context(cafile=certifi.where())
    ssl._createste_default_https_context = lambda: ssl_context
    print("✅ Certifi instalado y SSL configurado")

# =============================================================================
# CONFIGURACIÓN
# =============================================================================

# Directorio base del proyecto
BASE_DIR = Path(__file__).parent.parent
DATA_DIR = BASE_DIR / "data"
PROTEOMES_DIR = DATA_DIR / "organism_proteomes"

# Crear directorios
DATA_DIR.mkdir(exist_ok=True)
PROTEOMES_DIR.mkdir(exist_ok=True)

# Tu email (requerido por NCBI)
ENTREZ_EMAIL = "gocarlox6@gmail.com"  # Puedes cambiarlo pero funciona así
Entrez.email = ENTREZ_EMAIL

# Amino acids estándar
AMINOACIDS_STANDARD = set("ACDEFGHIKLMNPQRSTVWY")

# =============================================================================
# INFORMACIÓN DE ORGANISMOS
# =============================================================================

ORGANISMS = {
    "methanopyrus_kandleri": {
        "name": "Methanopyrus kandleri AV19",
        "taxonomy_id": "190192",
        "ncbi_genome": "GCF_000007185.1",
        "domain": "Archaea",
        "environment": "Hyperthermophile",
        "optimal_temp": 98,
        "notes": "Grows at 90-110°C, deep-sea hydrothermal"
    },
    "pyrococcus_furiosus": {
        "name": "Pyrococcus furiosus DSM 3638",
        "taxonomy_id": "186497",
        "ncbi_genome": "GCF_000007	.1",
        "domain": "Archaea",
        "environment": "Hyperthermophile",
        "optimal_temp": 100,
        "notes": "Model hyperthermophile, grows at 70-103°C"
    },
    "thermococcus_gammatolerans": {
        "name": "Thermococcus gammatolerans EJ3",
        "taxonomy_id": "593117",
        "ncbi_genome": "GCF_000020025.1",
        "domain": "Archaea",
        "environment": "Hyperthermophile + radioresistant",
        "optimal_temp": 88,
        "notes": "Extremely radioresistant hyperthermophile"
    },
    "escherichia_coli": {
        "name": "Escherichia coli K-12 MG1655",
        "taxonomy_id": "511145",
        "ncbi_genome": "GCF_000005845.2",
        "domain": "Bacteria",
        "environment": "Mesophile",
        "optimal_temp": 37,
        "notes": "Model organism, well-characterized"
    }
}

# =============================================================================
# FUNCIONES DE DESCARGA
# =============================================================================

def download_proteome(organism_id, organism_info, max_retries=3):
    """
    Descarga el proteome completo de un organism desde NCBI.
    
    Args:
        organism_id: ID del organism (ej: "methanopyrus_kandleri")
        organism_info: Diccionario con información del organism
        max_retries: Número máximo de intentos
    
    Returns:
        Path al archivo FASTA downloadsdo, o None si falla
    """
    if not BIOPYTHON_AVAILABLE:
        print(f"  ⚠️  Biopython no disponible, saltando {organism_id}")
        return None
    
    output_file = PROTEOMES_DIR / f"{organism_id}.fasta"
    
    # Si ya existe, saltar
    if output_file.exists():
        print(f"  ✓ {organism_info['name']} - ya downloadsdo")
        return output_file
    
    print(f"  📥 Desloading {organism_info['name']}...")
    print(f"     Taxonomy ID: {organism_info['taxonomy_id']}")
    
    for attempt in range(max_retries):
        try:
            # Buscar proteome en NCBI
            search_term = f"txid{organism_info['taxonomy_id']}[Organism:noexp]"
            
            # Primero, obtener IDs de proteínas
            print(f"     Intento {attempt + 1}/{max_retries}: Buscando proteínas...")
            
            handle = Entrez.esearch(
                db="protein",
                term=search_term,
                retmax=10000  # Máximo de proteínas a obtener
            )
            record = Entrez.read(handle)
            handle.close()
            
            protein_ids = record["IdList"]
            print(f"     Encontradas: {len(protein_ids)} proteínas")
            
            if len(protein_ids) == 0:
                print(f"  ⚠️  No se encontraron proteínas para {organism_id}")
                return None
            
            # Descargar sequences en lotes (NCBI limita a 10000 por request)
            batch_size = 200  # Reducido para mayor estabilidad
            all_records = []
            
            print(f"     Desloading sequences en lotes de {batch_size}...")
            
            for i in range(0, len(protein_ids), batch_size):
                batch_ids = protein_ids[i:i+batch_size]
                
                # Esperar para no saturar NCBI
                time.sleep(1.0)  # Aumentado a 1 segundo
                
                try:
                    handle = Entrez.efetch(
                        db="protein",
                        id=batch_ids,
                        rettype="fasta",
                        retmode="text"
                    )
                    
                    records = list(SeqIO.parse(handle, "fasta"))
                    all_records.extend(records)
                    handle.close()
                    
                    print(f"     Progreso: {len(all_records)}/{len(protein_ids)}", end="\r")
                    
                except Exception as batch_error:
                    print(f"\n     ⚠️  Error en lote {i}-{i+batch_size}: {batch_error}")
                    time.sleep(2.0)  # Espera extra antes de continuar
                    continue
            
            print()  # Nueva línea
            
            if len(all_records) == 0:
                raise Exception("No se pudieron downloadsr sequences")
            
            # Guardar a archivo
            print(f"     Saving en {output_file}...")
            SeqIO.write(all_records, output_file, "fasta")
            
            print(f"  ✅ {organism_info['name']} - {len(all_records)} sequences downloadsdas")
            return output_file
            
        except Exception as e:
            print(f"  ⚠️  Error en intento {attempt + 1}: {e}")
            if attempt < max_retries - 1:
                wait_time = (attempt + 1) * 5
                print(f"     Esperando {wait_time}s antes de reintentar...")
                time.sleep(wait_time)
            else:
                print(f"  ❌ Falló después de {max_retries} intentos: {organism_id}")
                return None

def analyze_proteome(fasta_file, organism_id):
    """
    Analiza un archivo FASTA y cuenta frequencys de amino acids.
    
    Args:
        fasta_file: Path al archivo FASTA
        organism_id: ID del organism
    
    Returns:
        Dict con frequencys de amino acids
    """
    if not fasta_file or not fasta_file.exists():
        return None
    
    print(f"  📊 Analyzing {organism_id}...")
    
    # Contador de amino acids
    aa_counter = Counter()
    total_sequences = 0
    total_residues = 0
    
    # Leer FASTA
    for record in SeqIO.parse(fasta_file, "fasta"):
        total_sequences += 1
        sequence = str(record.seq).upper()
        
        # Contar solo amino acids estándar
        for aa in sequence:
            if aa in AMINOACIDS_STANDARD:
                aa_counter[aa] += 1
                total_residues += 1
    
    # Calcular frequencys
    frequencies = {}
    for aa in AMINOACIDS_STANDARD:
        count = aa_counter.get(aa, 0)
        freq = count / total_residues if total_residues > 0 else 0.0
        frequencies[aa] = freq
    
    print(f"     Secuencias: {total_sequences:,}")
    print(f"     Residuos: {total_residues:,}")
    
    return {
        "organism_id": organism_id,
        "total_sequences": total_sequences,
        "total_residues": total_residues,
        "frequencies": frequencies,
        "date_analyzed": datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    }

# =============================================================================
# FUNCIÓN PRINCIPAL
# =============================================================================

def main():
    """
    Función principal para downloadsr y analyzesr proteomes.
    """
    print("="*80)
    print("CHAPTER 9 - PASO 2: PROTEOME DOWNLOAD (SSL FIXED)")
    print("="*80)
    print()
    
    if not BIOPYTHON_AVAILABLE:
        print("❌ ERROR: Biopython no está instalado")
        print()
        print("Instalar con:")
        print("  pip install biopython --break-system-packages")
        print()
        return 1
    
    # Resultados
    results = {}
    download_log = {
        "date": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "organisms": {},
        "summary": {}
    }
    
    # Procesar cada organism
    print("📥 DESCARGANDO PROTEOMAS")
    print("="*80)
    print()
    
    for org_id, org_info in ORGANISMS.items():
        print(f"[{org_id}]")
        
        # Descargar con reintentos
        fasta_file = download_proteome(org_id, org_info, max_retries=3)
        
        # Registrar en log
        download_log["organisms"][org_id] = {
            "name": org_info["name"],
            "taxonomy_id": org_info["taxonomy_id"],
            "file": str(fasta_file) if fasta_file else None,
            "downloaded": fasta_file is not None
        }
        
        # Analizar
        if fasta_file:
            analysis = analyze_proteome(fasta_file, org_id)
            if analysis:
                results[org_id] = analysis
                results[org_id].update({
                    "organism_info": org_info
                })
        
        print()
    
    # Guardar results
    print("="*80)
    print("💾 GUARDANDO RESULTS")
    print("="*80)
    print()
    
    # Frecuencias de AA
    output_freq = DATA_DIR / "organism_aa_frequencies.json"
    print(f"Saving frequencys en: {output_freq}")
    with open(output_freq, 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print("  ✅ Guardado")
    print()
    
    # Log de downloads
    output_log = DATA_DIR / "organism_download_log.json"
    print(f"Saving log en: {output_log}")
    
    # Estadísticas de resumen
    total_organisms = len(ORGANISMS)
    downloaded = sum(1 for v in download_log["organisms"].values() if v["downloaded"])
    
    download_log["summary"] = {
        "total_organisms": total_organisms,
        "successfully_downloaded": downloaded,
        "failed": total_organisms - downloaded
    }
    
    with open(output_log, 'w', encoding='utf-8') as f:
        json.dump(download_log, f, indent=2, ensure_ascii=False)
    print("  ✅ Guardado")
    print()
    
    # Mostrar resumen
    print("="*80)
    print("📊 RESUMEN")
    print("="*80)
    print()
    print(f"Organismos procesados: {downloaded}/{total_organisms}")
    
    if downloaded == 0:
        print()
        print("⚠️  NO se descargó ningún organism.")
        print()
        print("SOLUCIONES ALTERNATIVAS:")
        print("1. Verificar conexión a internet")
        print("2. Verificar firewall/antivirus")
        print("3. Usar script alternativo 09b_alternative.py")
        print("   (downloads desde fuente alternativa)")
        print()
    else:
        print()
        print("Top 5 amino acids por organism:")
        print()
        
        for org_id, data in results.items():
            if "frequencies" in data:
                print(f"{ORGANISMS[org_id]['name']}:")
                freqs = data["frequencies"]
                sorted_aa = sorted(freqs.items(), key=lambda x: x[1], reverse=True)
                for i, (aa, freq) in enumerate(sorted_aa[:5], 1):
                    print(f"  {i}. {aa}: {freq:.4f}")
                print()
    
    print("="*80)
    print("✅ PROCESO COMPLETADO")
    print("="*80)
    print()
    
    if downloaded > 0:
        print("PRÓXIMO PASO:")
        print("  python scripts\\09c_baseline_models.py")
    else:
        print("ALTERNATIVA:")
        print("  Continuar sin proteomes (usar solo Miller-Urey para validation)")
        print("  python scripts\\09c_baseline_models.py")
    print()
    
    return 0

if __name__ == "__main__":
    import sys
    sys.exit(main())
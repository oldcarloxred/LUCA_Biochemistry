#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
================================================================================
CHAPTER 4: INVENTARIO DE AMINOÁCIDOS DE LUCA
================================================================================
Project: The Universal Biochemical Code
Author: Carlos Rodríguez
Date: November 2025

OBJETIVO:
    Analizar todas las sequences FASTA downloadsdas y createsr un inventario
    completo de la frequency de los 20 amino acids estándar en LUCA.

INPUT:
    - data/sequences/*.fasta (185 archivos, ~1.3M sequences, 638 MB)

OUTPUT:
    - data/luca_aminoacid_inventory.json    → Datos completos en JSON
    - data/luca_aminoacid_frequencies.csv   → Tabla de frequencys
    - data/luca_aminoacid_per_ko.csv        → Frecuencias por cada KO
    - data/luca_aminoacid_summary.txt       → Resumen legible

TIEMPO ESTIMADO: 2-5 minutos (dependiendo del disco)
================================================================================
"""

import os
import json
import time
from pathlib import Path
from collections import Counter
from datetime import datetime
from tqdm import tqdm  # Barra de progreso

# =============================================================================
# CONFIGURACIÓN
# =============================================================================

# Directorio base del proyecto
BASE_DIR = Path(__file__).parent.parent

# Rutas de entrada y salida
SEQUENCES_DIR = BASE_DIR / "data" / "sequences"
OUTPUT_DIR = BASE_DIR / "data"

# Archivos de salida
OUTPUT_INVENTORY = OUTPUT_DIR / "luca_aminoacid_inventory.json"
OUTPUT_FREQUENCIES = OUTPUT_DIR / "luca_aminoacid_frequencies.csv"
OUTPUT_PER_KO = OUTPUT_DIR / "luca_aminoacid_per_ko.csv"
OUTPUT_SUMMARY = OUTPUT_DIR / "luca_aminoacid_summary.txt"

# Los 20 amino acids estándar
# Código de una letra → Nombre completo
AMINOACIDS = {
    'A': 'Alanine',
    'R': 'Arginine',
    'N': 'Asparagine',
    'D': 'Aspartic acid',
    'C': 'Cysteine',
    'E': 'Glutamic acid',
    'Q': 'Glutamine',
    'G': 'Glycine',
    'H': 'Histidine',
    'I': 'Isoleucine',
    'L': 'Leucine',
    'K': 'Lysine',
    'M': 'Methionine',
    'F': 'Phenylalanine',
    'P': 'Proline',
    'S': 'Serine',
    'T': 'Threonine',
    'W': 'Tryptophan',
    'Y': 'Tyrosine',
    'V': 'Valine'
}

# Amino acids ordenados por código
AA_CODES = sorted(AMINOACIDS.keys())


# =============================================================================
# FUNCIONES AUXILIARES
# =============================================================================

def parse_fasta(filepath):
    """
    Lee un archivo FASTA y extracts las sequences de amino acids.
    
    Args:
        filepath: Ruta al archivo FASTA
        
    Returns:
        Lista de sequences (strings de amino acids)
    """
    sequences = []
    current_seq = []
    
    with open(filepath, 'r', encoding='utf-8', errors='ignore') as f:
        for line in f:
            line = line.strip()
            if line.startswith('>'):
                # Nueva sequence - guardar la anterior si existe
                if current_seq:
                    sequences.append(''.join(current_seq))
                    current_seq = []
            else:
                # Línea de sequence - añadir al buffer
                current_seq.append(line.upper())
        
        # No olvidar la última sequence
        if current_seq:
            sequences.append(''.join(current_seq))
    
    return sequences


def count_aminoacids(sequences):
    """
    Cuenta la frequency de cada amino acid en una lista de sequences.
    
    Args:
        sequences: Lista de strings (sequences de amino acids)
        
    Returns:
        Counter con las frequencys
    """
    counter = Counter()
    for seq in sequences:
        counter.update(seq)
    return counter


def calculateste_frequencies(counter, aa_codes):
    """
    Calcula frequencys relativas (porcentajes) a partir de conteos.
    
    Args:
        counter: Counter con conteos absolutos
        aa_codes: Lista de códigos de amino acids a considerar
        
    Returns:
        Dict con frequencys relativas (0-1)
    """
    # Solo contar amino acids estándar
    total = sum(counter.get(aa, 0) for aa in aa_codes)
    
    if total == 0:
        return {aa: 0.0 for aa in aa_codes}
    
    return {aa: counter.get(aa, 0) / total for aa in aa_codes}


def format_number(n):
    """Formatea números grandes con separadores de miles."""
    return f"{n:,}".replace(",", ".")


# =============================================================================
# FUNCIÓN PRINCIPAL
# =============================================================================

def main():
    """Función principal del script."""
    
    print("=" * 70)
    print("CHAPTER 4: INVENTARIO DE AMINOÁCIDOS DE LUCA")
    print("=" * 70)
    print()
    
    start_time = time.time()
    
    # -------------------------------------------------------------------------
    # PASO 1: Verificar que existen los archivos FASTA
    # -------------------------------------------------------------------------
    print("[1/5] Verificando archivos FASTA...")
    
    if not SEQUENCES_DIR.exists():
        print(f"   ❌ ERROR: No existe el directorio {SEQUENCES_DIR}")
        print("   → Ejecuta primero el Chapter 3 (03_download_sequences.py)")
        return
    
    fasta_files = sorted(SEQUENCES_DIR.glob("*.fasta"))
    
    if not fasta_files:
        print(f"   ❌ ERROR: No hay archivos .fasta en {SEQUENCES_DIR}")
        return
    
    print(f"   ✓ Encontrados {len(fasta_files)} archivos FASTA")
    print()
    
    # -------------------------------------------------------------------------
    # PASO 2: Procesar todos los archivos FASTA
    # -------------------------------------------------------------------------
    print("[2/5] Processing sequences (esto puede tardar unos minutos)...")
    print()
    
    # Contadores globales
    global_counter = Counter()
    total_sequences = 0
    total_residues = 0
    
    # Datos por KO
    ko_data = {}
    
    # Procesar cada archivo con barra de progreso
    for fasta_file in tqdm(fasta_files, desc="   Processing", unit="archivo"):
        ko_id = fasta_file.stem  # Nombre sin extensión (ej: K00001)
        
        # Leer sequences
        sequences = parse_fasta(fasta_file)
        
        if not sequences:
            continue
        
        # Contar amino acids en este KO
        ko_counter = count_aminoacids(sequences)
        
        # Calcular estadísticas para este KO
        ko_residues = sum(ko_counter.get(aa, 0) for aa in AA_CODES)
        ko_freqs = calculateste_frequencies(ko_counter, AA_CODES)
        
        # Guardar datos del KO
        ko_data[ko_id] = {
            'num_sequences': len(sequences),
            'total_residues': ko_residues,
            'counts': {aa: ko_counter.get(aa, 0) for aa in AA_CODES},
            'frequencies': ko_freqs
        }
        
        # Acumular en contadores globales
        global_counter.update(ko_counter)
        total_sequences += len(sequences)
        total_residues += ko_residues
    
    print()
    
    # -------------------------------------------------------------------------
    # PASO 3: Calcular estadísticas globales
    # -------------------------------------------------------------------------
    print("[3/5] Calculating estadísticas globales...")
    
    # Conteos absolutos de amino acids estándar
    global_counts = {aa: global_counter.get(aa, 0) for aa in AA_CODES}
    
    # Frecuencias relativas
    global_frequencies = calculateste_frequencies(global_counter, AA_CODES)
    
    # Caracteres no estándar (X, B, Z, *, etc.)
    non_standard = {k: v for k, v in global_counter.items() if k not in AA_CODES}
    total_non_standard = sum(non_standard.values())
    
    # Ordenar amino acids por frequency (mayor a menor)
    sorted_by_freq = sorted(global_frequencies.items(), key=lambda x: x[1], reverse=True)
    
    print(f"   ✓ Total sequences: {format_number(total_sequences)}")
    print(f"   ✓ Total residuos (aa estándar): {format_number(total_residues)}")
    print(f"   ✓ Caracteres no estándar: {format_number(total_non_standard)}")
    print()
    
    # -------------------------------------------------------------------------
    # PASO 4: Guardar results
    # -------------------------------------------------------------------------
    print("[4/5] Saving results...")
    
    # 4.1: JSON completo con todo
    inventory = {
        'metadata': {
            'project': 'The Universal Biochemical Code',
            'chapter': 4,
            'description': 'Amino acid inventory of LUCA proteins',
            'date': datetime.now().isoformat(),
            'source': 'Weiss et al. 2016 LUCA genes via KEGG'
        },
        'summary': {
            'total_ko_analyzed': len(ko_data),
            'total_sequences': total_sequences,
            'total_standard_residues': total_residues,
            'total_non_standard': total_non_standard
        },
        'global_counts': global_counts,
        'global_frequencies': global_frequencies,
        'ranked_by_frequency': [
            {'rank': i+1, 'aminoacid': aa, 'name': AMINOACIDS[aa], 
             'frequency': freq, 'percentage': f"{freq*100:.2f}%"}
            for i, (aa, freq) in enumerate(sorted_by_freq)
        ],
        'non_standard_characters': non_standard,
        'aminoacid_names': AMINOACIDS
    }
    
    with open(OUTPUT_INVENTORY, 'w', encoding='utf-8') as f:
        json.dump(inventory, f, indent=2, ensure_ascii=False)
    print(f"   ✓ {OUTPUT_INVENTORY.name}")
    
    # 4.2: CSV de frequencys globales
    with open(OUTPUT_FREQUENCIES, 'w', encoding='utf-8') as f:
        f.write("aminoacid,name,count,frequency,percentage\n")
        for aa, freq in sorted_by_freq:
            count = global_counts[aa]
            name = AMINOACIDS[aa]
            f.write(f"{aa},{name},{count},{freq:.6f},{freq*100:.2f}%\n")
    print(f"   ✓ {OUTPUT_FREQUENCIES.name}")
    
    # 4.3: CSV de frequencys por KO
    with open(OUTPUT_PER_KO, 'w', encoding='utf-8') as f:
        # Header
        header = "ko_id,num_sequences,total_residues," + ",".join(AA_CODES)
        f.write(header + "\n")
        
        # Datos
        for ko_id in sorted(ko_data.keys()):
            data = ko_data[ko_id]
            freqs = [f"{data['frequencies'][aa]:.6f}" for aa in AA_CODES]
            row = f"{ko_id},{data['num_sequences']},{data['total_residues']}," + ",".join(freqs)
            f.write(row + "\n")
    print(f"   ✓ {OUTPUT_PER_KO.name}")
    
    # 4.4: Resumen legible en texto
    with open(OUTPUT_SUMMARY, 'w', encoding='utf-8') as f:
        f.write("=" * 70 + "\n")
        f.write("INVENTARIO DE AMINOÁCIDOS DE LUCA\n")
        f.write("The Universal Biochemical Code - Chapter 4\n")
        f.write("=" * 70 + "\n\n")
        
        f.write("RESUMEN GENERAL\n")
        f.write("-" * 40 + "\n")
        f.write(f"Archivos KO analyzesdos:    {len(ko_data)}\n")
        f.write(f"Secuencias procesadas:     {format_number(total_sequences)}\n")
        f.write(f"Residuos estándar:         {format_number(total_residues)}\n")
        f.write(f"Caracteres no estándar:    {format_number(total_non_standard)}\n")
        f.write(f"Date de análisis:         {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")
        
        f.write("FRECUENCIA DE AMINOÁCIDOS (ordenado por abundancia)\n")
        f.write("-" * 70 + "\n")
        f.write(f"{'Rank':<6}{'AA':<4}{'Nombre':<18}{'Conteo':<15}{'Frecuencia':<12}{'%':>8}\n")
        f.write("-" * 70 + "\n")
        
        for i, (aa, freq) in enumerate(sorted_by_freq):
            count = global_counts[aa]
            name = AMINOACIDS[aa]
            f.write(f"{i+1:<6}{aa:<4}{name:<18}{format_number(count):<15}{freq:.6f}    {freq*100:>6.2f}%\n")
        
        f.write("-" * 70 + "\n\n")
        
        # Top 5 y Bottom 5
        f.write("AMINOÁCIDOS MÁS ABUNDANTES (Top 5)\n")
        f.write("-" * 40 + "\n")
        for i, (aa, freq) in enumerate(sorted_by_freq[:5]):
            f.write(f"  {i+1}. {AMINOACIDS[aa]} ({aa}): {freq*100:.2f}%\n")
        
        f.write("\nAMINOÁCIDOS MENOS ABUNDANTES (Bottom 5)\n")
        f.write("-" * 40 + "\n")
        for i, (aa, freq) in enumerate(sorted_by_freq[-5:]):
            f.write(f"  {16+i}. {AMINOACIDS[aa]} ({aa}): {freq*100:.2f}%\n")
        
        if non_standard:
            f.write("\nCARACTERES NO ESTÁNDAR ENCONTRADOS\n")
            f.write("-" * 40 + "\n")
            for char, count in sorted(non_standard.items(), key=lambda x: x[1], reverse=True)[:10]:
                f.write(f"  '{char}': {format_number(count)}\n")
        
        f.write("\n" + "=" * 70 + "\n")
        f.write("ARCHIVOS GENERADOS:\n")
        f.write(f"  - {OUTPUT_INVENTORY.name}\n")
        f.write(f"  - {OUTPUT_FREQUENCIES.name}\n")
        f.write(f"  - {OUTPUT_PER_KO.name}\n")
        f.write(f"  - {OUTPUT_SUMMARY.name}\n")
        f.write("=" * 70 + "\n")
    
    print(f"   ✓ {OUTPUT_SUMMARY.name}")
    print()
    
    # -------------------------------------------------------------------------
    # PASO 5: Mostrar results en consola
    # -------------------------------------------------------------------------
    print("[5/5] Resultados del análisis")
    print("=" * 70)
    print()
    print(f"📊 ESTADÍSTICAS GLOBALES:")
    print(f"   • KOs analyzesdos:        {len(ko_data)}")
    print(f"   • Secuencias totales:    {format_number(total_sequences)}")
    print(f"   • Residuos analyzesdos:   {format_number(total_residues)}")
    print()
    
    print(f"🏆 TOP 5 AMINOÁCIDOS MÁS ABUNDANTES EN LUCA:")
    for i, (aa, freq) in enumerate(sorted_by_freq[:5]):
        bar = "█" * int(freq * 100)
        print(f"   {i+1}. {AMINOACIDS[aa]:15} ({aa}): {freq*100:5.2f}% {bar}")
    print()
    
    print(f"📉 TOP 5 AMINOÁCIDOS MENOS ABUNDANTES EN LUCA:")
    for i, (aa, freq) in enumerate(sorted_by_freq[-5:]):
        bar = "█" * max(1, int(freq * 100))
        print(f"   {16+i}. {AMINOACIDS[aa]:15} ({aa}): {freq*100:5.2f}% {bar}")
    print()
    
    elapsed = time.time() - start_time
    print("=" * 70)
    print(f"✅ CHAPTER 4 COMPLETADO")
    print(f"   Tiempo total: {elapsed:.1f} segundos")
    print()
    print("📁 Archivos generatesdos en data/:")
    print(f"   • {OUTPUT_INVENTORY.name}")
    print(f"   • {OUTPUT_FREQUENCIES.name}")
    print(f"   • {OUTPUT_PER_KO.name}")
    print(f"   • {OUTPUT_SUMMARY.name}")
    print()
    print("➡️  Próximo paso: Chapter 5 (Moléculas Espaciales)")
    print("=" * 70)


# =============================================================================
# PUNTO DE ENTRADA
# =============================================================================

if __name__ == "__main__":
    main()
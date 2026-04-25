#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
================================================================================
CHAPTER 3: SEQUENCE DOWNLOAD DESDE KEGG
================================================================================
Project: The Universal Biochemical Code
Author: Carlos Rodríguez
Date: November 2025

DESCRIPTION:
This script downloads las sequences de amino acids para cada ID KO desde la
API de KEGG. Para cada KO, se obtienen todas las sequences de proteínas
asociadas de múltiples organisms.

IMPORTANTE:
- Este proceso tarda 8-12 horas (respetando límites de la API)
- ES REANUDABLE: Si se interrumpe (Ctrl+C), puede continuar donde quedó
- Guarda progreso automáticamente cada 10 KOs procesados
- Delay de 0.5s entre peticiones para no saturar KEGG

INPUT:
- data/luca_ko_ids.txt (del Chapter 2)

OUTPUT:
- data/sequences/*.fasta (un archivo por KO con múltiples sequences)
- data/sequences_log.json (registro de progreso)
- data/sequences_summary.txt (resumen final)

API KEGG:
- Base URL: https://rest.kegg.jp/
- Endpoint para genes: /link/genes/{ko_id}
- Endpoint para sequences: /get/{gene_id}/aaseq

================================================================================
"""

import os
import sys
import json
import time
import re
from datetime import datetime, timedelta
from pathlib import Path
from collections import defaultdict

# Intentar importar librerías necesarias
try:
    import requests
    from requests.adapters import HTTPAdapter
    from urllib3.util.retry import Retry
except ImportError:
    print("❌ ERROR: La librería 'requests' no está instalada.")
    print("   Ejecuta: pip install requests")
    sys.exit(1)

try:
    from tqdm import tqdm
except ImportError:
    print("⚠️ AVISO: 'tqdm' no instalado. Usando barra de progreso simple.")
    tqdm = None


# ==============================================================================
# CONFIGURACIÓN
# ==============================================================================

# Directorio base del proyecto
SCRIPT_DIR = Path(__file__).parent.resolve()
if SCRIPT_DIR.name == "scripts":
    PROJECT_DIR = SCRIPT_DIR.parent
else:
    PROJECT_DIR = SCRIPT_DIR

DATA_DIR = PROJECT_DIR / "data"
SEQUENCES_DIR = DATA_DIR / "sequences"

# Archivos
INPUT_KO_FILE = DATA_DIR / "luca_ko_ids.txt"
LOG_FILE = DATA_DIR / "sequences_log.json"
SUMMARY_FILE = DATA_DIR / "sequences_summary.txt"

# Configuración de la API KEGG
KEGG_BASE_URL = "https://rest.kegg.jp"
DELAY_BETWEEN_REQUESTS = 0.5  # segundos entre peticiones (ser amable con KEGG)
MAX_RETRIES = 3
TIMEOUT = 30  # segundos

# Guardar progreso cada N KOs
SAVE_PROGRESS_EVERY = 10


# ==============================================================================
# FUNCIONES AUXILIARES
# ==============================================================================

def print_banner():
    """Muestra el banner inicial del script."""
    banner = """
╔══════════════════════════════════════════════════════════════════════════════╗
║                                                                              ║
║   ████████╗██╗  ██╗███████╗    ██╗   ██╗███╗   ██╗██╗██╗   ██╗███████╗      ║
║   ╚══██╔══╝██║  ██║██╔════╝    ██║   ██║████╗  ██║██║██║   ██║██╔════╝      ║
║      ██║   ███████║█████╗      ██║   ██║██╔██╗ ██║██║██║   ██║█████╗        ║
║      ██║   ██╔══██║██╔══╝      ██║   ██║██║╚██╗██║██║╚██╗ ██╔╝██╔══╝        ║
║      ██║   ██║  ██║███████╗    ╚██████╔╝██║ ╚████║██║ ╚████╔╝ ███████╗      ║
║      ╚═╝   ╚═╝  ╚═╝╚══════╝     ╚═════╝ ╚═╝  ╚═══╝╚═╝  ╚═══╝  ╚══════╝      ║
║                                                                              ║
║              CHAPTER 3: SEQUENCE DOWNLOAD KEGG                         ║
║              ~50,000 sequences de amino acids                               ║
║                                                                              ║
╚══════════════════════════════════════════════════════════════════════════════╝
    """
    print(banner)


def createste_session():
    """Crea una sesión de requests con reintentos."""
    session = requests.Session()
    retry_strategy = Retry(
        total=MAX_RETRIES,
        backoff_factor=1,
        status_forcelist=[429, 500, 502, 503, 504],
        allowed_methods=["GET"]
    )
    adapter = HTTPAdapter(max_retries=retry_strategy)
    session.mount("http://", adapter)
    session.mount("https://", adapter)
    return session


def load_progress():
    """Carga el progreso guardado si existe."""
    if LOG_FILE.exists():
        try:
            with open(LOG_FILE, 'r', encoding='utf-8') as f:
                return json.load(f)
        except Exception as e:
            print(f"⚠️ Error loading progreso: {e}")
    
    return {
        "started": datetime.now().isoformat(),
        "last_updated": None,
        "completed_kos": [],
        "failed_kos": [],
        "total_sequences": 0,
        "total_genes": 0,
        "stats": {}
    }


def save_progress(progress):
    """Guarda el progreso actual."""
    progress["last_updated"] = datetime.now().isoformat()
    with open(LOG_FILE, 'w', encoding='utf-8') as f:
        json.dump(progress, f, indent=2)


def get_genes_for_ko(session, ko_id):
    """
    Obtiene la lista de genes asociados a un KO ID.
    
    Args:
        session: Sesión de requests
        ko_id: ID de KEGG Orthology (ej: K00001)
    
    Returns:
        Lista de gene IDs o lista vacía si falla
    """
    url = f"{KEGG_BASE_URL}/link/genes/{ko_id}"
    
    try:
        response = session.get(url, timeout=TIMEOUT)
        response.raise_for_status()
        
        genes = []
        for line in response.text.strip().split('\n'):
            if line and '\t' in line:
                parts = line.split('\t')
                if len(parts) >= 2:
                    gene_id = parts[1].strip()
                    genes.append(gene_id)
        
        return genes
        
    except requests.exceptions.RequestException as e:
        return []


def get_sequence_for_gene(session, gene_id):
    """
    Obtiene la sequence de amino acids para un gene ID.
    
    Args:
        session: Sesión de requests
        gene_id: ID del gen (ej: eco:b0001)
    
    Returns:
        Tupla (header, sequence) o (None, None) si falla
    """
    url = f"{KEGG_BASE_URL}/get/{gene_id}/aaseq"
    
    try:
        response = session.get(url, timeout=TIMEOUT)
        response.raise_for_status()
        
        text = response.text.strip()
        if not text or not text.startswith('>'):
            return None, None
        
        lines = text.split('\n')
        header = lines[0]
        sequence = ''.join(lines[1:])
        
        return header, sequence
        
    except requests.exceptions.RequestException:
        return None, None


def get_sequences_batch(session, gene_ids, max_genes=10):
    """
    Obtiene sequences para múltiples genes en una sola petición.
    KEGG permite hasta 10 genes por petición.
    
    Args:
        session: Sesión de requests
        gene_ids: Lista de gene IDs
        max_genes: Máximo de genes por petición
    
    Returns:
        Lista de tuplas (gene_id, header, sequence)
    """
    results = []
    
    # Procesar en lotes de max_genes
    for i in range(0, len(gene_ids), max_genes):
        batch = gene_ids[i:i + max_genes]
        genes_str = "+".join(batch)
        url = f"{KEGG_BASE_URL}/get/{genes_str}/aaseq"
        
        try:
            response = session.get(url, timeout=TIMEOUT)
            response.raise_for_status()
            
            # Parsear múltiples sequences FASTA
            current_header = None
            current_seq = []
            
            for line in response.text.split('\n'):
                if line.startswith('>'):
                    if current_header:
                        # Extraer gene_id del header
                        gene_id = current_header.split()[0][1:].split(':')[0]
                        # Intentar obtener el ID completo
                        for gid in batch:
                            if gid in current_header or gene_id in gid:
                                gene_id = gid
                                break
                        results.append((gene_id, current_header, ''.join(current_seq)))
                    current_header = line
                    current_seq = []
                elif line.strip():
                    current_seq.append(line.strip())
            
            # No olvidar la última sequence
            if current_header:
                gene_id = current_header.split()[0][1:].split(':')[0]
                for gid in batch:
                    if gid in current_header or gene_id in gid:
                        gene_id = gid
                        break
                results.append((gene_id, current_header, ''.join(current_seq)))
            
            time.sleep(DELAY_BETWEEN_REQUESTS)
            
        except requests.exceptions.RequestException:
            # Si falla el batch, intentar uno por uno
            for gene_id in batch:
                header, seq = get_sequence_for_gene(session, gene_id)
                if header and seq:
                    results.append((gene_id, header, seq))
                time.sleep(DELAY_BETWEEN_REQUESTS)
    
    return results


def download_sequences_for_ko(session, ko_id, output_dir):
    """
    Descarga todas las sequences para un KO ID.
    
    Args:
        session: Sesión de requests
        ko_id: ID de KEGG Orthology
        output_dir: Directorio donde guardar el archivo FASTA
    
    Returns:
        dict con estadísticas de la downloads
    """
    stats = {
        "ko_id": ko_id,
        "genes_found": 0,
        "sequences_downloaded": 0,
        "errors": 0,
        "file_path": None
    }
    
    # Step 1: Obtener lista de genes
    genes = get_genes_for_ko(session, ko_id)
    stats["genes_found"] = len(genes)
    
    if not genes:
        return stats
    
    time.sleep(DELAY_BETWEEN_REQUESTS)
    
    # Step 2: Obtener sequences (en lotes para eficiencia)
    sequences = get_sequences_batch(session, genes, max_genes=10)
    
    if not sequences:
        return stats
    
    # Step 3: Guardar archivo FASTA
    output_file = output_dir / f"{ko_id}.fasta"
    
    with open(output_file, 'w', encoding='utf-8') as f:
        for gene_id, header, sequence in sequences:
            if header and sequence:
                # Asegurar que el header incluye el KO ID para referencia
                if ko_id not in header:
                    header = f"{header} [KO:{ko_id}]"
                f.write(f"{header}\n")
                # Escribir sequence en líneas de 70 caracteres
                for i in range(0, len(sequence), 70):
                    f.write(f"{sequence[i:i+70]}\n")
                stats["sequences_downloaded"] += 1
    
    stats["file_path"] = str(output_file)
    
    return stats


def format_time(seconds):
    """Formatea segundos a formato legible."""
    if seconds < 60:
        return f"{seconds:.0f}s"
    elif seconds < 3600:
        minutes = seconds / 60
        return f"{minutes:.1f}min"
    else:
        hours = seconds / 3600
        return f"{hours:.1f}h"


def estimate_remaining_time(elapsed, completed, total):
    """Estima el tiempo restante."""
    if completed == 0:
        return "calculatesndo..."
    
    rate = elapsed / completed  # segundos por KO
    remaining = (total - completed) * rate
    return format_time(remaining)


# ==============================================================================
# FUNCIÓN PRINCIPAL
# ==============================================================================

def main():
    """Función principal del script."""
    
    print_banner()
    
    # -------------------------------------------------------------------------
    # PASO 1: Verificar archivo de entrada
    # -------------------------------------------------------------------------
    print("\n" + "="*70)
    print("PASO 1: Verificando archivos de entrada")
    print("="*70)
    
    if not INPUT_KO_FILE.exists():
        print(f"\n❌ ERROR: No se encontro el archivo: {INPUT_KO_FILE}")
        print("   Ejecuta primero el Capitulo 2: python scripts/02_extract_ko_ids.py")
        return 1
    
    # Cargar IDs KO
    with open(INPUT_KO_FILE, 'r', encoding='utf-8') as f:
        ko_ids = [line.strip() for line in f if line.strip()]
    
    print(f"✅ Archivo de KOs encontrado: {len(ko_ids)} IDs")
    
    # Crear directorio de sequences
    SEQUENCES_DIR.mkdir(parents=True, exist_ok=True)
    print(f"✅ Directorio de salida: {SEQUENCES_DIR}")
    
    # -------------------------------------------------------------------------
    # PASO 2: Cargar progreso anterior (si existe)
    # -------------------------------------------------------------------------
    print("\n" + "="*70)
    print("PASO 2: Verificando progreso anterior")
    print("="*70)
    
    progress = load_progress()
    completed_kos = set(progress.get("completed_kos", []))
    
    if completed_kos:
        print(f"✅ Progreso encontrado: {len(completed_kos)} KOs ya downloadsdos")
        pending_kos = [ko for ko in ko_ids if ko not in completed_kos]
        print(f"   Pendientes: {len(pending_kos)} KOs")
    else:
        print("   No hay progreso anterior. Iniciando desde cero.")
        pending_kos = ko_ids
    
    if not pending_kos:
        print("\n✅ Todas las sequences ya fueron downloadsdas!")
        return 0
    
    # -------------------------------------------------------------------------
    # PASO 3: Iniciar downloads
    # -------------------------------------------------------------------------
    print("\n" + "="*70)
    print("PASO 3: Desloading sequences desde KEGG")
    print("="*70)
    
    print(f"\n📊 Configuracion:")
    print(f"   - KOs a procesar: {len(pending_kos)}")
    print(f"   - Delay entre peticiones: {DELAY_BETWEEN_REQUESTS}s")
    print(f"   - Guardar progreso cada: {SAVE_PROGRESS_EVERY} KOs")
    
    # Estimar tiempo
    estimated_time = len(pending_kos) * 5  # ~5 segundos por KO en promedio
    print(f"   - Tiempo estimado: {format_time(estimated_time)}")
    
    print("\n⚠️  NOTA: Puedes interrumpir con Ctrl+C y continuar despues.")
    print("    El progreso se guarda automaticamente.\n")
    
    # Crear sesión
    session = createste_session()
    
    # Contadores
    start_time = time.time()
    sequences_this_session = 0
    genes_this_session = 0
    errors_this_session = 0
    
    try:
        # Usar tqdm si está disponible
        if tqdm:
            iterator = tqdm(pending_kos, desc="Desloading", unit="KO")
        else:
            iterator = pending_kos
        
        for i, ko_id in enumerate(iterator):
            # Descargar sequences para este KO
            stats = download_sequences_for_ko(session, ko_id, SEQUENCES_DIR)
            
            # Actualizar contadores
            genes_this_session += stats["genes_found"]
            sequences_this_session += stats["sequences_downloaded"]
            
            if stats["sequences_downloaded"] == 0 and stats["genes_found"] > 0:
                errors_this_session += 1
                progress["failed_kos"].append(ko_id)
            
            # Marcar como completed
            progress["completed_kos"].append(ko_id)
            progress["total_sequences"] += stats["sequences_downloaded"]
            progress["total_genes"] += stats["genes_found"]
            progress["stats"][ko_id] = stats
            
            # Mostrar progreso (si no hay tqdm)
            if not tqdm:
                elapsed = time.time() - start_time
                remaining = estimate_remaining_time(elapsed, i + 1, len(pending_kos))
                print(f"   [{i+1}/{len(pending_kos)}] {ko_id}: "
                      f"{stats['sequences_downloaded']} seqs "
                      f"(Total: {sequences_this_session}) "
                      f"- Restante: {remaining}")
            
            # Guardar progreso periódicamente
            if (i + 1) % SAVE_PROGRESS_EVERY == 0:
                save_progress(progress)
            
            # Delay entre KOs
            time.sleep(DELAY_BETWEEN_REQUESTS)
        
        # Guardar progreso final
        save_progress(progress)
        
    except KeyboardInterrupt:
        print("\n\n⚠️ Descarga interrumpida por el usuario (Ctrl+C)")
        print("   Saving progreso...")
        save_progress(progress)
        print(f"   ✅ Progreso guardado. {len(progress['completed_kos'])} KOs completeds.")
        print("   Ejecuta el script de nuevo para continuar.")
        return 0
    
    # -------------------------------------------------------------------------
    # PASO 4: Generar resumen
    # -------------------------------------------------------------------------
    print("\n" + "="*70)
    print("PASO 4: Generating resumen")
    print("="*70)
    
    elapsed_total = time.time() - start_time
    
    # Contar archivos generatesdos
    fasta_files = list(SEQUENCES_DIR.glob("*.fasta"))
    total_size = sum(f.stat().st_size for f in fasta_files)
    
    summary_lines = [
        "=" * 80,
        "RESUMEN: SEQUENCE DOWNLOAD KEGG",
        "=" * 80,
        "",
        f"Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        f"Duracion: {format_time(elapsed_total)}",
        "",
        "ESTADISTICAS",
        "-" * 12,
        f"- KOs procesados: {len(progress['completed_kos'])}",
        f"- KOs con errores: {len(progress.get('failed_kos', []))}",
        f"- Genes encontrados: {progress['total_genes']}",
        f"- Secuencias downloadsdas: {progress['total_sequences']}",
        "",
        "ARCHIVOS",
        "-" * 8,
        f"- Archivos FASTA: {len(fasta_files)}",
        f"- Tamano total: {total_size / (1024*1024):.2f} MB",
        f"- Directorio: {SEQUENCES_DIR}",
        "",
        "SIGUIENTE PASO",
        "-" * 14,
        "Ejecutar Capitulo 4: python scripts/04_analyze_aminoacids.py",
        "",
        "=" * 80,
    ]
    
    summary = "\n".join(summary_lines)
    
    with open(SUMMARY_FILE, 'w', encoding='utf-8') as f:
        f.write(summary)
    
    print(summary)
    
    # -------------------------------------------------------------------------
    # RESUMEN FINAL
    # -------------------------------------------------------------------------
    print("\n" + "🎉" * 30)
    print("\n✅ CAPITULO 3 COMPLETADO EXITOSAMENTE!")
    print(f"\n   📊 {progress['total_sequences']} sequences downloadsdas")
    print(f"   📁 {len(fasta_files)} archivos FASTA generatesdos")
    print(f"   💾 {total_size / (1024*1024):.2f} MB de datos")
    print("\n➡️  Siguiente paso: Ejecutar CAPITULO 4 (04_analyze_aminoacids.py)")
    print("\n" + "🎉" * 30)
    
    return 0


# ==============================================================================
# PUNTO DE ENTRADA
# ==============================================================================

if __name__ == "__main__":
    try:
        exit_code = main()
        sys.exit(exit_code)
    except Exception as e:
        print(f"\n❌ ERROR CRITICO: {str(e)}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
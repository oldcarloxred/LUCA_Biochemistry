#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
================================================================================
CHAPTER 1: LUCA DATA DOWNLOAD
================================================================================
Project: The Universal Biochemical Code
Author: Carlos Rodríguez
Date: November 2025

DESCRIPTION:
This script downloads the supplementary data from the paper by Weiss et al. (2016):
"The physiology and habitat of the last universal common ancestor"
Nature Microbiology 1, 16116 (2016)
DOI: 10.1038/nmicrobiol.2016.116

The main file contiene las 355 familias de proteínas identificadas en LUCA.

OUTPUT FILES:
- data/luca_genes_weiss_2016.xlsx  (Supplementary Table 2 - ARCHIVO PRINCIPAL)
- data/luca_supplementary_info.pdf (Additional figures and tables)
- data/download_info.json (Metadatos de la downloads)

REFERENCES:
- Original paper: https://www.nature.com/articles/nmicrobiol2016116
- Paper PDF: https://www.molevol.hhu.de/fileadmin/redaktion/Fakultaeten/
  Mathematisch-Naturwissenschaftliche_Fakultaet/Biologie/Institute/
  Molekulare_Evolution/Dokumente/Weiss_et_al_Nat_Microbiol_2016.pdf
================================================================================
"""

import os
import sys
import json
import time
import hashlib
from datetime import datetime
from pathlib import Path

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
    import pandas as pd
except ImportError:
    print("❌ ERROR: La librería 'pandas' no está instalada.")
    print("   Ejecuta: pip install pandas openpyxl")
    sys.exit(1)

try:
    import openpyxl
except ImportError:
    print("❌ ERROR: La librería 'openpyxl' no está instalada.")
    print("   Ejecuta: pip install openpyxl")
    sys.exit(1)


# ==============================================================================
# CONFIGURACIÓN
# ==============================================================================

# Directorio base del proyecto (ajustar si es necesario)
# El script asume que se ejecuta desde la carpeta raíz del proyecto
# o desde la carpeta scripts/
SCRIPT_DIR = Path(__file__).parent.resolve()
if SCRIPT_DIR.name == "scripts":
    PROJECT_DIR = SCRIPT_DIR.parent
else:
    PROJECT_DIR = SCRIPT_DIR

DATA_DIR = PROJECT_DIR / "data"

# URLs de los archivos suplementarios de Nature Microbiology
# Fuente: https://www.nature.com/articles/nmicrobiol2016116#Sec12

URLS = {
    # ARCHIVO PRINCIPAL: Supplementary Table 2
    # Contiene las 355 familias de proteínas de LUCA con caracterización funcional
    "luca_genes_weiss_2016.xlsx": {
        "primary": "https://static-content.springer.com/esm/art%3A10.1038%2Fnmicrobiol.2016.116/MediaObjects/41564_2016_BFnmicrobiol2016116_MOESM152_ESM.xlsx",
        "description": "Supplementary Table 2: 355 protein families in LUCA (25% identity threshold)",
        "expected_size_kb": 95,  # Tamaño aproximado según Nature
    },
    
    # Información suplementaria (PDF con figuras y tablas adicionales)
    "luca_supplementary_info.pdf": {
        "primary": "https://static-content.springer.com/esm/art%3A10.1038%2Fnmicrobiol.2016.116/MediaObjects/41564_2016_BFnmicrobiol2016116_MOESM151_ESM.pdf",
        "description": "Supplementary Figures 1-3, Tables 1,3-6",
        "expected_size_kb": 1698,
    },
    
    # Supplementary Table 7: Enzimas dependientes de SAM
    "luca_sam_enzymes.xlsx": {
        "primary": "https://static-content.springer.com/esm/art%3A10.1038%2Fnmicrobiol.2016.116/MediaObjects/41564_2016_BFnmicrobiol2016116_MOESM153_ESM.xlsx",
        "description": "Supplementary Table 7: SAM-dependent enzymes",
        "expected_size_kb": 32,
    },
}

# URLs alternativas (backup) - desde el servidor de la universidad de los autores
BACKUP_URLS = {
    "paper_pdf": "https://www.molevol.hhu.de/fileadmin/redaktion/Fakultaeten/Mathematisch-Naturwissenschaftliche_Fakultaet/Biologie/Institute/Molekulare_Evolution/Dokumente/Weiss_et_al_Nat_Microbiol_2016.pdf",
}

# Headers para simular navegador (evita bloqueos)
HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36",
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,image/webp,*/*;q=0.8",
    "Accept-Language": "en-US,en;q=0.5",
    "Accept-Encoding": "gzip, deflate, br",
    "Connection": "keep-alive",
}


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
║              CHAPTER 1: LUCA DATA DOWNLOAD                              ║
║              Weiss et al. (2016) Nature Microbiology                         ║
║                                                                              ║
╚══════════════════════════════════════════════════════════════════════════════╝
    """
    print(banner)


def createste_session_with_retries(retries=3, backoff_factor=0.5):
    """
    Crea una sesión de requests con reintentos automáticos.
    
    Args:
        retries: Número de reintentos
        backoff_factor: Factor de espera entre reintentos
    
    Returns:
        requests.Session configurada
    """
    session = requests.Session()
    retry_strategy = Retry(
        total=retries,
        backoff_factor=backoff_factor,
        status_forcelist=[429, 500, 502, 503, 504],
        allowed_methods=["HEAD", "GET", "OPTIONS"]
    )
    adapter = HTTPAdapter(max_retries=retry_strategy)
    session.mount("http://", adapter)
    session.mount("https://", adapter)
    session.headers.update(HEADERS)
    return session


def calculateste_md5(filepath):
    """Calcula el hash MD5 de un archivo."""
    hash_md5 = hashlib.md5()
    with open(filepath, "rb") as f:
        for chunk in iter(lambda: f.read(4096), b""):
            hash_md5.update(chunk)
    return hash_md5.hexdigest()


def format_size(size_bytes):
    """Convierte bytes a formato legible (KB, MB, etc.)."""
    for unit in ['B', 'KB', 'MB', 'GB']:
        if size_bytes < 1024:
            return f"{size_bytes:.2f} {unit}"
        size_bytes /= 1024
    return f"{size_bytes:.2f} TB"


def download_file(session, url, filepath, description="archivo"):
    """
    Descarga un archivo desde una URL.
    
    Args:
        session: Sesión de requests
        url: URL del archivo
        filepath: Ruta donde guardar el archivo
        description: Descripción para mensajes
    
    Returns:
        dict con información de la downloads o None si falla
    """
    print(f"\n📥 Desloading: {description}")
    print(f"   URL: {url[:80]}...")
    print(f"   Destino: {filepath}")
    
    try:
        # Hacer la petición con streaming para archivos grandes
        response = session.get(url, stream=True, timeout=60)
        response.raise_for_status()
        
        # Obtener tamaño total si está disponible
        total_size = int(response.headers.get('content-length', 0))
        
        # Descargar con barra de progreso simple
        downloaded = 0
        with open(filepath, 'wb') as f:
            for chunk in response.iter_content(chunk_size=8192):
                if chunk:
                    f.write(chunk)
                    downloaded += len(chunk)
                    if total_size > 0:
                        percent = (downloaded / total_size) * 100
                        bar = '█' * int(percent / 5) + '░' * (20 - int(percent / 5))
                        print(f"\r   Progreso: [{bar}] {percent:.1f}%", end='', flush=True)
        
        print()  # Nueva línea después de la barra
        
        # Verificar que el archivo se descargó correctamente
        actual_size = os.path.getsize(filepath)
        md5_hash = calculateste_md5(filepath)
        
        print(f"   ✅ Descarga completada")
        print(f"   📊 Tamaño: {format_size(actual_size)}")
        print(f"   🔐 MD5: {md5_hash}")
        
        return {
            "success": True,
            "url": url,
            "filepath": str(filepath),
            "size_bytes": actual_size,
            "md5": md5_hash,
            "timestamp": datetime.now().isoformat(),
        }
        
    except requests.exceptions.Timeout:
        print(f"   ❌ ERROR: Timeout - El servidor tardó demasiado en responder")
        return None
        
    except requests.exceptions.HTTPError as e:
        print(f"   ❌ ERROR HTTP: {e.response.status_code} - {e.response.reason}")
        return None
        
    except requests.exceptions.ConnectionError:
        print(f"   ❌ ERROR: No se pudo conectar al servidor")
        return None
        
    except Exception as e:
        print(f"   ❌ ERROR inesperado: {str(e)}")
        return None


def validate_excel_file(filepath, min_rows=300):
    """
    Valida que el archivo Excel downloadsdo sea correcto.
    
    Args:
        filepath: Ruta al archivo Excel
        min_rows: Número mínimo de filas esperadas (355 genes)
    
    Returns:
        dict con información de validation
    """
    print(f"\n🔍 Validando archivo Excel...")
    
    try:
        # Intentar leer el archivo
        df = pd.read_excel(filepath, engine='openpyxl')
        
        num_rows = len(df)
        num_cols = len(df.columns)
        columns = list(df.columns)
        
        print(f"   📊 Filas: {num_rows}")
        print(f"   📊 Columnas: {num_cols}")
        print(f"   📊 Nombres de columnas: {columns[:5]}..." if len(columns) > 5 else f"   📊 Columnas: {columns}")
        
        # Verificar que tiene suficientes filas
        if num_rows >= min_rows:
            print(f"   ✅ Archivo válido: contiene {num_rows} entradas (esperadas: ~355)")
            return {
                "valid": True,
                "num_rows": num_rows,
                "num_cols": num_cols,
                "columns": columns,
                "sample_data": df.head(3).to_dict(),
            }
        else:
            print(f"   ⚠️ ADVERTENCIA: Solo {num_rows} filas (esperadas: ~355)")
            return {
                "valid": False,
                "num_rows": num_rows,
                "num_cols": num_cols,
                "columns": columns,
                "warning": f"Menos filas de las esperadas ({num_rows} < {min_rows})",
            }
            
    except Exception as e:
        print(f"   ❌ ERROR al leer Excel: {str(e)}")
        return {
            "valid": False,
            "error": str(e),
        }


def createste_manual_download_instructions():
    """
    Genera instrucciones para downloads manual si la automática falla.
    """
    instructions = """
╔══════════════════════════════════════════════════════════════════════════════╗
║                    INSTRUCCIONES PARA DESCARGA MANUAL                        ║
╚══════════════════════════════════════════════════════════════════════════════╝

Si la downloads automática falló, puedes downloadsr los archivos manualmente:

1. ARCHIVO PRINCIPAL (OBLIGATORIO):
   ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
   • Ir a: https://www.nature.com/articles/nmicrobiol2016116#Sec12
   • Buscar "Supplementary information"
   • Descargar "Supplementary Table 2" (archivo .xlsx)
   • Guardar como: data/luca_genes_weiss_2016.xlsx

2. INFORMACIÓN SUPLEMENTARIA (OPCIONAL):
   ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
   • Desde la misma página
   • Descargar "Supplementary information" (archivo .pdf)
   • Guardar como: data/luca_supplementary_info.pdf

3. PAPER COMPLETO (OPCIONAL):
   ━━━━━━━━━━━━━━━━━━━━━━━━━━
   • PDF gratuito disponible en:
   • https://www.molevol.hhu.de/fileadmin/redaktion/Fakultaeten/
     Mathematisch-Naturwissenschaftliche_Fakultaet/Biologie/Institute/
     Molekulare_Evolution/Dokumente/Weiss_et_al_Nat_Microbiol_2016.pdf

IMPORTANTE: The main file (Supplementary Table 2) contiene las 355
familias de proteínas identificadas en LUCA. Este es el único archivo
realmente necesario para continuar con el proyecto.

Una vez downloadsdo, vuelve a ejecutar this script para validar el archivo.
"""
    return instructions


# ==============================================================================
# FUNCIÓN PRINCIPAL
# ==============================================================================

def main():
    """Función principal del script."""
    
    print_banner()
    
    # -------------------------------------------------------------------------
    # PASO 1: Crear directorio de datos si no existe
    # -------------------------------------------------------------------------
    print("\n" + "="*70)
    print("PASO 1: Preparando directorio de datos")
    print("="*70)
    
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    print(f"✅ Directorio de datos: {DATA_DIR}")
    
    # -------------------------------------------------------------------------
    # PASO 2: Crear sesión de downloads
    # -------------------------------------------------------------------------
    print("\n" + "="*70)
    print("PASO 2: Configurando conexión")
    print("="*70)
    
    session = createste_session_with_retries()
    print("✅ Sesión HTTP configurada con reintentos automáticos")
    
    # -------------------------------------------------------------------------
    # PASO 3: Descargar archivos
    # -------------------------------------------------------------------------
    print("\n" + "="*70)
    print("PASO 3: Desloading archivos de Nature Microbiology")
    print("="*70)
    
    download_results = {}
    main_file_downloaded = False
    
    for filename, info in URLS.items():
        filepath = DATA_DIR / filename
        
        # Si el archivo ya existe, verificar si es válido
        if filepath.exists():
            print(f"\n📁 Archivo ya existe: {filename}")
            existing_size = os.path.getsize(filepath)
            print(f"   Tamaño actual: {format_size(existing_size)}")
            
            # Verificar si el tamaño es razonable
            expected_min = info["expected_size_kb"] * 0.5 * 1024  # 50% del esperado
            if existing_size > expected_min:
                print(f"   ✅ Archivo parece válido, saltando downloads")
                download_results[filename] = {
                    "success": True,
                    "skipped": True,
                    "filepath": str(filepath),
                    "size_bytes": existing_size,
                }
                if filename == "luca_genes_weiss_2016.xlsx":
                    main_file_downloaded = True
                continue
            else:
                print(f"   ⚠️ Archivo parece incompleto, re-downloadsndo...")
        
        # Intentar downloads desde URL principal
        result = download_file(
            session, 
            info["primary"], 
            filepath, 
            info["description"]
        )
        
        if result:
            download_results[filename] = result
            if filename == "luca_genes_weiss_2016.xlsx":
                main_file_downloaded = True
        else:
            download_results[filename] = {"success": False, "url": info["primary"]}
            print(f"   ⚠️ No se pudo downloadsr {filename}")
    
    # -------------------------------------------------------------------------
    # PASO 4: Validar archivo principal
    # -------------------------------------------------------------------------
    print("\n" + "="*70)
    print("PASO 4: Validando archivo principal")
    print("="*70)
    
    main_file = DATA_DIR / "luca_genes_weiss_2016.xlsx"
    validation_result = None
    
    if main_file.exists():
        validation_result = validate_excel_file(main_file)
        download_results["validation"] = validation_result
    else:
        print("❌ ARCHIVO PRINCIPAL NO ENCONTRADO")
        print(createste_manual_download_instructions())
    
    # -------------------------------------------------------------------------
    # PASO 5: Guardar metadatos de downloads
    # -------------------------------------------------------------------------
    print("\n" + "="*70)
    print("PASO 5: Saving metadatos")
    print("="*70)
    
    metadata = {
        "project": "The Universal Biochemical Code",
        "chapter": 1,
        "description": "Download LUCA genes data from Weiss et al. (2016)",
        "source_paper": {
            "title": "The physiology and habitat of the last universal common ancestor",
            "authors": "Weiss MC, Sousa FL, Mrnjavac N, Neukirchen S, Roettger M, Nelson-Sathi S, Martin WF",
            "journal": "Nature Microbiology",
            "year": 2016,
            "volume": 1,
            "article_number": 16116,
            "doi": "10.1038/nmicrobiol.2016.116",
            "url": "https://www.nature.com/articles/nmicrobiol2016116",
        },
        "download_timestamp": datetime.now().isoformat(),
        "files": download_results,
    }
    
    metadata_file = DATA_DIR / "download_info.json"
    with open(metadata_file, 'w', encoding='utf-8') as f:
        json.dump(metadata, f, indent=2, ensure_ascii=False)
    
    print(f"✅ Metadata saved to: {metadata_file}")
    
    # -------------------------------------------------------------------------
    # RESUMEN FINAL
    # -------------------------------------------------------------------------
    print("\n" + "="*70)
    print("RESUMEN FINAL")
    print("="*70)
    
    print("\n📋 Estado de archivos:")
    for filename, result in download_results.items():
        if filename == "validation":
            continue
        if result.get("success"):
            status = "✅ OK" if not result.get("skipped") else "✅ Ya existía"
            size = format_size(result.get("size_bytes", 0))
            print(f"   {status} - {filename} ({size})")
        else:
            print(f"   ❌ FALLÓ - {filename}")
    
    # Verificar si podemos continuar
    if validation_result and validation_result.get("valid"):
        print("\n" + "🎉" * 30)
        print("\n✅ ¡CHAPTER 1 COMPLETADO EXITOSAMENTE!")
        print(f"\n📊 El archivo contiene {validation_result['num_rows']} familias de proteínas de LUCA")
        print("\n📁 Archivos generatesdos:")
        print(f"   • {DATA_DIR / 'luca_genes_weiss_2016.xlsx'} (PRINCIPAL)")
        print(f"   • {DATA_DIR / 'download_info.json'}")
        print("\n➡️  Siguiente paso: Ejecutar CHAPTER 2 (02_extract_ko_ids.py)")
        print("\n" + "🎉" * 30)
        return 0
    
    elif main_file.exists():
        print("\n⚠️ ADVERTENCIA: El archivo se descargó pero la validation no es concluyente.")
        print("   Puedes intentar continuar con el Chapter 2.")
        return 0
    
    else:
        print("\n❌ ERROR: No se pudo obtener el archivo principal.")
        print(createste_manual_download_instructions())
        return 1


# ==============================================================================
# PUNTO DE ENTRADA
# ==============================================================================

if __name__ == "__main__":
    try:
        exit_code = main()
        sys.exit(exit_code)
    except KeyboardInterrupt:
        print("\n\n⚠️ Descarga interrumpida por el usuario (Ctrl+C)")
        print("   Puedes volver a ejecutar el script para continuar.")
        sys.exit(1)
    except Exception as e:
        print(f"\n❌ ERROR CRÍTICO: {str(e)}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
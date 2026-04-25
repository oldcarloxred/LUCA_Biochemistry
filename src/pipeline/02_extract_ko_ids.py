#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
================================================================================
CHAPTER 2: KO ID EXTRACTION (KEGG Orthology)
================================================================================
Project: The Universal Biochemical Code
Author: Carlos Rodríguez
Date: November 2025

DESCRIPTION:
This script extracts los identificadores KO (KEGG Orthology) del archivo Excel
downloadsdo en el Chapter 1. Los IDs KO son códigos únicos que identifican
grupos de genes ortólogos en la base de datos KEGG.

Formato KO: K##### (ej: K00001, K00002, K01915)

Estos IDs serán usados en el Chapter 3 para downloadsr las sequences de
amino acids desde la API de KEGG.

INPUT:
- data/luca_genes_weiss_2016.xlsx (del Chapter 1)

OUTPUT:
- data/luca_ko_ids.txt (lista de IDs únicos, uno por línea)
- data/luca_ko_details.json (detalles completos de cada KO)
- data/luca_ko_summary.txt (resumen estadístico)

================================================================================
"""

import os
import sys
import re
import json
from datetime import datetime
from pathlib import Path
from collections import Counter

# Intentar importar librerías necesarias
try:
    import pandas as pd
except ImportError:
    print("❌ ERROR: La librería 'pandas' no está instalada.")
    print("   Ejecuta: pip install pandas")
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

# Directorio base del proyecto
SCRIPT_DIR = Path(__file__).parent.resolve()
if SCRIPT_DIR.name == "scripts":
    PROJECT_DIR = SCRIPT_DIR.parent
else:
    PROJECT_DIR = SCRIPT_DIR

DATA_DIR = PROJECT_DIR / "data"

# Archivos de entrada y salida
INPUT_FILE = DATA_DIR / "luca_genes_weiss_2016.xlsx"
OUTPUT_KO_LIST = DATA_DIR / "luca_ko_ids.txt"
OUTPUT_KO_DETAILS = DATA_DIR / "luca_ko_details.json"
OUTPUT_SUMMARY = DATA_DIR / "luca_ko_summary.txt"

# Patrón regex para identificar códigos KO
# Formato: K seguido de 5 dígitos (ej: K00001, K12345)
KO_PATTERN = re.compile(r'K\d{5}')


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
║              CHAPTER 2: KO ID EXTRACTION                                ║
║              KEGG Orthology Identifiers                                      ║
║                                                                              ║
╚══════════════════════════════════════════════════════════════════════════════╝
    """
    print(banner)


def extract_ko_from_text(text):
    """
    Extrae todos los códigos KO de un texto.
    
    Args:
        text: String que puede contener códigos KO
        
    Returns:
        Lista de códigos KO encontrados
    """
    if pd.isna(text) or not isinstance(text, str):
        return []
    return KO_PATTERN.findall(text)


def analyze_excel_structure(df):
    """
    Analiza la estructura del DataFrame para encontrar columnas con IDs KO.
    
    Args:
        df: DataFrame de pandas
        
    Returns:
        dict con información sobre las columnas
    """
    print("\n🔍 Analyzing estructura del archivo Excel...")
    print(f"   Dimensiones: {df.shape[0]} filas x {df.shape[1]} columnas")
    
    column_info = {}
    ko_columns = []
    
    for col in df.columns:
        # Contar KOs en esta columna
        ko_count = 0
        sample_kos = []
        
        for value in df[col].dropna().head(100):  # Revisar primeras 100 filas
            kos = extract_ko_from_text(str(value))
            ko_count += len(kos)
            if kos and len(sample_kos) < 3:
                sample_kos.extend(kos[:2])
        
        column_info[col] = {
            "ko_count": ko_count,
            "sample_kos": sample_kos[:3],
            "dtype": str(df[col].dtype),
        }
        
        if ko_count > 0:
            ko_columns.append((col, ko_count))
    
    # Ordenar columnas por cantidad de KOs
    ko_columns.sort(key=lambda x: x[1], reverse=True)
    
    print("\n   Columnas con IDs KO encontrados:")
    for col, count in ko_columns[:10]:  # Top 10
        samples = column_info[col]["sample_kos"]
        sample_str = ", ".join(samples[:3]) if samples else "N/A"
        print(f"      - '{col}': {count} KOs (ej: {sample_str})")
    
    return column_info, ko_columns


def extract_all_ko_ids(df, ko_columns):
    """
    Extrae todos los IDs KO únicos del DataFrame.
    
    Args:
        df: DataFrame de pandas
        ko_columns: Lista de tuplas (columna, count)
        
    Returns:
        set de IDs KO únicos, dict con detalles por fila
    """
    print("\n📥 Extrayendo IDs KO de todas las columnas...")
    
    all_kos = set()
    ko_details = []
    ko_source = Counter()  # De qué columna vino cada KO
    
    for idx, row in df.iterrows():
        row_kos = set()
        row_info = {
            "row_index": int(idx),
            "ko_ids": [],
            "sources": {},
        }
        
        # Buscar KOs en todas las columnas
        for col in df.columns:
            value = row[col]
            kos = extract_ko_from_text(str(value))
            
            if kos:
                row_kos.update(kos)
                row_info["sources"][col] = kos
                for ko in kos:
                    ko_source[col] += 1
        
        row_info["ko_ids"] = list(row_kos)
        
        # Guardar información adicional si está disponible
        # Buscar columnas comunes de función/descripción
        for col in df.columns:
            col_lower = str(col).lower()
            if any(keyword in col_lower for keyword in ['function', 'description', 'name', 'annotation', 'cog', 'pfam']):
                if pd.notna(row[col]):
                    row_info[str(col)] = str(row[col])[:200]  # Limitar longitud
        
        if row_kos:
            ko_details.append(row_info)
            all_kos.update(row_kos)
    
    print("\n   Resumen de extraccion:")
    print(f"      - Filas procesadas: {len(df)}")
    print(f"      - Filas con KOs: {len(ko_details)}")
    print(f"      - IDs KO unicos: {len(all_kos)}")
    
    print("\n   KOs por columna fuente:")
    for col, count in ko_source.most_common(5):
        print(f"      - '{col}': {count} KOs")
    
    return all_kos, ko_details


def generateste_summary(ko_ids, ko_details, df):
    """
    Genera un resumen estadístico de la extracción.
    
    Args:
        ko_ids: Set de IDs KO únicos
        ko_details: Lista de detalles por fila
        df: DataFrame original
        
    Returns:
        String con el resumen
    """
    # Analizar distribución de KOs
    kos_per_row = [len(d["ko_ids"]) for d in ko_details]
    
    # Calcular estadísticas
    min_kos = min(kos_per_row) if kos_per_row else 0
    max_kos = max(kos_per_row) if kos_per_row else 0
    avg_kos = sum(kos_per_row) / len(kos_per_row) if kos_per_row else 0
    
    # Crear muestra de KOs
    sorted_kos = sorted(ko_ids)
    sample_kos = "\n".join(sorted_kos[:20])
    if len(sorted_kos) > 20:
        sample_kos += "\n..."
    
    # Construir el resumen línea por línea
    lines = [
        "=" * 80,
        "RESUMEN: EXTRACCION DE IDs KO - LUCA",
        "=" * 80,
        "",
        "Date de extraccion: " + datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
        "",
        "ESTADISTICAS GENERALES",
        "-" * 22,
        "- Total de filas en Excel: " + str(len(df)),
        "- Filas con al menos un KO: " + str(len(ko_details)),
        "- IDs KO unicos extraidos: " + str(len(ko_ids)),
        "",
        "DISTRIBUCION DE KOs POR FILA",
        "-" * 28,
        "- Minimo KOs por fila: " + str(min_kos),
        "- Maximo KOs por fila: " + str(max_kos),
        "- Promedio KOs por fila: " + f"{avg_kos:.2f}",
        "",
        "MUESTRA DE IDs KO EXTRAIDOS",
        "-" * 27,
        sample_kos,
        "",
        "ARCHIVOS GENERADOS",
        "-" * 18,
        "- luca_ko_ids.txt - Lista de " + str(len(ko_ids)) + " IDs unicos (uno por linea)",
        "- luca_ko_details.json - Detalles completos de cada entrada",
        "- luca_ko_summary.txt - Este archivo",
        "",
        "SIGUIENTE PASO",
        "-" * 14,
        "Ejecutar Capitulo 3: python scripts/03_download_sequences.py",
        "This script usara los " + str(len(ko_ids)) + " IDs KO para downloadsr sequences desde KEGG.",
        "",
        "=" * 80,
        "Project: The Universal Biochemical Code",
        "Fuente: Weiss et al. (2016) Nature Microbiology",
        "=" * 80,
    ]
    
    return "\n".join(lines)


# ==============================================================================
# FUNCIÓN PRINCIPAL
# ==============================================================================

def main():
    """Función principal del script."""
    
    print_banner()
    
    # -------------------------------------------------------------------------
    # PASO 1: Verificar que existe el archivo de entrada
    # -------------------------------------------------------------------------
    print("\n" + "="*70)
    print("PASO 1: Verificando archivo de entrada")
    print("="*70)
    
    if not INPUT_FILE.exists():
        print("\n❌ ERROR: No se encontro el archivo de entrada:")
        print(f"   {INPUT_FILE}")
        print("\n   Asegurate de haber completed el Capitulo 1 primero.")
        print("   Ejecuta: python scripts/01_download_luca_data.py")
        return 1
    
    file_size = INPUT_FILE.stat().st_size
    print(f"✅ Archivo encontrado: {INPUT_FILE.name}")
    print(f"   Tamano: {file_size / 1024:.2f} KB")
    
    # -------------------------------------------------------------------------
    # PASO 2: Cargar el archivo Excel
    # -------------------------------------------------------------------------
    print("\n" + "="*70)
    print("PASO 2: Loading archivo Excel")
    print("="*70)
    
    try:
        # Intentar leer todas las hojas
        xlsx = pd.ExcelFile(INPUT_FILE, engine='openpyxl')
        sheet_names = xlsx.sheet_names
        print(f"   Hojas encontradas: {sheet_names}")
        
        # Leer la primera hoja (generateslmente contiene los datos principales)
        df = pd.read_excel(INPUT_FILE, sheet_name=0, engine='openpyxl')
        print("✅ Excel cargado correctamente")
        print(f"   Usando hoja: '{sheet_names[0]}'")
        
    except Exception as e:
        print(f"❌ ERROR al leer el archivo Excel: {str(e)}")
        return 1
    
    # Mostrar las primeras columnas
    print(f"\n   Columnas del archivo ({len(df.columns)} total):")
    for i, col in enumerate(df.columns[:10]):
        print(f"      {i+1}. {col}")
    if len(df.columns) > 10:
        print(f"      ... y {len(df.columns) - 10} mas")
    
    # -------------------------------------------------------------------------
    # PASO 3: Analizar estructura y encontrar columnas con KO
    # -------------------------------------------------------------------------
    print("\n" + "="*70)
    print("PASO 3: Analyzing estructura del archivo")
    print("="*70)
    
    column_info, ko_columns = analyze_excel_structure(df)
    
    if not ko_columns:
        print("\n⚠️ ADVERTENCIA: No se encontraron IDs KO en el archivo.")
        print("   El formato del archivo puede haber cambiado.")
        print("   Revisando contenido de las primeras filas...")
        print(df.head().to_string())
        return 1
    
    # -------------------------------------------------------------------------
    # PASO 4: Extraer todos los IDs KO
    # -------------------------------------------------------------------------
    print("\n" + "="*70)
    print("PASO 4: Extrayendo IDs KO")
    print("="*70)
    
    ko_ids, ko_details = extract_all_ko_ids(df, ko_columns)
    
    if not ko_ids:
        print("\n❌ ERROR: No se pudieron extractsr IDs KO.")
        return 1
    
    # -------------------------------------------------------------------------
    # PASO 5: Guardar results
    # -------------------------------------------------------------------------
    print("\n" + "="*70)
    print("PASO 5: Saving results")
    print("="*70)
    
    # 5a. Guardar lista de IDs KO (uno por línea)
    sorted_kos = sorted(ko_ids)
    with open(OUTPUT_KO_LIST, 'w', encoding='utf-8') as f:
        f.write('\n'.join(sorted_kos))
    print(f"✅ Lista de KOs guardada: {OUTPUT_KO_LIST}")
    print(f"   {len(sorted_kos)} IDs unicos")
    
    # 5b. Guardar detalles completos en JSON
    output_data = {
        "metadata": {
            "source_file": str(INPUT_FILE),
            "extraction_date": datetime.now().isoformat(),
            "total_ko_ids": len(ko_ids),
            "total_rows_with_ko": len(ko_details),
        },
        "ko_ids": sorted_kos,
        "details": ko_details,
    }
    
    with open(OUTPUT_KO_DETAILS, 'w', encoding='utf-8') as f:
        json.dump(output_data, f, indent=2, ensure_ascii=False)
    print(f"✅ Detalles guardados: {OUTPUT_KO_DETAILS}")
    
    # 5c. Guardar resumen
    summary = generateste_summary(ko_ids, ko_details, df)
    with open(OUTPUT_SUMMARY, 'w', encoding='utf-8') as f:
        f.write(summary)
    print(f"✅ Resumen guardado: {OUTPUT_SUMMARY}")
    
    # -------------------------------------------------------------------------
    # RESUMEN FINAL
    # -------------------------------------------------------------------------
    print("\n" + "="*70)
    print("RESUMEN FINAL")
    print("="*70)
    
    print("\n RESULTS DE LA EXTRACCION:")
    print(f"\n   - IDs KO unicos extraidos: {len(ko_ids)}")
    print(f"   - Filas procesadas: {len(df)}")
    print(f"   - Filas con al menos un KO: {len(ko_details)}")
    
    print("\n ARCHIVOS GENERADOS:")
    print(f"\n   1. {OUTPUT_KO_LIST}")
    print(f"      -> Lista simple de {len(ko_ids)} IDs (para Capitulo 3)")
    print(f"\n   2. {OUTPUT_KO_DETAILS}")
    print("      -> Detalles completos en formato JSON")
    print(f"\n   3. {OUTPUT_SUMMARY}")
    print("      -> Resumen estadistico legible")
    
    # Muestra de IDs
    sample = ", ".join(sorted_kos[:10])
    if len(sorted_kos) > 10:
        sample += "..."
    print(f"\n MUESTRA DE IDs EXTRAIDOS:")
    print(f"   {sample}")
    
    # Verificar si el número es razonable
    if len(ko_ids) < 100:
        print(f"\n⚠️ ADVERTENCIA: Se extrajeron solo {len(ko_ids)} IDs KO.")
        print("   El paper original reporta ~355 familias de proteinas.")
        print("   Esto puede ser normal si algunas entradas no tienen KO asignado.")
    elif len(ko_ids) > 500:
        print(f"\n⚠️ NOTA: Se extrajeron {len(ko_ids)} IDs KO.")
        print("   Esto es mas que las ~355 familias reportadas.")
        print("   Algunas filas pueden tener multiples KOs asignados.")
    
    print("\n" + "🎉" * 30)
    print("\n✅ CAPITULO 2 COMPLETADO EXITOSAMENTE!")
    print(f"\n   {len(ko_ids)} IDs KO extraidos y listos para downloadsr sequences")
    print("\n➡️  Siguiente paso: Ejecutar CAPITULO 3 (03_download_sequences.py)")
    print("   Este proceso downloadsra ~50,000 sequences y tardara 8-12 horas.")
    print("\n" + "🎉" * 30)
    
    return 0


# ==============================================================================
# PUNTO DE ENTRADA
# ==============================================================================

if __name__ == "__main__":
    try:
        exit_code = main()
        sys.exit(exit_code)
    except KeyboardInterrupt:
        print("\n\n⚠️ Proceso interrumpido por el usuario (Ctrl+C)")
        sys.exit(1)
    except Exception as e:
        print(f"\n❌ ERROR CRITICO: {str(e)}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
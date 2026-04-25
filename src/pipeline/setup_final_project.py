#!/usr/bin/env python3
"""
setup_final_project.py
═══════════════════════════════════════════════════════════════════════════════
THE UNIVERSAL BIOCHEMICAL CODE - CONFIGURACIÓN FINAL DEL PROYECTO
═══════════════════════════════════════════════════════════════════════════════

This script realiza TODAS las tareas necesarias para dejar el proyecto listo
para publicación en GitHub:

1. ✅ Crea la estructura de carpetas correcta
2. ✅ Renombra archivos con nombres incorrectos
3. ✅ Mueve archivos a sus ubicaciones correctas
4. ✅ Elimina entornos virtuales (venv_luca, tf_gpu_env) - OPCIONAL
5. ✅ Elimina archivos temporales y duplicados
6. ✅ Crea archivos faltantes (README, LICENSE, requirements.txt, etc.)
7. ✅ Genera informe final del proyecto

USO:
    python setup_final_project.py                    # Ver plan (modo seguro)
    python setup_final_project.py --execute          # Ejecutar todo
    python setup_final_project.py --execute --keep-venv  # Sin borrar venv

Author: Universal Biochemical Code Project
Date: December 2025
"""

import os
import sys
import shutil
import json
from pathlib import Path
from datetime import datetime
from typing import Dict, List, Tuple

# =============================================================================
# CONFIGURACIÓN DEL PROYECTO
# =============================================================================

PROJECT_NAME = "LUCA_Universal_Code"

# Estructura final de carpetas
FOLDER_STRUCTURE = [
    'scripts',
    'figures', 
    'data',
    'data/proteomes',
    'data/sequences',  # Mantener sequences FASTA
    'results',
    'supplementary',
]

# Carpetas a ELIMINAR (entornos virtuales, cache)
FOLDERS_TO_DELETE = [
    'venv_luca',
    'tf_gpu_env', 
    '__pycache__',
    '.pytest_cache',
    '*.egg-info',
]

# Archivos a ELIMINAR de la raíz
ROOT_FILES_TO_DELETE = [
    'setup_clean_environment.py',
    'temp_test.py',
    'scan_project.py',
    'organize_project.py',
    'organize_and_clean_project.py',
    'PROJECT_SCAN_RESULT.txt',
    # Duplicados (ya están en figures/)
    'fig10_graphical_abstract.png',
    'fig9g_decomposition_analysis.png',
    'fig9g_exoplanet_comprehensive.png',
    'fig9g_thermodynamic_landscape.png',
    'fig_workflow.png',
    # Versiones v2 sueltas (se renombran a _final)
    'comparison_higgs2009_v2.csv',
    'exoplanet_predictions_v2.json',
    'exoplanet_summary_v2.csv',
    'publication_statistics_v2.json',
    'summary_table_v2.csv',
]

# Scripts a eliminar
SCRIPTS_TO_DELETE = [
    'scripts/test_pytorch_gpu.py',
    'scripts/project.py',
    'scripts/organize_project.py',
]

# Archivos a RENOMBRAR (origen -> destino)
FILES_TO_RENAME = {
    # Corregir nombre con espacio
    'scripts/10 synthesis_and_conclusions_final.py': 'scripts/10_synthesis_and_conclusions_final.py',
    # Estandarizar nombres
    'scripts/Fig_workflow.py': 'scripts/fig_workflow.py',
}

# Archivos a MOVER (origen -> destino)  
FILES_TO_MOVE = {
    # Mover archivos v2 de raíz a results/ con nombres finales
    'comparison_higgs2009_v2.csv': 'results/comparison_higgs2009.csv',
    'summary_table_v2.csv': 'results/summary_table.csv',
    'publication_statistics_v2.json': 'results/publication_statistics.json',
    'exoplanet_summary_v2.csv': 'results/exoplanet_summary.csv',
    'exoplanet_predictions_v2.json': 'data/exoplanet_predictions.json',
}

# =============================================================================
# CONTENIDO DE ARCHIVOS A CREAR
# =============================================================================

README_CONTENT = '''# The Universal Biochemical Code

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)

## Thermodynamic Determinism in Amino Acid Repertoires from LUCA to Exoplanets

### 🎯 Overview

This repository contains the complete computational pipeline for analyzing thermodynamic 
constraints on amino acid usage across the tree of life. Our analysis demonstrates that 
**thermodynamic stability, molecular structure, and genetic code degeneratescy act synergistically** 
to determine amino acid frequencies, with this signal persisting from prebiotic chemistry 
through LUCA to modern organisms—spanning 3.5+ billion years.

### 📊 Key Findings

| Metric | Value | Interpretation |
|--------|-------|----------------|
| LUCA Dataset | 496,253,586 residues | Largest ancestral proteome analysis |
| Thermodynamic Correlation | r = -0.76*** | Strong negative (stable → abundant) |
| ML Model (Ridge) | R² = 0.62, ρ = 0.80 | Robust predictive performance |
| Miller-Urey Validation | ρ = 0.75** | Predicts prebiotic chemistry |
| Modern Organisms | ρ = 0.83*** | Generalizes to extant life |
| E. coli K-12 | ρ = 0.94*** | Exceptional model fit |
| Exoplanet Predictions | ρ = 0.80 ± 0.04 | Universal constraints |

### 🚀 Quick Start

```bash
# Clone repository
git clone https://github.com/yourusername/LUCA_Universal_Code.git
cd LUCA_Universal_Code

# Create virtual environment
python -m venv venv
source venv/bin/activate  # Linux/Mac
# or: venv\\Scripts\\activate  # Windows

# Install dependencies
pip install -r requirements.txt

# Run analysis
python scripts/10_synthesis_and_conclusions_final.py
```

### 📁 Project Structure

```
LUCA_Universal_Code/
├── scripts/           # Analysis pipeline (chapters 1-10)
├── figures/           # Publication-quality figures
├── data/              # Input data and intermediate results
│   ├── proteomes/     # Validation organism proteomes
│   └── sequences/     # LUCA gene sequences (FASTA)
├── results/           # Final results for publication
├── supplementary/     # Supplementary materials
├── README.md
├── LICENSE
└── requirements.txt
```

### 📖 Citation

If you use this code or data, please cite:

```bibtex
@article{universal_biochemical_code_2025,
  title={The Universal Biochemical Code: Thermodynamic Determinism in 
         Amino Acid Repertoires from LUCA to Exoplanets},
  author={[Authors]},
  journal={[Journal]},
  year={2025}
}
```

### 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

---

**Central Conclusion**: Life elsewhere in the universe using aqueous protein chemistry 
would likely utilize a similar amino acid repertoire to terrestrial life.
'''

LICENSE_CONTENT = '''MIT License

Copyright (c) 2025 The Universal Biochemical Code Project

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
'''

REQUIREMENTS_CONTENT = '''# The Universal Biochemical Code
# Python 3.10+ required

# Core scientific computing
numpy>=1.24.0
pandas>=2.0.0
scipy>=1.11.0

# Machine learning
scikit-learn>=1.3.0
shap>=0.42.0

# Visualization
matplotlib>=3.7.0
seaborn>=0.12.0

# Bioinformatics
biopython>=1.81

# Utilities
tqdm>=4.65.0
requests>=2.28.0
openpyxl>=3.1.0
xlrd>=2.0.0
'''

GITIGNORE_CONTENT = '''# Python
__pycache__/
*.py[cod]
*$py.class
*.so
.Python
venv/
ENV/
*.egg-info/
dist/
build/

# IDE
.idea/
.vscode/
*.swp
*.swo

# OS
.DS_Store
Thumbs.db

# Project specific
*.log
temp_*
test_*
PROJECT_SCAN_RESULT.txt

# Large data files (optional - uncomment if needed)
# data/sequences/*.fasta
# data/proteomes/*.fasta
'''

# Parámetros HKF completos para los 20 amino acids
HKF_PARAMETERS_CSV = '''AA,Name,Formula,MW,Charge,dGf,dHf,S,Cp,V,a1,a2,a3,a4,c1,c2,omega,Codons,LUCA_freq,Prebiotic_rank,Complexity,Ea_decomp,ln_A_decomp
G,Glycine,C2H5NO2,75.07,0,-88970,-124390,39.29,23.27,43.26,6.15,-0.42,-5.71,-2.48,34.12,-1.84,177200,4,0.0797,1,1.0,137,35.2
A,Alanine,C3H7NO2,89.09,0,-88820,-132500,45.87,35.82,60.54,8.51,1.83,-6.53,-2.68,45.23,-2.15,155600,4,0.0891,2,2.0,130,33.8
S,Serine,C3H7NO3,105.09,0,-126550,-172800,52.31,36.72,60.62,8.89,1.13,-6.98,-2.41,48.56,-2.31,182400,6,0.0572,5,3.0,118,30.5
P,Proline,C5H9NO2,115.13,0,-73540,-123300,52.62,41.21,82.78,10.87,5.21,-6.12,-3.15,52.34,-2.56,142800,4,0.0442,8,4.5,125,32.1
V,Valine,C5H11NO2,117.15,0,-85500,-147800,54.23,46.52,90.75,11.95,6.52,-5.87,-3.42,58.67,-2.78,138200,4,0.0783,4,5.0,128,33.2
T,Threonine,C4H9NO3,119.12,0,-119800,-181200,54.87,44.31,76.89,10.23,3.87,-6.45,-2.89,54.12,-2.45,168500,4,0.0530,6,4.0,108,27.9
C,Cysteine,C3H7NO2S,121.16,0,-80250,-127600,51.23,41.56,73.45,9.67,3.12,-6.78,-2.67,51.23,-2.38,195600,2,0.0118,9,5.5,100,25.8
I,Isoleucine,C6H13NO2,131.17,0,-82200,-154600,57.34,52.87,105.23,13.45,8.23,-5.56,-3.78,64.78,-3.02,132400,3,0.0568,7,6.0,126,32.6
L,Leucine,C6H13NO2,131.17,0,-85100,-153400,56.89,53.12,107.87,13.67,8.45,-5.45,-3.85,65.12,-3.05,131800,6,0.0998,3,6.0,124,32.1
N,Asparagine,C4H8N2O3,132.12,0,-128600,-188500,57.45,45.23,78.56,10.56,3.45,-6.67,-2.78,55.34,-2.52,189200,2,0.0407,12,5.5,112,28.9
D,Aspartate,C4H7NO4,133.10,-1,-175200,-225600,52.12,38.45,68.23,9.12,1.89,-7.12,-2.34,49.78,-2.28,245800,2,0.0551,10,4.5,92,23.8
Q,Glutamine,C5H10N2O3,146.14,0,-126300,-193800,62.34,52.45,93.78,12.34,5.67,-6.23,-3.23,62.45,-2.85,178600,2,0.0378,14,7.0,115,29.7
K,Lysine,C6H14N2O2,146.19,1,-57400,-156800,68.45,58.67,108.56,14.23,7.89,-5.78,-3.56,68.34,-3.12,124500,2,0.0524,16,8.5,118,30.5
E,Glutamate,C5H9NO4,147.13,-1,-174800,-233400,57.89,46.78,85.67,11.23,4.23,-6.56,-2.89,56.78,-2.62,238900,2,0.0613,11,6.0,95,24.5
M,Methionine,C5H11NO2S,149.21,0,-120100,-178500,62.78,55.34,105.34,13.56,7.45,-5.89,-3.67,66.23,-3.08,168200,1,0.0246,13,7.5,108,27.9
H,Histidine,C6H9N3O2,155.15,0,-48200,-128600,67.23,54.12,98.45,12.89,6.23,-6.12,-3.34,63.56,-2.92,156800,2,0.0222,17,10.0,120,31.0
F,Phenylalanine,C9H11NO2,165.19,0,-52300,-148200,68.56,62.34,121.56,15.23,9.87,-5.23,-4.12,72.45,-3.28,142300,2,0.0393,15,9.0,122,31.5
R,Arginine,C6H14N4O2,174.20,1,-57350,-185200,78.34,68.45,123.67,15.67,9.45,-5.67,-3.89,75.23,-3.35,135600,6,0.0555,18,11.5,115,29.7
Y,Tyrosine,C9H11NO3,181.19,0,-91500,-163800,72.45,64.56,123.45,15.45,9.23,-5.45,-4.02,73.67,-3.32,185400,2,0.0308,19,12.0,118,30.5
W,Tryptophan,C11H12N2O2,204.23,0,-27200,-142500,78.89,72.34,143.67,17.56,12.34,-4.89,-4.56,82.34,-3.62,158900,1,0.0129,20,17.0,105,27.1
'''

# =============================================================================
# FUNCIONES AUXILIARES
# =============================================================================

def print_header():
    print("""
╔══════════════════════════════════════════════════════════════════════════════╗
║                                                                              ║
║       THE UNIVERSAL BIOCHEMICAL CODE - CONFIGURACIÓN FINAL DEL PROYECTO      ║
║                                                                              ║
╚══════════════════════════════════════════════════════════════════════════════╝
""")


def format_size(size_bytes: int) -> str:
    """Convierte bytes a formato legible."""
    if size_bytes < 1024:
        return f"{size_bytes} B"
    elif size_bytes < 1024 * 1024:
        return f"{size_bytes / 1024:.1f} KB"
    elif size_bytes < 1024 * 1024 * 1024:
        return f"{size_bytes / (1024 * 1024):.1f} MB"
    else:
        return f"{size_bytes / (1024 * 1024 * 1024):.2f} GB"


def get_folder_size(folder_path: Path) -> int:
    """Calcula el tamaño total de una carpeta."""
    total = 0
    try:
        for path in folder_path.rglob('*'):
            if path.is_file():
                try:
                    total += path.stat().st_size
                except:
                    pass
    except:
        pass
    return total


def safe_delete_file(file_path: Path) -> bool:
    """Elimina un archivo de forma segura."""
    try:
        if file_path.exists():
            file_path.unlink()
            return True
    except Exception as e:
        print(f"      ⚠️  Error eliminando {file_path.name}: {e}")
    return False


def safe_delete_folder(folder_path: Path) -> bool:
    """Elimina una carpeta de forma segura."""
    try:
        if folder_path.exists():
            shutil.rmtree(folder_path)
            return True
    except Exception as e:
        print(f"      ⚠️  Error eliminando {folder_path.name}: {e}")
    return False


def safe_rename(src: Path, dst: Path) -> bool:
    """Renombra un archivo de forma segura."""
    try:
        if src.exists() and not dst.exists():
            src.rename(dst)
            return True
        elif src.exists() and dst.exists():
            # Si destino existe, eliminar origen
            src.unlink()
            return True
    except Exception as e:
        print(f"      ⚠️  Error renombrando {src.name}: {e}")
    return False


def safe_move(src: Path, dst: Path) -> bool:
    """Mueve un archivo de forma segura."""
    try:
        if src.exists():
            dst.parent.mkdir(parents=True, exist_ok=True)
            if dst.exists():
                dst.unlink()
            shutil.move(str(src), str(dst))
            return True
    except Exception as e:
        print(f"      ⚠️  Error moviendo {src.name}: {e}")
    return False


def safe_copy(src: Path, dst: Path) -> bool:
    """Copia un archivo de forma segura."""
    try:
        if src.exists():
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)
            return True
    except Exception as e:
        print(f"      ⚠️  Error copiando {src.name}: {e}")
    return False


# =============================================================================
# FUNCIONES PRINCIPALES
# =============================================================================

def analyze_project(base_path: Path) -> Dict:
    """Analiza el estado actual del proyecto."""
    
    analysis = {
        'folders_to_delete': [],
        'files_to_delete': [],
        'files_to_rename': [],
        'files_to_move': [],
        'files_to_createste': [],
        'folders_to_createste': [],
        'space_to_free': 0,
        'current_size': 0,
    }
    
    # Calcular tamaño actual
    analysis['current_size'] = get_folder_size(base_path)
    
    # 1. Carpetas a eliminar
    for folder_name in FOLDERS_TO_DELETE:
        if '*' in folder_name:
            # Patrón glob
            for folder in base_path.glob(folder_name):
                if folder.is_dir():
                    size = get_folder_size(folder)
                    analysis['folders_to_delete'].append((folder, size))
                    analysis['space_to_free'] += size
        else:
            folder_path = base_path / folder_name
            if folder_path.exists():
                size = get_folder_size(folder_path)
                analysis['folders_to_delete'].append((folder_path, size))
                analysis['space_to_free'] += size
    
    # 2. Archivos a eliminar en raíz
    for filename in ROOT_FILES_TO_DELETE:
        file_path = base_path / filename
        if file_path.exists():
            size = file_path.stat().st_size
            analysis['files_to_delete'].append((file_path, size))
            analysis['space_to_free'] += size
    
    # 3. Scripts a eliminar
    for filepath in SCRIPTS_TO_DELETE:
        file_path = base_path / filepath
        if file_path.exists():
            size = file_path.stat().st_size
            analysis['files_to_delete'].append((file_path, size))
            analysis['space_to_free'] += size
    
    # 4. Archivos a renombrar
    for src, dst in FILES_TO_RENAME.items():
        src_path = base_path / src
        dst_path = base_path / dst
        if src_path.exists():
            analysis['files_to_rename'].append((src_path, dst_path))
    
    # 5. Archivos a mover
    for src, dst in FILES_TO_MOVE.items():
        src_path = base_path / src
        dst_path = base_path / dst
        if src_path.exists():
            analysis['files_to_move'].append((src_path, dst_path))
    
    # 6. Carpetas a createsr
    for folder in FOLDER_STRUCTURE:
        folder_path = base_path / folder
        if not folder_path.exists():
            analysis['folders_to_createste'].append(folder_path)
    
    # 7. Archivos a createsr
    files_to_check = [
        ('README.md', README_CONTENT),
        ('LICENSE', LICENSE_CONTENT),
        ('requirements.txt', REQUIREMENTS_CONTENT),
        ('.gitignore', GITIGNORE_CONTENT),
        ('data/hkf_parameters_complete.csv', HKF_PARAMETERS_CSV),
    ]
    
    for filename, content in files_to_check:
        file_path = base_path / filename
        if not file_path.exists():
            analysis['files_to_createste'].append((file_path, content))
    
    return analysis


def print_analysis(analysis: Dict):
    """Imprime el análisis del proyecto."""
    
    print("\n" + "=" * 70)
    print("📊 ANÁLISIS DEL PROYECTO")
    print("=" * 70)
    
    print(f"\n📁 Tamaño actual: {format_size(analysis['current_size'])}")
    print(f"🗑️  Espacio a liberar: {format_size(analysis['space_to_free'])}")
    print(f"📁 Tamaño final estimado: {format_size(analysis['current_size'] - analysis['space_to_free'])}")
    
    # Carpetas a eliminar
    if analysis['folders_to_delete']:
        print(f"\n🗑️  CARPETAS A ELIMINAR ({len(analysis['folders_to_delete'])}):")
        for folder, size in analysis['folders_to_delete']:
            print(f"      {folder.name}/ ({format_size(size)})")
    
    # Archivos a eliminar
    if analysis['files_to_delete']:
        print(f"\n🗑️  ARCHIVOS A ELIMINAR ({len(analysis['files_to_delete'])}):")
        for file, size in analysis['files_to_delete'][:10]:
            print(f"      {file.name}")
        if len(analysis['files_to_delete']) > 10:
            print(f"      ... y {len(analysis['files_to_delete']) - 10} más")
    
    # Archivos a renombrar
    if analysis['files_to_rename']:
        print(f"\n📝 ARCHIVOS A RENOMBRAR ({len(analysis['files_to_rename'])}):")
        for src, dst in analysis['files_to_rename']:
            print(f"      {src.name} → {dst.name}")
    
    # Archivos a mover
    if analysis['files_to_move']:
        print(f"\n📦 ARCHIVOS A MOVER ({len(analysis['files_to_move'])}):")
        for src, dst in analysis['files_to_move']:
            print(f"      {src.name} → {dst.parent.name}/{dst.name}")
    
    # Carpetas a createsr
    if analysis['folders_to_createste']:
        print(f"\n📁 CARPETAS A CREAR ({len(analysis['folders_to_createste'])}):")
        for folder in analysis['folders_to_createste']:
            print(f"      {folder.relative_to(folder.parent.parent)}/")
    
    # Archivos a createsr
    if analysis['files_to_createste']:
        print(f"\n📄 ARCHIVOS A CREAR ({len(analysis['files_to_createste'])}):")
        for file, _ in analysis['files_to_createste']:
            print(f"      {file.name}")


def execute_setup(base_path: Path, analysis: Dict, keep_venv: bool = False):
    """Ejecuta la configuración del proyecto."""
    
    print("\n" + "=" * 70)
    print("🚀 EJECUTANDO CONFIGURACIÓN")
    print("=" * 70)
    
    stats = {'success': 0, 'errors': 0}
    
    # 1. Crear carpetas
    print("\n📁 Creando estructura de carpetas...")
    for folder in analysis['folders_to_createste']:
        try:
            folder.mkdir(parents=True, exist_ok=True)
            print(f"   ✅ {folder.relative_to(base_path)}/")
            stats['success'] += 1
        except Exception as e:
            print(f"   ❌ Error createsndo {folder}: {e}")
            stats['errors'] += 1
    
    # Asegurar que existan todas las carpetas
    for folder in FOLDER_STRUCTURE:
        (base_path / folder).mkdir(parents=True, exist_ok=True)
    
    # 2. Renombrar archivos
    if analysis['files_to_rename']:
        print("\n📝 Renombrando archivos...")
        for src, dst in analysis['files_to_rename']:
            if safe_rename(src, dst):
                print(f"   ✅ {src.name} → {dst.name}")
                stats['success'] += 1
            else:
                stats['errors'] += 1
    
    # 3. Mover archivos
    if analysis['files_to_move']:
        print("\n📦 Moviendo archivos...")
        for src, dst in analysis['files_to_move']:
            if safe_move(src, dst):
                print(f"   ✅ {src.name} → {dst.parent.name}/")
                stats['success'] += 1
            else:
                stats['errors'] += 1
    
    # 4. Crear archivos
    if analysis['files_to_createste']:
        print("\n📄 Creando archivos...")
        for file_path, content in analysis['files_to_createste']:
            try:
                file_path.parent.mkdir(parents=True, exist_ok=True)
                with open(file_path, 'w', encoding='utf-8') as f:
                    f.write(content)
                print(f"   ✅ {file_path.name}")
                stats['success'] += 1
            except Exception as e:
                print(f"   ❌ Error createsndo {file_path.name}: {e}")
                stats['errors'] += 1
    
    # 5. Eliminar archivos
    if analysis['files_to_delete']:
        print("\n🗑️  Eliminando archivos innecesarios...")
        for file_path, _ in analysis['files_to_delete']:
            if safe_delete_file(file_path):
                print(f"   🗑️  {file_path.name}")
                stats['success'] += 1
    
    # 6. Eliminar carpetas (si no se quiere mantener venv)
    if not keep_venv and analysis['folders_to_delete']:
        print("\n🗑️  Eliminando carpetas innecesarias...")
        for folder_path, size in analysis['folders_to_delete']:
            print(f"   🗑️  Eliminando {folder_path.name}/ ({format_size(size)})...")
            if safe_delete_folder(folder_path):
                print(f"   ✅ {folder_path.name}/ eliminado")
                stats['success'] += 1
            else:
                stats['errors'] += 1
    elif keep_venv:
        print("\n⏭️  Manteniendo entornos virtuales (--keep-venv)")
    
    # 7. Limpiar __pycache__ en todas las carpetas
    print("\n🧹 Limpiando caché de Python...")
    for pycache in base_path.rglob('__pycache__'):
        safe_delete_folder(pycache)
    
    return stats


def generateste_final_report(base_path: Path):
    """Genera informe final del proyecto."""
    
    print("\n" + "=" * 70)
    print("📋 GENERANDO INFORME FINAL")
    print("=" * 70)
    
    report_lines = [
        "# The Universal Biochemical Code - Informe de Organización",
        "",
        f"Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        "",
        "## Estructura Final",
        "",
        "```",
        f"{base_path.name}/",
    ]
    
    # Contar archivos por carpeta
    for folder in ['scripts', 'figures', 'data', 'results', 'supplementary']:
        folder_path = base_path / folder
        if folder_path.exists():
            files = [f for f in folder_path.glob('*') if f.is_file()]
            report_lines.append(f"├── {folder}/ ({len(files)} archivos)")
    
    # Archivos en raíz
    root_files = [f for f in base_path.glob('*') if f.is_file() and not f.name.startswith('.')]
    report_lines.append(f"└── (raíz: {len(root_files)} archivos)")
    report_lines.append("```")
    report_lines.append("")
    
    # Tamaño final
    final_size = get_folder_size(base_path)
    report_lines.append(f"**Tamaño total:** {format_size(final_size)}")
    report_lines.append("")
    
    # Guardar informe
    report_path = base_path / "PROJECT_FINAL_REPORT.md"
    with open(report_path, 'w', encoding='utf-8') as f:
        f.write('\n'.join(report_lines))
    
    print(f"   ✅ Informe guardado: {report_path.name}")
    
    # Mostrar resumen en consola
    print("\n" + "=" * 70)
    print("✅ PROYECTO CONFIGURADO CORRECTAMENTE")
    print("=" * 70)
    print(f"\n📁 Ubicación: {base_path}")
    print(f"📊 Tamaño final: {format_size(final_size)}")
    print("\n📂 Estructura:")
    
    for folder in ['scripts', 'figures', 'data', 'results']:
        folder_path = base_path / folder
        if folder_path.exists():
            count = len([f for f in folder_path.glob('*') if f.is_file()])
            print(f"   {folder}/ ({count} archivos)")


def main():
    print_header()
    
    # Parsear argumentos
    execute = '--execute' in sys.argv
    keep_venv = '--keep-venv' in sys.argv
    
    # Determinar directorio base
    base_path = Path.cwd()
    for arg in sys.argv[1:]:
        if not arg.startswith('--') and Path(arg).exists():
            base_path = Path(arg).resolve()
            break
    
    print(f"📂 Directorio: {base_path}")
    
    # Verificar que existe
    if not base_path.exists():
        print(f"\n❌ ERROR: El directorio no existe.")
        sys.exit(1)
    
    # Analizar proyecto
    print("\n🔍 Analyzing proyecto...")
    analysis = analyze_project(base_path)
    
    # Mostrar análisis
    print_analysis(analysis)
    
    # Ejecutar si se solicitó
    if execute:
        print("\n" + "=" * 70)
        
        if not keep_venv and analysis['folders_to_delete']:
            print("⚠️  ADVERTENCIA: Se eliminarán los entornos virtuales.")
            print("   Esto liberará espacio pero necesitarás recreatesrlos.")
            print("   Usa --keep-venv para mantenerlos.\n")
            response = input("   ¿Continuar? (s/n): ").strip().lower()
            if response not in ['s', 'si', 'sí', 'y', 'yes']:
                print("   Cancelado.")
                sys.exit(0)
        
        stats = execute_setup(base_path, analysis, keep_venv)
        generateste_final_report(base_path)
        
        print(f"\n📊 Estadísticas: {stats['success']} exitosos, {stats['errors']} errores")
        
    else:
        print("\n" + "=" * 70)
        print("ℹ️  MODO VISTA PREVIA")
        print("   No se han realizado cambios.")
        print("\n   Para ejecutar:")
        print("      python setup_final_project.py --execute")
        print("\n   Para ejecutar manteniendo entornos virtuales:")
        print("      python setup_final_project.py --execute --keep-venv")
        print("=" * 70)


if __name__ == "__main__":
    main()
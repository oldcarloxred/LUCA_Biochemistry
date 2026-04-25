#!/usr/bin/env python3
"""
create_environment.py
═══════════════════════════════════════════════════════════════════════════════
THE UNIVERSAL BIOCHEMICAL CODE - CREADOR DE ENTORNO VIRTUAL
═══════════════════════════════════════════════════════════════════════════════

Este script crea y configura el entorno virtual para el proyecto.

FUNCIONALIDADES:
1. Crea un entorno virtual nuevo (venv)
2. Instala todas las dependencias del requirements.txt
3. Verifica que las instalaciones sean correctas
4. Genera scripts de activación para diferentes sistemas

USO:
    python create_environment.py                    # Crear entorno 'venv'
    python create_environment.py --name mi_entorno  # Nombre personalizado
    python create_environment.py --gpu              # Incluir soporte GPU (PyTorch)

Autor: Universal Biochemical Code Project
Fecha: Diciembre 2025
"""

import os
import sys
import subprocess
import platform
from pathlib import Path

# =============================================================================
# CONFIGURACIÓN
# =============================================================================

DEFAULT_VENV_NAME = "venv"

# Dependencias base del proyecto
BASE_REQUIREMENTS = """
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
joblib>=1.3.0
"""

# Dependencias adicionales para GPU
GPU_REQUIREMENTS = """
# PyTorch with CUDA support
--index-url https://download.pytorch.org/whl/cu121
torch>=2.0.0
torchvision>=0.15.0
torchaudio>=2.0.0
"""

# =============================================================================
# FUNCIONES
# =============================================================================

def print_header():
    print("""
╔══════════════════════════════════════════════════════════════════════════════╗
║                                                                              ║
║       THE UNIVERSAL BIOCHEMICAL CODE - CREADOR DE ENTORNO VIRTUAL            ║
║                                                                              ║
╚══════════════════════════════════════════════════════════════════════════════╝
""")


def get_python_executable():
    """Obtiene el ejecutable de Python correcto."""
    return sys.executable


def check_python_version():
    """Verifica la versión de Python."""
    version = sys.version_info
    print(f"🐍 Python {version.major}.{version.minor}.{version.micro}")
    
    if version.major < 3 or (version.major == 3 and version.minor < 10):
        print("⚠️  ADVERTENCIA: Se recomienda Python 3.10 o superior")
        return False
    return True


def create_venv(venv_path: Path) -> bool:
    """Crea el entorno virtual."""
    print(f"\n📦 Creando entorno virtual: {venv_path.name}/")
    
    try:
        subprocess.run(
            [sys.executable, "-m", "venv", str(venv_path)],
            check=True,
            capture_output=True
        )
        print(f"   ✅ Entorno creado correctamente")
        return True
    except subprocess.CalledProcessError as e:
        print(f"   ❌ Error creando entorno: {e}")
        return False


def get_venv_python(venv_path: Path) -> Path:
    """Obtiene la ruta al Python del entorno virtual."""
    if platform.system() == "Windows":
        return venv_path / "Scripts" / "python.exe"
    else:
        return venv_path / "bin" / "python"


def get_venv_pip(venv_path: Path) -> Path:
    """Obtiene la ruta al pip del entorno virtual."""
    if platform.system() == "Windows":
        return venv_path / "Scripts" / "pip.exe"
    else:
        return venv_path / "bin" / "pip"


def upgrade_pip(venv_path: Path) -> bool:
    """Actualiza pip en el entorno virtual."""
    print("\n📦 Actualizando pip...")
    pip_path = get_venv_pip(venv_path)
    python_path = get_venv_python(venv_path)
    
    try:
        subprocess.run(
            [str(python_path), "-m", "pip", "install", "--upgrade", "pip"],
            check=True,
            capture_output=True
        )
        print("   ✅ pip actualizado")
        return True
    except subprocess.CalledProcessError as e:
        print(f"   ⚠️  Error actualizando pip: {e}")
        return False


def install_requirements(venv_path: Path, requirements_file: Path = None, 
                        requirements_text: str = None) -> bool:
    """Instala las dependencias."""
    pip_path = get_venv_pip(venv_path)
    
    if requirements_file and requirements_file.exists():
        print(f"\n📦 Instalando desde {requirements_file.name}...")
        cmd = [str(pip_path), "install", "-r", str(requirements_file)]
    elif requirements_text:
        print("\n📦 Instalando dependencias base...")
        # Crear archivo temporal
        temp_req = venv_path.parent / "temp_requirements.txt"
        with open(temp_req, 'w') as f:
            f.write(requirements_text)
        cmd = [str(pip_path), "install", "-r", str(temp_req)]
    else:
        print("   ❌ No hay requirements para instalar")
        return False
    
    try:
        # Ejecutar instalación mostrando progreso
        process = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            universal_newlines=True
        )
        
        for line in process.stdout:
            line = line.strip()
            if line.startswith("Successfully installed"):
                print(f"   ✅ {line}")
            elif line.startswith("Requirement already satisfied"):
                pass  # Silenciar
            elif "error" in line.lower() or "Error" in line:
                print(f"   ⚠️  {line}")
        
        process.wait()
        
        # Limpiar archivo temporal
        if requirements_text:
            temp_req = venv_path.parent / "temp_requirements.txt"
            if temp_req.exists():
                temp_req.unlink()
        
        if process.returncode == 0:
            print("   ✅ Dependencias instaladas correctamente")
            return True
        else:
            print("   ⚠️  Algunas dependencias podrían no haberse instalado")
            return False
            
    except Exception as e:
        print(f"   ❌ Error instalando dependencias: {e}")
        return False


def install_gpu_support(venv_path: Path) -> bool:
    """Instala soporte para GPU (PyTorch con CUDA)."""
    print("\n🎮 Instalando soporte GPU (PyTorch + CUDA)...")
    pip_path = get_venv_pip(venv_path)
    
    try:
        # Instalar PyTorch con CUDA
        subprocess.run(
            [str(pip_path), "install", "torch", "torchvision", "torchaudio",
             "--index-url", "https://download.pytorch.org/whl/cu121"],
            check=True,
            capture_output=True
        )
        print("   ✅ PyTorch con CUDA instalado")
        return True
    except subprocess.CalledProcessError as e:
        print(f"   ⚠️  Error instalando GPU support: {e}")
        print("   💡 Puedes instalarlo manualmente con:")
        print("      pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121")
        return False


def verify_installation(venv_path: Path) -> dict:
    """Verifica que las instalaciones sean correctas."""
    print("\n🔍 Verificando instalación...")
    python_path = get_venv_python(venv_path)
    
    packages_to_check = [
        ("numpy", "np"),
        ("pandas", "pd"),
        ("scipy", "scipy"),
        ("sklearn", "sklearn"),
        ("matplotlib", "plt"),
        ("seaborn", "sns"),
        ("Bio", "Bio"),
        ("shap", "shap"),
    ]
    
    results = {}
    
    for package, alias in packages_to_check:
        try:
            result = subprocess.run(
                [str(python_path), "-c", f"import {package}; print({package}.__version__)"],
                capture_output=True,
                text=True,
                timeout=30
            )
            if result.returncode == 0:
                version = result.stdout.strip()
                print(f"   ✅ {package}: {version}")
                results[package] = version
            else:
                print(f"   ❌ {package}: No instalado")
                results[package] = None
        except Exception as e:
            print(f"   ⚠️  {package}: Error verificando")
            results[package] = None
    
    return results


def create_activation_scripts(venv_path: Path, base_path: Path):
    """Crea scripts de activación convenientes."""
    print("\n📝 Creando scripts de activación...")
    
    venv_name = venv_path.name
    
    # Script para Windows (BAT)
    bat_content = f'''@echo off
echo Activando entorno virtual: {venv_name}
call "{venv_path}\\Scripts\\activate.bat"
echo.
echo Entorno activado. Para desactivar, escribe: deactivate
echo.
'''
    bat_path = base_path / f"activate_{venv_name}.bat"
    with open(bat_path, 'w') as f:
        f.write(bat_content)
    print(f"   ✅ {bat_path.name} (Windows)")
    
    # Script para Linux/Mac (SH)
    sh_content = f'''#!/bin/bash
echo "Activando entorno virtual: {venv_name}"
source "{venv_path}/bin/activate"
echo ""
echo "Entorno activado. Para desactivar, escribe: deactivate"
echo ""
'''
    sh_path = base_path / f"activate_{venv_name}.sh"
    with open(sh_path, 'w') as f:
        f.write(sh_content)
    # Hacer ejecutable en Unix
    try:
        os.chmod(sh_path, 0o755)
    except:
        pass
    print(f"   ✅ {sh_path.name} (Linux/Mac)")
    
    # Script para PowerShell
    ps_content = f'''Write-Host "Activando entorno virtual: {venv_name}"
& "{venv_path}\\Scripts\\Activate.ps1"
Write-Host ""
Write-Host "Entorno activado. Para desactivar, escribe: deactivate"
Write-Host ""
'''
    ps_path = base_path / f"activate_{venv_name}.ps1"
    with open(ps_path, 'w') as f:
        f.write(ps_content)
    print(f"   ✅ {ps_path.name} (PowerShell)")


def print_final_instructions(venv_path: Path, base_path: Path):
    """Imprime instrucciones finales."""
    venv_name = venv_path.name
    
    print("\n" + "=" * 70)
    print("✅ ENTORNO VIRTUAL CREADO CORRECTAMENTE")
    print("=" * 70)
    
    print(f"\n📁 Ubicación: {venv_path}")
    
    print("\n🚀 Para activar el entorno:")
    
    if platform.system() == "Windows":
        print(f"\n   CMD:")
        print(f"      {venv_name}\\Scripts\\activate.bat")
        print(f"\n   PowerShell:")
        print(f"      .\\{venv_name}\\Scripts\\Activate.ps1")
        print(f"\n   O usa el script:")
        print(f"      activate_{venv_name}.bat")
    else:
        print(f"\n   Bash/Zsh:")
        print(f"      source {venv_name}/bin/activate")
        print(f"\n   O usa el script:")
        print(f"      ./activate_{venv_name}.sh")
    
    print("\n📦 Para instalar dependencias adicionales:")
    print(f"   pip install <paquete>")
    
    print("\n🔄 Para desactivar:")
    print("   deactivate")
    
    print("\n" + "=" * 70)


def main():
    print_header()
    
    # Parsear argumentos
    venv_name = DEFAULT_VENV_NAME
    include_gpu = '--gpu' in sys.argv
    
    for i, arg in enumerate(sys.argv):
        if arg == '--name' and i + 1 < len(sys.argv):
            venv_name = sys.argv[i + 1]
    
    # Directorio base
    base_path = Path.cwd()
    venv_path = base_path / venv_name
    
    print(f"📂 Directorio: {base_path}")
    print(f"📦 Nombre del entorno: {venv_name}")
    if include_gpu:
        print("🎮 Soporte GPU: Sí (PyTorch + CUDA)")
    
    # Verificar Python
    check_python_version()
    
    # Verificar si ya existe
    if venv_path.exists():
        print(f"\n⚠️  El entorno '{venv_name}' ya existe.")
        response = input("   ¿Deseas eliminarlo y crear uno nuevo? (s/n): ").strip().lower()
        if response in ['s', 'si', 'sí', 'y', 'yes']:
            import shutil
            print(f"   🗑️  Eliminando {venv_name}/...")
            shutil.rmtree(venv_path)
        else:
            print("   Cancelado.")
            sys.exit(0)
    
    # Crear entorno
    if not create_venv(venv_path):
        sys.exit(1)
    
    # Actualizar pip
    upgrade_pip(venv_path)
    
    # Instalar dependencias
    requirements_file = base_path / "requirements.txt"
    if requirements_file.exists():
        install_requirements(venv_path, requirements_file=requirements_file)
    else:
        print("\n⚠️  No se encontró requirements.txt, instalando dependencias base...")
        install_requirements(venv_path, requirements_text=BASE_REQUIREMENTS)
    
    # Instalar GPU si se solicitó
    if include_gpu:
        install_gpu_support(venv_path)
    
    # Verificar instalación
    verify_installation(venv_path)
    
    # Crear scripts de activación
    create_activation_scripts(venv_path, base_path)
    
    # Instrucciones finales
    print_final_instructions(venv_path, base_path)


if __name__ == "__main__":
    main()

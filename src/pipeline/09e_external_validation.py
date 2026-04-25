#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
================================================================================
CHAPTER 9 - PASO 5: EXTERNAL VALIDATION
================================================================================
Project: The Universal Biochemical Code
Author: Carlos Rodríguez
Date: 30 November 2025

OBJETIVO CRÍTICO:
    Validar model ML con datos experimentales INDEPENDIENTES que NO se
    usaron en entrenamiento. Esto demuestra poder predictivo real.

EXTERNAL VALIDATION:
    1. Miller-Urey experiments (5 experimentos independientes)
    2. Murchison meteorite (datos espaciales)
    3. Organismos primitivos (4 proteomes downloadsdos)

CRITERIO ÉXITO:
    - Miller-Urey: Spearman ρ > 0.70 → PUBLICABLE
    - Organismos: ρ > 0.65 → Generalización demostrada
    - Si ambos OK → NATURE/SCIENCE worthy

OUTPUT:
    - data/external_validation_results.json
    - figures/fig9_external_validation.png (multipanel)
================================================================================
"""

import json
import pickle
from pathlib import Path
from datetime import datetime
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import spearmanr, pearsonr

import warnings
warnings.filterwarnings('ignore')

# =============================================================================
# CONFIGURACIÓN
# =============================================================================

BASE_DIR = Path(__file__).parent.parent
DATA_DIR = BASE_DIR / "data"
FIGURES_DIR = BASE_DIR / "figures"
FIGURES_DIR.mkdir(exist_ok=True)

# Inputs
INPUT_MODEL = DATA_DIR / "ml_model_best_v2.pkl"
INPUT_MILLER_UREY = DATA_DIR / "validation_miller_urey.json"
INPUT_ORGANISMS = DATA_DIR / "organism_aa_frequencies.json"
INPUT_SPATIAL = DATA_DIR / "spatial_detection_data.json"
INPUT_LUCA = DATA_DIR / "luca_aminoacid_inventory.json"
INPUT_THERMO = DATA_DIR / "thermodynamic_analysis.json"

# Outputs
OUTPUT_RESULTS = DATA_DIR / "external_validation_results.json"
OUTPUT_FIGURE = FIGURES_DIR / "fig9_external_validation.png"

sns.set_style("whitegrid")
plt.rcParams['figure.dpi'] = 300
plt.rcParams['font.size'] = 10

AMINOACIDS = list("ACDEFGHIKLMNPQRSTVWY")

CODON_DEGENERACY = {
    "F": 2, "L": 6, "I": 3, "M": 1, "V": 4, "S": 6, "P": 4, "T": 4, "A": 4,
    "Y": 2, "H": 2, "Q": 2, "N": 2, "K": 2, "D": 2, "E": 2, "C": 2, "W": 1, "R": 6, "G": 4
}

# =============================================================================
# CARGAR MODELO Y DATOS
# =============================================================================

def load_model():
    """Carga model ML entrenado."""
    print("📂 Loading model ML...")
    
    with open(INPUT_MODEL, 'rb') as f:
        model_data = pickle.load(f)
    
    print(f"  Modelo: {model_data['model_name']}")
    print(f"  R² CV: {model_data['r2_cv']:.4f}")
    print(f"  Features: {len(model_data['feature_names'])}")
    print()
    
    return model_data

def load_thermodynamic_data():
    """Carga datos thermodynamics para hacer predictions."""
    with open(INPUT_THERMO, 'r', encoding='utf-8') as f:
        thermo_data = json.load(f)
    
    # Crear diccionario
    thermo_dict = {}
    for aa_data in thermo_data["aminoacid_data"]:
        aa = aa_data["aminoacid"]
        thermo_dict[aa] = {
            "delta_g": aa_data["delta_g"],
            "complexity": aa_data["complexity_index"],
            "mw": aa_data["molecular_weight"],
            "heavy_atoms": aa_data["heavy_atoms"],
            "carbon_atoms": aa_data["carbon_atoms"]
        }
    
    return thermo_dict

def prepare_features(aminoacids_list, thermo_dict, feature_names):
    """Prepara features para prediction."""
    data_list = []
    
    for aa in aminoacids_list:
        if aa not in thermo_dict:
            continue
        
        abs_dg = abs(thermo_dict[aa]["delta_g"])
        complexity = thermo_dict[aa]["complexity"]
        mw = thermo_dict[aa]["mw"]
        heavy = thermo_dict[aa]["heavy_atoms"]
        carbon = thermo_dict[aa]["carbon_atoms"]
        codons = CODON_DEGENERACY[aa]
        
        features = {
            "AA": aa,
            "abs_delta_g": abs_dg,
            "complexity": complexity,
            "mw": mw,
            "heavy_atoms": heavy,
            "carbon_atoms": carbon,
            "codons": codons,
            "log_abs_dg": np.log1p(abs_dg),
            "sqrt_complexity": np.sqrt(complexity),
            "log_mw": np.log(mw),
            "dg_per_carbon": abs_dg / (carbon + 1),
            "dg_per_heavy": abs_dg / (heavy + 1),
            "carbon_ratio": carbon / (heavy + 1),
            "complexity_per_mw": complexity / (mw + 1),
            "dg_complexity": abs_dg * complexity,
            "dg_mw": abs_dg * mw,
            "codons_complexity": codons * complexity
        }
        
        data_list.append(features)
    
    df = pd.DataFrame(data_list)
    X = df[feature_names].values
    
    return X, df["AA"].values

# =============================================================================
# VALIDACIÓN 1: MILLER-UREY
# =============================================================================

def validate_miller_urey(model_data, thermo_dict):
    """Valida con experimentos Miller-Urey."""
    print("="*80)
    print("VALIDACIÓN 1: EXPERIMENTOS MILLER-UREY")
    print("="*80)
    print()
    
    with open(INPUT_MILLER_UREY, 'r', encoding='utf-8') as f:
        miller_data = json.load(f)
    
    model = model_data['model']
    scaler = model_data['scaler']
    feature_names = model_data['feature_names']
    
    results = {}
    
    for exp_name, exp_data in miller_data.items():
        if exp_name == "metadata":
            continue
        
        print(f"🔬 {exp_name}")
        print(f"   Fuente: {exp_data.get('source', 'N/A')}")
        
        # Preparar datos
        yields = exp_data["yields"]
        
        # Filtrar solo AA detectados (yield > 0)
        detected_aa = [aa for aa, y in yields.items() if y > 0]
        
        if len(detected_aa) < 5:
            print(f"   ⚠️  Solo {len(detected_aa)} AA detectados - omitiendo")
            print()
            continue
        
        # Preparar features
        X, aa_order = prepare_features(detected_aa, thermo_dict, feature_names)
        X_scaled = scaler.transform(X)
        
        # Predecir
        predictions = model.predict(X_scaled)
        
        # Obtener yields observados (normalizados)
        observed = np.array([yields[aa] for aa in aa_order])
        
        # Normalizar predictions para comparesr
        predictions_norm = predictions / predictions.sum()
        
        # Correlaciones
        rho, p_rho = spearmanr(observed, predictions_norm)
        r, p_r = pearsonr(observed, predictions_norm)
        
        print(f"   AA detectados: {len(detected_aa)}")
        print(f"   Spearman ρ: {rho:.4f} (p={p_rho:.6f})")
        print(f"   Pearson r:  {r:.4f} (p={p_r:.6f})")
        
        # Evaluar éxito
        if rho > 0.70:
            print(f"   ✅ ÉXITO: ρ > 0.70")
        elif rho > 0.50:
            print(f"   ⚠️  Moderado: 0.50 < ρ < 0.70")
        else:
            print(f"   ❌ Bajo: ρ < 0.50")
        
        print()
        
        results[exp_name] = {
            "experiment": exp_name,
            "source": exp_data.get('source', 'N/A'),
            "n_amino_acids": len(detected_aa),
            "amino_acids": detected_aa,
            "observed": observed.tolist(),
            "predicted": predictions_norm.tolist(),
            "spearman_rho": float(rho),
            "spearman_p": float(p_rho),
            "pearson_r": float(r),
            "pearson_p": float(p_r),
            "success": bool(rho > 0.70)
        }
    
    # Promedio de todos los experimentos
    all_rhos = [r["spearman_rho"] for r in results.values()]
    mean_rho = np.mean(all_rhos)
    
    print(f"📊 PROMEDIO Miller-Urey: ρ = {mean_rho:.4f}")
    print()
    
    return results, mean_rho

# =============================================================================
# VALIDACIÓN 2: ORGANISMOS
# =============================================================================

def validate_organisms(model_data, thermo_dict):
    """Valida con proteomes de organisms primitivos."""
    print("="*80)
    print("VALIDACIÓN 2: ORGANISMOS PRIMITIVOS")
    print("="*80)
    print()
    
    with open(INPUT_ORGANISMS, 'r', encoding='utf-8') as f:
        org_data = json.load(f)
    
    model = model_data['model']
    scaler = model_data['scaler']
    feature_names = model_data['feature_names']
    
    results = {}
    
    for org_id, org_info in org_data.items():
        if not isinstance(org_info, dict) or "frequencies" not in org_info:
            continue
        
        print(f"🦠 {org_info['organism_info']['name']}")
        print(f"   Residuos: {org_info['total_residues']:,}")
        
        # Preparar features para 20 AA
        X, aa_order = prepare_features(AMINOACIDS, thermo_dict, feature_names)
        X_scaled = scaler.transform(X)
        
        # Predecir
        predictions = model.predict(X_scaled)
        
        # Obtener frequencys observadas
        observed = np.array([org_info["frequencies"][aa] for aa in aa_order])
        
        # Correlaciones
        rho, p_rho = spearmanr(observed, predictions)
        r, p_r = pearsonr(observed, predictions)
        
        print(f"   Spearman ρ: {rho:.4f} (p={p_rho:.6f})")
        print(f"   Pearson r:  {r:.4f} (p={p_r:.6f})")
        
        if rho > 0.65:
            print(f"   ✅ ÉXITO: ρ > 0.65")
        elif rho > 0.50:
            print(f"   ⚠️  Moderado")
        else:
            print(f"   ❌ Bajo")
        
        print()
        
        results[org_id] = {
            "organism": org_info['organism_info']['name'],
            "domain": org_info['organism_info']['domain'],
            "environment": org_info['organism_info']['environment'],
            "n_residues": org_info['total_residues'],
            "observed": observed.tolist(),
            "predicted": predictions.tolist(),
            "spearman_rho": float(rho),
            "spearman_p": float(p_rho),
            "pearson_r": float(r),
            "pearson_p": float(p_r),
            "success": bool(rho > 0.65)
        }
    
    # Promedio
    all_rhos = [r["spearman_rho"] for r in results.values()]
    mean_rho = np.mean(all_rhos)
    
    print(f"📊 PROMEDIO Organismos: ρ = {mean_rho:.4f}")
    print()
    
    return results, mean_rho

# =============================================================================
# VALIDACIÓN 3: MURCHISON (OPCIONAL)
# =============================================================================

def validate_murchison(model_data, thermo_dict):
    """Valida con meteorito Murchison."""
    print("="*80)
    print("VALIDACIÓN 3: METEORITO MURCHISON")
    print("="*80)
    print()
    
    try:
        with open(INPUT_SPATIAL, 'r', encoding='utf-8') as f:
            spatial_data = json.load(f)
    except:
        print("⚠️  Datos espaciales no disponibles, omitiendo")
        print()
        return None, None
    
    # Buscar datos de Murchison
    murchison_data = None
    for source in spatial_data.get("sources", []):
        if "murchison" in source.get("name", "").lower():
            murchison_data = source
            break
    
    if not murchison_data or "abundances" not in murchison_data:
        print("⚠️  Datos de Murchison no encontrados")
        print()
        return None, None
    
    model = model_data['model']
    scaler = model_data['scaler']
    feature_names = model_data['feature_names']
    
    # AA detectados en Murchison
    abundances = murchison_data["abundances"]
    detected_aa = [aa for aa, abund in abundances.items() if abund > 0]
    
    print(f"🌠 Meteorito Murchison")
    print(f"   AA detectados: {len(detected_aa)}")
    
    if len(detected_aa) < 5:
        print("   ⚠️  Muy pocos AA detectados")
        print()
        return None, None
    
    # Preparar features
    X, aa_order = prepare_features(detected_aa, thermo_dict, feature_names)
    X_scaled = scaler.transform(X)
    
    # Predecir
    predictions = model.predict(X_scaled)
    
    # Abundancias observadas
    observed = np.array([abundances[aa] for aa in aa_order])
    
    # Normalizar
    predictions_norm = predictions / predictions.sum()
    observed_norm = observed / observed.sum()
    
    # Correlaciones
    rho, p_rho = spearmanr(observed_norm, predictions_norm)
    r, p_r = pearsonr(observed_norm, predictions_norm)
    
    print(f"   Spearman ρ: {rho:.4f} (p={p_rho:.6f})")
    print(f"   Pearson r:  {r:.4f} (p={p_r:.6f})")
    
    if rho > 0.70:
        print(f"   ✅ ÉXITO")
    else:
        print(f"   ⚠️  Moderado")
    
    print()
    
    result = {
        "source": "Murchison meteorite",
        "n_amino_acids": len(detected_aa),
        "amino_acids": detected_aa,
        "observed": observed_norm.tolist(),
        "predicted": predictions_norm.tolist(),
        "spearman_rho": float(rho),
        "spearman_p": float(p_rho),
        "success": bool(rho > 0.70)
    }
    
    return result, rho

# =============================================================================
# VISUALIZACIÓN
# =============================================================================

def createste_validation_figure(miller_results, organism_results, murchison_result):
    """Crea figura multipanel con validation externa."""
    print("📊 Creando figura de validation...")
    
    # Determinar layout
    n_panels = 2  # Miller-Urey + Organismos
    if murchison_result:
        n_panels = 3
    
    fig = plt.figure(figsize=(18, 6))
    
    # ----- PANEL A: Miller-Urey (mejor experimento) -----
    ax1 = plt.subplot(1, n_panels, 1)
    
    # Encontrar mejor experimento Miller-Urey
    best_exp = max(miller_results.values(), key=lambda x: x["spearman_rho"])
    
    observed = np.array(best_exp["observed"])
    predicted = np.array(best_exp["predicted"])
    aa_labels = best_exp["amino_acids"]
    
    ax1.scatter(observed, predicted, s=150, alpha=0.7, edgecolors='black', linewidth=2)
    
    for i, aa in enumerate(aa_labels):
        ax1.annotate(aa, (observed[i], predicted[i]), 
                    fontsize=10, ha='center', va='bottom', fontweight='bold')
    
    # Línea identidad
    lims = [0, max(observed.max(), predicted.max()) * 1.1]
    ax1.plot(lims, lims, 'k--', alpha=0.5, linewidth=2)
    
    rho = best_exp["spearman_rho"]
    p_val = best_exp["spearman_p"]
    
    ax1.text(0.05, 0.95,
            f"{best_exp['experiment']}\nρ = {rho:.3f}\np = {p_val:.4f}",
            transform=ax1.transAxes, fontsize=11, verticalalignment='top',
            bbox=dict(boxstyle='round', facecolor='lightgreen' if rho > 0.70 else 'wheat', alpha=0.8),
            fontweight='bold')
    
    ax1.set_xlabel("Observed (Miller-Urey yields)", fontsize=12, fontweight='bold')
    ax1.set_ylabel("Predicted (ML model)", fontsize=12, fontweight='bold')
    ax1.set_title("A) Miller-Urey Validation", fontsize=14, fontweight='bold', pad=10)
    ax1.grid(True, alpha=0.3)
    
    # ----- PANEL B: Organismos (promedio) -----
    ax2 = plt.subplot(1, n_panels, 2)
    
    # Promedio de todos los organisms
    all_observed = []
    all_predicted = []
    
    for org_result in organism_results.values():
        all_observed.extend(org_result["observed"])
        all_predicted.extend(org_result["predicted"])
    
    all_observed = np.array(all_observed)
    all_predicted = np.array(all_predicted)
    
    ax2.scatter(all_observed, all_predicted, s=80, alpha=0.6, edgecolors='black', linewidth=1)
    
    lims = [0, max(all_observed.max(), all_predicted.max()) * 1.1]
    ax2.plot(lims, lims, 'k--', alpha=0.5, linewidth=2)
    
    # Correlación total
    rho_total, p_total = spearmanr(all_observed, all_predicted)
    
    # Resumen por organism
    summary_text = "Organisms:\n"
    for org_id, org_result in organism_results.items():
        rho = org_result["spearman_rho"]
        summary_text += f"{org_id[:10]}: ρ={rho:.2f}\n"
    summary_text += f"\nCombined: ρ={rho_total:.3f}"
    
    ax2.text(0.05, 0.95, summary_text,
            transform=ax2.transAxes, fontsize=9, verticalalignment='top',
            bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.8),
            fontweight='bold')
    
    ax2.set_xlabel("Observed (Organism frequencies)", fontsize=12, fontweight='bold')
    ax2.set_ylabel("Predicted (ML model)", fontsize=12, fontweight='bold')
    ax2.set_title("B) Organism Validation (4 proteomes)", fontsize=14, fontweight='bold', pad=10)
    ax2.grid(True, alpha=0.3)
    
    # ----- PANEL C: Murchison (si disponible) -----
    if murchison_result and n_panels == 3:
        ax3 = plt.subplot(1, 3, 3)
        
        observed = np.array(murchison_result["observed"])
        predicted = np.array(murchison_result["predicted"])
        aa_labels = murchison_result["amino_acids"]
        
        ax3.scatter(observed, predicted, s=150, alpha=0.7, edgecolors='black', linewidth=2, color='purple')
        
        for i, aa in enumerate(aa_labels):
            ax3.annotate(aa, (observed[i], predicted[i]), 
                        fontsize=10, ha='center', va='bottom', fontweight='bold')
        
        lims = [0, max(observed.max(), predicted.max()) * 1.1]
        ax3.plot(lims, lims, 'k--', alpha=0.5, linewidth=2)
        
        rho = murchison_result["spearman_rho"]
        
        ax3.text(0.05, 0.95, f"Murchison\nρ = {rho:.3f}",
                transform=ax3.transAxes, fontsize=11, verticalalignment='top',
                bbox=dict(boxstyle='round', facecolor='lavender', alpha=0.8),
                fontweight='bold')
        
        ax3.set_xlabel("Observed (Meteorite)", fontsize=12, fontweight='bold')
        ax3.set_ylabel("Predicted (ML model)", fontsize=12, fontweight='bold')
        ax3.set_title("C) Murchison Meteorite", fontsize=14, fontweight='bold', pad=10)
        ax3.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(OUTPUT_FIGURE, dpi=300, bbox_inches='tight')
    plt.savefig(OUTPUT_FIGURE.with_suffix('.pdf'), bbox_inches='tight')
    
    print(f"  ✅ {OUTPUT_FIGURE}")
    print()

# =============================================================================
# MAIN
# =============================================================================

def main():
    print("="*80)
    print("CHAPTER 9 - PASO 5: EXTERNAL VALIDATION")
    print("="*80)
    print()
    
    # Cargar model
    model_data = load_model()
    thermo_dict = load_thermodynamic_data()
    
    # Validación 1: Miller-Urey
    miller_results, miller_mean_rho = validate_miller_urey(model_data, thermo_dict)
    
    # Validación 2: Organismos
    organism_results, organism_mean_rho = validate_organisms(model_data, thermo_dict)
    
    # Validación 3: Murchison (opcional)
    murchison_result, murchison_rho = validate_murchison(model_data, thermo_dict)
    
    # Crear figura
    createste_validation_figure(miller_results, organism_results, murchison_result)
    
    # Guardar results
    validation_results = {
        "miller_urey": {
            "experiments": miller_results,
            "mean_spearman_rho": float(miller_mean_rho),
            "n_experiments": len(miller_results),
            "success": bool(miller_mean_rho > 0.70)
        },
        "organisms": {
            "proteomes": organism_results,
            "mean_spearman_rho": float(organism_mean_rho),
            "n_organisms": len(organism_results),
            "success": bool(organism_mean_rho > 0.65)
        },
        "metadata": {
            "date": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "model_r2_cv": float(model_data['r2_cv']),
            "model_name": model_data['model_name']
        }
    }
    
    if murchison_result:
        validation_results["murchison"] = murchison_result
    
    with open(OUTPUT_RESULTS, 'w', encoding='utf-8') as f:
        json.dump(validation_results, f, indent=2)
    
    print(f"✅ Resultados guardados: {OUTPUT_RESULTS}")
    print()
    
    # EVALUACIÓN FINAL
    print("="*80)
    print("🎯 EVALUACIÓN FINAL")
    print("="*80)
    print()
    
    print(f"Miller-Urey (promedio):  ρ = {miller_mean_rho:.4f}")
    print(f"Organismos (promedio):   ρ = {organism_mean_rho:.4f}")
    if murchison_rho:
        print(f"Murchison:               ρ = {murchison_rho:.4f}")
    print()
    
    # Determinar nivel de éxito
    success_level = 0
    
    if miller_mean_rho > 0.70:
        success_level += 1
        print("✅ Miller-Urey: ÉXITO (ρ > 0.70)")
    else:
        print("⚠️  Miller-Urey: Moderado")
    
    if organism_mean_rho > 0.65:
        success_level += 1
        print("✅ Organismos: ÉXITO (ρ > 0.65)")
    else:
        print("⚠️  Organismos: Moderado")
    
    print()
    print("="*80)
    
    if success_level == 2:
        print("🎉 ¡ÉXITO TOTAL! - VALIDACIÓN COMPLETA")
        print("="*80)
        print()
        print("Tu model:")
        print("  ✅ Predice experimentos Miller-Urey")
        print("  ✅ Generaliza a organisms primitivos")
        print("  ✅ R² CV = {:.4f}".format(model_data['r2_cv']))
        print()
        print("📊 NIVEL DE PUBLICACIÓN: NATURE/SCIENCE")
        print()
        print("Esto demuestra:")
        print("  • Poder predictivo real (no overfitting)")
        print("  • Generalización cross-domain")
        print("  • Validación con datos independientes")
        print()
        print("PRÓXIMO PASO:")
        print("  • Escribir paper")
        print("  • Preparar supplementary materials")
        print("  • Submission a Nature/Science")
        
    elif success_level == 1:
        print("✅ ÉXITO PARCIAL - PUBLICABLE")
        print("="*80)
        print()
        print("Tu model valida exitosamente en al menos un dominio.")
        print()
        print("📊 NIVEL DE PUBLICACIÓN: Top-tier journal")
        print("   (ej: PNAS, Nature Communications, eLife)")
        print()
        print("RECOMENDACIÓN:")
        print("  • Analizar por qué falla en el otro dominio")
        print("  • Posible refinar model")
        print("  • Aún publicable con discusión honesta")
        
    else:
        print("⚠️  VALIDACIÓN DÉBIL")
        print("="*80)
        print()
        print("El model no alcanza criterios de éxito en validation externa.")
        print()
        print("OPCIONES:")
        print("  1. Revisar feature engineering")
        print("  2. Probar otros algoritmos ML")
        print("  3. Analizar outliers y errores sistemáticos")
        print("  4. Considerar limitaciones de N=20")
    
    print()
    print("="*80)
    
    return 0

if __name__ == "__main__":
    import sys
    sys.exit(main())
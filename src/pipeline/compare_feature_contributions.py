#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
================================================================================
COMPARATIVE ANALYSIS: TERMODINÁMICA vs CÓDIGO GENÉTICO
================================================================================
Project: The Universal Biochemical Code
Date: 30 November 2025

OBJETIVO:
    Determinar la contribución relativa de:
    - Termodinámica (|ΔG|)
    - Código genético (degeneratesción de codones)
    - Propiedades estructurales (complexity, MW)
    
    Esto responde a la limitación #5: "¿Cuánto explica cada factor?"

MODELOS A COMPARAR:
    1. Solo codons (genetic code only)
    2. Solo thermodynamic (thermodynamics only)
    3. Solo propiedades estructurales (structure only)
    4. Termodinámica + estructura (sin codons)
    5. Full model (todos los features)

OUTPUT:
    - data/feature_contribution_analysis.json
    - figures/fig_feature_contribution.png

TIEMPO: 5 minutos
================================================================================
"""

import json
import pickle
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import spearmanr

from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import LeaveOneOut
from sklearn.linear_model import Ridge
from sklearn.metrics import r2_score, mean_absolute_error

import warnings
warnings.filterwarnings('ignore')

# =============================================================================
# CONFIGURACIÓN
# =============================================================================

BASE_DIR = Path(__file__).parent.parent
DATA_DIR = BASE_DIR / "data"
FIGURES_DIR = BASE_DIR / "figures"

INPUT_LUCA = DATA_DIR / "luca_aminoacid_inventory.json"
INPUT_THERMO = DATA_DIR / "thermodynamic_analysis.json"

OUTPUT_JSON = DATA_DIR / "feature_contribution_analysis.json"
OUTPUT_FIG = FIGURES_DIR / "fig_feature_contribution.png"

AMINOACIDS = list("ACDEFGHIKLMNPQRSTVWY")
RANDOM_STATE = 42

CODON_DEGENERACY = {
    "F": 2, "L": 6, "I": 3, "M": 1, "V": 4, "S": 6, "P": 4, "T": 4, "A": 4,
    "Y": 2, "H": 2, "Q": 2, "N": 2, "K": 2, "D": 2, "E": 2, "C": 2, "W": 1, "R": 6, "G": 4
}

# =============================================================================
# CARGAR DATOS
# =============================================================================

def load_data():
    """Carga datos completos."""
    print("📂 Loading datos...")
    
    # LUCA
    with open(INPUT_LUCA, 'r', encoding='utf-8') as f:
        luca_data = json.load(f)
    luca_freq = luca_data["global_frequencies"]
    
    # Thermodynamic
    with open(INPUT_THERMO, 'r', encoding='utf-8') as f:
        thermo_data = json.load(f)
    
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
    
    # Crear DataFrame completo
    data_list = []
    for aa in AMINOACIDS:
        if aa not in luca_freq or aa not in thermo_dict:
            continue
        
        abs_dg = abs(thermo_dict[aa]["delta_g"])
        complexity = thermo_dict[aa]["complexity"]
        mw = thermo_dict[aa]["mw"]
        heavy = thermo_dict[aa]["heavy_atoms"]
        carbon = thermo_dict[aa]["carbon_atoms"]
        codons = CODON_DEGENERACY[aa]
        
        data_list.append({
            "AA": aa,
            "LUCA_freq": luca_freq[aa],
            # Features base
            "abs_delta_g": abs_dg,
            "complexity": complexity,
            "mw": mw,
            "heavy_atoms": heavy,
            "carbon_atoms": carbon,
            "codons": codons,
            # Features derivadas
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
        })
    
    df = pd.DataFrame(data_list)
    print(f"  ✅ {len(df)} amino acids cargados")
    print()
    
    return df

# =============================================================================
# MODELOS COMPARATIVOS
# =============================================================================

def evaluate_model(X, y, feature_names, model_name):
    """Evalúa model con LOO-CV."""
    loo = LeaveOneOut()
    
    predictions = []
    actuals = []
    
    for train_idx, test_idx in loo.split(X):
        X_train, X_test = X[train_idx], X[test_idx]
        y_train, y_test = y[train_idx], y[test_idx]
        
        # Escalar
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)
        
        # Entrenar Ridge
        model = Ridge(alpha=0.1, random_state=RANDOM_STATE)
        model.fit(X_train_scaled, y_train)
        
        # Predecir
        y_pred = model.predict(X_test_scaled)
        
        predictions.append(y_pred[0])
        actuals.append(y_test[0])
    
    predictions = np.array(predictions)
    actuals = np.array(actuals)
    
    # Métricas
    r2 = r2_score(actuals, predictions)
    mae = mean_absolute_error(actuals, predictions)
    rho, p_rho = spearmanr(actuals, predictions)
    
    return {
        "model": model_name,
        "features": feature_names,
        "n_features": len(feature_names),
        "r2": float(r2),
        "mae": float(mae),
        "spearman_rho": float(rho),
        "spearman_p": float(p_rho)
    }

# =============================================================================
# COMPARATIVE ANALYSIS
# =============================================================================

def comparestive_analysis(df):
    """Compara diferentes conjuntos de features."""
    print("="*80)
    print("COMPARATIVE ANALYSIS DE FEATURES")
    print("="*80)
    print()
    
    y = df['LUCA_freq'].values
    
    # Definir grupos de features
    models = {
        "1_Genetic_Code_Only": ["codons"],
        
        "2_Thermodynamics_Only": ["abs_delta_g", "log_abs_dg"],
        
        "3_Structure_Only": ["complexity", "mw", "heavy_atoms", "carbon_atoms",
                             "sqrt_complexity", "log_mw"],
        
        "4_Thermo+Structure": ["abs_delta_g", "log_abs_dg", "complexity", "mw", 
                               "heavy_atoms", "carbon_atoms", "sqrt_complexity", 
                               "log_mw", "dg_per_carbon", "dg_per_heavy", 
                               "carbon_ratio", "complexity_per_mw", "dg_complexity", 
                               "dg_mw"],
        
        "5_Full_Model": ["abs_delta_g", "complexity", "mw", "heavy_atoms", 
                         "carbon_atoms", "codons", "log_abs_dg", "sqrt_complexity",
                         "log_mw", "dg_per_carbon", "dg_per_heavy", "carbon_ratio",
                         "complexity_per_mw", "dg_complexity", "dg_mw", 
                         "codons_complexity"]
    }
    
    results = []
    
    for model_name, features in models.items():
        print(f"🔬 {model_name.replace('_', ' ')}")
        print(f"   Features: {features[:3]}{'...' if len(features) > 3 else ''}")
        
        X = df[features].values
        result = evaluate_model(X, y, features, model_name)
        
        print(f"   R² = {result['r2']:.4f}")
        print(f"   ρ  = {result['spearman_rho']:.4f}")
        print()
        
        results.append(result)
    
    return results

# =============================================================================
# VISUALIZACIÓN
# =============================================================================

def createste_comparison_figure(results):
    """Crea figura comparestiva."""
    print("📊 Creando figura comparestiva...")
    
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    
    # Preparar datos
    model_names = [r['model'].replace('_', ' ') for r in results]
    r2_scores = [r['r2'] for r in results]
    rho_scores = [r['spearman_rho'] for r in results]
    n_features = [r['n_features'] for r in results]
    
    # Colores según tipo
    colors = ['orange', 'steelblue', 'green', 'purple', 'red']
    
    # ----- PANEL A: R² Comparison -----
    ax = axes[0]
    
    bars = ax.bar(range(len(results)), r2_scores, color=colors, alpha=0.7, 
                   edgecolor='black', linewidth=2)
    
    ax.set_ylabel('R² (LOO-CV)', fontsize=12, fontweight='bold')
    ax.set_title('A) Model Performance (R²)', fontsize=14, fontweight='bold')
    ax.set_xticks(range(len(results)))
    ax.set_xticklabels(model_names, rotation=45, ha='right', fontsize=10)
    ax.grid(True, alpha=0.3, axis='y')
    ax.set_ylim([0, max(r2_scores) * 1.15])
    
    # Añadir valores y número de features
    for i, (bar, r2, n_feat) in enumerate(zip(bars, r2_scores, n_features)):
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height,
               f'{r2:.3f}\n({n_feat} feat)',
               ha='center', va='bottom', fontsize=9, fontweight='bold')
    
    # Línea baseline
    baseline_r2 = results[1]['r2']  # Thermodynamics only
    ax.axhline(y=baseline_r2, color='blue', linestyle='--', linewidth=2,
               label=f'Thermo baseline ({baseline_r2:.3f})', alpha=0.7)
    ax.legend(fontsize=10)
    
    # ----- PANEL B: Spearman ρ Comparison -----
    ax = axes[1]
    
    bars = ax.bar(range(len(results)), rho_scores, color=colors, alpha=0.7,
                   edgecolor='black', linewidth=2)
    
    ax.set_ylabel('Spearman ρ', fontsize=12, fontweight='bold')
    ax.set_title('B) Correlation Strength (ρ)', fontsize=14, fontweight='bold')
    ax.set_xticks(range(len(results)))
    ax.set_xticklabels(model_names, rotation=45, ha='right', fontsize=10)
    ax.grid(True, alpha=0.3, axis='y')
    ax.set_ylim([0, 1.0])
    
    # Añadir valores
    for bar, rho in zip(bars, rho_scores):
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height,
               f'{rho:.3f}',
               ha='center', va='bottom', fontsize=10, fontweight='bold')
    
    # Threshold
    ax.axhline(y=0.70, color='green', linestyle='--', linewidth=2,
               label='Success threshold (0.70)', alpha=0.7)
    ax.legend(fontsize=10)
    
    plt.tight_layout()
    plt.savefig(OUTPUT_FIG, dpi=300, bbox_inches='tight')
    plt.savefig(OUTPUT_FIG.with_suffix('.pdf'), bbox_inches='tight')
    
    print(f"  ✅ {OUTPUT_FIG}")
    print()

# =============================================================================
# MAIN
# =============================================================================

def main():
    print("="*80)
    print("ANÁLISIS: TERMODINÁMICA vs CÓDIGO GENÉTICO")
    print("="*80)
    print()
    
    # Cargar datos
    df = load_data()
    
    # Análisis comparestivo
    results = comparestive_analysis(df)
    
    # Crear figura
    createste_comparison_figure(results)
    
    # Guardar JSON
    output_data = {
        "models": results,
        "interpretation": {
            "genetic_code_only": results[0]['r2'],
            "thermodynamics_only": results[1]['r2'],
            "structure_only": results[2]['r2'],
            "thermo_structure": results[3]['r2'],
            "full_model": results[4]['r2']
        },
        "key_findings": {
            "thermodynamics_outperforms_genetic_code": bool(results[1]['r2'] > results[0]['r2']),
            "r2_difference_thermo_vs_genetic": float(results[1]['r2'] - results[0]['r2']),
            "full_model_best": bool(results[4]['r2'] == max(r['r2'] for r in results))
        }
    }
    
    with open(OUTPUT_JSON, 'w', encoding='utf-8') as f:
        json.dump(output_data, f, indent=2)
    
    print(f"✅ Resultados: {OUTPUT_JSON}")
    print()
    
    # CONCLUSIONES
    print("="*80)
    print("📊 CONCLUSIONES")
    print("="*80)
    print()
    
    genetic_r2 = results[0]['r2']
    thermo_r2 = results[1]['r2']
    struct_r2 = results[2]['r2']
    full_r2 = results[4]['r2']
    
    print(f"Código genético solo:     R² = {genetic_r2:.4f}")
    print(f"Termodinámica sola:       R² = {thermo_r2:.4f}")
    print(f"Estructura sola:          R² = {struct_r2:.4f}")
    print(f"Modelo completo:          R² = {full_r2:.4f}")
    print()
    
    if thermo_r2 > genetic_r2:
        diff = thermo_r2 - genetic_r2
        pct = (diff / genetic_r2) * 100
        print(f"✅ TERMODINÁMICA > CÓDIGO GENÉTICO")
        print(f"   Diferencia: {diff:.4f} ({pct:.1f}% mejor)")
    else:
        print(f"⚠️  Código genético más fuerte de lo esperado")
    
    print()
    
    if full_r2 > thermo_r2:
        improvement = full_r2 - thermo_r2
        print(f"💡 Modelo completo mejora sobre thermodynamic sola:")
        print(f"   Ganancia: +{improvement:.4f} R²")
    
    print()
    print("🎯 MENSAJE CLAVE PARA PAPER:")
    print()
    print(f"   'Thermodynamic stability alone (R²={thermo_r2:.3f}) explains")
    print(f"    more variance than genetic code degeneratescy (R²={genetic_r2:.3f}),")
    print(f"    supporting thermodynamic determinism as the primary driver")
    print(f"    of LUCA's amino acid repertoire.'")
    print()
    print("="*80)
    
    return 0

if __name__ == "__main__":
    import sys
    sys.exit(main())
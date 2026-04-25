#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
================================================================================
CHAPTER 9 - PASO 6: INTERPRETABILITY DEL MODELO (SHAP)
================================================================================
Project: The Universal Biochemical Code
Author: Carlos Rodríguez
Date: 30 November 2025

OBJETIVO:
    Hacer el model ML INTERPRETABLE usando SHAP (SHapley Additive exPlanations).
    Esto responde: ¿QUÉ features contribuyen más a cada prediction?

ANÁLISIS:
    1. SHAP values globales (feature importance promedio)
    2. SHAP values por amino acid (explicaciones individuales)
    3. Partial dependence plots (relaciones no-lineales)
    4. Feature interactions (sinergias)

BENEFICIO:
    - Reviewers AMAN interpretabilidad
    - Demuestra que model no es "black box"
    - Identifica drivers específicos para cada AA

OUTPUT:
    - data/shap_analysis.json
    - figures/fig9_shap_analysis.png (4 paneles)

NOTA: SHAP puede tardar ~5 min con LOO-CV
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

from sklearn.preprocessing import StandardScaler
from sklearn.inspection import PartialDependenceDisplay

import warnings
warnings.filterwarnings('ignore')

# SHAP puede no estar instalado
try:
    import shap
    SHAP_AVAILABLE = True
except ImportError:
    SHAP_AVAILABLE = False
    print("⚠️  SHAP no instalado. Instalando...")
    import subprocess
    subprocess.check_call(['pip', 'install', 'shap', '--break-system-packages'])
    import shap
    SHAP_AVAILABLE = True

# =============================================================================
# CONFIGURACIÓN
# =============================================================================

BASE_DIR = Path(__file__).parent.parent
DATA_DIR = BASE_DIR / "data"
FIGURES_DIR = BASE_DIR / "figures"

INPUT_MODEL = DATA_DIR / "ml_model_best_v2.pkl"
INPUT_LUCA = DATA_DIR / "luca_aminoacid_inventory.json"
INPUT_THERMO = DATA_DIR / "thermodynamic_analysis.json"

OUTPUT_JSON = DATA_DIR / "shap_analysis.json"
OUTPUT_FIG = FIGURES_DIR / "fig9_shap_analysis.png"

AMINOACIDS = list("ACDEFGHIKLMNPQRSTVWY")

CODON_DEGENERACY = {
    "F": 2, "L": 6, "I": 3, "M": 1, "V": 4, "S": 6, "P": 4, "T": 4, "A": 4,
    "Y": 2, "H": 2, "Q": 2, "N": 2, "K": 2, "D": 2, "E": 2, "C": 2, "W": 1, "R": 6, "G": 4
}

# =============================================================================
# CARGAR DATOS Y MODELO
# =============================================================================

def load_data():
    """Carga datos completos para SHAP."""
    print("📂 Loading datos y model...")
    
    # Modelo
    with open(INPUT_MODEL, 'rb') as f:
        model_data = pickle.load(f)
    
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
    
    # Crear DataFrame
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
        })
    
    df = pd.DataFrame(data_list)
    
    print(f"  Modelo: {model_data['model_name']}")
    print(f"  Features: {len(model_data['feature_names'])}")
    print(f"  Amino acids: {len(df)}")
    print()
    
    return model_data, df

# =============================================================================
# SHAP ANALYSIS
# =============================================================================

def compute_shap_values(model_data, df):
    """Calcula SHAP values para interpretar model."""
    print("="*80)
    print("ANÁLISIS SHAP (puede tardar ~5 min)")
    print("="*80)
    print()
    
    model = model_data['model']
    scaler = model_data['scaler']
    feature_names = model_data['feature_names']
    
    # Preparar datos
    X = df[feature_names].values
    X_scaled = scaler.transform(X)
    
    # Crear explainer
    print("🔬 Creando SHAP explainer...")
    
    # Para models lineales (Ridge), usar LinearExplainer
    if model_data['model_name'] in ['Ridge', 'ElasticNet', 'Lasso']:
        explainer = shap.LinearExplainer(model, X_scaled, feature_perturbation="interventional")
        shap_values = explainer.shap_values(X_scaled)
        
    else:
        # Para otros models, usar KernelExplainer (más lento pero funciona con todo)
        explainer = shap.KernelExplainer(model.predict, X_scaled)
        shap_values = explainer.shap_values(X_scaled)
    
    print("  ✅ SHAP values calculatesdos")
    print()
    
    # SHAP values es una matriz (n_samples, n_features)
    # Cada fila corresponde a un AA, cada columna a un feature
    
    return shap_values, explainer, X_scaled, feature_names

# =============================================================================
# ANÁLISIS GLOBAL
# =============================================================================

def global_feature_importance(shap_values, feature_names):
    """Calcula importancia global de features."""
    print("📊 Importancia global de features (promedio |SHAP|)...")
    
    # Importancia = promedio del valor absoluto de SHAP
    importance = np.abs(shap_values).mean(axis=0)
    
    # Crear DataFrame
    importance_df = pd.DataFrame({
        'feature': feature_names,
        'importance': importance
    }).sort_values('importance', ascending=False)
    
    print()
    print("Top 5 features más importantes:")
    for i, row in importance_df.head(5).iterrows():
        print(f"  {i+1}. {row['feature']:20s} → {row['importance']:.4f}")
    print()
    
    return importance_df

# =============================================================================
# ANÁLISIS POR AMINOÁCIDO
# =============================================================================

def per_aminoacid_analysis(shap_values, feature_names, df):
    """Analiza qué features explican cada amino acid."""
    print("🔍 Análisis por amino acid...")
    
    aa_explanations = []
    
    for i, aa in enumerate(df['AA'].values):
        # SHAP values para este AA
        aa_shap = shap_values[i, :]
        
        # Feature más importante (valor absoluto mayor)
        top_feature_idx = np.argmax(np.abs(aa_shap))
        top_feature = feature_names[top_feature_idx]
        top_value = aa_shap[top_feature_idx]
        
        aa_explanations.append({
            'amino_acid': aa,
            'luca_freq': float(df.iloc[i]['LUCA_freq']),
            'top_feature': top_feature,
            'top_shap_value': float(top_value),
            'all_shap_values': {feat: float(val) for feat, val in zip(feature_names, aa_shap)}
        })
    
    # Mostrar ejemplos
    print()
    print("Ejemplos de explicaciones individuales:")
    for aa_exp in aa_explanations[:3]:
        aa = aa_exp['amino_acid']
        feat = aa_exp['top_feature']
        val = aa_exp['top_shap_value']
        direction = "aumenta" if val > 0 else "disminuye"
        print(f"  {aa}: '{feat}' {direction} frequency (SHAP={val:.4f})")
    print()
    
    return aa_explanations

# =============================================================================
# VISUALIZACIÓN
# =============================================================================

def createste_shap_figure(shap_values, feature_names, X_scaled, df, importance_df):
    """Crea figura con 4 paneles de análisis SHAP."""
    print("📊 Creando figura SHAP...")
    
    fig = plt.figure(figsize=(18, 12))
    
    # ----- PANEL A: Feature Importance (Bar plot) -----
    ax1 = plt.subplot(2, 2, 1)
    
    top_n = 10
    top_features = importance_df.head(top_n)
    
    colors = plt.cm.viridis(np.linspace(0.3, 0.9, len(top_features)))
    bars = ax1.barh(range(len(top_features)), top_features['importance'], 
                     color=colors, alpha=0.8, edgecolor='black', linewidth=1.5)
    
    ax1.set_yticks(range(len(top_features)))
    ax1.set_yticklabels(top_features['feature'], fontsize=10, fontweight='bold')
    ax1.invert_yaxis()
    ax1.set_xlabel('Mean |SHAP value|', fontsize=12, fontweight='bold')
    ax1.set_title('A) Global Feature Importance', fontsize=14, fontweight='bold', pad=10)
    ax1.grid(True, alpha=0.3, axis='x')
    
    # Añadir valores
    for i, (bar, val) in enumerate(zip(bars, top_features['importance'])):
        ax1.text(val, bar.get_y() + bar.get_height()/2, 
                f'{val:.4f}', ha='left', va='center', fontsize=9, fontweight='bold')
    
    # ----- PANEL B: SHAP Summary Plot (Beeswarm) -----
    ax2 = plt.subplot(2, 2, 2)
    
    # Summary plot muestra distribución de SHAP values
    # Para cada feature, puntos = AAs, color = valor del feature
    
    # Seleccionar top features para claridad
    top_indices = [list(feature_names).index(f) for f in top_features['feature'].values[:8]]
    
    shap_subset = shap_values[:, top_indices]
    X_subset = X_scaled[:, top_indices]
    feature_subset = [feature_names[i] for i in top_indices]
    
    # Crear scatter plot manualmente (versión simplificada de beeswarm)
    for i, feat in enumerate(feature_subset):
        shap_vals = shap_subset[:, i]
        x_vals = X_subset[:, i]
        
        # Normalizar x_vals para color
        x_norm = (x_vals - x_vals.min()) / (x_vals.max() - x_vals.min() + 1e-10)
        
        # Scatter
        sc = ax2.scatter(shap_vals, [i] * len(shap_vals), 
                        c=x_norm, cmap='coolwarm', s=60, alpha=0.7, 
                        edgecolors='black', linewidth=0.5)
    
    ax2.set_yticks(range(len(feature_subset)))
    ax2.set_yticklabels(feature_subset, fontsize=10, fontweight='bold')
    ax2.set_xlabel('SHAP value (impact on prediction)', fontsize=12, fontweight='bold')
    ax2.set_title('B) SHAP Value Distribution', fontsize=14, fontweight='bold', pad=10)
    ax2.axvline(x=0, color='gray', linestyle='--', linewidth=2, alpha=0.5)
    ax2.grid(True, alpha=0.3, axis='x')
    
    # Colorbar
    cbar = plt.colorbar(sc, ax=ax2)
    cbar.set_label('Feature value\n(low → high)', fontsize=10, fontweight='bold')
    
    # ----- PANEL C: Individual AA Explanations (Waterfall) -----
    ax3 = plt.subplot(2, 2, 3)
    
    # Mostrar explicación para un AA específico (ej: Leucina, más abundante)
    leu_idx = df[df['AA'] == 'L'].index[0]
    leu_shap = shap_values[leu_idx, :]
    
    # Ordenar features por |SHAP|
    sorted_idx = np.argsort(np.abs(leu_shap))[::-1][:8]
    
    sorted_features = [feature_names[i] for i in sorted_idx]
    sorted_values = leu_shap[sorted_idx]
    
    colors_waterfall = ['green' if v > 0 else 'red' for v in sorted_values]
    
    bars = ax3.barh(range(len(sorted_features)), sorted_values, 
                     color=colors_waterfall, alpha=0.7, edgecolor='black', linewidth=1.5)
    
    ax3.set_yticks(range(len(sorted_features)))
    ax3.set_yticklabels(sorted_features, fontsize=10, fontweight='bold')
    ax3.invert_yaxis()
    ax3.set_xlabel('SHAP value', fontsize=12, fontweight='bold')
    ax3.set_title(f"C) Example: Leucine (L) Explanation", fontsize=14, fontweight='bold', pad=10)
    ax3.axvline(x=0, color='black', linestyle='-', linewidth=2)
    ax3.grid(True, alpha=0.3, axis='x')
    
    # Añadir valores
    for bar, val in zip(bars, sorted_values):
        x_pos = val + (0.001 if val > 0 else -0.001)
        ha = 'left' if val > 0 else 'right'
        ax3.text(x_pos, bar.get_y() + bar.get_height()/2, 
                f'{val:.4f}', ha=ha, va='center', fontsize=9, fontweight='bold')
    
    # ----- PANEL D: Feature Interactions (Scatter) -----
    ax4 = plt.subplot(2, 2, 4)
    
    # Mostrar relación entre top 2 features y SHAP
    top_feat1 = top_features['feature'].values[0]
    top_feat2 = top_features['feature'].values[1]
    
    idx1 = list(feature_names).index(top_feat1)
    idx2 = list(feature_names).index(top_feat2)
    
    x_vals = X_scaled[:, idx1]
    y_vals = X_scaled[:, idx2]
    shap_total = np.abs(shap_values).sum(axis=1)
    
    sc = ax4.scatter(x_vals, y_vals, c=shap_total, cmap='viridis', 
                     s=150, alpha=0.7, edgecolors='black', linewidth=1.5)
    
    # Añadir labels de AA
    for i, aa in enumerate(df['AA'].values):
        ax4.annotate(aa, (x_vals[i], y_vals[i]), 
                    fontsize=9, ha='center', va='bottom', fontweight='bold')
    
    ax4.set_xlabel(f'{top_feat1} (scaled)', fontsize=12, fontweight='bold')
    ax4.set_ylabel(f'{top_feat2} (scaled)', fontsize=12, fontweight='bold')
    ax4.set_title('D) Top Feature Interaction', fontsize=14, fontweight='bold', pad=10)
    ax4.grid(True, alpha=0.3)
    
    cbar = plt.colorbar(sc, ax=ax4)
    cbar.set_label('Total |SHAP|', fontsize=10, fontweight='bold')
    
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
    print("CHAPTER 9 - PASO 6: INTERPRETABILITY (SHAP)")
    print("="*80)
    print()
    
    if not SHAP_AVAILABLE:
        print("❌ SHAP no disponible. Instala con: pip install shap")
        return 1
    
    # Cargar datos
    model_data, df = load_data()
    
    # Calcular SHAP values
    shap_values, explainer, X_scaled, feature_names = compute_shap_values(model_data, df)
    
    # Análisis global
    importance_df = global_feature_importance(shap_values, feature_names)
    
    # Análisis por AA
    aa_explanations = per_aminoacid_analysis(shap_values, feature_names, df)
    
    # Crear figura
    createste_shap_figure(shap_values, feature_names, X_scaled, df, importance_df)
    
    # Guardar results
    results = {
        "global_importance": importance_df.to_dict('records'),
        "aminoacid_explanations": aa_explanations,
        "metadata": {
            "date": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "model": model_data['model_name'],
            "n_features": len(feature_names),
            "n_samples": len(df)
        }
    }
    
    with open(OUTPUT_JSON, 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=2)
    
    print(f"✅ Resultados guardados: {OUTPUT_JSON}")
    print()
    
    # Resumen
    print("="*80)
    print("📊 RESUMEN INTERPRETABILITY")
    print("="*80)
    print()
    print("Top 3 features más importantes:")
    for i, row in importance_df.head(3).iterrows():
        print(f"  {i+1}. {row['feature']:20s} (importancia: {row['importance']:.4f})")
    print()
    
    print("💡 MENSAJE CLAVE:")
    top_feat = importance_df.iloc[0]['feature']
    print(f"   El feature '{top_feat}' es el driver más importante")
    print(f"   de las predictions del model, seguido por")
    print(f"   '{importance_df.iloc[1]['feature']}' y '{importance_df.iloc[2]['feature']}'.")
    print()
    print("   Esto demuestra que el model NO es una caja negra:")
    print("   podemos entender exactamente QUÉ propiedades determinan")
    print("   la frequency de cada amino acid.")
    print()
    print("="*80)
    print()
    print("PRÓXIMO PASO:")
    print("  python scripts/09g_exoplanet_predictions.py")
    print()
    
    return 0

if __name__ == "__main__":
    import sys
    sys.exit(main())
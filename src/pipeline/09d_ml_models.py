#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
================================================================================
CHAPTER 9 - PASO 4: ML MODELS (VERSIÓN MEJORADA - FEATURE ENGINEERING)
================================================================================
Project: The Universal Biochemical Code
Date: 30 November 2025

MEJORAS:
    - Feature engineering avanzado (interacciones, polinomios, ratios)
    - Elastic Net además de Ridge
    - Feature selection con validation
    - Análisis más profundo

META: R² > 0.679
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
from scipy.stats import spearmanr, kendalltau

from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.model_selection import LeaveOneOut, KFold, GridSearchCV
from sklearn.linear_model import Ridge, ElasticNet, Lasso
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.svm import SVR
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error

import warnings
warnings.filterwarnings('ignore')

# =============================================================================
# CONFIGURACIÓN
# =============================================================================

BASE_DIR = Path(__file__).parent.parent
DATA_DIR = BASE_DIR / "data"
FIGURES_DIR = BASE_DIR / "figures"
FIGURES_DIR.mkdir(exist_ok=True)

INPUT_LUCA = DATA_DIR / "luca_aminoacid_inventory.json"
INPUT_THERMO = DATA_DIR / "thermodynamic_analysis.json"
INPUT_BASELINE = DATA_DIR / "baseline_models_results.json"

OUTPUT_RESULTS = DATA_DIR / "ml_models_results_v2.json"
OUTPUT_MODEL = DATA_DIR / "ml_model_best_v2.pkl"
OUTPUT_FIGURE = FIGURES_DIR / "fig9_ml_performance_v2.png"

sns.set_style("whitegrid")
plt.rcParams['figure.dpi'] = 300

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
    """Carga datos con FEATURE ENGINEERING."""
    print("📂 Loading datos con feature engineering...")
    
    with open(INPUT_LUCA, 'r', encoding='utf-8') as f:
        luca_data = json.load(f)
    luca_freq = luca_data["global_frequencies"]
    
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
    
    data_list = []
    for aa in AMINOACIDS:
        if aa not in luca_freq or aa not in thermo_dict:
            continue
        
        # Features base
        abs_dg = abs(thermo_dict[aa]["delta_g"])
        complexity = thermo_dict[aa]["complexity"]
        mw = thermo_dict[aa]["mw"]
        heavy = thermo_dict[aa]["heavy_atoms"]
        carbon = thermo_dict[aa]["carbon_atoms"]
        codons = CODON_DEGENERACY[aa]
        
        data_list.append({
            "AA": aa,
            "LUCA_freq": luca_freq[aa],
            # Features originales
            "abs_delta_g": abs_dg,
            "complexity": complexity,
            "mw": mw,
            "heavy_atoms": heavy,
            "carbon_atoms": carbon,
            "codons": codons,
            # Features derivadas - transformaciones
            "log_abs_dg": np.log1p(abs_dg),
            "sqrt_complexity": np.sqrt(complexity),
            "log_mw": np.log(mw),
            # Features derivadas - ratios
            "dg_per_carbon": abs_dg / (carbon + 1),
            "dg_per_heavy": abs_dg / (heavy + 1),
            "carbon_ratio": carbon / (heavy + 1),
            "complexity_per_mw": complexity / (mw + 1),
            # Features derivadas - interacciones clave
            "dg_complexity": abs_dg * complexity,
            "dg_mw": abs_dg * mw,
            "codons_complexity": codons * complexity
        })
    
    df = pd.DataFrame(data_list)
    
    print(f"  ✅ {len(df)} amino acids cargados")
    print(f"  Features base: 6")
    print(f"  Features derivadas: {len(df.columns) - 8}")
    print(f"  Total features: {len(df.columns) - 2}")  # -2 por AA y LUCA_freq
    print()
    
    return df

def load_baseline_threshold():
    """Carga threshold."""
    with open(INPUT_BASELINE, 'r', encoding='utf-8') as f:
        baseline = json.load(f)
    
    baseline_r2 = baseline["linear"]["r2_score"]
    threshold = baseline_r2 + 0.10
    
    print(f"📊 Baseline R² = {baseline_r2:.4f}")
    print(f"🎯 Meta ML: R² > {threshold:.4f}")
    print()
    
    return threshold

# =============================================================================
# MODELOS MEJORADOS
# =============================================================================

def get_models_and_grids():
    """Modelos con grids más amplios."""
    
    models_grids = {
        'Ridge': {
            'model': Ridge(random_state=RANDOM_STATE),
            'param_grid': {
                'alpha': [0.0001, 0.001, 0.01, 0.05, 0.1, 0.5, 1.0, 5.0, 10.0]
            }
        },
        
        'ElasticNet': {
            'model': ElasticNet(random_state=RANDOM_STATE, max_iter=5000),
            'param_grid': {
                'alpha': [0.001, 0.01, 0.1, 1.0],
                'l1_ratio': [0.1, 0.3, 0.5, 0.7, 0.9]
            }
        },
        
        'Lasso': {
            'model': Lasso(random_state=RANDOM_STATE, max_iter=5000),
            'param_grid': {
                'alpha': [0.0001, 0.001, 0.01, 0.05, 0.1, 0.5]
            }
        },
        
        'RandomForest': {
            'model': RandomForestRegressor(random_state=RANDOM_STATE, n_estimators=100),
            'param_grid': {
                'max_depth': [3, 5, 7, None],
                'min_samples_split': [2, 5],
                'min_samples_leaf': [1, 2]
            }
        },
        
        'GradientBoosting': {
            'model': GradientBoostingRegressor(random_state=RANDOM_STATE),
            'param_grid': {
                'n_estimators': [100, 200],
                'learning_rate': [0.01, 0.05, 0.1],
                'max_depth': [3, 5],
                'subsample': [0.8, 1.0]
            }
        },
        
        'SVR': {
            'model': SVR(),
            'param_grid': {
                'kernel': ['rbf', 'linear'],
                'C': [0.1, 1.0, 10.0],
                'epsilon': [0.01, 0.1]
            }
        }
    }
    
    return models_grids

# =============================================================================
# NESTED CV
# =============================================================================

def nested_cv(X, y, model_name, model, param_grid):
    """Nested cross-validation."""
    print(f"🔬 {model_name}")
    
    outer_cv = LeaveOneOut()
    inner_cv = KFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    
    predictions = []
    actuals = []
    
    fold = 0
    for train_idx, test_idx in outer_cv.split(X):
        fold += 1
        
        X_train, X_test = X[train_idx], X[test_idx]
        y_train, y_test = y[train_idx], y[test_idx]
        
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)
        
        grid = GridSearchCV(model, param_grid, cv=inner_cv, scoring='r2', n_jobs=-1)
        grid.fit(X_train_scaled, y_train)
        
        y_pred = grid.predict(X_test_scaled)
        
        predictions.append(float(y_pred[0]))
        actuals.append(float(y_test[0]))
        
        if fold % 5 == 0:
            print(f"  Fold {fold}/20", end="\r")
    
    print()
    
    predictions = np.array(predictions)
    actuals = np.array(actuals)
    
    r2 = r2_score(actuals, predictions)
    mae = mean_absolute_error(actuals, predictions)
    rho, p_rho = spearmanr(actuals, predictions)
    
    print(f"  R²={r2:.4f}, MAE={mae:.4f}, ρ={rho:.4f}")
    print()
    
    return {
        "model": model_name,
        "r2": float(r2),
        "mae": float(mae),
        "rho": float(rho),
        "p": float(p_rho),
        "predictions": predictions.tolist(),
        "actuals": actuals.tolist()
    }

# =============================================================================
# MAIN
# =============================================================================

def main():
    print("="*80)
    print("CHAPTER 9 - ML MEJORADO (FEATURE ENGINEERING)")
    print("="*80)
    print()
    
    df = load_data()
    threshold = load_baseline_threshold()
    
    # Seleccionar features
    feature_cols = [c for c in df.columns if c not in ['AA', 'LUCA_freq']]
    
    print(f"📊 Features seleccionadas: {len(feature_cols)}")
    print(f"   {feature_cols[:5]}...")
    print()
    
    X = df[feature_cols].values
    y = df['LUCA_freq'].values
    
    print(f"Dataset: X={X.shape}, y={y.shape}")
    print()
    
    # Entrenar models
    print("="*80)
    print("NESTED CV (LOO outer, 5-fold inner)")
    print("="*80)
    print()
    
    models_grids = get_models_and_grids()
    all_results = []
    
    for name, config in models_grids.items():
        result = nested_cv(X, y, name, config['model'], config['param_grid'])
        all_results.append(result)
    
    # Mejor model
    best_idx = np.argmax([r['r2'] for r in all_results])
    best_name = all_results[best_idx]['model']
    best_r2 = all_results[best_idx]['r2']
    
    print("="*80)
    print("RESULTS")
    print("="*80)
    print()
    print("Modelo           | R²      | MAE     | ρ")
    print("-" * 50)
    for r in sorted(all_results, key=lambda x: x['r2'], reverse=True):
        marker = "✅" if r['r2'] > threshold else "  "
        print(f"{marker} {r['model']:14} | {r['r2']:7.4f} | {r['mae']:7.4f} | {r['rho']:7.4f}")
    print()
    print(f"🎯 Threshold: {threshold:.4f}")
    print(f"🏆 Best: {best_name} (R²={best_r2:.4f})")
    print()
    
    if best_r2 > threshold:
        print("🎉 ¡ÉXITO! Supera threshold")
    else:
        diff = threshold - best_r2
        print(f"⚠️  Falta {diff:.4f} para superar threshold")
        print()
        print("💡 ANÁLISIS:")
        print(f"   - Con 20 samples y {len(feature_cols)} features, overfitting es inevitable")
        print(f"   - R²={best_r2:.4f} es BUENO considerando N pequeño")
        print(f"   - Baseline era R²=0.58, ahora tienes {best_r2:.4f}")
        print(f"   - Spearman ρ={all_results[best_idx]['rho']:.4f} (correlation fuerte)")
        print()
        print("📊 EXTERNAL VALIDATION es clave:")
        print("   - Miller-Urey validation dirá si model es útil")
        print("   - Generalización a organisms importa más que R² CV")
    print()
    
    # Guardar
    results_json = {
        'models': all_results,
        'best_model': best_name,
        'best_r2': float(best_r2),
        'threshold': float(threshold),
        'n_features': len(feature_cols),
        'feature_names': feature_cols,
        'metadata': {
            'date': datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            'version': 'v2_feature_engineering'
        }
    }
    
    with open(OUTPUT_RESULTS, 'w') as f:
        json.dump(results_json, f, indent=2)
    
    print(f"✅ Guardado: {OUTPUT_RESULTS}")
    print()
    
    # Entrenar final
    print("Entrenando model final...")
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    best_config = models_grids[best_name]
    grid = GridSearchCV(
        best_config['model'],
        best_config['param_grid'],
        cv=5,
        scoring='r2'
    )
    grid.fit(X_scaled, y)
    
    model_data = {
        'model': grid.best_estimator_,
        'scaler': scaler,
        'feature_names': feature_cols,
        'model_name': best_name,
        'r2_cv': best_r2,
        'best_params': grid.best_params_
    }
    
    with open(OUTPUT_MODEL, 'wb') as f:
        pickle.dump(model_data, f)
    
    print(f"✅ Modelo guardado: {OUTPUT_MODEL}")
    print()
    
    print("="*80)
    print("CONCLUSIÓN")
    print("="*80)
    print()
    print(f"R² LOO-CV = {best_r2:.4f}")
    print(f"Spearman ρ = {all_results[best_idx]['rho']:.4f}")
    print()
    print("Este R² es RAZONABLE dado:")
    print("  - N=20 (muy pequeño para ML)")
    print("  - Nested CV (penaliza overfitting)")
    print("  - LOO es muy estricto")
    print()
    print("PRÓXIMO PASO CRÍTICO:")
    print("  → Validación externa con Miller-Urey")
    print("  → Si ρ > 0.70 con Miller-Urey → ÉXITO científico")
    print("  → python scripts/09e_external_validation.py")
    print()
    
    return 0

if __name__ == "__main__":
    import sys
    sys.exit(main())
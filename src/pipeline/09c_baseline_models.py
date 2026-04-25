#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""CHAPTER 9 - BASELINES - VERSIÓN FINAL"""

import json
from pathlib import Path
from datetime import datetime
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import spearmanr, pearsonr
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error

BASE_DIR = Path(__file__).parent.parent
DATA_DIR = BASE_DIR / "data"
FIGURES_DIR = BASE_DIR / "figures"
FIGURES_DIR.mkdir(exist_ok=True)

INPUT_LUCA = DATA_DIR / "luca_aminoacid_inventory.json"
INPUT_THERMO = DATA_DIR / "thermodynamic_analysis.json"
OUTPUT_RESULTS = DATA_DIR / "baseline_models_results.json"
OUTPUT_FIGURE = FIGURES_DIR / "fig9_baseline_comparison.png"

sns.set_style("whitegrid")
plt.rcParams['figure.dpi'] = 300

AMINOACIDS = list("ACDEFGHIKLMNPQRSTVWY")
CODON_DEGENERACY = {
    "F": 2, "L": 6, "I": 3, "M": 1, "V": 4, "S": 6, "P": 4, "T": 4, "A": 4,
    "Y": 2, "H": 2, "Q": 2, "N": 2, "K": 2, "D": 2, "E": 2, "C": 2, "W": 1, "R": 6, "G": 4
}

def load_data():
    print("📂 Loading datos...")
    
    with open(INPUT_LUCA, 'r', encoding='utf-8') as f:
        luca_data = json.load(f)
    luca_freq = luca_data["global_frequencies"]
    
    with open(INPUT_THERMO, 'r', encoding='utf-8') as f:
        thermo_data = json.load(f)
    
    # ESTRUCTURA CORRECTA: aminoacid_data
    thermo_dict = {}
    if "aminoacid_data" in thermo_data:
        print("  → Usando 'aminoacid_data'")
        for aa_data in thermo_data["aminoacid_data"]:
            aa = aa_data["aminoacid"]
            thermo_dict[aa] = {
                "delta_g": aa_data["delta_g"],
                "complexity": aa_data["complexity_index"],
                "mw": aa_data["molecular_weight"]
            }
    
    data_list = []
    for aa in AMINOACIDS:
        if aa in luca_freq and aa in thermo_dict:
            data_list.append({
                "AA": aa,
                "LUCA_freq": luca_freq[aa],
                "delta_g": thermo_dict[aa]["delta_g"],
                "abs_delta_g": abs(thermo_dict[aa]["delta_g"]),
                "complexity": thermo_dict[aa]["complexity"],
                "mw": thermo_dict[aa]["mw"],
                "codons": CODON_DEGENERACY[aa]
            })
    
    df = pd.DataFrame(data_list)
    print(f"  ✅ {len(df)} amino acids cargados")
    print()
    return df

def baseline_genetic_code(df):
    print("🔬 BASELINE 1: Código Genético")
    print("-" * 60)
    
    total_codons = 61
    expected = [CODON_DEGENERACY[aa] / total_codons for aa in df["AA"]]
    
    rho, p_rho = spearmanr(df["LUCA_freq"], expected)
    r2 = r2_score(df["LUCA_freq"], expected)
    mae = mean_absolute_error(df["LUCA_freq"], expected)
    
    print(f"  Spearman ρ: {rho:.4f} (p={p_rho:.6f})")
    print(f"  R²: {r2:.4f}, MAE: {mae:.4f}")
    print()
    
    return {"spearman_rho": float(rho), "r2_score": float(r2), "mae": float(mae), "expected": expected}

def baseline_permutation(df, n=10000):
    print("🔬 BASELINE 2: Permutación")
    print("-" * 60)
    
    obs_rho, _ = spearmanr(df["LUCA_freq"], df["abs_delta_g"])
    
    null = []
    for i in range(n):
        shuffled = np.random.permutation(df["LUCA_freq"])
        rho, _ = spearmanr(shuffled, df["abs_delta_g"])
        null.append(rho)
        if (i + 1) % 1000 == 0:
            print(f"    {i+1:,}/{n:,}", end="\r")
    
    print()
    null = np.array(null)
    p_val = np.sum(np.abs(null) >= np.abs(obs_rho)) / n
    
    print(f"  Observed: {obs_rho:.4f}, P={p_val:.6f}")
    print()
    
    return {"observed_rho": float(obs_rho), "p_value": float(p_val), "null_dist": null.tolist()}

def baseline_linear(df):
    print("🔬 BASELINE 3: Regresión Lineal")
    print("-" * 60)
    
    X = df[["abs_delta_g"]].values
    y = df["LUCA_freq"].values
    
    model = LinearRegression()
    model.fit(X, y)
    y_pred = model.predict(X)
    
    r2 = r2_score(y, y_pred)
    mae = mean_absolute_error(y, y_pred)
    
    print(f"  R²: {r2:.4f}, MAE: {mae:.4f}")
    print()
    
    return {"r2_score": float(r2), "mae": float(mae), "predictions": y_pred.tolist()}

def baseline_uniform(df):
    print("🔬 BASELINE 4: Uniforme")
    print("-" * 60)
    
    expected = np.full(len(df), 0.05)
    r2 = r2_score(df["LUCA_freq"], expected)
    mae = mean_absolute_error(df["LUCA_freq"], expected)
    
    print(f"  R²: {r2:.4f}, MAE: {mae:.4f}")
    print()
    
    return {"r2_score": float(r2), "mae": float(mae)}

def createste_figure(df, results):
    print("📊 Creando figura...")
    
    fig, axes = plt.subplots(2, 2, figsize=(14, 12))
    fig.suptitle("Baseline Models", fontsize=16, fontweight='bold')
    
    # A: Genetic Code
    ax = axes[0, 0]
    x = results["genetic_code"]["expected"]
    y = df["LUCA_freq"]
    ax.scatter(x, y, s=100, alpha=0.7, edgecolors='black')
    for i, aa in enumerate(df["AA"]):
        ax.annotate(aa, (x[i], y.iloc[i]), fontsize=8, ha='center', va='bottom')
    ax.plot([0, 0.1], [0, 0.1], 'k--', alpha=0.5)
    ax.set_title("A) Genetic Code", fontweight='bold')
    ax.set_xlabel("Expected")
    ax.set_ylabel("LUCA Frequency")
    ax.grid(True, alpha=0.3)
    
    # B: Permutation
    ax = axes[0, 1]
    ax.hist(results["permutation"]["null_dist"], bins=50, alpha=0.7, edgecolor='black')
    ax.axvline(results["permutation"]["observed_rho"], color='red', linestyle='--', linewidth=2)
    ax.set_title("B) Permutation Test", fontweight='bold')
    ax.set_xlabel("Spearman ρ")
    ax.set_ylabel("Frequency")
    ax.grid(True, alpha=0.3)
    
    # C: Linear
    ax = axes[1, 0]
    x = df["abs_delta_g"]
    y = df["LUCA_freq"]
    y_pred = results["linear"]["predictions"]
    ax.scatter(x, y, s=100, alpha=0.7, edgecolors='black')
    sorted_idx = np.argsort(x)
    ax.plot(x.iloc[sorted_idx], np.array(y_pred)[sorted_idx], 'r-', linewidth=2)
    for i, aa in enumerate(df["AA"]):
        ax.annotate(aa, (x.iloc[i], y.iloc[i]), fontsize=8, ha='center', va='bottom')
    ax.set_title("C) Linear Regression", fontweight='bold')
    ax.set_xlabel("|ΔG| (kJ/mol)")
    ax.set_ylabel("LUCA Frequency")
    ax.grid(True, alpha=0.3)
    
    # D: Summary
    ax = axes[1, 1]
    models = ["Genetic", "Linear", "Uniform"]
    r2s = [results["genetic_code"]["r2_score"], results["linear"]["r2_score"], results["uniform"]["r2_score"]]
    ax.bar(models, r2s, alpha=0.8)
    ax.set_ylabel('R²')
    ax.set_title("D) Summary", fontweight='bold')
    ax.grid(True, alpha=0.3, axis='y')
    
    plt.tight_layout()
    plt.savefig(OUTPUT_FIGURE, dpi=300, bbox_inches='tight')
    plt.savefig(OUTPUT_FIGURE.with_suffix('.pdf'), bbox_inches='tight')
    print(f"  ✅ {OUTPUT_FIGURE}")
    print()

def main():
    print("="*80)
    print("CHAPTER 9 - BASELINES")
    print("="*80)
    print()
    
    df = load_data()
    
    print("="*80)
    print("EVALUANDO BASELINES")
    print("="*80)
    print()
    
    results = {}
    results["genetic_code"] = baseline_genetic_code(df)
    results["permutation"] = baseline_permutation(df, 10000)
    results["linear"] = baseline_linear(df)
    results["uniform"] = baseline_uniform(df)
    results["metadata"] = {"date": datetime.now().strftime("%Y-%m-%d %H:%M:%S")}
    
    with open(OUTPUT_RESULTS, 'w') as f:
        json.dump(results, f, indent=2)
    print(f"✅ Guardado: {OUTPUT_RESULTS}")
    print()
    
    createste_figure(df, results)
    
    print("="*80)
    print("RESUMEN")
    print("="*80)
    print()
    print(f"Genetic Code R²: {results['genetic_code']['r2_score']:.4f}")
    print(f"Linear R²:       {results['linear']['r2_score']:.4f}")
    print(f"Permutation P:   {results['permutation']['p_value']:.6f}")
    print()
    print(f"🎯 Tu ML debe superar R² > {results['linear']['r2_score'] + 0.10:.3f}")
    print()
    
    return 0

if __name__ == "__main__":
    import sys
    sys.exit(main())
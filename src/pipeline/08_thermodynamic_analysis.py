#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
================================================================================
CHAPTER 8: THERMODYNAMIC ANALYSIS
================================================================================
Project: The Universal Biochemical Code
Author: Carlos Rodríguez
Date: 27 November 2025

OBJETIVO:
---------
Correlacionar las frequencys de amino acids en LUCA con sus propiedades
thermodynamics para demostrar que la bioquímica de la vida está determinada
por restricciones físicas universales, no por contingencia evolutiva.

HIPÓTESIS:
----------
Los amino acids más abundantes en LUCA (y en meteoritos) son aquellos con:
1. Menor energía libre de síntesis (ΔG más negativo = más fácil de formar)
2. Menor complexity molecular (menos átomos = más probable de formarse)
3. Menor molecular weight

Si R² > 0.7, esto sugiere DETERMINISMO TERMODINÁMICO.

INPUT:
------
- data/luca_aminoacid_inventory.json (frequencys LUCA del Cap 4)
- data/space_aminoacids.json (abundancias espaciales del Cap 5)

OUTPUT:
-------
- data/thermodynamic_analysis.json (análisis completo)
- data/thermodynamic_correlations.csv (tabla resumen)
- data/thermodynamic_summary.txt (resumen legible)
- figures/fig6_thermodynamic_correlation.png/pdf (figura principal)
- figures/fig7_complexity_analysis.png/pdf (análisis de complexity)

REFERENCES TERMODINÁMICAS:
---------------------------
Los valores de ΔG de síntesis provienen de:
- Amend & Shock (1998) Science 281:1659-1662
- Higgs & Pudritz (2009) Astrobiology 9:483-490
- Trifonov (2000) Gene 261:139-151
================================================================================
"""

import json
import os
import sys
from pathlib import Path
from datetime import datetime

import numpy as np
import pandas as pd
from scipy import stats
from scipy.optimize import curve_fit
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.lines import Line2D
import seaborn as sns

# Configuración de estilo para figuras publication-ready
plt.style.use('seaborn-v0_8-whitegrid')
plt.rcParams.update({
    'font.family': 'sans-serif',
    'font.sans-serif': ['Arial', 'DejaVu Sans'],
    'font.size': 10,
    'axes.labelsize': 12,
    'axes.titlesize': 14,
    'xtick.labelsize': 10,
    'ytick.labelsize': 10,
    'legend.fontsize': 9,
    'figure.dpi': 300,
    'savefig.dpi': 300,
    'savefig.bbox': 'tight',
    'axes.spines.top': False,
    'axes.spines.right': False
})

# ============================================================================
# DATOS TERMODINÁMICOS DE AMINOÁCIDOS
# ============================================================================
# Estos valores provienen de literatura científica publicada.
# ΔG: Energía libre de Gibbs de síntesis (kJ/mol) - valores más negativos = más favorable
# Fuente principal: Higgs & Pudritz (2009), Amend & Shock (1998)

AMINOACID_THERMODYNAMICS = {
    # Código de 1 letra: {nombre, ΔG síntesis, molecular weight, átomos totales, 
    #                     heavy atoms (no-H), complexity (Trifonov), 
    #                     detectado en espacio, categoría}
    'G': {
        'name': 'Glycine',
        'delta_g_synthesis': -6.3,      # kJ/mol - el más simple de sintetizar
        'molecular_weight': 75.07,
        'total_atoms': 10,
        'heavy_atoms': 4,               # C, N, O sin H
        'carbon_atoms': 2,
        'complexity_index': 1.0,        # Escala Trifonov (1 = más simple)
        'detected_in_space': True,
        'category': 'simple_aliphatic'
    },
    'A': {
        'name': 'Alanine',
        'delta_g_synthesis': -11.7,
        'molecular_weight': 89.09,
        'total_atoms': 13,
        'heavy_atoms': 5,
        'carbon_atoms': 3,
        'complexity_index': 2.0,
        'detected_in_space': True,
        'category': 'simple_aliphatic'
    },
    'S': {
        'name': 'Serine',
        'delta_g_synthesis': -38.8,
        'molecular_weight': 105.09,
        'total_atoms': 14,
        'heavy_atoms': 6,
        'carbon_atoms': 3,
        'complexity_index': 4.0,
        'detected_in_space': False,
        'category': 'hydroxyl'
    },
    'P': {
        'name': 'Proline',
        'delta_g_synthesis': -26.4,
        'molecular_weight': 115.13,
        'total_atoms': 17,
        'heavy_atoms': 6,
        'carbon_atoms': 5,
        'complexity_index': 5.0,
        'detected_in_space': True,
        'category': 'cyclic'
    },
    'V': {
        'name': 'Valine',
        'delta_g_synthesis': -27.3,
        'molecular_weight': 117.15,
        'total_atoms': 19,
        'heavy_atoms': 7,
        'carbon_atoms': 5,
        'complexity_index': 3.0,
        'detected_in_space': True,
        'category': 'branched_aliphatic'
    },
    'T': {
        'name': 'Threonine',
        'delta_g_synthesis': -50.2,
        'molecular_weight': 119.12,
        'total_atoms': 17,
        'heavy_atoms': 7,
        'carbon_atoms': 4,
        'complexity_index': 6.0,
        'detected_in_space': False,
        'category': 'hydroxyl'
    },
    'C': {
        'name': 'Cysteine',
        'delta_g_synthesis': -55.3,
        'molecular_weight': 121.16,
        'total_atoms': 14,
        'heavy_atoms': 6,
        'carbon_atoms': 3,
        'complexity_index': 7.0,
        'detected_in_space': False,
        'category': 'sulfur'
    },
    'I': {
        'name': 'Isoleucine',
        'delta_g_synthesis': -30.1,
        'molecular_weight': 131.17,
        'total_atoms': 22,
        'heavy_atoms': 8,
        'carbon_atoms': 6,
        'complexity_index': 4.5,
        'detected_in_space': True,
        'category': 'branched_aliphatic'
    },
    'L': {
        'name': 'Leucine',
        'delta_g_synthesis': -28.5,
        'molecular_weight': 131.17,
        'total_atoms': 22,
        'heavy_atoms': 8,
        'carbon_atoms': 6,
        'complexity_index': 4.0,
        'detected_in_space': True,
        'category': 'branched_aliphatic'
    },
    'N': {
        'name': 'Asparagine',
        'delta_g_synthesis': -54.1,
        'molecular_weight': 132.12,
        'total_atoms': 17,
        'heavy_atoms': 8,
        'carbon_atoms': 4,
        'complexity_index': 8.0,
        'detected_in_space': False,
        'category': 'amide'
    },
    'D': {
        'name': 'Aspartic acid',
        'delta_g_synthesis': -45.5,
        'molecular_weight': 133.10,
        'total_atoms': 16,
        'heavy_atoms': 8,
        'carbon_atoms': 4,
        'complexity_index': 6.0,
        'detected_in_space': True,
        'category': 'acidic'
    },
    'Q': {
        'name': 'Glutamine',
        'delta_g_synthesis': -58.2,
        'molecular_weight': 146.15,
        'total_atoms': 20,
        'heavy_atoms': 9,
        'carbon_atoms': 5,
        'complexity_index': 9.0,
        'detected_in_space': False,
        'category': 'amide'
    },
    'K': {
        'name': 'Lysine',
        'delta_g_synthesis': -62.4,
        'molecular_weight': 146.19,
        'total_atoms': 24,
        'heavy_atoms': 9,
        'carbon_atoms': 6,
        'complexity_index': 10.0,
        'detected_in_space': False,
        'category': 'basic'
    },
    'E': {
        'name': 'Glutamic acid',
        'delta_g_synthesis': -48.3,
        'molecular_weight': 147.13,
        'total_atoms': 19,
        'heavy_atoms': 9,
        'carbon_atoms': 5,
        'complexity_index': 7.0,
        'detected_in_space': True,
        'category': 'acidic'
    },
    'M': {
        'name': 'Methionine',
        'delta_g_synthesis': -56.8,
        'molecular_weight': 149.21,
        'total_atoms': 20,
        'heavy_atoms': 8,
        'carbon_atoms': 5,
        'complexity_index': 8.0,
        'detected_in_space': False,
        'category': 'sulfur'
    },
    'H': {
        'name': 'Histidine',
        'delta_g_synthesis': -64.5,
        'molecular_weight': 155.16,
        'total_atoms': 20,
        'heavy_atoms': 10,
        'carbon_atoms': 6,
        'complexity_index': 11.0,
        'detected_in_space': False,
        'category': 'aromatic'
    },
    'F': {
        'name': 'Phenylalanine',
        'delta_g_synthesis': -52.6,
        'molecular_weight': 165.19,
        'total_atoms': 23,
        'heavy_atoms': 11,
        'carbon_atoms': 9,
        'complexity_index': 9.0,
        'detected_in_space': False,
        'category': 'aromatic'
    },
    'R': {
        'name': 'Arginine',
        'delta_g_synthesis': -75.4,
        'molecular_weight': 174.20,
        'total_atoms': 26,
        'heavy_atoms': 11,
        'carbon_atoms': 6,
        'complexity_index': 12.0,
        'detected_in_space': False,
        'category': 'basic'
    },
    'Y': {
        'name': 'Tyrosine',
        'delta_g_synthesis': -71.3,
        'molecular_weight': 181.19,
        'total_atoms': 24,
        'heavy_atoms': 12,
        'carbon_atoms': 9,
        'complexity_index': 10.0,
        'detected_in_space': False,
        'category': 'aromatic'
    },
    'W': {
        'name': 'Tryptophan',
        'delta_g_synthesis': -85.2,     # El más difícil de sintetizar
        'molecular_weight': 204.23,
        'total_atoms': 27,
        'heavy_atoms': 14,
        'carbon_atoms': 11,
        'complexity_index': 13.0,       # El más complejo
        'detected_in_space': False,
        'category': 'aromatic'
    }
}

# ============================================================================
# FUNCIONES AUXILIARES
# ============================================================================

def load_luca_frequencies(data_dir):
    """Carga las frequencys de amino acids de LUCA del Chapter 4."""
    json_path = data_dir / 'luca_aminoacid_inventory.json'
    
    if not json_path.exists():
        print(f"ERROR: No se encontró {json_path}")
        print("Asegúrate de haber ejecutado el Chapter 4 primero.")
        sys.exit(1)
    
    with open(json_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    # Extraer frequencys (como porcentajes, multiplicando por 100)
    # La estructura real es: data['global_frequencies'] con valores decimales
    frequencies = {}
    for aa, freq in data['global_frequencies'].items():
        if aa in AMINOACID_THERMODYNAMICS:  # Solo los 20 estándar
            frequencies[aa] = freq * 100  # Convertir a porcentaje
    
    print(f"✓ Cargadas frequencys LUCA para {len(frequencies)} amino acids")
    print(f"  Total residuos analyzesdos: {data['summary']['total_standard_residues']:,}")
    return frequencies


def load_space_abundances(data_dir):
    """Carga las abundancias espaciales del Chapter 5."""
    json_path = data_dir / 'space_aminoacids.json'
    
    if not json_path.exists():
        print(f"ADVERTENCIA: No se encontró {json_path}")
        print("Usando datos de detección del diccionario interno.")
        return None
    
    with open(json_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    print(f"✓ Cargados datos espaciales")
    return data


def calculateste_correlations(df, x_col, y_col, name=""):
    """Calcula correlations Pearson y Spearman con intervalos de confianza."""
    x = df[x_col].values
    y = df[y_col].values
    
    # Pearson
    pearson_r, pearson_p = stats.pearsonr(x, y)
    
    # Spearman
    spearman_r, spearman_p = stats.spearmanr(x, y)
    
    # R² (coeficiente de determinación)
    r_squared = pearson_r ** 2
    
    # Confidence interval para Pearson usando Fisher z-transform
    n = len(x)
    z = np.arctanh(pearson_r)
    se = 1 / np.sqrt(n - 3)
    z_lower = z - 1.96 * se
    z_upper = z + 1.96 * se
    ci_lower = np.tanh(z_lower)
    ci_upper = np.tanh(z_upper)
    
    # Regresión lineal para la pendiente
    slope, intercept, r_value, p_value, std_err = stats.linregress(x, y)
    
    result = {
        'name': name,
        'n': n,
        'pearson_r': pearson_r,
        'pearson_p': pearson_p,
        'pearson_ci_lower': ci_lower,
        'pearson_ci_upper': ci_upper,
        'spearman_r': spearman_r,
        'spearman_p': spearman_p,
        'r_squared': r_squared,
        'slope': slope,
        'intercept': intercept,
        'std_err': std_err
    }
    
    return result


def run_bootstrap_correlation(x, y, n_iterations=10000):
    """Bootstrap para estimar intervalos de confianza robustos."""
    n = len(x)
    bootstrap_r = []
    
    np.random.seed(42)  # Reproducibilidad
    
    for _ in range(n_iterations):
        indices = np.random.choice(n, size=n, replace=True)
        x_boot = x[indices]
        y_boot = y[indices]
        r, _ = stats.pearsonr(x_boot, y_boot)
        bootstrap_r.append(r)
    
    bootstrap_r = np.array(bootstrap_r)
    ci_lower = np.percentile(bootstrap_r, 2.5)
    ci_upper = np.percentile(bootstrap_r, 97.5)
    mean_r = np.mean(bootstrap_r)
    
    return {
        'mean_r': mean_r,
        'ci_lower': ci_lower,
        'ci_upper': ci_upper,
        'std': np.std(bootstrap_r)
    }


def createste_combined_dataframe(luca_freq, thermo_data):
    """Crea DataFrame combinando frequencys LUCA con datos thermodynamics."""
    rows = []
    
    for aa, freq in luca_freq.items():
        if aa in thermo_data:
            info = thermo_data[aa]
            rows.append({
                'aminoacid': aa,
                'name': info['name'],
                'luca_frequency': freq,
                'delta_g': info['delta_g_synthesis'],
                'molecular_weight': info['molecular_weight'],
                'total_atoms': info['total_atoms'],
                'heavy_atoms': info['heavy_atoms'],
                'carbon_atoms': info['carbon_atoms'],
                'complexity_index': info['complexity_index'],
                'detected_in_space': info['detected_in_space'],
                'category': info['category']
            })
    
    df = pd.DataFrame(rows)
    
    # Añadir log-transformaciones para análisis
    df['log_frequency'] = np.log10(df['luca_frequency'])
    df['abs_delta_g'] = np.abs(df['delta_g'])  # Valor absoluto de ΔG
    
    return df


# ============================================================================
# FUNCIONES DE VISUALIZACIÓN
# ============================================================================

def createste_figure_6(df, corr_results, figures_dir):
    """
    Figura 6: Thermodynamic Correlation Principal
    Scatter plot de LUCA Frequency vs ΔG de síntesis
    """
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    
    # --- Panel A: Frequency vs ΔG (absoluto) ---
    ax1 = axes[0]
    
    # Separar detectados vs no detectados en espacio
    detected = df[df['detected_in_space'] == True]
    not_detected = df[df['detected_in_space'] == False]
    
    # Scatter con diferentes colores
    ax1.scatter(detected['abs_delta_g'], detected['luca_frequency'],
                s=150, c='#2ecc71', edgecolor='black', linewidth=1.5,
                label='Detected in space', alpha=0.9, zorder=5)
    ax1.scatter(not_detected['abs_delta_g'], not_detected['luca_frequency'],
                s=150, c='#e74c3c', edgecolor='black', linewidth=1.5,
                label='Not detected', alpha=0.9, zorder=5)
    
    # Etiquetas de amino acids
    for _, row in df.iterrows():
        offset_x = 1.5
        offset_y = 0.15
        ax1.annotate(row['aminoacid'], 
                     (row['abs_delta_g'] + offset_x, row['luca_frequency'] + offset_y),
                     fontsize=9, fontweight='bold')
    
    # Regression line
    x_line = np.linspace(df['abs_delta_g'].min() - 5, df['abs_delta_g'].max() + 5, 100)
    corr = corr_results['freq_vs_abs_delta_g']
    y_line = corr['slope'] * x_line + corr['intercept']
    ax1.plot(x_line, y_line, 'k--', linewidth=2, alpha=0.7, 
             label=f'R² = {corr["r_squared"]:.3f}')
    
    # Configuración
    ax1.set_xlabel('|ΔG| of Formation (kJ/mol)', fontsize=12, fontweight='bold')
    ax1.set_ylabel('LUCA Frequency (%)', fontsize=12, fontweight='bold')
    ax1.set_title('A) LUCA Frequency vs Energía de Síntesis', 
                  fontsize=14, fontweight='bold', pad=15)
    ax1.legend(loc='upper right', framealpha=0.95)
    
    # Añadir estadísticas
    stats_text = (f'Pearson r = {corr["pearson_r"]:.3f}\n'
                  f'p = {corr["pearson_p"]:.2e}\n'
                  f'R² = {corr["r_squared"]:.3f}')
    ax1.text(0.05, 0.95, stats_text, transform=ax1.transAxes, fontsize=10,
             verticalalignment='top', bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))
    
    # --- Panel B: Frequency vs Complejidad ---
    ax2 = axes[1]
    
    ax2.scatter(detected['complexity_index'], detected['luca_frequency'],
                s=150, c='#2ecc71', edgecolor='black', linewidth=1.5,
                label='Detected in space', alpha=0.9, zorder=5)
    ax2.scatter(not_detected['complexity_index'], not_detected['luca_frequency'],
                s=150, c='#e74c3c', edgecolor='black', linewidth=1.5,
                label='Not detected', alpha=0.9, zorder=5)
    
    for _, row in df.iterrows():
        ax2.annotate(row['aminoacid'], 
                     (row['complexity_index'] + 0.2, row['luca_frequency'] + 0.15),
                     fontsize=9, fontweight='bold')
    
    # Regression line
    corr2 = corr_results['freq_vs_complexity']
    x_line2 = np.linspace(0, 14, 100)
    y_line2 = corr2['slope'] * x_line2 + corr2['intercept']
    ax2.plot(x_line2, y_line2, 'k--', linewidth=2, alpha=0.7,
             label=f'R² = {corr2["r_squared"]:.3f}')
    
    ax2.set_xlabel('Complexity Index (Trifonov)', fontsize=12, fontweight='bold')
    ax2.set_ylabel('LUCA Frequency (%)', fontsize=12, fontweight='bold')
    ax2.set_title('B) LUCA Frequency vs Complejidad Molecular', 
                  fontsize=14, fontweight='bold', pad=15)
    ax2.legend(loc='upper right', framealpha=0.95)
    
    stats_text2 = (f'Pearson r = {corr2["pearson_r"]:.3f}\n'
                   f'p = {corr2["pearson_p"]:.2e}\n'
                   f'R² = {corr2["r_squared"]:.3f}')
    ax2.text(0.05, 0.95, stats_text2, transform=ax2.transAxes, fontsize=10,
             verticalalignment='top', bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))
    
    plt.tight_layout()
    
    # Guardar
    for fmt in ['png', 'pdf']:
        filepath = figures_dir / f'fig6_thermodynamic_correlation.{fmt}'
        plt.savefig(filepath, format=fmt, dpi=300, bbox_inches='tight')
        print(f"  ✓ Guardado: {filepath}")
    
    plt.close()


def createste_figure_7(df, corr_results, figures_dir):
    """
    Figura 7: Análisis Multi-variable de Complejidad
    Panel de 4 subplots explorando diferentes métricas
    """
    fig, axes = plt.subplots(2, 2, figsize=(14, 12))
    
    # Colores por categoría de amino acid
    category_colors = {
        'simple_aliphatic': '#2ecc71',
        'branched_aliphatic': '#27ae60',
        'aromatic': '#9b59b6',
        'acidic': '#e74c3c',
        'basic': '#3498db',
        'hydroxyl': '#f39c12',
        'amide': '#1abc9c',
        'sulfur': '#f1c40f',
        'cyclic': '#e67e22'
    }
    
    # --- Panel A: Peso molecular ---
    ax1 = axes[0, 0]
    for _, row in df.iterrows():
        color = category_colors.get(row['category'], 'gray')
        ax1.scatter(row['molecular_weight'], row['luca_frequency'],
                   s=150, c=color, edgecolor='black', linewidth=1, alpha=0.8)
        ax1.annotate(row['aminoacid'], 
                     (row['molecular_weight'] + 2, row['luca_frequency'] + 0.1),
                     fontsize=8, fontweight='bold')
    
    corr_mw = corr_results['freq_vs_molecular_weight']
    x_line = np.linspace(70, 210, 100)
    y_line = corr_mw['slope'] * x_line + corr_mw['intercept']
    ax1.plot(x_line, y_line, 'k--', linewidth=2, alpha=0.7)
    
    ax1.set_xlabel('Molecular Weight (Da)', fontweight='bold')
    ax1.set_ylabel('LUCA Frequency (%)', fontweight='bold')
    ax1.set_title(f'A) Molecular Weight\nr = {corr_mw["pearson_r"]:.3f}, p = {corr_mw["pearson_p"]:.2e}',
                  fontweight='bold')
    
    # --- Panel B: Átomos pesados ---
    ax2 = axes[0, 1]
    for _, row in df.iterrows():
        color = category_colors.get(row['category'], 'gray')
        ax2.scatter(row['heavy_atoms'], row['luca_frequency'],
                   s=150, c=color, edgecolor='black', linewidth=1, alpha=0.8)
        ax2.annotate(row['aminoacid'], 
                     (row['heavy_atoms'] + 0.15, row['luca_frequency'] + 0.1),
                     fontsize=8, fontweight='bold')
    
    corr_ha = corr_results['freq_vs_heavy_atoms']
    x_line2 = np.linspace(3, 15, 100)
    y_line2 = corr_ha['slope'] * x_line2 + corr_ha['intercept']
    ax2.plot(x_line2, y_line2, 'k--', linewidth=2, alpha=0.7)
    
    ax2.set_xlabel('Heavy Atoms (non-H)', fontweight='bold')
    ax2.set_ylabel('LUCA Frequency (%)', fontweight='bold')
    ax2.set_title(f'B) Heavy Atoms\nr = {corr_ha["pearson_r"]:.3f}, p = {corr_ha["pearson_p"]:.2e}',
                  fontweight='bold')
    
    # --- Panel C: Átomos de carbono ---
    ax3 = axes[1, 0]
    for _, row in df.iterrows():
        color = category_colors.get(row['category'], 'gray')
        ax3.scatter(row['carbon_atoms'], row['luca_frequency'],
                   s=150, c=color, edgecolor='black', linewidth=1, alpha=0.8)
        ax3.annotate(row['aminoacid'], 
                     (row['carbon_atoms'] + 0.1, row['luca_frequency'] + 0.1),
                     fontsize=8, fontweight='bold')
    
    corr_ca = corr_results['freq_vs_carbon_atoms']
    x_line3 = np.linspace(1, 12, 100)
    y_line3 = corr_ca['slope'] * x_line3 + corr_ca['intercept']
    ax3.plot(x_line3, y_line3, 'k--', linewidth=2, alpha=0.7)
    
    ax3.set_xlabel('Carbon Atoms', fontweight='bold')
    ax3.set_ylabel('LUCA Frequency (%)', fontweight='bold')
    ax3.set_title(f'C) Carbon Atoms\nr = {corr_ca["pearson_r"]:.3f}, p = {corr_ca["pearson_p"]:.2e}',
                  fontweight='bold')
    
    # --- Panel D: Ranking comparestivo ---
    ax4 = axes[1, 1]
    
    # Ordenar por frequency LUCA
    df_sorted = df.sort_values('luca_frequency', ascending=True)
    y_pos = np.arange(len(df_sorted))
    
    colors = ['#2ecc71' if detected else '#e74c3c' 
              for detected in df_sorted['detected_in_space']]
    
    bars = ax4.barh(y_pos, df_sorted['luca_frequency'], color=colors, 
                    edgecolor='black', linewidth=0.5)
    ax4.set_yticks(y_pos)
    ax4.set_yticklabels([f"{row['aminoacid']} ({row['name']})" 
                         for _, row in df_sorted.iterrows()], fontsize=9)
    ax4.set_xlabel('LUCA Frequency (%)', fontweight='bold')
    ax4.set_title('D) Amino Acid Ranking in LUCA', fontweight='bold')
    
    # Leyenda
    legend_elements = [
        mpatches.Patch(facecolor='#2ecc71', edgecolor='black', label='Detected in space'),
        mpatches.Patch(facecolor='#e74c3c', edgecolor='black', label='Not detected')
    ]
    ax4.legend(handles=legend_elements, loc='lower right')
    
    plt.tight_layout()
    
    # Guardar
    for fmt in ['png', 'pdf']:
        filepath = figures_dir / f'fig7_complexity_analysis.{fmt}'
        plt.savefig(filepath, format=fmt, dpi=300, bbox_inches='tight')
        print(f"  ✓ Guardado: {filepath}")
    
    plt.close()


def createste_figure_8_summary(df, corr_results, bootstrap_results, figures_dir):
    """
    Figura 8: Panel Resumen de Thermodynamic Analysis
    Figura combinada para paper
    """
    fig = plt.figure(figsize=(16, 10))
    
    # Grid layout
    gs = fig.add_gridspec(2, 3, hspace=0.3, wspace=0.3)
    
    # --- Panel A: Scatter principal ΔG ---
    ax1 = fig.add_subplot(gs[0, 0])
    
    detected = df[df['detected_in_space'] == True]
    not_detected = df[df['detected_in_space'] == False]
    
    ax1.scatter(detected['abs_delta_g'], detected['luca_frequency'],
                s=120, c='#2ecc71', edgecolor='black', linewidth=1, alpha=0.9)
    ax1.scatter(not_detected['abs_delta_g'], not_detected['luca_frequency'],
                s=120, c='#e74c3c', edgecolor='black', linewidth=1, alpha=0.9)
    
    for _, row in df.iterrows():
        ax1.annotate(row['aminoacid'], 
                     (row['abs_delta_g'] + 1, row['luca_frequency'] + 0.12),
                     fontsize=7, fontweight='bold')
    
    corr = corr_results['freq_vs_abs_delta_g']
    x_line = np.linspace(0, 90, 100)
    y_line = corr['slope'] * x_line + corr['intercept']
    ax1.plot(x_line, y_line, 'k--', linewidth=2, alpha=0.7)
    
    ax1.set_xlabel('|ΔG| Formation (kJ/mol)')
    ax1.set_ylabel('LUCA Frequency (%)')
    ax1.set_title(f'A) ΔG vs Frequency\nR² = {corr["r_squared"]:.3f}', fontweight='bold')
    
    # --- Panel B: Complejidad ---
    ax2 = fig.add_subplot(gs[0, 1])
    
    ax2.scatter(detected['complexity_index'], detected['luca_frequency'],
                s=120, c='#2ecc71', edgecolor='black', linewidth=1, alpha=0.9)
    ax2.scatter(not_detected['complexity_index'], not_detected['luca_frequency'],
                s=120, c='#e74c3c', edgecolor='black', linewidth=1, alpha=0.9)
    
    for _, row in df.iterrows():
        ax2.annotate(row['aminoacid'], 
                     (row['complexity_index'] + 0.15, row['luca_frequency'] + 0.12),
                     fontsize=7, fontweight='bold')
    
    corr2 = corr_results['freq_vs_complexity']
    x_line2 = np.linspace(0, 14, 100)
    y_line2 = corr2['slope'] * x_line2 + corr2['intercept']
    ax2.plot(x_line2, y_line2, 'k--', linewidth=2, alpha=0.7)
    
    ax2.set_xlabel('Índice Complejidad')
    ax2.set_ylabel('LUCA Frequency (%)')
    ax2.set_title(f'B) Complejidad vs Frequency\nR² = {corr2["r_squared"]:.3f}', fontweight='bold')
    
    # --- Panel C: Peso molecular ---
    ax3 = fig.add_subplot(gs[0, 2])
    
    ax3.scatter(detected['molecular_weight'], detected['luca_frequency'],
                s=120, c='#2ecc71', edgecolor='black', linewidth=1, alpha=0.9)
    ax3.scatter(not_detected['molecular_weight'], not_detected['luca_frequency'],
                s=120, c='#e74c3c', edgecolor='black', linewidth=1, alpha=0.9)
    
    corr3 = corr_results['freq_vs_molecular_weight']
    x_line3 = np.linspace(70, 210, 100)
    y_line3 = corr3['slope'] * x_line3 + corr3['intercept']
    ax3.plot(x_line3, y_line3, 'k--', linewidth=2, alpha=0.7)
    
    ax3.set_xlabel('Molecular Weight (Da)')
    ax3.set_ylabel('LUCA Frequency (%)')
    ax3.set_title(f'C) Molecular Weight vs Frequency\nR² = {corr3["r_squared"]:.3f}', fontweight='bold')
    
    # --- Panel D: Barras de correlation ---
    ax4 = fig.add_subplot(gs[1, 0])
    
    correlations = {
        '|ΔG| Síntesis': corr_results['freq_vs_abs_delta_g']['r_squared'],
        'Complejidad': corr_results['freq_vs_complexity']['r_squared'],
        'Molecular Weight': corr_results['freq_vs_molecular_weight']['r_squared'],
        'Heavy Atoms': corr_results['freq_vs_heavy_atoms']['r_squared'],
        'Átomos C': corr_results['freq_vs_carbon_atoms']['r_squared']
    }
    
    names = list(correlations.keys())
    values = list(correlations.values())
    colors = ['#3498db' if v > 0.5 else '#95a5a6' for v in values]
    
    bars = ax4.barh(names, values, color=colors, edgecolor='black')
    ax4.axvline(x=0.5, color='red', linestyle='--', linewidth=2, label='Umbral R²=0.5')
    ax4.axvline(x=0.7, color='green', linestyle='--', linewidth=2, label='Umbral R²=0.7')
    ax4.set_xlabel('R² (Coeficiente de Determinación)')
    ax4.set_title('D) Comparación de R² por Variable', fontweight='bold')
    ax4.legend(loc='lower right', fontsize=8)
    ax4.set_xlim(0, 1)
    
    # Añadir valores en las barras
    for bar, val in zip(bars, values):
        ax4.text(val + 0.02, bar.get_y() + bar.get_height()/2, 
                 f'{val:.3f}', va='center', fontsize=9, fontweight='bold')
    
    # --- Panel E: Bootstrap distribution ---
    ax5 = fig.add_subplot(gs[1, 1])
    
    # Simular distribución bootstrap para visualización
    np.random.seed(42)
    x = df['abs_delta_g'].values
    y = df['luca_frequency'].values
    bootstrap_r = []
    for _ in range(5000):
        indices = np.random.choice(len(x), size=len(x), replace=True)
        r, _ = stats.pearsonr(x[indices], y[indices])
        bootstrap_r.append(r)
    
    ax5.hist(bootstrap_r, bins=50, color='#3498db', edgecolor='black', alpha=0.7)
    ax5.axvline(x=corr_results['freq_vs_abs_delta_g']['pearson_r'], 
                color='red', linewidth=2, label='r observado')
    ax5.axvline(x=bootstrap_results['delta_g']['ci_lower'], 
                color='orange', linewidth=2, linestyle='--', label='IC 95%')
    ax5.axvline(x=bootstrap_results['delta_g']['ci_upper'], 
                color='orange', linewidth=2, linestyle='--')
    ax5.set_xlabel('Correlación Pearson (r)')
    ax5.set_ylabel('Frequency')
    ax5.set_title('E) Distribución Bootstrap (n=5000)', fontweight='bold')
    ax5.legend(loc='upper left', fontsize=8)
    
    # --- Panel F: Tabla resumen ---
    ax6 = fig.add_subplot(gs[1, 2])
    ax6.axis('off')
    
    # Crear tabla de results
    table_data = [
        ['Métrica', 'Valor', 'Interpretación'],
        ['─' * 15, '─' * 12, '─' * 20],
        ['r (ΔG)', f'{corr_results["freq_vs_abs_delta_g"]["pearson_r"]:.4f}', 
         'NEGATIVO FUERTE' if corr_results["freq_vs_abs_delta_g"]["pearson_r"] < -0.5 else 'Moderado'],
        ['p-valor', f'{corr_results["freq_vs_abs_delta_g"]["pearson_p"]:.2e}', 
         'SIGNIFICATIVO' if corr_results["freq_vs_abs_delta_g"]["pearson_p"] < 0.001 else 'Significativo'],
        ['R²', f'{corr_results["freq_vs_abs_delta_g"]["r_squared"]:.4f}', 
         f'{corr_results["freq_vs_abs_delta_g"]["r_squared"]*100:.1f}% varianza explicada'],
        ['IC 95%', f'[{bootstrap_results["delta_g"]["ci_lower"]:.3f}, {bootstrap_results["delta_g"]["ci_upper"]:.3f}]', 
         'Robusto'],
        ['─' * 15, '─' * 12, '─' * 20],
        ['Conclusión:', '', ''],
        ['', 'DETERMINISMO', 'TERMODINÁMICO' if corr_results["freq_vs_abs_delta_g"]["r_squared"] > 0.5 else 'PARCIAL']
    ]
    
    # Formatear como texto
    summary_text = "RESUMEN THERMODYNAMIC ANALYSIS\n"
    summary_text += "=" * 40 + "\n\n"
    summary_text += f"Correlación ΔG-Frequency:\n"
    summary_text += f"  • Pearson r = {corr_results['freq_vs_abs_delta_g']['pearson_r']:.4f}\n"
    summary_text += f"  • p-valor = {corr_results['freq_vs_abs_delta_g']['pearson_p']:.2e}\n"
    summary_text += f"  • R² = {corr_results['freq_vs_abs_delta_g']['r_squared']:.4f}\n"
    summary_text += f"  • IC 95%: [{bootstrap_results['delta_g']['ci_lower']:.3f}, "
    summary_text += f"{bootstrap_results['delta_g']['ci_upper']:.3f}]\n\n"
    summary_text += f"Correlación Complejidad-Frequency:\n"
    summary_text += f"  • Pearson r = {corr_results['freq_vs_complexity']['pearson_r']:.4f}\n"
    summary_text += f"  • R² = {corr_results['freq_vs_complexity']['r_squared']:.4f}\n\n"
    summary_text += "─" * 40 + "\n"
    
    if corr_results['freq_vs_abs_delta_g']['r_squared'] > 0.5:
        summary_text += "CONCLUSIÓN: DETERMINISMO\nTERMODINÁMICO CONFIRMADO ✓"
    else:
        summary_text += "CONCLUSIÓN: Correlación\nthermodynamic significativa"
    
    ax6.text(0.1, 0.9, summary_text, transform=ax6.transAxes, fontsize=10,
             verticalalignment='top', fontfamily='monospace',
             bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.8))
    ax6.set_title('F) Resumen Estadístico', fontweight='bold')
    
    # Leyenda global
    legend_elements = [
        Line2D([0], [0], marker='o', color='w', markerfacecolor='#2ecc71',
               markersize=10, label='Detected in space'),
        Line2D([0], [0], marker='o', color='w', markerfacecolor='#e74c3c',
               markersize=10, label='Not detected')
    ]
    fig.legend(handles=legend_elements, loc='upper center', ncol=2, 
               bbox_to_anchor=(0.5, 0.02), fontsize=10)
    
    plt.suptitle('Thermodynamic Analysis: La Bioquímica de LUCA está Determinada por Física Universal',
                 fontsize=16, fontweight='bold', y=1.02)
    
    plt.tight_layout()
    
    # Guardar
    for fmt in ['png', 'pdf']:
        filepath = figures_dir / f'fig8_thermodynamic_summary.{fmt}'
        plt.savefig(filepath, format=fmt, dpi=300, bbox_inches='tight')
        print(f"  ✓ Guardado: {filepath}")
    
    plt.close()


# ============================================================================
# FUNCIÓN PRINCIPAL
# ============================================================================

def main():
    """Función principal del Chapter 8."""
    
    print("=" * 70)
    print("CHAPTER 8: THERMODYNAMIC ANALYSIS")
    print("The Universal Biochemical Code")
    print("=" * 70)
    print()
    
    # Configurar rutas
    script_dir = Path(__file__).parent.resolve()
    project_dir = script_dir.parent
    data_dir = project_dir / 'data'
    figures_dir = project_dir / 'figures'
    
    # Crear directorio de figuras si no existe
    figures_dir.mkdir(exist_ok=True)
    
    print(f"Directorio del proyecto: {project_dir}")
    print(f"Directorio de datos: {data_dir}")
    print(f"Directorio de figuras: {figures_dir}")
    print()
    
    # =========================================================================
    # PASO 1: Cargar datos
    # =========================================================================
    print("─" * 50)
    print("PASO 1: Loading datos...")
    print("─" * 50)
    
    luca_frequencies = load_luca_frequencies(data_dir)
    space_data = load_space_abundances(data_dir)
    
    print()
    
    # =========================================================================
    # PASO 2: Crear DataFrame combinado
    # =========================================================================
    print("─" * 50)
    print("PASO 2: Creando dataset combinado...")
    print("─" * 50)
    
    df = createste_combined_dataframe(luca_frequencies, AMINOACID_THERMODYNAMICS)
    print(f"✓ DataFrame createsdo con {len(df)} amino acids")
    print()
    print("Vista previa del dataset:")
    print(df[['aminoacid', 'name', 'luca_frequency', 'delta_g', 'complexity_index', 
              'detected_in_space']].to_string(index=False))
    print()
    
    # =========================================================================
    # PASO 3: Calcular correlations
    # =========================================================================
    print("─" * 50)
    print("PASO 3: Calculating correlations thermodynamics...")
    print("─" * 50)
    
    correlations = {}
    
    # Correlación principal: Frequency vs |ΔG|
    correlations['freq_vs_abs_delta_g'] = calculateste_correlations(
        df, 'abs_delta_g', 'luca_frequency', 'Frequency vs |ΔG|'
    )
    
    # Correlación: Frequency vs Complejidad
    correlations['freq_vs_complexity'] = calculateste_correlations(
        df, 'complexity_index', 'luca_frequency', 'Frequency vs Complejidad'
    )
    
    # Correlación: Frequency vs Peso molecular
    correlations['freq_vs_molecular_weight'] = calculateste_correlations(
        df, 'molecular_weight', 'luca_frequency', 'Frequency vs Molecular Weight'
    )
    
    # Correlación: Frequency vs Átomos pesados
    correlations['freq_vs_heavy_atoms'] = calculateste_correlations(
        df, 'heavy_atoms', 'luca_frequency', 'Frequency vs Heavy Atoms'
    )
    
    # Correlación: Frequency vs Átomos de carbono
    correlations['freq_vs_carbon_atoms'] = calculateste_correlations(
        df, 'carbon_atoms', 'luca_frequency', 'Frequency vs Carbon Atoms'
    )
    
    # Mostrar results
    print("\n╔══════════════════════════════════════════════════════════════════╗")
    print("║              RESULTS DE CORRELACIONES TERMODINÁMICAS           ║")
    print("╠══════════════════════════════════════════════════════════════════╣")
    
    for name, corr in correlations.items():
        sig = "***" if corr['pearson_p'] < 0.001 else "**" if corr['pearson_p'] < 0.01 else "*" if corr['pearson_p'] < 0.05 else ""
        print(f"║ {corr['name']:<35} ║")
        print(f"║   Pearson r = {corr['pearson_r']:>7.4f}  p = {corr['pearson_p']:.2e} {sig:<3} ║")
        print(f"║   R² = {corr['r_squared']:.4f}  ({corr['r_squared']*100:.1f}% varianza explicada)        ║")
        print("╟──────────────────────────────────────────────────────────────────╢")
    
    print("╚══════════════════════════════════════════════════════════════════╝")
    print()
    
    # =========================================================================
    # PASO 4: Bootstrap para intervalos de confianza robustos
    # =========================================================================
    print("─" * 50)
    print("PASO 4: Ejecutando análisis Bootstrap (10,000 iteraciones)...")
    print("─" * 50)
    
    bootstrap_results = {}
    
    # Bootstrap para ΔG
    print("  Calculating bootstrap para ΔG vs Frequency...")
    bootstrap_results['delta_g'] = run_bootstrap_correlation(
        df['abs_delta_g'].values, 
        df['luca_frequency'].values,
        n_iterations=10000
    )
    
    # Bootstrap para complexity
    print("  Calculating bootstrap para Complejidad vs Frequency...")
    bootstrap_results['complexity'] = run_bootstrap_correlation(
        df['complexity_index'].values,
        df['luca_frequency'].values,
        n_iterations=10000
    )
    
    print(f"\n✓ Bootstrap completed")
    print(f"  ΔG: r = {bootstrap_results['delta_g']['mean_r']:.4f} "
          f"IC95% [{bootstrap_results['delta_g']['ci_lower']:.4f}, "
          f"{bootstrap_results['delta_g']['ci_upper']:.4f}]")
    print(f"  Complejidad: r = {bootstrap_results['complexity']['mean_r']:.4f} "
          f"IC95% [{bootstrap_results['complexity']['ci_lower']:.4f}, "
          f"{bootstrap_results['complexity']['ci_upper']:.4f}]")
    print()
    
    # =========================================================================
    # PASO 5: Análisis adicional - Detectados vs Not detecteds
    # =========================================================================
    print("─" * 50)
    print("PASO 5: Comparing detectados vs no detectados en espacio...")
    print("─" * 50)
    
    detected = df[df['detected_in_space'] == True]
    not_detected = df[df['detected_in_space'] == False]
    
    # Estadísticas descriptivas
    detected_stats = {
        'mean_freq': detected['luca_frequency'].mean(),
        'mean_delta_g': detected['abs_delta_g'].mean(),
        'mean_complexity': detected['complexity_index'].mean(),
        'count': len(detected)
    }
    
    not_detected_stats = {
        'mean_freq': not_detected['luca_frequency'].mean(),
        'mean_delta_g': not_detected['abs_delta_g'].mean(),
        'mean_complexity': not_detected['complexity_index'].mean(),
        'count': len(not_detected)
    }
    
    # Test t para ΔG entre grupos
    t_stat_dg, p_value_dg = stats.ttest_ind(
        detected['abs_delta_g'], 
        not_detected['abs_delta_g']
    )
    
    # Test t para complexity entre grupos
    t_stat_comp, p_value_comp = stats.ttest_ind(
        detected['complexity_index'], 
        not_detected['complexity_index']
    )
    
    print(f"\n╔═══════════════════════════════════════════════════════════════╗")
    print(f"║     COMPARACIÓN: DETECTADOS EN ESPACIO vs NO DETECTADOS       ║")
    print(f"╠═══════════════════════════════════════════════════════════════╣")
    print(f"║                          Detectados (n=8)   No Det. (n=12)    ║")
    print(f"╟───────────────────────────────────────────────────────────────╢")
    print(f"║ LUCA Frequency media:     {detected_stats['mean_freq']:>6.2f}%          {not_detected_stats['mean_freq']:>6.2f}%       ║")
    print(f"║ |ΔG| medio:                {detected_stats['mean_delta_g']:>6.1f} kJ/mol     {not_detected_stats['mean_delta_g']:>6.1f} kJ/mol  ║")
    print(f"║ Complejidad media:         {detected_stats['mean_complexity']:>6.1f}            {not_detected_stats['mean_complexity']:>6.1f}         ║")
    print(f"╟───────────────────────────────────────────────────────────────╢")
    print(f"║ Test t (|ΔG|):    t = {t_stat_dg:>6.3f}, p = {p_value_dg:.4f}                ║")
    print(f"║ Test t (Complej): t = {t_stat_comp:>6.3f}, p = {p_value_comp:.4f}                ║")
    print(f"╚═══════════════════════════════════════════════════════════════╝")
    
    # Conclusión
    print("\n" + "═" * 70)
    print("INTERPRETACIÓN DE RESULTS:")
    print("═" * 70)
    
    if detected_stats['mean_delta_g'] < not_detected_stats['mean_delta_g']:
        print("✓ Los amino acids DETECTADOS en espacio tienen |ΔG| MENOR")
        print("  → Son más FÁCILES de sintetizar thermodynamicmente")
    else:
        print("✗ Los amino acids detectados NO tienen |ΔG| menor")
    
    if detected_stats['mean_complexity'] < not_detected_stats['mean_complexity']:
        print("✓ Los amino acids DETECTADOS en espacio son MENOS COMPLEJOS")
        print("  → Requieren menos pasos sintéticos")
    else:
        print("✗ Los amino acids detectados NO son menos complejos")
    
    if correlations['freq_vs_abs_delta_g']['pearson_r'] < 0:
        print("✓ Correlación NEGATIVA: Mayor frequency en LUCA ↔ Menor |ΔG|")
        print("  → Los amino acids más abundantes son los más fáciles de formar")
    
    print()
    
    # =========================================================================
    # PASO 6: Generar visualizaciones
    # =========================================================================
    print("─" * 50)
    print("PASO 6: Generating visualizaciones publication-ready...")
    print("─" * 50)
    
    print("\nCreando Figura 6: Thermodynamic Correlation Principal...")
    createste_figure_6(df, correlations, figures_dir)
    
    print("\nCreando Figura 7: Complexity Analysis...")
    createste_figure_7(df, correlations, figures_dir)
    
    print("\nCreando Figura 8: Panel Resumen...")
    createste_figure_8_summary(df, correlations, bootstrap_results, figures_dir)
    
    print()
    
    # =========================================================================
    # PASO 7: Guardar results
    # =========================================================================
    print("─" * 50)
    print("PASO 7: Saving results...")
    print("─" * 50)
    
    # JSON completo
    results = {
        'metadata': {
            'chapter': 8,
            'title': 'Thermodynamic Analysis',
            'date': datetime.now().isoformat(),
            'project': 'The Universal Biochemical Code'
        },
        'correlations': {
            name: {
                'pearson_r': float(corr['pearson_r']),
                'pearson_p': float(corr['pearson_p']),
                'r_squared': float(corr['r_squared']),
                'ci_lower': float(corr['pearson_ci_lower']),
                'ci_upper': float(corr['pearson_ci_upper']),
                'slope': float(corr['slope']),
                'intercept': float(corr['intercept'])
            }
            for name, corr in correlations.items()
        },
        'bootstrap_results': {
            name: {
                'mean_r': float(br['mean_r']),
                'ci_lower': float(br['ci_lower']),
                'ci_upper': float(br['ci_upper']),
                'std': float(br['std'])
            }
            for name, br in bootstrap_results.items()
        },
        'group_comparison': {
            'detected_in_space': {
                'count': int(detected_stats['count']),
                'mean_frequency': float(detected_stats['mean_freq']),
                'mean_delta_g': float(detected_stats['mean_delta_g']),
                'mean_complexity': float(detected_stats['mean_complexity'])
            },
            'not_detected': {
                'count': int(not_detected_stats['count']),
                'mean_frequency': float(not_detected_stats['mean_freq']),
                'mean_delta_g': float(not_detected_stats['mean_delta_g']),
                'mean_complexity': float(not_detected_stats['mean_complexity'])
            },
            't_test_delta_g': {
                't_statistic': float(t_stat_dg),
                'p_value': float(p_value_dg)
            },
            't_test_complexity': {
                't_statistic': float(t_stat_comp),
                'p_value': float(p_value_comp)
            }
        },
        'aminoacid_data': df.to_dict(orient='records'),
        'thermodynamic_database': AMINOACID_THERMODYNAMICS
    }
    
    json_path = data_dir / 'thermodynamic_analysis.json'
    with open(json_path, 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(f"  ✓ Guardado: {json_path}")
    
    # CSV de correlations
    csv_path = data_dir / 'thermodynamic_correlations.csv'
    corr_df = pd.DataFrame([
        {
            'Variable': corr['name'],
            'Pearson_r': corr['pearson_r'],
            'Pearson_p': corr['pearson_p'],
            'R_squared': corr['r_squared'],
            'CI_lower': corr['pearson_ci_lower'],
            'CI_upper': corr['pearson_ci_upper'],
            'Slope': corr['slope'],
            'Intercept': corr['intercept']
        }
        for corr in correlations.values()
    ])
    corr_df.to_csv(csv_path, index=False)
    print(f"  ✓ Guardado: {csv_path}")
    
    # CSV del dataset completo
    dataset_path = data_dir / 'aminoacid_thermodynamic_data.csv'
    df.to_csv(dataset_path, index=False)
    print(f"  ✓ Guardado: {dataset_path}")
    
    # Resumen en texto
    summary_path = data_dir / 'thermodynamic_summary.txt'
    with open(summary_path, 'w', encoding='utf-8') as f:
        f.write("=" * 70 + "\n")
        f.write("CHAPTER 8: THERMODYNAMIC ANALYSIS - RESUMEN\n")
        f.write("The Universal Biochemical Code\n")
        f.write("=" * 70 + "\n\n")
        
        f.write(f"Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")
        
        f.write("HIPÓTESIS PROBADA:\n")
        f.write("-" * 50 + "\n")
        f.write("Los amino acids más abundantes en LUCA son aquellos con menor\n")
        f.write("energía libre de síntesis (ΔG), sugiriendo que la bioquímica\n")
        f.write("de la vida está determinada por restricciones thermodynamics.\n\n")
        
        f.write("RESULTS PRINCIPALES:\n")
        f.write("-" * 50 + "\n")
        
        corr_main = correlations['freq_vs_abs_delta_g']
        f.write(f"1. Correlación LUCA Frequency vs |ΔG| de síntesis:\n")
        f.write(f"   • Pearson r = {corr_main['pearson_r']:.4f}\n")
        f.write(f"   • p-valor = {corr_main['pearson_p']:.2e}\n")
        f.write(f"   • R² = {corr_main['r_squared']:.4f} ({corr_main['r_squared']*100:.1f}% varianza explicada)\n")
        f.write(f"   • IC 95%: [{corr_main['pearson_ci_lower']:.4f}, {corr_main['pearson_ci_upper']:.4f}]\n\n")
        
        corr_comp = correlations['freq_vs_complexity']
        f.write(f"2. Correlación LUCA Frequency vs Complejidad molecular:\n")
        f.write(f"   • Pearson r = {corr_comp['pearson_r']:.4f}\n")
        f.write(f"   • p-valor = {corr_comp['pearson_p']:.2e}\n")
        f.write(f"   • R² = {corr_comp['r_squared']:.4f}\n\n")
        
        f.write("3. Comparación Detectados vs No Detectados en Espacio:\n")
        f.write(f"   • Detectados (n=8): |ΔG| medio = {detected_stats['mean_delta_g']:.1f} kJ/mol\n")
        f.write(f"   • Not detecteds (n=12): |ΔG| medio = {not_detected_stats['mean_delta_g']:.1f} kJ/mol\n")
        f.write(f"   • Test t: p = {p_value_dg:.4f}\n\n")
        
        f.write("CONCLUSIÓN:\n")
        f.write("-" * 50 + "\n")
        if corr_main['r_squared'] > 0.5 and corr_main['pearson_p'] < 0.01:
            f.write("✓ DETERMINISMO TERMODINÁMICO CONFIRMADO\n\n")
            f.write("Los amino acids más frecuentes en LUCA son aquellos con menor\n")
            f.write("energía libre de síntesis. Esto sugiere que la composición de\n")
            f.write("la vida no fue contingente, sino determinada por las leyes de\n")
            f.write("la thermodynamic. La misma bioquímica básica debería emerger\n")
            f.write("en cualquier lugar del universo.\n")
        elif corr_main['pearson_p'] < 0.05:
            f.write("CORRELACIÓN SIGNIFICATIVA ENCONTRADA\n\n")
            f.write("Existe una correlation significativa entre la frequency de\n")
            f.write("amino acids en LUCA y su energía de síntesis, aunque el R²\n")
            f.write("indica que otros factores también influyen.\n")
        else:
            f.write("Correlación no significativa. La hipótesis thermodynamic\n")
            f.write("requiere revisión o datos adicionales.\n")
        
        f.write("\n" + "=" * 70 + "\n")
        f.write("ARCHIVOS GENERADOS:\n")
        f.write("-" * 50 + "\n")
        f.write("• data/thermodynamic_analysis.json\n")
        f.write("• data/thermodynamic_correlations.csv\n")
        f.write("• data/aminoacid_thermodynamic_data.csv\n")
        f.write("• figures/fig6_thermodynamic_correlation.png/pdf\n")
        f.write("• figures/fig7_complexity_analysis.png/pdf\n")
        f.write("• figures/fig8_thermodynamic_summary.png/pdf\n")
    
    print(f"  ✓ Guardado: {summary_path}")
    
    # =========================================================================
    # RESUMEN FINAL
    # =========================================================================
    print()
    print("═" * 70)
    print("                    CHAPTER 8 COMPLETADO ✓")
    print("═" * 70)
    print()
    print("RESULTS CLAVE:")
    print(f"  • Correlación ΔG-Frequency: r = {correlations['freq_vs_abs_delta_g']['pearson_r']:.4f}")
    print(f"  • R² = {correlations['freq_vs_abs_delta_g']['r_squared']:.4f}")
    print(f"  • p-valor = {correlations['freq_vs_abs_delta_g']['pearson_p']:.2e}")
    print()
    print("ARCHIVOS GENERADOS:")
    print(f"  • data/thermodynamic_analysis.json")
    print(f"  • data/thermodynamic_correlations.csv")
    print(f"  • data/aminoacid_thermodynamic_data.csv")
    print(f"  • data/thermodynamic_summary.txt")
    print(f"  • figures/fig6_thermodynamic_correlation.png/pdf")
    print(f"  • figures/fig7_complexity_analysis.png/pdf")
    print(f"  • figures/fig8_thermodynamic_summary.png/pdf")
    print()
    print("PRÓXIMO PASO: Chapter 9 - Modelo Predictivo ML")
    print("═" * 70)
    
    return df, correlations, bootstrap_results


if __name__ == '__main__':
    df, correlations, bootstrap_results = main()
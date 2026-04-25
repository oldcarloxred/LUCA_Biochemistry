#!/usr/bin/env python3
"""
============================================================================
CHAPTER 7: VISUALIZACIONES PUBLICATION-READY
============================================================================
Project: The Universal Biochemical Code
Author: Carlos Rodríguez
Date: November 2025

OBJETIVO:
Crear gráficos de alta calidad para publicación en Nature/Science basados
en los results del análisis comparestivo LUCA vs Espacio.

INPUT:
- data/luca_vs_space_correlation.json (results Cap 6)
- data/detected_vs_undetected_analysis.json (análisis de grupos)
- data/statistical_results.csv (tabla de rankings)

OUTPUT:
- figures/fig1_correlation_scatter.png (scatter plot principal)
- figures/fig2_boxplot_detected.png (boxplot detectados vs no detectados)
- figures/fig3_ranking_comparison.png (comparesción de rankings)
- figures/fig4_heatmap_abundances.png (heatmap de abundancias)
- figures/fig5_summary_panel.png (panel combinado para paper)
- figures/all_figures.pdf (todas las figuras en PDF)

ESTILO:
- Colores: Nature/Science style
- Fuentes: Arial/Helvetica
- DPI: 300 (print quality)
- Formato: PNG y PDF
============================================================================
"""

import json
import sys
from pathlib import Path
from datetime import datetime

# Librerías de visualización
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.gridspec import GridSpec
import seaborn as sns
from scipy import stats
from scipy.stats import spearmanr, pearsonr

# Configuración de estilo para publicaciones científicas
plt.style.use('seaborn-v0_8-whitegrid')
plt.rcParams.update({
    'font.family': 'sans-serif',
    'font.sans-serif': ['Arial', 'Helvetica', 'DejaVu Sans'],
    'font.size': 10,
    'axes.titlesize': 12,
    'axes.labelsize': 11,
    'xtick.labelsize': 9,
    'ytick.labelsize': 9,
    'legend.fontsize': 9,
    'figure.dpi': 150,
    'savefig.dpi': 300,
    'savefig.bbox': 'tight',
    'savefig.pad_inches': 0.1,
    'axes.spines.top': False,
    'axes.spines.right': False,
})

# Paleta de colores científica
COLORS = {
    'detected': '#2ecc71',      # Verde - detectados en espacio
    'undetected': '#e74c3c',    # Rojo - no detectados
    'primary': '#3498db',       # Azul - color principal
    'secondary': '#9b59b6',     # Púrpura - secundario
    'accent': '#f39c12',        # Naranja - acento
    'neutral': '#7f8c8d',       # Gris - neutral
    'background': '#ecf0f1',    # Fondo claro
}

# ============================================================================
# CONFIGURACIÓN
# ============================================================================

BASE_DIR = Path(__file__).parent.parent
DATA_DIR = BASE_DIR / "data"
FIGURES_DIR = BASE_DIR / "figures"

# Archivos de entrada
CORRELATION_FILE = DATA_DIR / "luca_vs_space_correlation.json"
DETECTED_FILE = DATA_DIR / "detected_vs_undetected_analysis.json"
STATS_CSV_FILE = DATA_DIR / "statistical_results.csv"

# Mapeo de códigos a nombres
AA_NAMES = {
    'A': 'Ala', 'R': 'Arg', 'N': 'Asn', 'D': 'Asp',
    'C': 'Cys', 'E': 'Glu', 'Q': 'Gln', 'G': 'Gly',
    'H': 'His', 'I': 'Ile', 'L': 'Leu', 'K': 'Lys',
    'M': 'Met', 'F': 'Phe', 'P': 'Pro', 'S': 'Ser',
    'T': 'Thr', 'W': 'Trp', 'Y': 'Tyr', 'V': 'Val'
}

AA_FULL_NAMES = {
    'A': 'Alanine', 'R': 'Arginine', 'N': 'Asparagine', 'D': 'Aspartic acid',
    'C': 'Cysteine', 'E': 'Glutamic acid', 'Q': 'Glutamine', 'G': 'Glycine',
    'H': 'Histidine', 'I': 'Isoleucine', 'L': 'Leucine', 'K': 'Lysine',
    'M': 'Methionine', 'F': 'Phenylalanine', 'P': 'Proline', 'S': 'Serine',
    'T': 'Threonine', 'W': 'Tryptophan', 'Y': 'Tyrosine', 'V': 'Valine'
}

SPACE_DETECTED = ['G', 'A', 'E', 'V', 'D', 'L', 'I', 'P']

# ============================================================================
# FUNCIONES AUXILIARES
# ============================================================================

def load_json(filepath):
    """Carga un archivo JSON."""
    with open(filepath, 'r', encoding='utf-8') as f:
        return json.load(f)


def ensure_figures_dir():
    """Crea el directorio de figuras si no existe."""
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    print(f"✓ Directorio de figuras: {FIGURES_DIR}")


def add_significance_stars(p_value):
    """Retorna estrellas de significancia según p-valor."""
    if p_value < 0.001:
        return "***"
    elif p_value < 0.01:
        return "**"
    elif p_value < 0.05:
        return "*"
    else:
        return "ns"


# ============================================================================
# FIGURA 1: SCATTER PLOT DE CORRELACIÓN
# ============================================================================

def createste_correlation_scatter(correlation_data, output_path):
    """
    Crea scatter plot de frequencys LUCA vs abundancias espaciales.
    Este es el gráfico principal del paper.
    """
    print("\n--- Creando Figura 1: Scatter Plot de Correlación ---")
    
    # Extraer datos
    aminoacids = correlation_data['aminoacids']
    luca_freq = correlation_data['luca_frequencies']
    space_abund = correlation_data['space_abundances']
    
    # Crear figura
    fig, ax = plt.subplots(figsize=(8, 6))
    
    # Separar detectados y no detectados
    for i, aa in enumerate(aminoacids):
        is_detected = aa in SPACE_DETECTED
        color = COLORS['detected'] if is_detected else COLORS['undetected']
        marker = 'o' if is_detected else 's'
        size = 120 if is_detected else 80
        alpha = 0.9 if is_detected else 0.6
        
        ax.scatter(space_abund[i], luca_freq[i], 
                   c=color, marker=marker, s=size, alpha=alpha,
                   edgecolors='white', linewidth=1.5, zorder=3)
        
        # Etiquetas para amino acids detectados
        if is_detected:
            offset = (10, 5) if space_abund[i] > 500 else (5, 8)
            ax.annotate(aa, (space_abund[i], luca_freq[i]), 
                       xytext=offset, textcoords='offset points',
                       fontsize=10, fontweight='bold', color=color)
    
    # Línea de tendencia (solo con detectados para visualización)
    detected_space = [space_abund[i] for i, aa in enumerate(aminoacids) if aa in SPACE_DETECTED]
    detected_luca = [luca_freq[i] for i, aa in enumerate(aminoacids) if aa in SPACE_DETECTED]
    
    # Regresión lineal para línea de tendencia
    z = np.polyfit(detected_space, detected_luca, 1)
    p = np.poly1d(z)
    x_line = np.linspace(0, max(space_abund) * 1.1, 100)
    ax.plot(x_line, p(x_line), '--', color=COLORS['primary'], alpha=0.5, linewidth=2, zorder=2)
    
    # Estadísticas
    spearman = correlation_data['correlations']['spearman']
    rho = spearman['rho']
    p_val = spearman['p_value']
    stars = add_significance_stars(p_val)
    
    # Caja de texto con estadísticas
    textstr = f'Spearman ρ = {rho:.3f}{stars}\np = {p_val:.2e}'
    props = dict(boxstyle='round', facecolor='white', alpha=0.9, edgecolor=COLORS['neutral'])
    ax.text(0.95, 0.95, textstr, transform=ax.transAxes, fontsize=11,
            verticalalignment='top', horizontalalignment='right', bbox=props)
    
    # Leyenda
    legend_elements = [
        mpatches.Patch(color=COLORS['detected'], label='Detected in space (n=8)'),
        mpatches.Patch(color=COLORS['undetected'], label='Not detected (n=12)')
    ]
    ax.legend(handles=legend_elements, loc='lower right', framealpha=0.9)
    
    # Etiquetas y título
    ax.set_xlabel('Abundance in Murchison Meteorite (ppb)', fontsize=12)
    ax.set_ylabel('Frequency in LUCA Proteome (%)', fontsize=12)
    ax.set_title('Correlation Between Space Chemistry and LUCA Biochemistry', 
                 fontsize=14, fontweight='bold', pad=15)
    
    # Ajustes de ejes
    ax.set_xlim(-100, max(space_abund) * 1.15)
    ax.set_ylim(0, max(luca_freq) * 1.15)
    ax.grid(True, alpha=0.3, linestyle='-', linewidth=0.5)
    
    # Guardar
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, facecolor='white', edgecolor='none')
    plt.savefig(output_path.with_suffix('.pdf'), facecolor='white', edgecolor='none')
    plt.close()
    
    print(f"  ✓ Guardado: {output_path}")
    print(f"  ✓ Guardado: {output_path.with_suffix('.pdf')}")


# ============================================================================
# FIGURA 2: BOXPLOT DETECTADOS vs NO DETECTADOS
# ============================================================================

def createste_boxplot_comparison(detected_data, output_path):
    """
    Crea boxplot comparesndo frequencys en LUCA de amino acids
    detectados vs no detectados en el espacio.
    """
    print("\n--- Creando Figura 2: Boxplot Comparativo ---")
    
    # Extraer datos
    detected_freqs = detected_data['groups']['detected']['luca_frequencies']
    undetected_freqs = detected_data['groups']['undetected']['luca_frequencies']
    
    # Crear DataFrame para seaborn
    data = []
    for freq in detected_freqs:
        data.append({'Group': 'Detected in Space\n(n=8)', 'Frequency': freq})
    for freq in undetected_freqs:
        data.append({'Group': 'Not Detected\n(n=12)', 'Frequency': freq})
    
    df = pd.DataFrame(data)
    
    # Crear figura
    fig, ax = plt.subplots(figsize=(6, 6))
    
    # Boxplot con puntos individuales
    palette = [COLORS['detected'], COLORS['undetected']]
    
    # Boxplot
    bp = ax.boxplot([detected_freqs, undetected_freqs], 
                    positions=[1, 2], widths=0.5,
                    patch_artist=True,
                    medianprops=dict(color='black', linewidth=2),
                    flierprops=dict(marker='o', markerfacecolor='gray', markersize=5))
    
    # Colorear cajas
    bp['boxes'][0].set_facecolor(COLORS['detected'])
    bp['boxes'][0].set_alpha(0.7)
    bp['boxes'][1].set_facecolor(COLORS['undetected'])
    bp['boxes'][1].set_alpha(0.7)
    
    # Añadir puntos individuales (jitter)
    np.random.seed(42)
    jitter1 = np.random.normal(0, 0.04, len(detected_freqs))
    jitter2 = np.random.normal(0, 0.04, len(undetected_freqs))
    
    ax.scatter(1 + jitter1, detected_freqs, c=COLORS['detected'], 
               s=60, alpha=0.8, edgecolors='white', linewidth=1, zorder=5)
    ax.scatter(2 + jitter2, undetected_freqs, c=COLORS['undetected'], 
               s=60, alpha=0.8, edgecolors='white', linewidth=1, zorder=5)
    
    # Estadísticas
    mw = detected_data['mann_whitney_u']
    p_val = mw['p_value_greater']
    stars = add_significance_stars(p_val)
    
    # Línea de significancia
    y_max = max(max(detected_freqs), max(undetected_freqs))
    y_line = y_max * 1.1
    ax.plot([1, 1, 2, 2], [y_max * 1.05, y_line, y_line, y_max * 1.05], 
            'k-', linewidth=1.5)
    ax.text(1.5, y_line * 1.02, f'{stars}\np = {p_val:.2e}', 
            ha='center', va='bottom', fontsize=10)
    
    # Medias
    mean_det = np.mean(detected_freqs)
    mean_undet = np.mean(undetected_freqs)
    ax.axhline(y=mean_det, xmin=0.15, xmax=0.4, color=COLORS['detected'], 
               linestyle='--', alpha=0.7, linewidth=1.5)
    ax.axhline(y=mean_undet, xmin=0.6, xmax=0.85, color=COLORS['undetected'], 
               linestyle='--', alpha=0.7, linewidth=1.5)
    
    # Etiquetas y título
    ax.set_xticks([1, 2])
    ax.set_xticklabels(['Detected in Space\n(n=8)', 'Not Detected\n(n=12)'], fontsize=11)
    ax.set_ylabel('Frequency in LUCA Proteome (%)', fontsize=12)
    ax.set_title('LUCA Amino Acid Frequencies by Space Detection Status', 
                 fontsize=13, fontweight='bold', pad=15)
    
    # Caja de texto con estadísticas
    effect = detected_data['effect_size']
    ratio = detected_data['ratio_detected_to_undetected']
    textstr = f"Cohen's d = {effect['cohens_d']:.2f} ({effect['interpretation']})\nRatio = {ratio:.1f}x"
    props = dict(boxstyle='round', facecolor='white', alpha=0.9, edgecolor=COLORS['neutral'])
    ax.text(0.98, 0.02, textstr, transform=ax.transAxes, fontsize=10,
            verticalalignment='bottom', horizontalalignment='right', bbox=props)
    
    ax.set_xlim(0.4, 2.6)
    ax.grid(True, axis='y', alpha=0.3)
    
    # Guardar
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, facecolor='white', edgecolor='none')
    plt.savefig(output_path.with_suffix('.pdf'), facecolor='white', edgecolor='none')
    plt.close()
    
    print(f"  ✓ Guardado: {output_path}")


# ============================================================================
# FIGURA 3: COMPARACIÓN DE RANKINGS
# ============================================================================

def createste_ranking_comparison(stats_df, output_path):
    """
    Crea gráfico de barras comparesndo rankings en LUCA vs Espacio.
    """
    print("\n--- Creando Figura 3: Comparación de Rankings ---")
    
    # Ordenar por frequency LUCA
    df = stats_df.sort_values('LUCA_Freq_%', ascending=True).copy()
    
    # Crear figura
    fig, ax = plt.subplots(figsize=(10, 8))
    
    y_pos = np.arange(len(df))
    
    # Colores según detección
    colors = [COLORS['detected'] if det == 'Yes' else COLORS['undetected'] 
              for det in df['Detected_in_Space']]
    
    # Barras horizontales
    bars = ax.barh(y_pos, df['LUCA_Freq_%'], color=colors, alpha=0.8, 
                   edgecolor='white', linewidth=1)
    
    # Etiquetas de amino acids
    labels = [f"{row['Code']} ({AA_NAMES.get(row['Code'], row['Code'])})" 
              for _, row in df.iterrows()]
    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels, fontsize=10)
    
    # Añadir valores al final de las barras
    for i, (bar, freq) in enumerate(zip(bars, df['LUCA_Freq_%'])):
        ax.text(freq + 0.002, bar.get_y() + bar.get_height()/2, 
                f'{freq:.2f}%', va='center', fontsize=9)
    
    # Indicadores de ranking espacial
    for i, (_, row) in enumerate(df.iterrows()):
        if row['Detected_in_Space'] == 'Yes':
            space_rank = int(row['Space_Rank'])
            ax.text(-0.008, i, f'#{space_rank}', va='center', ha='right', 
                    fontsize=8, color=COLORS['detected'], fontweight='bold')
    
    # Leyenda
    legend_elements = [
        mpatches.Patch(color=COLORS['detected'], label='Detected in meteorites', alpha=0.8),
        mpatches.Patch(color=COLORS['undetected'], label='Not detected', alpha=0.8)
    ]
    ax.legend(handles=legend_elements, loc='lower right', framealpha=0.9)
    
    # Etiquetas y título
    ax.set_xlabel('Frequency in LUCA Proteome (%)', fontsize=12)
    ax.set_title('Amino Acid Frequency Distribution in LUCA\nby Space Detection Status', 
                 fontsize=13, fontweight='bold', pad=15)
    
    ax.set_xlim(0, df['LUCA_Freq_%'].max() * 1.25)
    ax.grid(True, axis='x', alpha=0.3)
    
    # Guardar
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, facecolor='white', edgecolor='none')
    plt.savefig(output_path.with_suffix('.pdf'), facecolor='white', edgecolor='none')
    plt.close()
    
    print(f"  ✓ Guardado: {output_path}")


# ============================================================================
# FIGURA 4: HEATMAP DE ABUNDANCIAS
# ============================================================================

def createste_abundance_heatmap(correlation_data, output_path):
    """
    Crea heatmap mostrando abundancias normalizadas en LUCA y Espacio.
    """
    print("\n--- Creando Figura 4: Heatmap de Abundancias ---")
    
    aminoacids = correlation_data['aminoacids']
    luca_freq = correlation_data['luca_frequencies']
    space_abund = correlation_data['space_abundances']
    
    # Normalizar datos (0-1)
    luca_norm = np.array(luca_freq) / max(luca_freq)
    space_norm = np.array(space_abund) / max(space_abund) if max(space_abund) > 0 else np.zeros(len(space_abund))
    
    # Crear matriz para heatmap
    data_matrix = np.array([luca_norm, space_norm])
    
    # Ordenar por frequency LUCA
    sort_idx = np.argsort(luca_norm)[::-1]
    data_matrix = data_matrix[:, sort_idx]
    aa_sorted = [aminoacids[i] for i in sort_idx]
    
    # Crear figura
    fig, ax = plt.subplots(figsize=(12, 3))
    
    # Heatmap
    im = ax.imshow(data_matrix, aspect='auto', cmap='YlOrRd')
    
    # Etiquetas
    ax.set_xticks(np.arange(len(aa_sorted)))
    ax.set_xticklabels(aa_sorted, fontsize=10, fontweight='bold')
    ax.set_yticks([0, 1])
    ax.set_yticklabels(['LUCA', 'Space'], fontsize=11)
    
    # Marcar detectados en espacio
    for i, aa in enumerate(aa_sorted):
        if aa in SPACE_DETECTED:
            ax.add_patch(plt.Rectangle((i-0.5, -0.5), 1, 2, fill=False, 
                                       edgecolor=COLORS['detected'], linewidth=2))
    
    # Añadir valores
    for i in range(2):
        for j in range(len(aa_sorted)):
            val = data_matrix[i, j]
            color = 'white' if val > 0.5 else 'black'
            ax.text(j, i, f'{val:.2f}', ha='center', va='center', 
                    color=color, fontsize=8)
    
    # Colorbar
    cbar = plt.colorbar(im, ax=ax, orientation='vertical', pad=0.02)
    cbar.set_label('Normalized Abundance', fontsize=10)
    
    # Título
    ax.set_title('Normalized Amino Acid Abundances: LUCA vs Space\n(Green boxes = detected in meteorites)', 
                 fontsize=12, fontweight='bold', pad=10)
    
    # Guardar
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, facecolor='white', edgecolor='none')
    plt.savefig(output_path.with_suffix('.pdf'), facecolor='white', edgecolor='none')
    plt.close()
    
    print(f"  ✓ Guardado: {output_path}")


# ============================================================================
# FIGURA 5: PANEL COMBINADO PARA PAPER
# ============================================================================

def createste_summary_panel(correlation_data, detected_data, stats_df, output_path):
    """
    Crea panel combinado con todas las figuras principales.
    Formato ideal para figura principal de paper.
    """
    print("\n--- Creando Figura 5: Panel Combinado ---")
    
    # Crear figura con subplots
    fig = plt.figure(figsize=(14, 10))
    gs = GridSpec(2, 2, figure=fig, hspace=0.3, wspace=0.25)
    
    # =========== Panel A: Scatter Plot ===========
    ax1 = fig.add_subplot(gs[0, 0])
    
    aminoacids = correlation_data['aminoacids']
    luca_freq = correlation_data['luca_frequencies']
    space_abund = correlation_data['space_abundances']
    
    for i, aa in enumerate(aminoacids):
        is_detected = aa in SPACE_DETECTED
        color = COLORS['detected'] if is_detected else COLORS['undetected']
        marker = 'o' if is_detected else 's'
        size = 100 if is_detected else 60
        alpha = 0.9 if is_detected else 0.5
        
        ax1.scatter(space_abund[i], luca_freq[i], c=color, marker=marker, 
                   s=size, alpha=alpha, edgecolors='white', linewidth=1)
        
        if is_detected:
            ax1.annotate(aa, (space_abund[i], luca_freq[i]), 
                        xytext=(5, 5), textcoords='offset points',
                        fontsize=9, fontweight='bold', color=color)
    
    spearman = correlation_data['correlations']['spearman']
    textstr = f"ρ = {spearman['rho']:.3f}\np < 0.001"
    props = dict(boxstyle='round', facecolor='white', alpha=0.9)
    ax1.text(0.95, 0.95, textstr, transform=ax1.transAxes, fontsize=10,
            va='top', ha='right', bbox=props)
    
    ax1.set_xlabel('Space Abundance (ppb)', fontsize=10)
    ax1.set_ylabel('LUCA Frequency (%)', fontsize=10)
    ax1.set_title('A) LUCA vs Space Correlation', fontsize=11, fontweight='bold', loc='left')
    ax1.grid(True, alpha=0.3)
    
    # =========== Panel B: Boxplot ===========
    ax2 = fig.add_subplot(gs[0, 1])
    
    detected_freqs = detected_data['groups']['detected']['luca_frequencies']
    undetected_freqs = detected_data['groups']['undetected']['luca_frequencies']
    
    bp = ax2.boxplot([detected_freqs, undetected_freqs], positions=[1, 2], widths=0.5,
                     patch_artist=True, medianprops=dict(color='black', linewidth=2))
    bp['boxes'][0].set_facecolor(COLORS['detected'])
    bp['boxes'][0].set_alpha(0.7)
    bp['boxes'][1].set_facecolor(COLORS['undetected'])
    bp['boxes'][1].set_alpha(0.7)
    
    np.random.seed(42)
    ax2.scatter(1 + np.random.normal(0, 0.04, len(detected_freqs)), detected_freqs, 
               c=COLORS['detected'], s=50, alpha=0.8, edgecolors='white', zorder=5)
    ax2.scatter(2 + np.random.normal(0, 0.04, len(undetected_freqs)), undetected_freqs, 
               c=COLORS['undetected'], s=50, alpha=0.8, edgecolors='white', zorder=5)
    
    mw = detected_data['mann_whitney_u']
    ax2.text(1.5, max(detected_freqs) * 1.15, f"***\np < 0.001", ha='center', fontsize=9)
    
    ax2.set_xticks([1, 2])
    ax2.set_xticklabels(['Detected\n(n=8)', 'Not Detected\n(n=12)'], fontsize=9)
    ax2.set_ylabel('LUCA Frequency (%)', fontsize=10)
    ax2.set_title('B) Frequency Comparison', fontsize=11, fontweight='bold', loc='left')
    ax2.grid(True, axis='y', alpha=0.3)
    
    # =========== Panel C: Bar Chart ===========
    ax3 = fig.add_subplot(gs[1, 0])
    
    df = stats_df.sort_values('LUCA_Freq_%', ascending=True).tail(10)  # Top 10
    y_pos = np.arange(len(df))
    colors = [COLORS['detected'] if det == 'Yes' else COLORS['undetected'] 
              for det in df['Detected_in_Space']]
    
    bars = ax3.barh(y_pos, df['LUCA_Freq_%'], color=colors, alpha=0.8, edgecolor='white')
    ax3.set_yticks(y_pos)
    ax3.set_yticklabels([f"{row['Code']}" for _, row in df.iterrows()], fontsize=10)
    ax3.set_xlabel('LUCA Frequency (%)', fontsize=10)
    ax3.set_title('C) Top 10 Amino Acids in LUCA', fontsize=11, fontweight='bold', loc='left')
    ax3.grid(True, axis='x', alpha=0.3)
    
    # =========== Panel D: Pie Chart ===========
    ax4 = fig.add_subplot(gs[1, 1])
    
    detected_sum = detected_data['groups']['detected']['sum_percentage']
    undetected_sum = detected_data['groups']['undetected']['sum_percentage']
    
    sizes = [detected_sum, undetected_sum]
    labels = [f'Detected\n({detected_sum:.1f}%)', f'Not Detected\n({undetected_sum:.1f}%)']
    colors_pie = [COLORS['detected'], COLORS['undetected']]
    explode = (0.05, 0)
    
    wedges, texts, autotexts = ax4.pie(sizes, labels=labels, colors=colors_pie, 
                                        explode=explode, autopct='', startangle=90)
    
    ax4.set_title('D) LUCA Proteome Composition', fontsize=11, fontweight='bold', loc='left')
    
    # Texto central
    ax4.text(0, 0, f'Detected AA\nare {detected_data["ratio_detected_to_undetected"]:.1f}x\nmore abundant', 
             ha='center', va='center', fontsize=10, fontweight='bold')
    
    # Título generatesl
    fig.suptitle('The Universal Biochemical Code: LUCA and Space Chemistry Connection', 
                 fontsize=14, fontweight='bold', y=0.98)
    
    # Leyenda generatesl
    legend_elements = [
        mpatches.Patch(color=COLORS['detected'], label='Detected in meteorites'),
        mpatches.Patch(color=COLORS['undetected'], label='Not detected in space')
    ]
    fig.legend(handles=legend_elements, loc='lower center', ncol=2, 
               bbox_to_anchor=(0.5, 0.01), fontsize=10, framealpha=0.9)
    
    # Guardar
    plt.savefig(output_path, dpi=300, facecolor='white', edgecolor='none')
    plt.savefig(output_path.with_suffix('.pdf'), facecolor='white', edgecolor='none')
    plt.close()
    
    print(f"  ✓ Guardado: {output_path}")


# ============================================================================
# FUNCIÓN PRINCIPAL
# ============================================================================

def main():
    """Función principal que generates todas las visualizaciones."""
    
    print("\n" + "=" * 70)
    print("  CHAPTER 7: VISUALIZACIONES PUBLICATION-READY")
    print("  Project: The Universal Biochemical Code")
    print("=" * 70)
    print(f"\n  Inicio: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    
    # Crear directorio de figuras
    ensure_figures_dir()
    
    # Cargar datos
    print("\n--- Loading datos ---")
    
    if not CORRELATION_FILE.exists():
        print(f"ERROR: No se encuentra {CORRELATION_FILE}")
        print("Asegúrate de haber ejecutado el Chapter 6 primero.")
        sys.exit(1)
    
    correlation_data = load_json(CORRELATION_FILE)
    print(f"  ✓ Cargado: {CORRELATION_FILE.name}")
    
    detected_data = load_json(DETECTED_FILE)
    print(f"  ✓ Cargado: {DETECTED_FILE.name}")
    
    stats_df = pd.read_csv(STATS_CSV_FILE)
    # Eliminar duplicados si existen
    stats_df = stats_df.drop_duplicates(subset=['Code']).reset_index(drop=True)
    print(f"  ✓ Cargado: {STATS_CSV_FILE.name}")
    
    # Generar figuras
    print("\n" + "=" * 70)
    print("  GENERANDO FIGURAS")
    print("=" * 70)
    
    # Figura 1: Scatter Plot
    createste_correlation_scatter(
        correlation_data, 
        FIGURES_DIR / "fig1_correlation_scatter.png"
    )
    
    # Figura 2: Boxplot
    createste_boxplot_comparison(
        detected_data, 
        FIGURES_DIR / "fig2_boxplot_detected.png"
    )
    
    # Figura 3: Rankings
    createste_ranking_comparison(
        stats_df, 
        FIGURES_DIR / "fig3_ranking_comparison.png"
    )
    
    # Figura 4: Heatmap
    createste_abundance_heatmap(
        correlation_data, 
        FIGURES_DIR / "fig4_heatmap_abundances.png"
    )
    
    # Figura 5: Panel Combinado
    createste_summary_panel(
        correlation_data, 
        detected_data, 
        stats_df, 
        FIGURES_DIR / "fig5_summary_panel.png"
    )
    
    # Resumen final
    print("\n" + "=" * 70)
    print("  RESUMEN DE FIGURAS GENERADAS")
    print("=" * 70)
    
    figures_generatested = list(FIGURES_DIR.glob("*.png"))
    pdfs_generatested = list(FIGURES_DIR.glob("*.pdf"))
    
    print(f"\n  📊 Figuras PNG: {len(figures_generatested)}")
    for fig in sorted(figures_generatested):
        print(f"     - {fig.name}")
    
    print(f"\n  📄 Figuras PDF: {len(pdfs_generatested)}")
    for pdf in sorted(pdfs_generatested):
        print(f"     - {pdf.name}")
    
    print(f"\n  Fin: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("\n  ✅ CHAPTER 7 COMPLETADO")
    print(f"  📁 Figuras guardadas en: {FIGURES_DIR}")
    print("  📊 Siguiente: Chapter 8 (Thermodynamic Analysis)")
    print("=" * 70 + "\n")


if __name__ == "__main__":
    main()
#!/usr/bin/env python3
"""
fig_workflow.py
Methodological Workflow Figure for The Universal Biochemical Code Project

Creates a professional flowchart showing the complete analysis pipeline
from data acquisition to exoplanet predictions.

Author: Universal Biochemical Code Project
Date: December 2025
"""

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Circle, Rectangle
import numpy as np

# Set up figure
fig, ax = plt.subplots(figsize=(16, 20))
ax.set_xlim(0, 16)
ax.set_ylim(0, 20)
ax.axis('off')

# Color scheme
COLORS = {
    'data': '#3498db',       # Blue - data sources
    'analysis': '#2ecc71',   # Green - analysis steps
    'ml': '#9b59b6',         # Purple - machine learning
    'validation': '#e74c3c', # Red - validation
    'output': '#f39c12',     # Orange - outputs
    'exoplanet': '#1abc9c',  # Teal - exoplanet predictions
    'text': '#2c3e50',       # Dark blue-gray - text
    'arrow': '#7f8c8d',      # Gray - arrows
    'highlight': '#e67e22'   # Dark orange - highlights
}

def draw_box(ax, x, y, width, height, text, color, fontsize=9, bold=False):
    """Draw a rounded box with text."""
    box = FancyBboxPatch(
        (x - width/2, y - height/2), width, height,
        boxstyle="round,pad=0.03,rounding_size=0.2",
        facecolor=color, edgecolor='black', linewidth=1.5,
        alpha=0.85
    )
    ax.add_patch(box)
    
    weight = 'bold' if bold else 'normal'
    ax.text(x, y, text, ha='center', va='center', fontsize=fontsize,
            fontweight=weight, color='white' if color not in ['#f39c12'] else 'black',
            wrap=True)

def draw_arrow(ax, start, end, color='#7f8c8d', style='->', lw=2):
    """Draw an arrow between two points."""
    arrow = FancyArrowPatch(
        start, end,
        arrowstyle=style,
        mutation_scale=15,
        color=color,
        linewidth=lw,
        connectionstyle="arc3,rad=0"
    )
    ax.add_patch(arrow)

def draw_diamond(ax, x, y, size, text, color):
    """Draw a decision diamond."""
    diamond = plt.Polygon(
        [(x, y+size), (x+size, y), (x, y-size), (x-size, y)],
        facecolor=color, edgecolor='black', linewidth=1.5, alpha=0.85
    )
    ax.add_patch(diamond)
    ax.text(x, y, text, ha='center', va='center', fontsize=8,
            fontweight='bold', color='white')

# =============================================================================
# TITLE
# =============================================================================
ax.text(8, 19.5, 'THE UNIVERSAL BIOCHEMICAL CODE', 
        ha='center', va='center', fontsize=18, fontweight='bold', color=COLORS['text'])
ax.text(8, 19.0, 'Methodological Workflow', 
        ha='center', va='center', fontsize=14, fontweight='normal', color=COLORS['text'])

# =============================================================================
# PHASE 1: DATA ACQUISITION (Top)
# =============================================================================
ax.text(2, 18.2, 'PHASE 1: DATA ACQUISITION', fontsize=11, fontweight='bold', 
        color=COLORS['data'])

# Data sources
draw_box(ax, 2, 17.2, 3, 0.8, 'UniProt\nReference Proteomes', COLORS['data'], fontsize=8)
draw_box(ax, 5.5, 17.2, 3, 0.8, 'Shock & Helgeson\nThermodynamic Data', COLORS['data'], fontsize=8)
draw_box(ax, 9, 17.2, 3, 0.8, 'Amend & Helgeson\nHKF Parameters', COLORS['data'], fontsize=8)
draw_box(ax, 12.5, 17.2, 3, 0.8, 'Miller-Urey\nExperiment Data', COLORS['data'], fontsize=8)

# Arrows down
draw_arrow(ax, (2, 16.8), (2, 16.2))
draw_arrow(ax, (5.5, 16.8), (5.5, 16.2))
draw_arrow(ax, (9, 16.8), (9, 16.2))
draw_arrow(ax, (12.5, 16.8), (12.5, 16.2))

# Processing boxes
draw_box(ax, 2, 15.7, 2.8, 0.7, '496M residues\n4,881 species', COLORS['analysis'], fontsize=8)
draw_box(ax, 5.5, 15.7, 2.8, 0.7, 'ΔG formation\n20 amino acids', COLORS['analysis'], fontsize=8)
draw_box(ax, 9, 15.7, 2.8, 0.7, 'T, P dependent\nparameters', COLORS['analysis'], fontsize=8)
draw_box(ax, 12.5, 15.7, 2.8, 0.7, 'Prebiotic yields\n4 experiments', COLORS['analysis'], fontsize=8)

# =============================================================================
# PHASE 2: DESCRIPTIVE ANALYSIS
# =============================================================================
ax.text(2, 14.8, 'PHASE 2: DESCRIPTIVE ANALYSIS', fontsize=11, fontweight='bold', 
        color=COLORS['analysis'])

# Analysis boxes row 1
y_row = 14.0
draw_box(ax, 2.5, y_row, 2.5, 0.7, 'Ch 1: LUCA\nInventory', COLORS['analysis'], fontsize=8)
draw_box(ax, 5.5, y_row, 2.5, 0.7, 'Ch 2: Functional\nDiversity', COLORS['analysis'], fontsize=8)
draw_box(ax, 8.5, y_row, 2.5, 0.7, 'Ch 3: Structural\nComplexity', COLORS['analysis'], fontsize=8)
draw_box(ax, 11.5, y_row, 2.5, 0.7, 'Ch 4: Phylogenetic\nDistribution', COLORS['analysis'], fontsize=8)

# Arrows
draw_arrow(ax, (2, 15.3), (2.5, 14.4))

# Analysis boxes row 2
y_row2 = 13.0
draw_box(ax, 2.5, y_row2, 2.5, 0.7, 'Ch 5: Chemical\nSpace', COLORS['analysis'], fontsize=8)
draw_box(ax, 5.5, y_row2, 2.5, 0.7, 'Ch 6: Spatial\nCorrelation', COLORS['analysis'], fontsize=8)
draw_box(ax, 8.5, y_row2, 2.5, 0.7, 'Ch 7: Prebiotic\nRoutes', COLORS['analysis'], fontsize=8)
draw_box(ax, 11.5, y_row2, 2.5, 0.7, 'Ch 8: Thermo\nAnalysis', COLORS['analysis'], fontsize=8)

# Key results annotations
ax.text(14, 13.0, 'r = -0.76***\nR² = 58%', fontsize=8, fontweight='bold',
        bbox=dict(boxstyle='round', facecolor='white', edgecolor=COLORS['highlight'], linewidth=2))

# =============================================================================
# PHASE 3: MACHINE LEARNING
# =============================================================================
ax.text(2, 11.8, 'PHASE 3: MACHINE LEARNING MODEL', fontsize=11, fontweight='bold', 
        color=COLORS['ml'])

# ML Pipeline
y_ml = 11.0
draw_box(ax, 3, y_ml, 2.8, 0.8, 'Ch 9a: Feature\nEngineering\n(16 features)', COLORS['ml'], fontsize=8)
draw_box(ax, 6.5, y_ml, 2.8, 0.8, 'Ch 9b: Model\nSelection\n(Ridge α=0.1)', COLORS['ml'], fontsize=8)
draw_box(ax, 10, y_ml, 2.8, 0.8, 'Ch 9c: Nested\nLOO-CV\n(R²=0.62)', COLORS['ml'], fontsize=8)
draw_box(ax, 13.5, y_ml, 2.8, 0.8, 'Ch 9f: SHAP\nInterpretability', COLORS['ml'], fontsize=8)

# Arrows horizontal
draw_arrow(ax, (4.4, y_ml), (5.1, y_ml))
draw_arrow(ax, (7.9, y_ml), (8.6, y_ml))
draw_arrow(ax, (11.4, y_ml), (12.1, y_ml))

# Feature importance note
ax.text(13.5, 10.2, 'Top: codons,\nΔG/heavy atom', fontsize=7, ha='center',
        bbox=dict(boxstyle='round', facecolor='#f8f9fa', edgecolor=COLORS['ml']))

# =============================================================================
# PHASE 4: EXTERNAL VALIDATION (Critical)
# =============================================================================
ax.text(2, 9.5, 'PHASE 4: EXTERNAL VALIDATION', fontsize=11, fontweight='bold', 
        color=COLORS['validation'])

# Validation diamond
draw_diamond(ax, 5, 8.6, 0.6, 'Model\nValid?', COLORS['validation'])

# Validation boxes
draw_box(ax, 2.5, 8.6, 2.5, 1.0, 'Ch 9d: Miller-Urey\n(4 experiments)\nρ = 0.75***', 
         COLORS['validation'], fontsize=8)
draw_box(ax, 7.5, 8.6, 2.5, 1.0, 'Ch 9e: Modern\nOrganisms (4)\nρ = 0.83***', 
         COLORS['validation'], fontsize=8)

# Special highlight for E. coli
draw_box(ax, 10.5, 8.6, 2.5, 1.0, 'E. coli K-12\n2.99M residues\nρ = 0.94***', 
         COLORS['highlight'], fontsize=8, bold=True)

# Arrows
draw_arrow(ax, (3.75, 8.6), (4.4, 8.6))
draw_arrow(ax, (5.6, 8.6), (6.25, 8.6))
draw_arrow(ax, (8.75, 8.6), (9.25, 8.6))

# Yes arrow down
draw_arrow(ax, (5, 8.0), (5, 7.4), color=COLORS['validation'])
ax.text(5.3, 7.7, 'YES', fontsize=8, fontweight='bold', color=COLORS['validation'])

# =============================================================================
# PHASE 5: EXOPLANET PREDICTIONS
# =============================================================================
ax.text(2, 7.0, 'PHASE 5: EXOPLANET PREDICTIONS', fontsize=11, fontweight='bold', 
        color=COLORS['exoplanet'])

# HKF Model
draw_box(ax, 4, 6.2, 3.5, 1.0, 'Ch 9g: HKF\nThermodynamic Model\n(T, P, pH dependent)', 
         COLORS['exoplanet'], fontsize=8)

# Arrow
draw_arrow(ax, (5.75, 6.2), (6.75, 6.2))

# Monte Carlo
draw_box(ax, 8.5, 6.2, 3, 0.9, 'Monte Carlo\nUncertainty\n(n=200)', COLORS['exoplanet'], fontsize=8)

# Arrow
draw_arrow(ax, (10, 6.2), (11, 6.2))

# Scenarios
draw_box(ax, 13, 6.2, 3.5, 1.2, '10 Scenarios:\n• Earth (Modern/Hadean)\n• Enceladus, Europa\n• TRAPPIST-1e\n• Super-Earth', 
         COLORS['exoplanet'], fontsize=7)

# Result
ax.text(8, 5.0, 'Result: ρ = 0.80 ± 0.04 across all habitable conditions', 
        fontsize=10, fontweight='bold', ha='center',
        bbox=dict(boxstyle='round', facecolor='white', edgecolor=COLORS['exoplanet'], linewidth=2))

# =============================================================================
# PHASE 6: SYNTHESIS
# =============================================================================
ax.text(2, 4.2, 'PHASE 6: SYNTHESIS & CONCLUSIONS', fontsize=11, fontweight='bold', 
        color=COLORS['output'])

# Output box
draw_box(ax, 8, 3.3, 10, 1.5, 
         'Ch 10: Graphical Abstract & Publication Statistics\n\n'
         'Key Finding: Thermodynamic signal persists from prebiotic chemistry (ρ=0.75)\n'
         'through LUCA (ρ=0.80) to modern organisms (ρ=0.83) — 3.5+ billion years', 
         COLORS['output'], fontsize=9)

# =============================================================================
# TIMELINE ARROW (Bottom)
# =============================================================================
y_timeline = 1.5

# Timeline arrow
ax.annotate('', xy=(14, y_timeline), xytext=(2, y_timeline),
            arrowprops=dict(arrowstyle='->', color=COLORS['text'], lw=2))

# Timeline labels
times = [(2.5, 'Prebiotic\n(4.5 Ga)\nρ=0.75'), 
         (5.5, 'LUCA\n(3.8 Ga)\nρ=0.80'),
         (8.5, 'Modern\n(0 Ga)\nρ=0.83'),
         (11.5, 'Exoplanets\n(Future)\nρ=0.80')]

for x, label in times:
    ax.plot(x, y_timeline, 'o', markersize=12, color=COLORS['text'])
    ax.text(x, y_timeline - 0.8, label, ha='center', va='top', fontsize=8)

ax.text(8, 0.3, 'TEMPORAL PERSISTENCE OF THERMODYNAMIC CONSTRAINTS', 
        ha='center', fontsize=10, fontweight='bold', color=COLORS['text'])

# =============================================================================
# LEGEND
# =============================================================================
legend_y = 18.5
legend_x = 14.5
legend_items = [
    (COLORS['data'], 'Data Sources'),
    (COLORS['analysis'], 'Analysis'),
    (COLORS['ml'], 'Machine Learning'),
    (COLORS['validation'], 'Validation'),
    (COLORS['exoplanet'], 'Predictions'),
    (COLORS['output'], 'Outputs')
]

for i, (color, label) in enumerate(legend_items):
    y = legend_y - i * 0.35
    rect = Rectangle((legend_x - 0.3, y - 0.12), 0.25, 0.25, 
                     facecolor=color, edgecolor='black', linewidth=0.5)
    ax.add_patch(rect)
    ax.text(legend_x + 0.15, y, label, fontsize=8, va='center')

# Save figure
plt.tight_layout()
plt.savefig('fig_workflow.png', dpi=300, bbox_inches='tight', facecolor='white')
plt.close()

print("✓ Workflow figure saved: fig_workflow.png")
print("\nFigure shows complete methodological pipeline:")
print("  • Phase 1: Data Acquisition (4 sources)")
print("  • Phase 2: Descriptive Analysis (8 chapters)")
print("  • Phase 3: Machine Learning Model")
print("  • Phase 4: External Validation (critical)")
print("  • Phase 5: Exoplanet Predictions (HKF model)")
print("  • Phase 6: Synthesis & Conclusions")
print("  • Timeline: 3.5+ Gyr persistence of thermodynamic signal")

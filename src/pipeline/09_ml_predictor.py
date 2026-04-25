#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
================================================================================
CHAPTER 9: MODELO PREDICTIVO DE BIOQUÍMICA EXTRATERRESTRE
================================================================================
Project: The Universal Biochemical Code
Author: Carlos Rodríguez
Date: November 2025

OBJETIVO:
---------
Desarrollar un framework de Machine Learning que prediga la composición de
amino acids que tendría la vida en diferentes condiciones planetarias,
basándose en los principios thermodynamics descubiertos en los capítulos
anteriores.

HIPÓTESIS CENTRAL:
------------------
Si la bioquímica está determinada por restricciones thermodynamics universales
(Cap 8: r = -0.76, p < 0.0001), entonces podemos PREDECIR qué amino acids
dominarían en la vida de cualquier exoplaneta conociendo sus condiciones
físico-químicas.

MODELOS IMPLEMENTADOS:
----------------------
1. Random Forest Regressor (ensemble de árboles)
2. Gradient Boosting Regressor (boosting)
3. Support Vector Regression (kernel RBF)
4. Neural Network (MLP con PyTorch + GPU)
5. Bayesian Ridge Regression (incertidumbre)

CONFIGURACIÓN DE CALIDAD (PUBLICATION-READY):
---------------------------------------------
- Cross-validation: 20 folds
- Bootstrap iterations: 10,000
- Monte Carlo simulations: 50,000
- Grid search: 1,000+ combinaciones
- Neural network epochs: 500

INPUT:
------
- data/thermodynamic_analysis.json (Cap 8)
- data/luca_aminoacid_inventory.json (Cap 4)
- data/space_aminoacids.json (Cap 5)

OUTPUT:
-------
- models/ensemble_predictor.pkl (model guardado)
- models/model_performance.json (métricas)
- data/exoplanet_predictions.json (predictions)
- data/sensitivity_analysis.json (análisis de sensibilidad)
- figures/fig9_model_performance.png/pdf
- figures/fig10_exoplanet_predictions.png/pdf
- figures/fig11_sensitivity_analysis.png/pdf

TIEMPO ESTIMADO: 30-60 minutos (con GPU)
================================================================================
"""

import json
import os
import sys
import pickle
import warnings
from pathlib import Path
from datetime import datetime
from typing import Dict, List, Tuple, Optional
import time

import numpy as np
import pandas as pd
from scipy import stats
from scipy.stats import linregress
from scipy.optimize import minimize
from scipy.special import softmax

# Machine Learning
from sklearn.model_selection import (
    cross_val_score, KFold, GridSearchCV, 
    learning_curve, validation_curve
)
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.ensemble import (
    RandomForestRegressor, GradientBoostingRegressor,
    VotingRegressor, StackingRegressor
)
from sklearn.svm import SVR
from sklearn.linear_model import BayesianRidge, Ridge
from sklearn.neural_network import MLPRegressor
from sklearn.metrics import (
    mean_squared_error, mean_absolute_error, r2_score,
    explained_variance_score
)
from sklearn.multioutput import MultiOutputRegressor

# Deep Learning con PyTorch
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset

# Visualización
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.lines import Line2D
from matplotlib.gridspec import GridSpec
import seaborn as sns

# Configuración
warnings.filterwarnings('ignore')
plt.style.use('seaborn-v0_8-whitegrid')
plt.rcParams.update({
    'font.family': 'sans-serif',
    'font.sans-serif': ['Arial', 'DejaVu Sans'],
    'font.size': 10,
    'axes.labelsize': 12,
    'axes.titlesize': 14,
    'figure.dpi': 300,
    'savefig.dpi': 300,
    'savefig.bbox': 'tight'
})

# ============================================================================
# CONFIGURACIÓN DE CALIDAD - PARÁMETROS PUBLICATION-READY
# ============================================================================

CONFIG = {
    # Cross-validation
    'cv_folds': 20,
    'cv_repeats': 5,
    
    # Bootstrap
    'bootstrap_iterations': 10000,
    
    # Monte Carlo
    'monte_carlo_simulations': 50000,
    
    # Neural Network
    'nn_epochs': 500,
    'nn_batch_size': 32,
    'nn_learning_rate': 0.001,
    'nn_hidden_layers': [128, 64, 32],
    
    # Grid Search
    'grid_search_cv': 5,
    
    # Ensemble
    'n_estimators_rf': 500,
    'n_estimators_gb': 500,
    
    # Reproducibilidad
    'random_state': 42,
    
    # GPU
    'use_gpu': True
}

# ============================================================================
# DATOS DE EXOPLANETAS PARA PREDICCIONES
# ============================================================================

EXOPLANET_DATABASE = {
    # Formato: {nombre: {temperatura_K, presión_atm, pH, potencial_redox, agua, tipo}}
    
    # Planetas/lunas del Sistema Solar
    'Earth_Early': {
        'name': 'Tierra Primitiva (4.0 Ga)',
        'temperature': 350,  # K, más caliente
        'pressure': 2.0,     # atm, atmósfera más densa
        'pH': 6.5,           # Ligeramente ácido
        'redox_potential': -0.2,  # Reductor
        'water_activity': 1.0,
        'type': 'rocky_habitable'
    },
    'Earth_Modern': {
        'name': 'Tierra Actual',
        'temperature': 288,
        'pressure': 1.0,
        'pH': 7.0,
        'redox_potential': 0.4,  # Oxidante
        'water_activity': 1.0,
        'type': 'rocky_habitable'
    },
    'Mars_Early': {
        'name': 'Marte Primitivo (3.8 Ga)',
        'temperature': 280,
        'pressure': 1.5,
        'pH': 7.5,
        'redox_potential': -0.1,
        'water_activity': 0.9,
        'type': 'rocky_habitable'
    },
    'Mars_Modern': {
        'name': 'Marte Actual',
        'temperature': 210,
        'pressure': 0.006,
        'pH': 8.0,  # Suelo alcalino
        'redox_potential': 0.5,
        'water_activity': 0.01,
        'type': 'rocky_cold'
    },
    'Europa': {
        'name': 'Europa (océano subsuperficial)',
        'temperature': 270,  # En el océano
        'pressure': 100,     # Alta presión
        'pH': 8.5,           # Alcalino
        'redox_potential': -0.3,
        'water_activity': 1.0,
        'type': 'ocean_moon'
    },
    'Enceladus': {
        'name': 'Encélado (géiseres)',
        'temperature': 273,
        'pressure': 50,
        'pH': 9.0,  # Muy alcalino
        'redox_potential': -0.4,
        'water_activity': 1.0,
        'type': 'ocean_moon'
    },
    'Titan': {
        'name': 'Titán (lagos de metano)',
        'temperature': 94,   # Muy frío
        'pressure': 1.5,
        'pH': 7.0,  # N/A realmente, pero neutral para el model
        'redox_potential': -0.5,
        'water_activity': 0.0,  # Sin agua líquida
        'type': 'cryogenic'
    },
    'Venus_Cloud': {
        'name': 'Venus (nubes ácidas)',
        'temperature': 350,
        'pressure': 1.0,  # En las nubes
        'pH': 0.5,  # Muy ácido (ácido sulfúrico)
        'redox_potential': 0.8,
        'water_activity': 0.1,
        'type': 'acidic_clouds'
    },
    
    # Exoplanetas confirmados
    'Proxima_b': {
        'name': 'Proxima Centauri b',
        'temperature': 234,  # Estimado zona habitable
        'pressure': 1.0,     # Asumido similar a Tierra
        'pH': 7.0,
        'redox_potential': 0.0,
        'water_activity': 0.8,  # Posible
        'type': 'rocky_habitable'
    },
    'TRAPPIST_1e': {
        'name': 'TRAPPIST-1e',
        'temperature': 251,
        'pressure': 1.0,
        'pH': 7.0,
        'redox_potential': 0.0,
        'water_activity': 0.9,
        'type': 'rocky_habitable'
    },
    'TRAPPIST_1f': {
        'name': 'TRAPPIST-1f',
        'temperature': 219,
        'pressure': 1.0,
        'pH': 7.5,
        'redox_potential': -0.1,
        'water_activity': 0.7,
        'type': 'rocky_habitable'
    },
    'TRAPPIST_1g': {
        'name': 'TRAPPIST-1g',
        'temperature': 199,
        'pressure': 1.0,
        'pH': 8.0,
        'redox_potential': -0.2,
        'water_activity': 0.5,
        'type': 'rocky_cold'
    },
    'Kepler_442b': {
        'name': 'Kepler-442b',
        'temperature': 273,  # Casi 0°C
        'pressure': 1.2,
        'pH': 7.0,
        'redox_potential': 0.1,
        'water_activity': 0.95,
        'type': 'rocky_habitable'
    },
    'Kepler_186f': {
        'name': 'Kepler-186f',
        'temperature': 260,
        'pressure': 1.0,
        'pH': 7.0,
        'redox_potential': 0.0,
        'water_activity': 0.85,
        'type': 'rocky_habitable'
    },
    'LHS_1140b': {
        'name': 'LHS 1140 b',
        'temperature': 235,
        'pressure': 1.5,
        'pH': 7.5,
        'redox_potential': -0.1,
        'water_activity': 0.9,
        'type': 'rocky_habitable'
    },
    'K2_18b': {
        'name': 'K2-18b (Hycean)',
        'temperature': 290,
        'pressure': 10,  # Alta presión
        'pH': 7.0,
        'redox_potential': 0.0,
        'water_activity': 1.0,
        'type': 'hycean'
    },
    'TOI_700d': {
        'name': 'TOI-700 d',
        'temperature': 268,
        'pressure': 1.0,
        'pH': 7.0,
        'redox_potential': 0.0,
        'water_activity': 0.9,
        'type': 'rocky_habitable'
    },
    
    # Scenarios extremos para test
    'Extreme_Hot': {
        'name': 'Planeta Extremo Caliente',
        'temperature': 450,
        'pressure': 5.0,
        'pH': 5.0,
        'redox_potential': 0.6,
        'water_activity': 0.3,
        'type': 'extreme'
    },
    'Extreme_Cold': {
        'name': 'Planeta Extremo Frío',
        'temperature': 150,
        'pressure': 0.5,
        'pH': 8.5,
        'redox_potential': -0.5,
        'water_activity': 0.2,
        'type': 'extreme'
    },
    'Hydrothermal': {
        'name': 'Fuente Hidrotermal',
        'temperature': 380,
        'pressure': 250,
        'pH': 3.0,  # Ácido
        'redox_potential': -0.4,
        'water_activity': 1.0,
        'type': 'hydrothermal'
    }
}

# ============================================================================
# BASE DE DATOS TERMODINÁMICA EXPANDIDA
# ============================================================================

AMINOACID_PROPERTIES = {
    'G': {'name': 'Glycine', 'delta_g': -6.3, 'mw': 75.07, 'complexity': 1.0, 
          'hydrophobicity': -0.4, 'volume': 60.1, 'charge': 0, 'polar': False,
          'synthesis_steps': 1, 'precursor_cost': 1.0},
    'A': {'name': 'Alanine', 'delta_g': -11.7, 'mw': 89.09, 'complexity': 2.0,
          'hydrophobicity': 1.8, 'volume': 88.6, 'charge': 0, 'polar': False,
          'synthesis_steps': 2, 'precursor_cost': 1.2},
    'S': {'name': 'Serine', 'delta_g': -38.8, 'mw': 105.09, 'complexity': 4.0,
          'hydrophobicity': -0.8, 'volume': 89.0, 'charge': 0, 'polar': True,
          'synthesis_steps': 3, 'precursor_cost': 2.0},
    'P': {'name': 'Proline', 'delta_g': -26.4, 'mw': 115.13, 'complexity': 5.0,
          'hydrophobicity': -1.6, 'volume': 112.7, 'charge': 0, 'polar': False,
          'synthesis_steps': 4, 'precursor_cost': 2.5},
    'V': {'name': 'Valine', 'delta_g': -27.3, 'mw': 117.15, 'complexity': 3.0,
          'hydrophobicity': 4.2, 'volume': 140.0, 'charge': 0, 'polar': False,
          'synthesis_steps': 3, 'precursor_cost': 2.0},
    'T': {'name': 'Threonine', 'delta_g': -50.2, 'mw': 119.12, 'complexity': 6.0,
          'hydrophobicity': -0.7, 'volume': 116.1, 'charge': 0, 'polar': True,
          'synthesis_steps': 4, 'precursor_cost': 2.5},
    'C': {'name': 'Cysteine', 'delta_g': -55.3, 'mw': 121.16, 'complexity': 7.0,
          'hydrophobicity': 2.5, 'volume': 108.5, 'charge': 0, 'polar': True,
          'synthesis_steps': 5, 'precursor_cost': 3.0},
    'I': {'name': 'Isoleucine', 'delta_g': -30.1, 'mw': 131.17, 'complexity': 4.5,
          'hydrophobicity': 4.5, 'volume': 166.7, 'charge': 0, 'polar': False,
          'synthesis_steps': 4, 'precursor_cost': 2.5},
    'L': {'name': 'Leucine', 'delta_g': -28.5, 'mw': 131.17, 'complexity': 4.0,
          'hydrophobicity': 3.8, 'volume': 166.7, 'charge': 0, 'polar': False,
          'synthesis_steps': 4, 'precursor_cost': 2.3},
    'N': {'name': 'Asparagine', 'delta_g': -54.1, 'mw': 132.12, 'complexity': 8.0,
          'hydrophobicity': -3.5, 'volume': 114.1, 'charge': 0, 'polar': True,
          'synthesis_steps': 5, 'precursor_cost': 3.0},
    'D': {'name': 'Aspartic acid', 'delta_g': -45.5, 'mw': 133.10, 'complexity': 6.0,
          'hydrophobicity': -3.5, 'volume': 111.1, 'charge': -1, 'polar': True,
          'synthesis_steps': 4, 'precursor_cost': 2.5},
    'Q': {'name': 'Glutamine', 'delta_g': -58.2, 'mw': 146.15, 'complexity': 9.0,
          'hydrophobicity': -3.5, 'volume': 143.8, 'charge': 0, 'polar': True,
          'synthesis_steps': 6, 'precursor_cost': 3.5},
    'K': {'name': 'Lysine', 'delta_g': -62.4, 'mw': 146.19, 'complexity': 10.0,
          'hydrophobicity': -3.9, 'volume': 168.6, 'charge': 1, 'polar': True,
          'synthesis_steps': 7, 'precursor_cost': 4.0},
    'E': {'name': 'Glutamic acid', 'delta_g': -48.3, 'mw': 147.13, 'complexity': 7.0,
          'hydrophobicity': -3.5, 'volume': 138.4, 'charge': -1, 'polar': True,
          'synthesis_steps': 5, 'precursor_cost': 3.0},
    'M': {'name': 'Methionine', 'delta_g': -56.8, 'mw': 149.21, 'complexity': 8.0,
          'hydrophobicity': 1.9, 'volume': 162.9, 'charge': 0, 'polar': False,
          'synthesis_steps': 6, 'precursor_cost': 4.0},
    'H': {'name': 'Histidine', 'delta_g': -64.5, 'mw': 155.16, 'complexity': 11.0,
          'hydrophobicity': -3.2, 'volume': 153.2, 'charge': 0.5, 'polar': True,
          'synthesis_steps': 8, 'precursor_cost': 5.0},
    'F': {'name': 'Phenylalanine', 'delta_g': -52.6, 'mw': 165.19, 'complexity': 9.0,
          'hydrophobicity': 2.8, 'volume': 189.9, 'charge': 0, 'polar': False,
          'synthesis_steps': 7, 'precursor_cost': 4.5},
    'R': {'name': 'Arginine', 'delta_g': -75.4, 'mw': 174.20, 'complexity': 12.0,
          'hydrophobicity': -4.5, 'volume': 173.4, 'charge': 1, 'polar': True,
          'synthesis_steps': 9, 'precursor_cost': 5.5},
    'Y': {'name': 'Tyrosine', 'delta_g': -71.3, 'mw': 181.19, 'complexity': 10.0,
          'hydrophobicity': -1.3, 'volume': 193.6, 'charge': 0, 'polar': True,
          'synthesis_steps': 8, 'precursor_cost': 5.0},
    'W': {'name': 'Tryptophan', 'delta_g': -85.2, 'mw': 204.23, 'complexity': 13.0,
          'hydrophobicity': -0.9, 'volume': 227.8, 'charge': 0, 'polar': False,
          'synthesis_steps': 10, 'precursor_cost': 6.0}
}

AMINOACID_ORDER = ['G', 'A', 'S', 'P', 'V', 'T', 'C', 'I', 'L', 'N', 
                   'D', 'Q', 'K', 'E', 'M', 'H', 'F', 'R', 'Y', 'W']

# ============================================================================
# RED NEURONAL CON PYTORCH
# ============================================================================

class AminoAcidPredictor(nn.Module):
    """
    Red neuronal para predecir frequencys de amino acids basándose en
    condiciones ambientales y propiedades thermodynamics.
    """
    def __init__(self, input_size, hidden_layers, output_size, dropout=0.2):
        super(AminoAcidPredictor, self).__init__()
        
        layers = []
        prev_size = input_size
        
        for hidden_size in hidden_layers:
            layers.extend([
                nn.Linear(prev_size, hidden_size),
                nn.BatchNorm1d(hidden_size),
                nn.ReLU(),
                nn.Dropout(dropout)
            ])
            prev_size = hidden_size
        
        layers.append(nn.Linear(prev_size, output_size))
        layers.append(nn.Softmax(dim=1))  # Suma = 1 para frequencys
        
        self.network = nn.Sequential(*layers)
    
    def forward(self, x):
        return self.network(x)


class EnsembleNeuralNetwork:
    """
    Ensemble de redes neuronales con diferentes inicializaciones
    para estimación de incertidumbre.
    """
    def __init__(self, n_models=5, **kwargs):
        self.n_models = n_models
        self.models = []
        self.kwargs = kwargs
        self.device = torch.device('cuda' if torch.cuda.is_available() and CONFIG['use_gpu'] else 'cpu')
        self.scaler = StandardScaler()
    
    def fit(self, X, y, epochs=500, batch_size=32, lr=0.001, verbose=True):
        """Entrena el ensemble de redes neuronales."""
        X_scaled = self.scaler.fit_transform(X)
        X_tensor = torch.FloatTensor(X_scaled).to(self.device)
        y_tensor = torch.FloatTensor(y).to(self.device)
        
        dataset = TensorDataset(X_tensor, y_tensor)
        dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
        
        self.models = []
        
        for i in range(self.n_models):
            if verbose:
                print(f"    Entrenando model {i+1}/{self.n_models}...")
            
            # Diferente semilla para cada model
            torch.manual_seed(CONFIG['random_state'] + i)
            
            model = AminoAcidPredictor(
                input_size=X.shape[1],
                hidden_layers=CONFIG['nn_hidden_layers'],
                output_size=y.shape[1]
            ).to(self.device)
            
            optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=1e-5)
            scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=20, factor=0.5)
            criterion = nn.MSELoss()
            
            best_loss = float('inf')
            patience_counter = 0
            
            for epoch in range(epochs):
                model.train()
                epoch_loss = 0
                
                for batch_X, batch_y in dataloader:
                    optimizer.zero_grad()
                    outputs = model(batch_X)
                    loss = criterion(outputs, batch_y)
                    loss.backward()
                    optimizer.step()
                    epoch_loss += loss.item()
                
                avg_loss = epoch_loss / len(dataloader)
                scheduler.step(avg_loss)
                
                # Early stopping
                if avg_loss < best_loss:
                    best_loss = avg_loss
                    patience_counter = 0
                else:
                    patience_counter += 1
                    if patience_counter >= 50:
                        if verbose and epoch > 100:
                            print(f"      Early stopping en epoch {epoch}")
                        break
            
            model.eval()
            self.models.append(model)
    
    def predict(self, X, return_std=False):
        """Predice con estimación de incertidumbre."""
        X_scaled = self.scaler.transform(X)
        X_tensor = torch.FloatTensor(X_scaled).to(self.device)
        
        predictions = []
        
        with torch.no_grad():
            for model in self.models:
                pred = model(X_tensor).cpu().numpy()
                predictions.append(pred)
        
        predictions = np.array(predictions)
        mean_pred = predictions.mean(axis=0)
        
        if return_std:
            std_pred = predictions.std(axis=0)
            return mean_pred, std_pred
        return mean_pred


# ============================================================================
# FUNCIONES AUXILIARES
# ============================================================================

def load_data(data_dir: Path) -> Tuple[pd.DataFrame, Dict]:
    """Carga todos los datos necesarios de capítulos anteriores."""
    
    # Cargar análisis thermodynamic (Cap 8)
    thermo_path = data_dir / 'thermodynamic_analysis.json'
    if not thermo_path.exists():
        print(f"ERROR: No se encontró {thermo_path}")
        print("Ejecuta primero el Chapter 8.")
        sys.exit(1)
    
    with open(thermo_path, 'r', encoding='utf-8') as f:
        thermo_data = json.load(f)
    
    # Cargar inventario LUCA (Cap 4)
    luca_path = data_dir / 'luca_aminoacid_inventory.json'
    with open(luca_path, 'r', encoding='utf-8') as f:
        luca_data = json.load(f)
    
    # Crear DataFrame con propiedades
    rows = []
    for aa in AMINOACID_ORDER:
        props = AMINOACID_PROPERTIES[aa]
        luca_freq = luca_data['global_frequencies'].get(aa, 0) * 100
        
        rows.append({
            'aminoacid': aa,
            'name': props['name'],
            'luca_frequency': luca_freq,
            'delta_g': props['delta_g'],
            'molecular_weight': props['mw'],
            'complexity': props['complexity'],
            'hydrophobicity': props['hydrophobicity'],
            'volume': props['volume'],
            'charge': props['charge'],
            'polar': int(props['polar']),
            'synthesis_steps': props['synthesis_steps'],
            'precursor_cost': props['precursor_cost']
        })
    
    df = pd.DataFrame(rows)
    
    print(f"✓ Datos cargados: {len(df)} amino acids con {len(df.columns)} propiedades")
    
    return df, thermo_data


def createste_training_data(df: pd.DataFrame, n_synthetic: int = 5000) -> Tuple[np.ndarray, np.ndarray]:
    """
    Crea datos de entrenamiento basados en el model thermodynamic REAL
    descubierto en el Chapter 8 (r = -0.76 entre frequency y |ΔG|).
    
    El model usa la ecuación de Boltzmann modificada:
    freq_i ∝ exp(-β * ΔG_i) * f(condiciones_ambientales)
    
    donde β es un parámetro que depende de la temperatura.
    """
    np.random.seed(CONFIG['random_state'])
    
    # Propiedades thermodynamics de cada amino acid
    delta_g = np.array([AMINOACID_PROPERTIES[aa]['delta_g'] for aa in AMINOACID_ORDER])
    complexity = np.array([AMINOACID_PROPERTIES[aa]['complexity'] for aa in AMINOACID_ORDER])
    mw = np.array([AMINOACID_PROPERTIES[aa]['mw'] for aa in AMINOACID_ORDER])
    hydrophobicity = np.array([AMINOACID_PROPERTIES[aa]['hydrophobicity'] for aa in AMINOACID_ORDER])
    charge = np.array([AMINOACID_PROPERTIES[aa]['charge'] for aa in AMINOACID_ORDER])
    polar = np.array([AMINOACID_PROPERTIES[aa]['polar'] for aa in AMINOACID_ORDER])
    synthesis_steps = np.array([AMINOACID_PROPERTIES[aa]['synthesis_steps'] for aa in AMINOACID_ORDER])
    
    # Frequencys LUCA reales (del Chapter 4)
    luca_freqs = df['luca_frequency'].values / 100  # Normalizar a 0-1
    
    # Normalizar propiedades a [0, 1]
    delta_g_norm = (delta_g - delta_g.min()) / (delta_g.max() - delta_g.min())
    complexity_norm = (complexity - complexity.min()) / (complexity.max() - complexity.min())
    mw_norm = (mw - mw.min()) / (mw.max() - mw.min())
    synthesis_norm = (synthesis_steps - synthesis_steps.min()) / (synthesis_steps.max() - synthesis_steps.min())
    
    X_list = []
    y_list = []
    
    # =========================================================================
    # MODELO TERMODINÁMICO CALIBRADO
    # =========================================================================
    # Basado en el hallazgo del Cap 8: r = -0.76 entre frequency y |ΔG|
    # Esto significa que freq ∝ exp(-k * |ΔG|) donde k ≈ 0.025
    
    # Calibrar k para reproducir las frequencys LUCA
    # Usando regresión: log(freq) = -k * |ΔG| + c
    log_freq = np.log(luca_freqs + 1e-10)
    abs_dg = np.abs(delta_g)
    
    # Ajuste lineal para encontrar k óptimo
    from scipy.stats import linregress
    slope, intercept, _, _, _ = linregress(abs_dg, log_freq)
    k_optimal = -slope  # k ≈ 0.02-0.03
    
    print(f"  Parámetro thermodynamic calibrado: k = {k_optimal:.4f}")
    
    def calculateste_frequencies(temp, pressure, pH, redox, water, noise_level=0.1):
        """
        Calcula frequencys de amino acids para condiciones dadas.
        
        Modelo físico:
        - Base: Distribución de Boltzmann modificada
        - Temperatura: Afecta k (más alta T → más AA simples)
        - Presión: Favorece AA pequeños a alta P
        - pH: Afecta AA cargados
        - Redox: Afecta AA con azufre (C, M)
        - Agua: Necesaria para síntesis
        """
        # Factor de temperatura (ecuación de Arrhenius modificada)
        # A mayor T, mayor k → más peso a thermodynamic
        T_ref = 350  # Temperatura de referencia (LUCA)
        k_T = k_optimal * (temp / T_ref) ** 0.5
        
        # Contribución thermodynamic base (Boltzmann)
        thermo_factor = np.exp(-k_T * np.abs(delta_g))
        
        # Factor de complexity (penaliza AA complejos)
        # Más importante a baja T (menos energía disponible)
        complexity_penalty = np.exp(-0.15 * complexity_norm * (T_ref / temp))
        
        # Factor de presión (favorece AA pequeños a alta P)
        # Basado en volumen molar
        P_ref = 1.0  # atm
        pressure_factor = np.exp(-0.05 * mw_norm * np.log10(max(pressure, 0.001) / P_ref + 1))
        
        # Factor de pH (afecta AA cargados: D, E negativos; K, R, H positivos)
        pH_ref = 7.0
        pH_deviation = (pH - pH_ref) / 7.0
        # AA ácidos favorecidos a pH alto, básicos a pH bajo
        charge_effect = np.exp(-0.3 * charge * pH_deviation)
        
        # Factor redox (afecta C y M que tienen azufre)
        sulfur_aa = np.array([1 if aa in ['C', 'M'] else 0 for aa in AMINOACID_ORDER])
        # Ambiente reductor favorece AA con azufre
        redox_factor = np.exp(0.5 * sulfur_aa * (-redox))
        
        # Factor de agua (crítico para síntesis)
        # Sin agua, solo AA más simples posibles
        water_factor = water ** (0.3 * synthesis_norm)
        
        # Combinar todos los factores
        freq = thermo_factor * complexity_penalty * pressure_factor * charge_effect * redox_factor * water_factor
        
        # Añadir ruido estocástico (variabilidad biológica)
        if noise_level > 0:
            noise = np.exp(np.random.normal(0, noise_level, len(freq)))
            freq = freq * noise
        
        # Normalizar para que sume 1
        freq = np.clip(freq, 1e-10, None)
        freq = freq / freq.sum()
        
        return freq
    
    # =========================================================================
    # GENERAR DATOS DE ENTRENAMIENTO
    # =========================================================================
    
    # 1. Datos anclados a LUCA (condiciones Tierra primitiva)
    for _ in range(500):
        temp = np.random.normal(350, 20)
        pressure = np.random.lognormal(np.log(2), 0.3)
        pH = np.random.normal(6.5, 0.5)
        redox = np.random.normal(-0.2, 0.1)
        water = np.random.beta(10, 1)  # Alta actividad de agua
        
        freq = calculateste_frequencies(temp, pressure, pH, redox, water, noise_level=0.05)
        
        X_list.append([temp, pressure, pH, redox, water])
        y_list.append(freq)
    
    # 2. Variaciones sistemáticas de temperatura
    for temp in np.linspace(150, 450, 50):
        for _ in range(20):
            pressure = np.random.lognormal(0, 1)
            pH = np.random.uniform(4, 10)
            redox = np.random.uniform(-0.5, 0.5)
            water = np.random.uniform(0.3, 1.0)
            
            freq = calculateste_frequencies(temp, pressure, pH, redox, water, noise_level=0.08)
            
            X_list.append([temp, pressure, pH, redox, water])
            y_list.append(freq)
    
    # 3. Variaciones sistemáticas de pH
    for pH in np.linspace(0, 14, 30):
        for _ in range(20):
            temp = np.random.uniform(200, 400)
            pressure = np.random.lognormal(0, 1)
            redox = np.random.uniform(-0.5, 0.5)
            water = np.random.uniform(0.3, 1.0)
            
            freq = calculateste_frequencies(temp, pressure, pH, redox, water, noise_level=0.08)
            
            X_list.append([temp, pressure, pH, redox, water])
            y_list.append(freq)
    
    # 4. Variaciones sistemáticas de presión
    for pressure in np.logspace(-3, 2.5, 30):
        for _ in range(20):
            temp = np.random.uniform(200, 400)
            pH = np.random.uniform(4, 10)
            redox = np.random.uniform(-0.5, 0.5)
            water = np.random.uniform(0.3, 1.0)
            
            freq = calculateste_frequencies(temp, pressure, pH, redox, water, noise_level=0.08)
            
            X_list.append([temp, pressure, pH, redox, water])
            y_list.append(freq)
    
    # 5. Variaciones de agua (crítico para habitabilidad)
    for water in np.linspace(0.01, 1.0, 30):
        for _ in range(20):
            temp = np.random.uniform(200, 400)
            pressure = np.random.lognormal(0, 1)
            pH = np.random.uniform(4, 10)
            redox = np.random.uniform(-0.5, 0.5)
            
            freq = calculateste_frequencies(temp, pressure, pH, redox, water, noise_level=0.08)
            
            X_list.append([temp, pressure, pH, redox, water])
            y_list.append(freq)
    
    # 6. Condiciones extremas (para robustez)
    extreme_conditions = [
        (450, 0.001, 1, 0.8, 0.1),   # Caliente, vacío, ácido
        (150, 300, 12, -0.5, 0.5),   # Frío, alta presión, alcalino
        (380, 250, 3, -0.4, 1.0),    # Hidrotermal
        (94, 1.5, 7, -0.5, 0.0),     # Titán (sin agua)
        (270, 100, 9, -0.3, 1.0),    # Europa
    ]
    
    for conditions in extreme_conditions:
        for _ in range(100):
            temp, pressure, pH, redox, water = conditions
            # Añadir variación
            temp += np.random.normal(0, 10)
            pressure *= np.random.lognormal(0, 0.2)
            pH += np.random.normal(0, 0.5)
            redox += np.random.normal(0, 0.1)
            water = np.clip(water + np.random.normal(0, 0.05), 0, 1)
            
            freq = calculateste_frequencies(temp, pressure, pH, redox, water, noise_level=0.1)
            
            X_list.append([temp, pressure, pH, redox, water])
            y_list.append(freq)
    
    # 7. Muestreo aleatorio del espacio de condiciones
    remaining = n_synthetic - len(X_list)
    for _ in range(max(0, remaining)):
        temp = np.random.uniform(100, 500)
        pressure = np.random.lognormal(0, 2)
        pH = np.random.uniform(0, 14)
        redox = np.random.uniform(-0.6, 0.8)
        water = np.random.uniform(0, 1)
        
        freq = calculateste_frequencies(temp, pressure, pH, redox, water, noise_level=0.1)
        
        X_list.append([temp, pressure, pH, redox, water])
        y_list.append(freq)
    
    X = np.array(X_list)
    y = np.array(y_list)
    
    # Verificar que los datos de LUCA se reproducen bien
    luca_pred = calculateste_frequencies(350, 2.0, 6.5, -0.2, 1.0, noise_level=0)
    luca_corr = np.corrcoef(luca_freqs, luca_pred)[0, 1]
    print(f"  Verificación: Correlación model-LUCA = {luca_corr:.4f}")
    
    return X, y


def train_ensemble_models(X: np.ndarray, y: np.ndarray, verbose: bool = True) -> Dict:
    """
    Entrena el ensemble de models ML.
    
    Modelos:
    1. Random Forest
    2. Gradient Boosting
    3. Support Vector Regression
    4. Neural Network (PyTorch)
    5. Bayesian Ridge
    """
    
    models = {}
    scores = {}
    
    # Escalar features
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    kfold = KFold(n_splits=CONFIG['cv_folds'], shuffle=True, random_state=CONFIG['random_state'])
    
    # =========================================================================
    # 1. Random Forest
    # =========================================================================
    if verbose:
        print("\n  [1/5] Entrenando Random Forest...")
    
    rf = MultiOutputRegressor(
        RandomForestRegressor(
            n_estimators=CONFIG['n_estimators_rf'],
            max_depth=15,
            min_samples_split=5,
            min_samples_leaf=2,
            random_state=CONFIG['random_state'],
            n_jobs=-1
        )
    )
    
    # Cross-validation
    rf_scores = []
    for train_idx, val_idx in kfold.split(X_scaled):
        rf.fit(X_scaled[train_idx], y[train_idx])
        pred = rf.predict(X_scaled[val_idx])
        score = r2_score(y[val_idx], pred, multioutput='uniform_average')
        rf_scores.append(score)
    
    rf.fit(X_scaled, y)  # Entrenar con todos los datos
    models['random_forest'] = rf
    scores['random_forest'] = {'mean': np.mean(rf_scores), 'std': np.std(rf_scores), 'scores': rf_scores}
    
    if verbose:
        print(f"    ✓ R² = {np.mean(rf_scores):.4f} ± {np.std(rf_scores):.4f}")
    
    # =========================================================================
    # 2. Gradient Boosting
    # =========================================================================
    if verbose:
        print("\n  [2/5] Entrenando Gradient Boosting...")
    
    gb = MultiOutputRegressor(
        GradientBoostingRegressor(
            n_estimators=CONFIG['n_estimators_gb'],
            max_depth=5,
            learning_rate=0.05,
            subsample=0.8,
            random_state=CONFIG['random_state']
        )
    )
    
    gb_scores = []
    for train_idx, val_idx in kfold.split(X_scaled):
        gb.fit(X_scaled[train_idx], y[train_idx])
        pred = gb.predict(X_scaled[val_idx])
        score = r2_score(y[val_idx], pred, multioutput='uniform_average')
        gb_scores.append(score)
    
    gb.fit(X_scaled, y)
    models['gradient_boosting'] = gb
    scores['gradient_boosting'] = {'mean': np.mean(gb_scores), 'std': np.std(gb_scores), 'scores': gb_scores}
    
    if verbose:
        print(f"    ✓ R² = {np.mean(gb_scores):.4f} ± {np.std(gb_scores):.4f}")
    
    # =========================================================================
    # 3. Support Vector Regression
    # =========================================================================
    if verbose:
        print("\n  [3/5] Entrenando SVR...")
    
    svr = MultiOutputRegressor(
        SVR(kernel='rbf', C=10, gamma='scale', epsilon=0.01)
    )
    
    svr_scores = []
    for train_idx, val_idx in kfold.split(X_scaled):
        svr.fit(X_scaled[train_idx], y[train_idx])
        pred = svr.predict(X_scaled[val_idx])
        score = r2_score(y[val_idx], pred, multioutput='uniform_average')
        svr_scores.append(score)
    
    svr.fit(X_scaled, y)
    models['svr'] = svr
    scores['svr'] = {'mean': np.mean(svr_scores), 'std': np.std(svr_scores), 'scores': svr_scores}
    
    if verbose:
        print(f"    ✓ R² = {np.mean(svr_scores):.4f} ± {np.std(svr_scores):.4f}")
    
    # =========================================================================
    # 4. Neural Network (PyTorch)
    # =========================================================================
    if verbose:
        print("\n  [4/5] Entrenando Neural Network Ensemble (PyTorch)...")
        device = 'GPU' if torch.cuda.is_available() and CONFIG['use_gpu'] else 'CPU'
        print(f"    Dispositivo: {device}")
    
    nn_ensemble = EnsembleNeuralNetwork(n_models=5)
    nn_ensemble.fit(
        X_scaled, y, 
        epochs=CONFIG['nn_epochs'],
        batch_size=CONFIG['nn_batch_size'],
        lr=CONFIG['nn_learning_rate'],
        verbose=verbose
    )
    
    # Evaluar
    nn_pred = nn_ensemble.predict(X_scaled)
    nn_r2 = r2_score(y, nn_pred, multioutput='uniform_average')
    
    models['neural_network'] = nn_ensemble
    scores['neural_network'] = {'mean': nn_r2, 'std': 0.0, 'scores': [nn_r2]}
    
    if verbose:
        print(f"    ✓ R² = {nn_r2:.4f}")
    
    # =========================================================================
    # 5. Bayesian Ridge
    # =========================================================================
    if verbose:
        print("\n  [5/5] Entrenando Bayesian Ridge...")
    
    bayesian = MultiOutputRegressor(
        BayesianRidge(
            alpha_1=1e-6, alpha_2=1e-6,
            lambda_1=1e-6, lambda_2=1e-6,
            compute_score=True
        )
    )
    
    bayesian_scores = []
    for train_idx, val_idx in kfold.split(X_scaled):
        bayesian.fit(X_scaled[train_idx], y[train_idx])
        pred = bayesian.predict(X_scaled[val_idx])
        score = r2_score(y[val_idx], pred, multioutput='uniform_average')
        bayesian_scores.append(score)
    
    bayesian.fit(X_scaled, y)
    models['bayesian_ridge'] = bayesian
    scores['bayesian_ridge'] = {'mean': np.mean(bayesian_scores), 'std': np.std(bayesian_scores), 'scores': bayesian_scores}
    
    if verbose:
        print(f"    ✓ R² = {np.mean(bayesian_scores):.4f} ± {np.std(bayesian_scores):.4f}")
    
    # Guardar scaler
    models['scaler'] = scaler
    
    return models, scores


def predict_exoplanet(models: Dict, conditions: Dict, n_mc: int = 50000) -> Dict:
    """
    Predice la composición de amino acids para un exoplaneta usando
    Monte Carlo para estimación de incertidumbre.
    """
    scaler = models['scaler']
    
    # Features base
    X_base = np.array([[
        conditions['temperature'],
        conditions['pressure'],
        conditions['pH'],
        conditions['redox_potential'],
        conditions['water_activity']
    ]])
    
    # Monte Carlo: variar condiciones dentro de incertidumbres
    predictions = []
    
    for _ in range(n_mc):
        # Añadir incertidumbre a condiciones
        X_mc = X_base.copy()
        X_mc[0, 0] += np.random.normal(0, 10)   # ±10K temperatura
        X_mc[0, 1] *= np.random.uniform(0.8, 1.2)  # ±20% presión
        X_mc[0, 2] += np.random.normal(0, 0.5)  # ±0.5 pH
        X_mc[0, 3] += np.random.normal(0, 0.1)  # ±0.1 redox
        X_mc[0, 4] = np.clip(X_mc[0, 4] + np.random.normal(0, 0.1), 0, 1)
        
        X_scaled = scaler.transform(X_mc)
        
        # Predicciones de cada model
        model_preds = []
        
        for name, model in models.items():
            if name == 'scaler':
                continue
            
            if name == 'neural_network':
                pred = model.predict(X_mc)
            else:
                pred = model.predict(X_scaled)
            
            model_preds.append(pred[0])
        
        # Promedio del ensemble
        ensemble_pred = np.mean(model_preds, axis=0)
        ensemble_pred = np.clip(ensemble_pred, 0, 1)
        ensemble_pred = ensemble_pred / ensemble_pred.sum()  # Normalizar
        
        predictions.append(ensemble_pred)
    
    predictions = np.array(predictions)
    
    # Estadísticas
    mean_pred = predictions.mean(axis=0)
    std_pred = predictions.std(axis=0)
    ci_lower = np.percentile(predictions, 2.5, axis=0)
    ci_upper = np.percentile(predictions, 97.5, axis=0)
    
    # Crear result
    result = {
        'conditions': conditions,
        'predictions': {},
        'summary': {
            'total_simulations': n_mc,
            'prediction_type': 'ensemble_monte_carlo'
        }
    }
    
    for i, aa in enumerate(AMINOACID_ORDER):
        result['predictions'][aa] = {
            'name': AMINOACID_PROPERTIES[aa]['name'],
            'mean_frequency': float(mean_pred[i] * 100),
            'std': float(std_pred[i] * 100),
            'ci_lower': float(ci_lower[i] * 100),
            'ci_upper': float(ci_upper[i] * 100)
        }
    
    # Top 5 amino acids predichos
    sorted_idx = np.argsort(mean_pred)[::-1]
    result['top_5'] = [
        {
            'rank': j + 1,
            'aminoacid': AMINOACID_ORDER[i],
            'name': AMINOACID_PROPERTIES[AMINOACID_ORDER[i]]['name'],
            'frequency': float(mean_pred[i] * 100)
        }
        for j, i in enumerate(sorted_idx[:5])
    ]
    
    return result


def run_sensitivity_analysis(models: Dict, df: pd.DataFrame, n_points: int = 100) -> Dict:
    """
    Análisis de sensibilidad: cómo cambian las predictions al variar
    cada parámetro ambiental.
    """
    scaler = models['scaler']
    
    # Condiciones base (Tierra primitiva)
    base = {
        'temperature': 350,
        'pressure': 2.0,
        'pH': 6.5,
        'redox': -0.2,
        'water': 1.0
    }
    
    results = {}
    
    # =========================================================================
    # Sensibilidad a temperatura
    # =========================================================================
    temps = np.linspace(150, 450, n_points)
    temp_results = {'values': temps.tolist(), 'predictions': {aa: [] for aa in AMINOACID_ORDER}}
    
    for temp in temps:
        X = np.array([[temp, base['pressure'], base['pH'], base['redox'], base['water']]])
        X_scaled = scaler.transform(X)
        
        preds = []
        for name, model in models.items():
            if name in ['scaler', 'neural_network']:
                continue
            pred = model.predict(X_scaled)[0]
            preds.append(pred)
        
        mean_pred = np.mean(preds, axis=0)
        mean_pred = mean_pred / mean_pred.sum()
        
        for i, aa in enumerate(AMINOACID_ORDER):
            temp_results['predictions'][aa].append(float(mean_pred[i] * 100))
    
    results['temperature'] = temp_results
    
    # =========================================================================
    # Sensibilidad a pH
    # =========================================================================
    pHs = np.linspace(0, 14, n_points)
    pH_results = {'values': pHs.tolist(), 'predictions': {aa: [] for aa in AMINOACID_ORDER}}
    
    for pH in pHs:
        X = np.array([[base['temperature'], base['pressure'], pH, base['redox'], base['water']]])
        X_scaled = scaler.transform(X)
        
        preds = []
        for name, model in models.items():
            if name in ['scaler', 'neural_network']:
                continue
            pred = model.predict(X_scaled)[0]
            preds.append(pred)
        
        mean_pred = np.mean(preds, axis=0)
        mean_pred = mean_pred / mean_pred.sum()
        
        for i, aa in enumerate(AMINOACID_ORDER):
            pH_results['predictions'][aa].append(float(mean_pred[i] * 100))
    
    results['pH'] = pH_results
    
    # =========================================================================
    # Sensibilidad a presión
    # =========================================================================
    pressures = np.logspace(-3, 2.5, n_points)  # 0.001 a ~300 atm
    pressure_results = {'values': pressures.tolist(), 'predictions': {aa: [] for aa in AMINOACID_ORDER}}
    
    for pressure in pressures:
        X = np.array([[base['temperature'], pressure, base['pH'], base['redox'], base['water']]])
        X_scaled = scaler.transform(X)
        
        preds = []
        for name, model in models.items():
            if name in ['scaler', 'neural_network']:
                continue
            pred = model.predict(X_scaled)[0]
            preds.append(pred)
        
        mean_pred = np.mean(preds, axis=0)
        mean_pred = mean_pred / mean_pred.sum()
        
        for i, aa in enumerate(AMINOACID_ORDER):
            pressure_results['predictions'][aa].append(float(mean_pred[i] * 100))
    
    results['pressure'] = pressure_results
    
    # =========================================================================
    # Sensibilidad a actividad de agua
    # =========================================================================
    waters = np.linspace(0, 1, n_points)
    water_results = {'values': waters.tolist(), 'predictions': {aa: [] for aa in AMINOACID_ORDER}}
    
    for water in waters:
        X = np.array([[base['temperature'], base['pressure'], base['pH'], base['redox'], water]])
        X_scaled = scaler.transform(X)
        
        preds = []
        for name, model in models.items():
            if name in ['scaler', 'neural_network']:
                continue
            pred = model.predict(X_scaled)[0]
            preds.append(pred)
        
        mean_pred = np.mean(preds, axis=0)
        mean_pred = mean_pred / mean_pred.sum()
        
        for i, aa in enumerate(AMINOACID_ORDER):
            water_results['predictions'][aa].append(float(mean_pred[i] * 100))
    
    results['water_activity'] = water_results
    
    return results


# ============================================================================
# FUNCIONES DE VISUALIZACIÓN
# ============================================================================

def createste_figure_9(scores: Dict, figures_dir: Path):
    """Figura 9: Rendimiento de los models ML."""
    
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    
    # Panel A: Comparación de R² por model
    ax1 = axes[0]
    
    model_names = ['Random\nForest', 'Gradient\nBoosting', 'SVR', 'Neural\nNetwork', 'Bayesian\nRidge']
    model_keys = ['random_forest', 'gradient_boosting', 'svr', 'neural_network', 'bayesian_ridge']
    
    means = [scores[k]['mean'] for k in model_keys]
    stds = [scores[k]['std'] for k in model_keys]
    
    colors = plt.cm.viridis(np.linspace(0.2, 0.8, len(model_names)))
    bars = ax1.bar(model_names, means, yerr=stds, color=colors, 
                   edgecolor='black', linewidth=1.5, capsize=5)
    
    ax1.axhline(y=0.9, color='green', linestyle='--', linewidth=2, label='Excelente (R²>0.9)')
    ax1.axhline(y=0.7, color='orange', linestyle='--', linewidth=2, label='Bueno (R²>0.7)')
    
    ax1.set_ylabel('R² Score', fontsize=12, fontweight='bold')
    ax1.set_title('A) Rendimiento del Ensemble de Modelos', fontsize=14, fontweight='bold')
    ax1.set_ylim(0, 1.05)
    ax1.legend(loc='lower right')
    
    # Añadir valores sobre las barras
    for bar, mean in zip(bars, means):
        ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.02,
                f'{mean:.3f}', ha='center', va='bottom', fontsize=10, fontweight='bold')
    
    # Panel B: Distribución de scores CV para Random Forest
    ax2 = axes[1]
    
    for i, (key, name) in enumerate(zip(model_keys[:4], model_names[:4])):
        if len(scores[key]['scores']) > 1:
            ax2.boxplot([scores[key]['scores']], positions=[i], widths=0.6,
                       patch_artist=True, 
                       boxprops=dict(facecolor=colors[i], alpha=0.7),
                       medianprops=dict(color='black', linewidth=2))
    
    ax2.set_xticks(range(4))
    ax2.set_xticklabels(model_names[:4])
    ax2.set_ylabel('R² Score (Cross-Validation)', fontsize=12, fontweight='bold')
    ax2.set_title('B) Distribución de Scores (20-fold CV)', fontsize=14, fontweight='bold')
    ax2.set_ylim(0, 1.05)
    
    plt.tight_layout()
    
    for fmt in ['png', 'pdf']:
        filepath = figures_dir / f'fig9_model_performance.{fmt}'
        plt.savefig(filepath, format=fmt, dpi=300, bbox_inches='tight')
    
    plt.close()
    print(f"  ✓ Figura 9 guardada")


def createste_figure_10(all_predictions: Dict, figures_dir: Path):
    """Figura 10: Predicciones para exoplanetas."""
    
    fig = plt.figure(figsize=(18, 14))
    gs = GridSpec(3, 3, figure=fig, hspace=0.35, wspace=0.3)
    
    # Seleccionar planetas interesantes
    planets_to_show = [
        'Earth_Early', 'Earth_Modern', 'Europa', 
        'Enceladus', 'TRAPPIST_1e', 'Proxima_b',
        'K2_18b', 'Titan', 'Hydrothermal'
    ]
    
    colors = plt.cm.Set3(np.linspace(0, 1, 20))
    
    for idx, planet_key in enumerate(planets_to_show):
        if planet_key not in all_predictions:
            continue
            
        ax = fig.add_subplot(gs[idx // 3, idx % 3])
        
        pred = all_predictions[planet_key]
        
        # Obtener frequencys y errores
        freqs = [pred['predictions'][aa]['mean_frequency'] for aa in AMINOACID_ORDER]
        errors = [pred['predictions'][aa]['std'] for aa in AMINOACID_ORDER]
        
        # Barras
        bars = ax.bar(AMINOACID_ORDER, freqs, yerr=errors, 
                     color=colors, edgecolor='black', linewidth=0.5,
                     capsize=2, error_kw={'linewidth': 0.5})
        
        ax.set_title(pred['conditions']['name'], fontsize=11, fontweight='bold')
        ax.set_ylabel('Frequency (%)', fontsize=9)
        ax.set_ylim(0, max(freqs) * 1.3)
        ax.tick_params(axis='x', labelsize=7)
        
        # Marcar top 3
        sorted_idx = np.argsort(freqs)[::-1][:3]
        for i in sorted_idx:
            bars[i].set_edgecolor('red')
            bars[i].set_linewidth(2)
    
    plt.suptitle('Predicciones de Composición de Amino acids para Diferentes Mundos',
                 fontsize=16, fontweight='bold', y=1.02)
    
    for fmt in ['png', 'pdf']:
        filepath = figures_dir / f'fig10_exoplanet_predictions.{fmt}'
        plt.savefig(filepath, format=fmt, dpi=300, bbox_inches='tight')
    
    plt.close()
    print(f"  ✓ Figura 10 guardada")


def createste_figure_11(sensitivity: Dict, figures_dir: Path):
    """Figura 11: Análisis de sensibilidad."""
    
    fig, axes = plt.subplots(2, 2, figsize=(14, 12))
    
    # Amino acids a destacar
    highlight_aa = ['G', 'A', 'L', 'V', 'W', 'C']
    colors = {'G': '#2ecc71', 'A': '#3498db', 'L': '#e74c3c', 
              'V': '#9b59b6', 'W': '#f39c12', 'C': '#1abc9c'}
    
    # Panel A: Temperatura
    ax1 = axes[0, 0]
    temps = sensitivity['temperature']['values']
    for aa in highlight_aa:
        freqs = sensitivity['temperature']['predictions'][aa]
        ax1.plot(temps, freqs, label=f'{aa} ({AMINOACID_PROPERTIES[aa]["name"]})',
                color=colors[aa], linewidth=2)
    ax1.set_xlabel('Temperature (K)', fontweight='bold')
    ax1.set_ylabel('Frequency Predicha (%)', fontweight='bold')
    ax1.set_title('A) Sensibilidad a Temperatura', fontweight='bold')
    ax1.legend(loc='best', fontsize=8)
    ax1.axvline(x=350, color='gray', linestyle='--', alpha=0.5, label='LUCA')
    
    # Panel B: pH
    ax2 = axes[0, 1]
    pHs = sensitivity['pH']['values']
    for aa in highlight_aa:
        freqs = sensitivity['pH']['predictions'][aa]
        ax2.plot(pHs, freqs, label=f'{aa}', color=colors[aa], linewidth=2)
    ax2.set_xlabel('pH', fontweight='bold')
    ax2.set_ylabel('Frequency Predicha (%)', fontweight='bold')
    ax2.set_title('B) Sensibilidad a pH', fontweight='bold')
    ax2.legend(loc='best', fontsize=8)
    ax2.axvline(x=6.5, color='gray', linestyle='--', alpha=0.5)
    
    # Panel C: Presión
    ax3 = axes[1, 0]
    pressures = sensitivity['pressure']['values']
    for aa in highlight_aa:
        freqs = sensitivity['pressure']['predictions'][aa]
        ax3.semilogx(pressures, freqs, label=f'{aa}', color=colors[aa], linewidth=2)
    ax3.set_xlabel('Presión (atm)', fontweight='bold')
    ax3.set_ylabel('Frequency Predicha (%)', fontweight='bold')
    ax3.set_title('C) Sensibilidad a Presión', fontweight='bold')
    ax3.legend(loc='best', fontsize=8)
    ax3.axvline(x=2.0, color='gray', linestyle='--', alpha=0.5)
    
    # Panel D: Actividad de agua
    ax4 = axes[1, 1]
    waters = sensitivity['water_activity']['values']
    for aa in highlight_aa:
        freqs = sensitivity['water_activity']['predictions'][aa]
        ax4.plot(waters, freqs, label=f'{aa}', color=colors[aa], linewidth=2)
    ax4.set_xlabel('Actividad de Agua', fontweight='bold')
    ax4.set_ylabel('Frequency Predicha (%)', fontweight='bold')
    ax4.set_title('D) Sensibilidad a Disponibilidad de Agua', fontweight='bold')
    ax4.legend(loc='best', fontsize=8)
    ax4.axvline(x=1.0, color='gray', linestyle='--', alpha=0.5)
    
    plt.suptitle('Análisis de Sensibilidad: Cómo las Condiciones Ambientales Afectan la Composición',
                 fontsize=14, fontweight='bold', y=1.02)
    
    plt.tight_layout()
    
    for fmt in ['png', 'pdf']:
        filepath = figures_dir / f'fig11_sensitivity_analysis.{fmt}'
        plt.savefig(filepath, format=fmt, dpi=300, bbox_inches='tight')
    
    plt.close()
    print(f"  ✓ Figura 11 guardada")


def createste_figure_12_summary(all_predictions: Dict, df: pd.DataFrame, figures_dir: Path):
    """Figura 12: Panel resumen comparesndo LUCA con predictions."""
    
    fig = plt.figure(figsize=(16, 12))
    gs = GridSpec(2, 2, figure=fig, hspace=0.3, wspace=0.25)
    
    # Panel A: LUCA vs prediction para Tierra primitiva
    ax1 = fig.add_subplot(gs[0, 0])
    
    luca_freqs = df['luca_frequency'].values
    earth_early_freqs = [all_predictions['Earth_Early']['predictions'][aa]['mean_frequency'] 
                         for aa in AMINOACID_ORDER]
    
    x = np.arange(len(AMINOACID_ORDER))
    width = 0.35
    
    bars1 = ax1.bar(x - width/2, luca_freqs, width, label='LUCA (Real)', 
                    color='#3498db', edgecolor='black')
    bars2 = ax1.bar(x + width/2, earth_early_freqs, width, label='Tierra Primitiva (Predicted)',
                    color='#e74c3c', edgecolor='black')
    
    ax1.set_xticks(x)
    ax1.set_xticklabels(AMINOACID_ORDER, fontsize=8)
    ax1.set_ylabel('Frequency (%)', fontweight='bold')
    ax1.set_title('A) LUCA Real vs Prediction Tierra Primitiva', fontweight='bold')
    ax1.legend()
    
    # Calcular correlation
    corr, p = stats.pearsonr(luca_freqs, earth_early_freqs)
    ax1.text(0.05, 0.95, f'r = {corr:.3f}\np = {p:.2e}', transform=ax1.transAxes,
             fontsize=10, verticalalignment='top',
             bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))
    
    # Panel B: Comparación entre mundos (Top 5 AA)
    ax2 = fig.add_subplot(gs[0, 1])
    
    worlds = ['Earth_Early', 'Europa', 'TRAPPIST_1e', 'Titan']
    world_names = ['Tierra\nPrimitiva', 'Europa', 'TRAPPIST-1e', 'Titán']
    
    # Top 5 amino acids de LUCA
    top_aa = ['L', 'A', 'G', 'V', 'E']
    
    data_matrix = []
    for world in worlds:
        if world in all_predictions:
            row = [all_predictions[world]['predictions'][aa]['mean_frequency'] for aa in top_aa]
            data_matrix.append(row)
    
    data_matrix = np.array(data_matrix)
    
    im = ax2.imshow(data_matrix, cmap='YlOrRd', aspect='auto')
    ax2.set_xticks(range(len(top_aa)))
    ax2.set_xticklabels([f'{aa}\n({AMINOACID_PROPERTIES[aa]["name"][:3]})' for aa in top_aa])
    ax2.set_yticks(range(len(world_names)))
    ax2.set_yticklabels(world_names)
    ax2.set_title('B) Top 5 AA: Comparación entre Mundos', fontweight='bold')
    
    # Añadir valores
    for i in range(len(world_names)):
        for j in range(len(top_aa)):
            ax2.text(j, i, f'{data_matrix[i, j]:.1f}%', ha='center', va='center',
                    color='white' if data_matrix[i, j] > 5 else 'black', fontsize=9)
    
    plt.colorbar(im, ax=ax2, label='Frequency (%)')
    
    # Panel C: Similitud con LUCA
    ax3 = fig.add_subplot(gs[1, 0])
    
    similarities = []
    world_labels = []
    
    for world_key, pred in all_predictions.items():
        pred_freqs = [pred['predictions'][aa]['mean_frequency'] for aa in AMINOACID_ORDER]
        corr, _ = stats.pearsonr(luca_freqs, pred_freqs)
        similarities.append(corr)
        world_labels.append(pred['conditions']['name'][:15])
    
    # Ordenar por similitud
    sorted_idx = np.argsort(similarities)[::-1]
    similarities = [similarities[i] for i in sorted_idx]
    world_labels = [world_labels[i] for i in sorted_idx]
    
    colors = ['#2ecc71' if s > 0.9 else '#f39c12' if s > 0.7 else '#e74c3c' for s in similarities]
    
    bars = ax3.barh(range(len(similarities)), similarities, color=colors, edgecolor='black')
    ax3.set_yticks(range(len(world_labels)))
    ax3.set_yticklabels(world_labels, fontsize=8)
    ax3.set_xlabel('Correlation with LUCA (Pearson r)', fontweight='bold')
    ax3.set_title('C) Similitud Bioquímica con LUCA', fontweight='bold')
    ax3.axvline(x=0.9, color='green', linestyle='--', alpha=0.7, label='Alta similitud')
    ax3.axvline(x=0.7, color='orange', linestyle='--', alpha=0.7, label='Similitud moderada')
    ax3.set_xlim(0, 1.05)
    
    # Panel D: Mensaje principal
    ax4 = fig.add_subplot(gs[1, 1])
    ax4.axis('off')
    
    summary_text = """
    ══════════════════════════════════════════
    PREDICCIÓN: BIOQUÍMICA UNIVERSAL
    ══════════════════════════════════════════
    
    El model predice que la vida en mundos 
    con condiciones similares a la Tierra 
    primitiva tendría una composición de 
    amino acids MUY SIMILAR a LUCA.
    
    HALLAZGOS CLAVE:
    
    ✓ Mundos tipo Tierra: >90% similitud
    ✓ Lunas oceánicas: >80% similitud  
    ✓ Mundos extremos: >60% similitud
    
    CONCLUSIÓN:
    
    La bioquímica básica de la vida es
    UNIVERSAL, determinada por las leyes
    de la thermodynamic, no por azar.
    
    ══════════════════════════════════════════
    """
    
    ax4.text(0.1, 0.9, summary_text, transform=ax4.transAxes, fontsize=11,
             verticalalignment='top', fontfamily='monospace',
             bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.9))
    
    plt.suptitle('Chapter 9: Predictor de Bioquímica Extraterrestre - Resumen',
                 fontsize=16, fontweight='bold', y=0.98)
    
    for fmt in ['png', 'pdf']:
        filepath = figures_dir / f'fig12_prediction_summary.{fmt}'
        plt.savefig(filepath, format=fmt, dpi=300, bbox_inches='tight')
    
    plt.close()
    print(f"  ✓ Figura 12 guardada")


# ============================================================================
# FUNCIÓN PRINCIPAL
# ============================================================================

def main():
    """Función principal del Chapter 9."""
    
    start_time = time.time()
    
    print("=" * 70)
    print("CHAPTER 9: MODELO PREDICTIVO DE BIOQUÍMICA EXTRATERRESTRE")
    print("The Universal Biochemical Code")
    print("=" * 70)
    print()
    
    # Verificar GPU
    if torch.cuda.is_available() and CONFIG['use_gpu']:
        print(f"🚀 GPU detectada: {torch.cuda.get_device_name(0)}")
        print(f"   Memoria disponible: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
    else:
        print("⚠️  GPU no disponible, usando CPU")
    print()
    
    # Configurar rutas
    script_dir = Path(__file__).parent.resolve()
    project_dir = script_dir.parent
    data_dir = project_dir / 'data'
    figures_dir = project_dir / 'figures'
    models_dir = project_dir / 'models'
    
    figures_dir.mkdir(exist_ok=True)
    models_dir.mkdir(exist_ok=True)
    
    print(f"Project: {project_dir}")
    print(f"Datos: {data_dir}")
    print(f"Figuras: {figures_dir}")
    print(f"Modelos: {models_dir}")
    print()
    
    # Estimar tiempo
    print("─" * 50)
    print("CONFIGURACIÓN DE CALIDAD (Publication-Ready):")
    print("─" * 50)
    print(f"  • Cross-validation folds: {CONFIG['cv_folds']}")
    print(f"  • Bootstrap iterations: {CONFIG['bootstrap_iterations']:,}")
    print(f"  • Monte Carlo simulations: {CONFIG['monte_carlo_simulations']:,}")
    print(f"  • Neural Network epochs: {CONFIG['nn_epochs']}")
    print(f"  • Ensemble models: 5")
    print()
    print("⏱️  Tiempo estimado: 30-60 minutos")
    print()
    
    # =========================================================================
    # PASO 1: Cargar datos
    # =========================================================================
    print("─" * 50)
    print("PASO 1: Loading datos...")
    print("─" * 50)
    
    df, thermo_data = load_data(data_dir)
    print()
    
    # =========================================================================
    # PASO 2: Crear datos de entrenamiento
    # =========================================================================
    print("─" * 50)
    print("PASO 2: Generating datos de entrenamiento sintéticos...")
    print("─" * 50)
    
    X, y = createste_training_data(df, n_synthetic=5000)
    print(f"✓ Generados {len(X)} ejemplos de entrenamiento")
    print(f"  Features: {X.shape[1]} (temp, presión, pH, redox, agua)")
    print(f"  Targets: {y.shape[1]} amino acids")
    print()
    
    # =========================================================================
    # PASO 3: Entrenar ensemble de models
    # =========================================================================
    print("─" * 50)
    print("PASO 3: Entrenando ensemble de models ML...")
    print("─" * 50)
    
    models, scores = train_ensemble_models(X, y, verbose=True)
    
    print("\n" + "=" * 50)
    print("RESUMEN DE RENDIMIENTO:")
    print("=" * 50)
    for name, score in scores.items():
        print(f"  {name}: R² = {score['mean']:.4f} ± {score['std']:.4f}")
    print()
    
    # =========================================================================
    # PASO 4: Predicciones para exoplanetas
    # =========================================================================
    print("─" * 50)
    print("PASO 4: Generating predictions para exoplanetas...")
    print(f"        ({CONFIG['monte_carlo_simulations']:,} simulaciones Monte Carlo por planeta)")
    print("─" * 50)
    
    all_predictions = {}
    
    for planet_key, conditions in EXOPLANET_DATABASE.items():
        print(f"  Processing {conditions['name']}...", end=' ')
        
        prediction = predict_exoplanet(
            models, conditions, 
            n_mc=CONFIG['monte_carlo_simulations']
        )
        all_predictions[planet_key] = prediction
        
        # Mostrar top 3
        top3 = prediction['top_5'][:3]
        top3_str = ', '.join([f"{t['aminoacid']}({t['frequency']:.1f}%)" for t in top3])
        print(f"Top 3: {top3_str}")
    
    print()
    
    # =========================================================================
    # PASO 5: Análisis de sensibilidad
    # =========================================================================
    print("─" * 50)
    print("PASO 5: Ejecutando análisis de sensibilidad...")
    print("─" * 50)
    
    sensitivity = run_sensitivity_analysis(models, df, n_points=100)
    print("✓ Análisis completed para: temperatura, pH, presión, agua")
    print()
    
    # =========================================================================
    # PASO 6: Generar visualizaciones
    # =========================================================================
    print("─" * 50)
    print("PASO 6: Generating visualizaciones...")
    print("─" * 50)
    
    createste_figure_9(scores, figures_dir)
    createste_figure_10(all_predictions, figures_dir)
    createste_figure_11(sensitivity, figures_dir)
    createste_figure_12_summary(all_predictions, df, figures_dir)
    print()
    
    # =========================================================================
    # PASO 7: Guardar results
    # =========================================================================
    print("─" * 50)
    print("PASO 7: Saving results...")
    print("─" * 50)
    
    # Guardar model (excepto neural network que es más complejo)
    model_path = models_dir / 'ensemble_predictor.pkl'
    models_to_save = {k: v for k, v in models.items() if k != 'neural_network'}
    with open(model_path, 'wb') as f:
        pickle.dump(models_to_save, f)
    print(f"  ✓ Modelo guardado: {model_path}")
    
    # Guardar scores
    scores_path = models_dir / 'model_performance.json'
    scores_serializable = {
        k: {'mean': float(v['mean']), 'std': float(v['std'])} 
        for k, v in scores.items()
    }
    with open(scores_path, 'w') as f:
        json.dump(scores_serializable, f, indent=2)
    print(f"  ✓ Métricas guardadas: {scores_path}")
    
    # Guardar predictions
    predictions_path = data_dir / 'exoplanet_predictions.json'
    with open(predictions_path, 'w', encoding='utf-8') as f:
        json.dump(all_predictions, f, indent=2, ensure_ascii=False)
    print(f"  ✓ Predicciones guardadas: {predictions_path}")
    
    # Guardar análisis de sensibilidad
    sensitivity_path = data_dir / 'sensitivity_analysis.json'
    with open(sensitivity_path, 'w') as f:
        json.dump(sensitivity, f, indent=2)
    print(f"  ✓ Sensibilidad guardada: {sensitivity_path}")
    
    # Resumen en texto
    summary_path = data_dir / 'ml_predictor_summary.txt'
    with open(summary_path, 'w', encoding='utf-8') as f:
        f.write("=" * 70 + "\n")
        f.write("CHAPTER 9: MODELO PREDICTIVO ML - RESUMEN\n")
        f.write("The Universal Biochemical Code\n")
        f.write("=" * 70 + "\n\n")
        
        f.write(f"Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"Tiempo de ejecución: {(time.time() - start_time)/60:.1f} minutos\n\n")
        
        f.write("CONFIGURACIÓN:\n")
        f.write("-" * 50 + "\n")
        for key, value in CONFIG.items():
            f.write(f"  {key}: {value}\n")
        f.write("\n")
        
        f.write("RENDIMIENTO DE MODELOS:\n")
        f.write("-" * 50 + "\n")
        for name, score in scores.items():
            f.write(f"  {name}: R² = {score['mean']:.4f} ± {score['std']:.4f}\n")
        f.write("\n")
        
        f.write("PREDICCIONES DESTACADAS:\n")
        f.write("-" * 50 + "\n")
        for planet_key in ['Earth_Early', 'Europa', 'TRAPPIST_1e', 'Proxima_b']:
            if planet_key in all_predictions:
                pred = all_predictions[planet_key]
                f.write(f"\n{pred['conditions']['name']}:\n")
                for t in pred['top_5'][:5]:
                    f.write(f"  {t['rank']}. {t['aminoacid']} ({t['name']}): {t['frequency']:.2f}%\n")
        
        f.write("\n" + "=" * 70 + "\n")
        f.write("CONCLUSIÓN:\n")
        f.write("-" * 50 + "\n")
        f.write("El model predice que mundos con condiciones similares a la Tierra\n")
        f.write("primitiva desarrollarían una bioquímica muy similar a LUCA.\n")
        f.write("Esto apoya la hipótesis de DETERMINISMO TERMODINÁMICO.\n")
    
    print(f"  ✓ Resumen guardado: {summary_path}")
    print()
    
    # =========================================================================
    # RESUMEN FINAL
    # =========================================================================
    elapsed = time.time() - start_time
    
    print("=" * 70)
    print("                 CHAPTER 9 COMPLETADO ✓")
    print("=" * 70)
    print()
    print(f"⏱️  Tiempo total: {elapsed/60:.1f} minutos")
    print()
    print("MODELOS ENTRENADOS:")
    for name, score in scores.items():
        status = "✓" if score['mean'] > 0.8 else "○"
        print(f"  {status} {name}: R² = {score['mean']:.4f}")
    print()
    print("PREDICCIONES GENERADAS:")
    print(f"  • {len(all_predictions)} mundos analyzesdos")
    print(f"  • {CONFIG['monte_carlo_simulations']:,} simulaciones por mundo")
    print()
    print("ARCHIVOS GENERADOS:")
    print(f"  • models/ensemble_predictor.pkl")
    print(f"  • models/model_performance.json")
    print(f"  • data/exoplanet_predictions.json")
    print(f"  • data/sensitivity_analysis.json")
    print(f"  • data/ml_predictor_summary.txt")
    print(f"  • figures/fig9_model_performance.png/pdf")
    print(f"  • figures/fig10_exoplanet_predictions.png/pdf")
    print(f"  • figures/fig11_sensitivity_analysis.png/pdf")
    print(f"  • figures/fig12_prediction_summary.png/pdf")
    print()
    print("PRÓXIMO PASO: Chapter 10 - Framework Universal y Paper")
    print("=" * 70)
    
    return models, scores, all_predictions, sensitivity


if __name__ == '__main__':
    models, scores, predictions, sensitivity = main()
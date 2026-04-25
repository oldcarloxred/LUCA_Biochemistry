#!/usr/bin/env python3
"""
MAJOR REVISIONS - 5 Critical Corrections
=========================================
1. Validate KEGG frequencies against Weiss et al. 2016 LUCA proteins
2. Reduce ML model to 3-5 features (no codons)
3. Compare ΔGf vs biosynthetic cost
4. Address Wehbi et al. 2024 (MW vs ΔGf)
5. Permutation testing for statistical robustness
"""

import json
import numpy as np
import pandas as pd
from scipy import stats
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

BASE = Path("/mnt/c/Users/Casa/Desktop/LUCA_Universal_Code")
DATA = BASE / "data"
RESULTS = BASE / "results"
RESULTS.mkdir(exist_ok=True)

print("=" * 70)
print("   MAJOR REVISIONS - 5 Critical Corrections")
print("=" * 70)

# ──────────────────────────────────────────────────────────
# LOAD DATA
# ──────────────────────────────────────────────────────────
thermo = pd.read_csv(DATA / "aminoacid_thermodynamic_data.csv")
freqs = pd.read_csv(DATA / "luca_aminoacid_frequencies.csv")

# Merge
df = thermo.copy()
# Ensure frequency is in fraction (0-1)
if df['luca_frequency'].max() > 1:
    df['luca_frequency'] = df['luca_frequency'] / 100.0

print(f"\n✅ Loaded {len(df)} amino acids")
print(f"   Frequency range: {df['luca_frequency'].min():.4f} - {df['luca_frequency'].max():.4f}")

# ──────────────────────────────────────────────────────────
# CORRECTION 1: Validate against Weiss et al. 2016
# ──────────────────────────────────────────────────────────
print("\n" + "=" * 70)
print("CORRECTION 1: Weiss et al. 2016 Validation")
print("=" * 70)

import openpyxl
wb = openpyxl.load_workbook(DATA / "luca_genes_weiss_2016.xlsx")
ws = wb.active

weiss_kos = []
for row in ws.iter_rows(min_row=4, values_only=True):
    ko = row[6]
    if ko and str(ko).startswith('K'):
        weiss_kos.append(str(ko).strip())

our_kos = set()
with open(DATA / "luca_ko_ids.txt") as f:
    for line in f:
        ko = line.strip()
        if ko:
            our_kos.add(ko)

weiss_set = set(weiss_kos)
overlap = weiss_set & our_kos
only_weiss = weiss_set - our_kos
only_ours = our_kos - weiss_set

print(f"  Weiss 2016 KOs: {len(weiss_set)}")
print(f"  Our KOs:        {len(our_kos)}")
print(f"  Overlap:        {len(overlap)} ({100*len(overlap)/len(weiss_set):.1f}% of Weiss)")
print(f"  Only in Weiss:  {len(only_weiss)}")
print(f"  Only in ours:   {len(only_ours)}")

# Now compute amino acid frequencies from ONLY Weiss KOs
# We need the per-KO amino acid data
try:
    ko_freqs = pd.read_csv(DATA / "luca_aminoacid_per_ko.csv")
    print(f"\n  Per-KO frequency file: {len(ko_freqs)} rows")
    
    # Filter to Weiss-only KOs
    if 'ko_id' in ko_freqs.columns:
        ko_col = 'ko_id'
    elif 'KO' in ko_freqs.columns:
        ko_col = 'KO'
    else:
        ko_col = ko_freqs.columns[0]
    
    print(f"  KO column: {ko_col}")
    print(f"  Columns: {list(ko_freqs.columns[:10])}")
    
    weiss_filtered = ko_freqs[ko_freqs[ko_col].isin(weiss_set)]
    print(f"  KOs matching Weiss: {weiss_filtered[ko_col].nunique()}")
    
    # If we have per-KO amino acid counts, aggregate
    aa_cols = [c for c in ko_freqs.columns if len(c) == 1 and c.isalpha() and c.isupper()]
    if aa_cols:
        weiss_aa_counts = weiss_filtered[aa_cols].sum()
        weiss_aa_freqs = weiss_aa_counts / weiss_aa_counts.sum()
        
        # Compare with our full KEGG frequencies
        kegg_freqs = df.set_index('aminoacid')['luca_frequency']
        
        # Align
        common_aa = sorted(set(weiss_aa_freqs.index) & set(kegg_freqs.index))
        w = weiss_aa_freqs[common_aa].values
        k = kegg_freqs[common_aa].values
        
        rho_wk, p_wk = stats.spearmanr(w, k)
        r_wk, p_r_wk = stats.pearsonr(w, k)
        
        print(f"\n  📊 KEGG-all vs Weiss-only comparison:")
        print(f"     Spearman ρ = {rho_wk:.4f} (p = {p_wk:.2e})")
        print(f"     Pearson r  = {r_wk:.4f} (p = {p_r_wk:.2e})")
        
        if rho_wk > 0.95:
            print(f"  ✅ KEGG averaging is a valid proxy (ρ > 0.95)")
        elif rho_wk > 0.85:
            print(f"  ⚠️  Moderate agreement - report as limitation")
        else:
            print(f"  ❌ Poor agreement - KEGG averaging may be invalid")
        
        # Save Weiss-only frequencies
        weiss_result = pd.DataFrame({
            'aminoacid': common_aa,
            'weiss_frequency': [weiss_aa_freqs[aa] for aa in common_aa],
            'kegg_frequency': [kegg_freqs[aa] for aa in common_aa]
        })
        weiss_result.to_csv(RESULTS / "weiss_vs_kegg_frequencies.csv", index=False)
        print(f"  💾 Saved to results/weiss_vs_kegg_frequencies.csv")
    else:
        print(f"  ⚠️  No single-letter AA columns found. Columns: {list(ko_freqs.columns)}")
        
except Exception as e:
    print(f"  ⚠️  Could not compute Weiss frequencies: {e}")
    print(f"  → Using KO overlap as validation metric instead")

# ──────────────────────────────────────────────────────────
# CORRECTION 2: Reduced ML model (3-5 features, NO codons)
# ──────────────────────────────────────────────────────────
print("\n" + "=" * 70)
print("CORRECTION 2: Reduced ML Model (no codons)")
print("=" * 70)

from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import LeaveOneOut

# Biosynthetic cost (ATP equivalents) from Akashi & Gojobori 2002
biosynthetic_cost = {
    'A': 11.7, 'C': 24.7, 'D': 12.7, 'E': 15.3, 'F': 52.0,
    'G': 11.7, 'H': 38.3, 'I': 32.3, 'K': 30.3, 'L': 27.3,
    'M': 34.3, 'N': 14.7, 'P': 12.3, 'Q': 16.3, 'R': 27.3,
    'S': 11.7, 'T': 18.7, 'V': 23.3, 'W': 74.3, 'Y': 50.0
}

df['biosynthetic_cost'] = df['aminoacid'].map(biosynthetic_cost)

# Codon degeneracy (number of codons)
codon_table = {
    'A': 4, 'C': 2, 'D': 2, 'E': 2, 'F': 2,
    'G': 4, 'H': 2, 'I': 3, 'K': 2, 'L': 6,
    'M': 1, 'N': 2, 'P': 4, 'Q': 2, 'R': 6,
    'S': 6, 'T': 4, 'V': 4, 'W': 1, 'Y': 2
}
df['codons'] = df['aminoacid'].map(codon_table)

y = df['luca_frequency'].values

# Model A: Full 16 features (original)
feature_names_full = ['abs_delta_g', 'complexity_index', 'molecular_weight', 
                      'heavy_atoms', 'carbon_atoms', 'codons']
# Add engineered features
df['log_abs_dg'] = np.log1p(df['abs_delta_g'])
df['sqrt_complexity'] = np.sqrt(df['complexity_index'])
df['log_mw'] = np.log(df['molecular_weight'])
df['dg_per_carbon'] = df['abs_delta_g'] / df['carbon_atoms']
df['dg_per_heavy'] = df['abs_delta_g'] / df['heavy_atoms']
df['carbon_ratio'] = df['carbon_atoms'] / df['heavy_atoms']
df['complexity_per_mw'] = df['complexity_index'] / df['molecular_weight']
df['dg_complexity'] = df['abs_delta_g'] * df['complexity_index']
df['dg_mw'] = df['abs_delta_g'] * df['molecular_weight']
df['codons_complexity'] = df['codons'] * df['complexity_index']

all_16 = ['abs_delta_g', 'complexity_index', 'molecular_weight', 'heavy_atoms',
           'carbon_atoms', 'codons', 'log_abs_dg', 'sqrt_complexity', 'log_mw',
           'dg_per_carbon', 'dg_per_heavy', 'carbon_ratio', 'complexity_per_mw',
           'dg_complexity', 'dg_mw', 'codons_complexity']

def loo_cv_ridge(X, y, alpha=1.0):
    """LOO-CV for Ridge regression"""
    loo = LeaveOneOut()
    preds = np.zeros(len(y))
    for train_idx, test_idx in loo.split(X):
        scaler = StandardScaler()
        X_train = scaler.fit_transform(X[train_idx])
        X_test = scaler.transform(X[test_idx])
        model = Ridge(alpha=alpha)
        model.fit(X_train, y[train_idx])
        preds[test_idx] = model.predict(X_test)
    
    ss_res = np.sum((y - preds) ** 2)
    ss_tot = np.sum((y - np.mean(y)) ** 2)
    r2 = 1 - ss_res / ss_tot
    rho, p = stats.spearmanr(y, preds)
    mae = np.mean(np.abs(y - preds))
    return r2, rho, p, mae, preds

# Test multiple model configurations
configs = {
    'A) Original 16 features': all_16,
    'B) 5 features WITH codons': ['abs_delta_g', 'complexity_index', 'molecular_weight', 'codons', 'carbon_ratio'],
    'C) 4 features NO codons': ['abs_delta_g', 'complexity_index', 'molecular_weight', 'carbon_atoms'],
    'D) 3 features (ΔG + MW + complexity)': ['abs_delta_g', 'molecular_weight', 'complexity_index'],
    'E) 2 features (ΔG + MW)': ['abs_delta_g', 'molecular_weight'],
    'F) 1 feature (ΔG only)': ['abs_delta_g'],
    'G) 1 feature (MW only)': ['molecular_weight'],
    'H) 1 feature (codons only)': ['codons'],
    'I) 1 feature (biosynthetic cost)': ['biosynthetic_cost'],
    'J) 3 features (ΔG + MW + hydrophobicity)': ['abs_delta_g', 'molecular_weight', 'carbon_ratio'],
}

print(f"\n{'Model':<45} {'R²':>8} {'ρ':>8} {'MAE':>10} {'N/p':>6}")
print("-" * 80)

results_models = {}
for name, feats in configs.items():
    X = df[feats].values
    r2, rho, p, mae, preds = loo_cv_ridge(X, y)
    ratio = len(y) / len(feats)
    print(f"{name:<45} {r2:>8.4f} {rho:>8.4f} {mae:>10.6f} {ratio:>6.1f}")
    results_models[name] = {
        'features': feats, 'r2': r2, 'rho': rho, 'mae': mae,
        'n_per_p': ratio, 'predictions': preds.tolist()
    }

# ──────────────────────────────────────────────────────────
# CORRECTION 3: ΔGf vs Biosynthetic Cost
# ──────────────────────────────────────────────────────────
print("\n" + "=" * 70)
print("CORRECTION 3: ΔGf vs Biosynthetic Cost (Akashi & Gojobori 2002)")
print("=" * 70)

r_dg, p_dg = stats.pearsonr(df['abs_delta_g'], df['luca_frequency'])
r_cost, p_cost = stats.pearsonr(df['biosynthetic_cost'], df['luca_frequency'])
rho_dg, prho_dg = stats.spearmanr(df['abs_delta_g'], df['luca_frequency'])
rho_cost, prho_cost = stats.spearmanr(df['biosynthetic_cost'], df['luca_frequency'])

# Correlation between ΔG and cost themselves
r_dg_cost, p_dg_cost = stats.pearsonr(df['abs_delta_g'], df['biosynthetic_cost'])

# Partial correlation: ΔG controlling for cost
from numpy.linalg import lstsq
def partial_corr(x, y, z):
    """Partial correlation between x and y, controlling for z"""
    # Residualize x on z
    z_mat = np.column_stack([z, np.ones(len(z))])
    bx = lstsq(z_mat, x, rcond=None)[0]
    rx = x - z_mat @ bx
    # Residualize y on z
    by = lstsq(z_mat, y, rcond=None)[0]
    ry = y - z_mat @ by
    return stats.pearsonr(rx, ry)

r_dg_partial, p_dg_partial = partial_corr(
    df['abs_delta_g'].values, df['luca_frequency'].values, df['biosynthetic_cost'].values)
r_cost_partial, p_cost_partial = partial_corr(
    df['biosynthetic_cost'].values, df['luca_frequency'].values, df['abs_delta_g'].values)

print(f"\n  Simple correlations with LUCA frequency:")
print(f"    |ΔGf|:              r = {r_dg:.4f} (p = {p_dg:.2e})")
print(f"    Biosynthetic cost:  r = {r_cost:.4f} (p = {p_cost:.2e})")
print(f"    Spearman |ΔGf|:     ρ = {rho_dg:.4f} (p = {prho_dg:.2e})")
print(f"    Spearman cost:      ρ = {rho_cost:.4f} (p = {prho_cost:.2e})")
print(f"\n  ΔGf ↔ Cost correlation:  r = {r_dg_cost:.4f} (p = {p_dg_cost:.2e})")
print(f"\n  Partial correlations (controlling for the other):")
print(f"    |ΔGf| | cost:       r = {r_dg_partial:.4f} (p = {p_dg_partial:.4f})")
print(f"    Cost  | |ΔGf|:      r = {r_cost_partial:.4f} (p = {p_cost_partial:.4f})")

if abs(r_dg_partial) > abs(r_cost_partial):
    print(f"\n  → ΔGf retains MORE predictive power after controlling for cost")
elif abs(r_cost_partial) > abs(r_dg_partial):
    print(f"\n  → Biosynthetic cost retains MORE predictive power after controlling for ΔGf")
else:
    print(f"\n  → Both have similar partial correlations")

# ──────────────────────────────────────────────────────────
# CORRECTION 4: Address Wehbi et al. 2024 (MW vs ΔGf)
# ──────────────────────────────────────────────────────────
print("\n" + "=" * 70)
print("CORRECTION 4: MW vs ΔGf (Wehbi et al. 2024 challenge)")
print("=" * 70)

r_mw, p_mw = stats.pearsonr(df['molecular_weight'], df['luca_frequency'])
rho_mw, prho_mw = stats.spearmanr(df['molecular_weight'], df['luca_frequency'])

r_mw_partial, p_mw_partial = partial_corr(
    df['molecular_weight'].values, df['luca_frequency'].values, df['abs_delta_g'].values)
r_dg_partial_mw, p_dg_partial_mw = partial_corr(
    df['abs_delta_g'].values, df['luca_frequency'].values, df['molecular_weight'].values)

print(f"\n  Simple correlations with LUCA frequency:")
print(f"    MW:    r = {r_mw:.4f} (p = {p_mw:.2e}), ρ = {rho_mw:.4f}")
print(f"    |ΔGf|: r = {r_dg:.4f} (p = {p_dg:.2e}), ρ = {rho_dg:.4f}")
print(f"\n  Partial correlations:")
print(f"    MW  | ΔGf:  r = {r_mw_partial:.4f} (p = {p_mw_partial:.4f})")
print(f"    ΔGf | MW:   r = {r_dg_partial_mw:.4f} (p = {p_dg_partial_mw:.4f})")

# MW-ΔG collinearity
r_mw_dg, _ = stats.pearsonr(df['molecular_weight'], df['abs_delta_g'])
print(f"\n  MW ↔ |ΔGf| collinearity: r = {r_mw_dg:.4f}")
print(f"  → These variables share {100*r_mw_dg**2:.1f}% variance")

if abs(r_mw) > abs(r_dg):
    print(f"\n  ⚠️  MW is a stronger univariate predictor (consistent with Wehbi 2024)")
else:
    print(f"\n  → ΔGf is stronger than MW in our LUCA frequency data")

# ──────────────────────────────────────────────────────────
# CORRECTION 5: Permutation Testing
# ──────────────────────────────────────────────────────────
print("\n" + "=" * 70)
print("CORRECTION 5: Permutation Testing (10,000 iterations)")
print("=" * 70)

np.random.seed(42)
n_perm = 10000

# Test the recommended 3-feature model
feat_3 = ['abs_delta_g', 'molecular_weight', 'complexity_index']
X_3 = df[feat_3].values

# Real R²
real_r2, real_rho, _, _, _ = loo_cv_ridge(X_3, y)

# Permutation distribution
perm_r2s = np.zeros(n_perm)
for i in range(n_perm):
    y_perm = np.random.permutation(y)
    perm_r2s[i], _, _, _, _ = loo_cv_ridge(X_3, y_perm)
    if (i+1) % 2000 == 0:
        print(f"  ... {i+1}/{n_perm} permutations")

perm_p = np.mean(perm_r2s >= real_r2)
print(f"\n  3-feature model (ΔG + MW + complexity):")
print(f"    Real R² = {real_r2:.4f}")
print(f"    Permutation p-value = {perm_p:.6f}")
print(f"    Mean null R² = {np.mean(perm_r2s):.4f} ± {np.std(perm_r2s):.4f}")
print(f"    95th percentile null = {np.percentile(perm_r2s, 95):.4f}")
print(f"    99th percentile null = {np.percentile(perm_r2s, 99):.4f}")

if perm_p < 0.001:
    print(f"  ✅ Highly significant (p < 0.001)")
elif perm_p < 0.01:
    print(f"  ✅ Significant (p < 0.01)")
elif perm_p < 0.05:
    print(f"  ⚠️  Marginally significant (p < 0.05)")
else:
    print(f"  ❌ Not significant (p >= 0.05)")

# Also test ΔG-only
X_1 = df[['abs_delta_g']].values
real_r2_1, _, _, _, _ = loo_cv_ridge(X_1, y)
perm_r2s_1 = np.zeros(n_perm)
for i in range(n_perm):
    y_perm = np.random.permutation(y)
    perm_r2s_1[i], _, _, _, _ = loo_cv_ridge(X_1, y_perm)

perm_p_1 = np.mean(perm_r2s_1 >= real_r2_1)
print(f"\n  ΔG-only model:")
print(f"    Real R² = {real_r2_1:.4f}")
print(f"    Permutation p-value = {perm_p_1:.6f}")

# ──────────────────────────────────────────────────────────
# SAVE ALL RESULTS
# ──────────────────────────────────────────────────────────
print("\n" + "=" * 70)
print("SAVING RESULTS")
print("=" * 70)

revision_results = {
    'correction_1_weiss_validation': {
        'weiss_kos': len(weiss_set),
        'our_kos': len(our_kos),
        'overlap': len(overlap),
        'overlap_pct': 100*len(overlap)/len(weiss_set)
    },
    'correction_2_model_comparison': {
        k: {kk: vv for kk, vv in v.items() if kk != 'predictions'}
        for k, v in results_models.items()
    },
    'correction_3_dg_vs_cost': {
        'r_dg_simple': r_dg,
        'r_cost_simple': r_cost,
        'r_dg_cost_collinearity': r_dg_cost,
        'r_dg_partial': r_dg_partial,
        'r_cost_partial': r_cost_partial,
        'p_dg_partial': p_dg_partial,
        'p_cost_partial': p_cost_partial
    },
    'correction_4_mw_vs_dg': {
        'r_mw_simple': r_mw,
        'r_dg_simple': r_dg,
        'r_mw_partial_controlling_dg': r_mw_partial,
        'r_dg_partial_controlling_mw': r_dg_partial_mw,
        'mw_dg_collinearity': r_mw_dg,
        'shared_variance_pct': 100*r_mw_dg**2
    },
    'correction_5_permutation': {
        '3feature_real_r2': real_r2,
        '3feature_perm_p': perm_p,
        '3feature_null_mean': float(np.mean(perm_r2s)),
        '3feature_null_95pct': float(np.percentile(perm_r2s, 95)),
        'dg_only_real_r2': real_r2_1,
        'dg_only_perm_p': perm_p_1,
        'n_permutations': n_perm
    }
}

with open(RESULTS / "major_revisions.json", 'w') as f:
    json.dump(revision_results, f, indent=2, default=str)

print(f"💾 Saved to results/major_revisions.json")

print("\n" + "=" * 70)
print("   ALL 5 CORRECTIONS COMPLETE")
print("=" * 70)

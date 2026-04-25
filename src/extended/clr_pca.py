# -*- coding: utf-8 -*-
import os, json
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt

# Archivos
FREQS = '../analysis_outputs/expanded_dataset.csv'   # aa x organism long (aa, organism, freq)
# Convert to wide (organism rows, AA columns)
df_long = pd.read_csv(FREQS)
AMINO = list('ARNDCEQGHILKMFPSTWYV')

wide = df_long.pivot(index='organism', columns='aa', values='freq')[AMINO].fillna(0.0)

# Replace zeros with small pseudocount (multiplicative replacement would be better; this is simple)
pseudocount = 1e-6
wide = wide + pseudocount
# Convert to composition (rows sum to 1) — already sums to 1 but safe
wide = wide.div(wide.sum(axis=1), axis=0)

# CLR transform: log(x) - mean(log(x))
logw = np.log(wide)
clr = logw.sub(logw.mean(axis=1), axis=0)

# Save clr matrix
os.makedirs('../analysis_outputs', exist_ok=True)
clr.to_csv('../analysis_outputs/clr_matrix_by_organism.csv')

# PCA on CLR
scaler = StandardScaler(with_mean=True, with_std=True)
clr_scaled = scaler.fit_transform(clr)  # standardize for PCA stability (optional)
pca = PCA(n_components=3)
scores = pca.fit_transform(clr_scaled)
expl = pca.explained_variance_ratio_

# Save PCA scores and loadings
scores_df = pd.DataFrame(scores, index=clr.index, columns=['PC1','PC2','PC3'])
scores_df.to_csv('../analysis_outputs/clr_pca_scores.csv')

loadings = pd.DataFrame(pca.components_.T, index=clr.columns, columns=['PC1','PC2','PC3'])
loadings.to_csv('../analysis_outputs/clr_pca_loadings.csv')

# Plot biplot (PC1 vs PC2) organisms + arrows for amino acids
plt.figure(figsize=(7,6))
plt.scatter(scores_df['PC1'], scores_df['PC2'])
for i, org in enumerate(scores_df.index):
    plt.text(scores_df['PC1'].iloc[i], scores_df['PC2'].iloc[i], org.replace('_',' '), fontsize=7)

# scale loadings for plotting arrows
scale= (max(scores_df['PC1'].max()-scores_df['PC1'].min(), scores_df['PC2'].max()-scores_df['PC2'].min()))*0.4
for aa in loadings.index:
    x = loadings.loc[aa,'PC1']*scale
    y = loadings.loc[aa,'PC2']*scale
    plt.arrow(0,0,x,y, color='red', alpha=0.7)
    plt.text(x*1.1, y*1.1, aa, color='red', fontsize=9)

plt.xlabel(f'PC1 ({expl[0]*100:.1f}%)')
plt.ylabel(f'PC2 ({expl[1]*100:.1f}%)')
plt.title('CLR-PCA biplot (organisms and amino-acid loadings)')
plt.grid(False)
plt.tight_layout()
plt.savefig('../analysis_outputs/clr_pca_biplot.png', dpi=300)
print('OK -> analysis_outputs/clr_matrix_by_organism.csv, clr_pca_scores.csv, clr_pca_loadings.csv, clr_pca_biplot.png')

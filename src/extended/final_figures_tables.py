# -*- coding: utf-8 -*-
import pandas as pd, numpy as np, os
import seaborn as sns
import matplotlib.pyplot as plt

df = pd.read_csv('../analysis_outputs/expanded_dataset.csv')
pivot = df.pivot_table(index='organism', columns='aa', values='freq', aggfunc='mean').fillna(1e-9)
pivot = pivot.div(pivot.sum(axis=1), axis=0)

os.makedirs('../analysis_outputs', exist_ok=True)
pivot.to_csv('../analysis_outputs/aa_freq_matrix.csv')

# clustermap
sns.set(context='paper', style='white')
cg = sns.clustermap(pivot, metric='euclidean', method='average', cmap='vlag', standard_scale=1, figsize=(10,10))
cg.fig.suptitle('Amino acid frequencies (rows standardized)')
plt.savefig('../analysis_outputs/aa_freq_clustermap.png', dpi=300)
plt.close()

# combine key tables
p1 = pd.read_csv('../analysis_outputs/pca_clr_loadings.csv', index_col=0)
rf = pd.read_csv('../analysis_outputs/rf_feature_importances.csv')
ef = pd.read_csv('../analysis_outputs/effect_sizes_per_AA.csv')
# merge into summary
summary = p1[['PC1','PC2']].join(rf.set_index('aa')[['perm_mean']], how='left').join(ef.set_index('aa')[['mean_diff','cohens_d']], how='left')
summary.to_csv('../analysis_outputs/aa_summary_table.csv')

print('OK -> analysis_outputs/aa_freq_matrix.csv, aa_freq_clustermap.png, aa_summary_table.csv')

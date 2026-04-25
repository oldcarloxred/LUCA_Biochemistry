# -*- coding: utf-8 -*-
import os, json
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt

DATA_PATH = '../analysis_outputs/expanded_dataset.csv'
if not os.path.exists(DATA_PATH):
    raise SystemExit(f'ERROR: data not found at {DATA_PATH}. Run build_massive_dataset.py first.')

df = pd.read_csv(DATA_PATH)

# detect columns (robusto)
sample_col = None
for c in df.columns:
    low = c.lower()
    if 'organism' in low or 'source' in low or 'file' in low or 'sample' in low:
        sample_col = c
        break
if sample_col is None:
    raise SystemExit('No sample column found.')

aa_col = None
for c in df.columns:
    if c.lower() in ['aa','amino_acid','aminoacid']:
        aa_col = c
        break
if aa_col is None:
    raise SystemExit('No aa column found.')

freq_col = None
for c in df.columns:
    if 'freq' in c.lower() or 'frequency' in c.lower():
        freq_col = c
        break
if freq_col is None:
    raise SystemExit('No freq column found.')

print('Using columns -> sample:', sample_col, 'aa:', aa_col, 'freq:', freq_col)

# Pivot to wide (organism x AA)
pivot = df.pivot_table(index=sample_col, columns=aa_col, values=freq_col, aggfunc='mean').fillna(1e-9)
pivot = pivot.div(pivot.sum(axis=1), axis=0)  # ensure rows sum to 1

# domain mapping heuristic (same used before)
domain_map = {}
for org in pivot.index:
    name = org.lower()
    if any(x in name for x in ['homo','mus','danio','drosophila','caenor','arabidopsis','oryza','zea','saccharomyces','schizosaccharomyces','caenorhabditis']):
        domain_map[org] = 'Eukarya'
    elif any(x in name for x in ['methano','pyro','sulfolobus','nano','thermococcus','halobacterium']):
        domain_map[org] = 'Archaea'
    else:
        domain_map[org] = 'Bacteria'

# CLR transform
mat = pivot.values
# avoid zeros
mat = np.where(mat <= 0, 1e-9, mat)
logm = np.log(mat)
gm = np.exp(np.mean(logm, axis=1))
clr = (logm.T - np.log(gm)).T  # rows organisms, cols AA

# PCA on CLR
pca = PCA(n_components=3)
scores = pca.fit_transform(clr)
loadings = pca.components_.T  # cols: PCs

explained = pca.explained_variance_ratio_

# Save outputs
os.makedirs('../analysis_outputs', exist_ok=True)
pd.DataFrame(loadings, index=pivot.columns, columns=['PC1','PC2','PC3']).to_csv('../analysis_outputs/pca_clr_loadings.csv')
pd.DataFrame(scores, index=pivot.index, columns=['PC1','PC2','PC3']).to_csv('../analysis_outputs/pca_clr_scores.csv')

# compute top contributors (absolute) for PC1 and PC2
load_df = pd.DataFrame(loadings, index=pivot.columns, columns=['PC1','PC2','PC3'])
top_pc1 = load_df['PC1'].abs().sort_values(ascending=False).head(5)
top_pc2 = load_df['PC2'].abs().sort_values(ascending=False).head(5)

# Plot biplot PC1 vs PC2 colored by domain
colors = {'Bacteria':'C0','Archaea':'C1','Eukarya':'C2'}
plt.figure(figsize=(8,6))
for i, org in enumerate(pivot.index):
    d = domain_map.get(org, 'Bacteria')
    plt.scatter(scores[i,0], scores[i,1], color=colors.get(d,'k'))
    plt.text(scores[i,0], scores[i,1], org, fontsize=7)

# arrows for AAs
scale = max(np.ptp(scores[:,0]), np.ptp(scores[:,1])) * 0.4
for i, aa in enumerate(pivot.columns):
    plt.arrow(0,0, loadings[i,0]*scale, loadings[i,1]*scale, color='red', alpha=0.7, head_width=0.0)
    plt.text(loadings[i,0]*scale*1.12, loadings[i,1]*scale*1.12, aa, color='red', fontsize=9)

plt.xlabel(f'PC1 ({explained[0]*100:.1f}%)')
plt.ylabel(f'PC2 ({explained[1]*100:.1f}%)')
plt.title('PCA (CLR) biplot by domain')
plt.grid(False)
plt.tight_layout()
plt.savefig('../analysis_outputs/pca_clr_biplot_by_domain.png', dpi=300)

# Save top contributors
top_dict = {
    'top_PC1': top_pc1.to_dict(),
    'top_PC2': top_pc2.to_dict(),
    'explained_variance': explained.tolist()
}
with open('../analysis_outputs/pca_top_loadings.json','w',encoding='utf8') as f:
    json.dump(top_dict, f, indent=2)

print('OK -> analysis_outputs/pca_clr_loadings.csv, pca_clr_scores.csv, pca_clr_biplot_by_domain.png, pca_top_loadings.json')
print('\\nExplained variance (PC1,PC2,PC3):', [round(float(x),4) for x in explained])
print('\\nTop contributors PC1 (abs loadings):')
for aa, val in top_pc1.items():
    print(f'  {aa}: {val:.4f}')
print('\\nTop contributors PC2 (abs loadings):')
for aa, val in top_pc2.items():
    print(f'  {aa}: {val:.4f}')

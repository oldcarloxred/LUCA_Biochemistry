import pandas as pd, numpy as np, matplotlib.pyplot as plt, os, json
scores = pd.read_csv('../analysis_outputs/pca_clr_scores.csv', index_col=0)
loadings = pd.read_csv('../analysis_outputs/pca_clr_loadings.csv', index_col=0)
# domain map
domains = {}
for idx in scores.index:
    n=idx.lower()
    if any(x in n for x in ['homo','mus','danio','drosophila','caenor','arabidopsis','oryza','zea','saccharomyces']): domains[idx]='Eukarya'
    elif any(x in n for x in ['methano','pyro','sulfolobus','nano','thermococcus','halobacterium']): domains[idx]='Archaea'
    else: domains[idx]='Bacteria'

colors = {'Bacteria':'#1f77b4','Archaea':'#ff7f0e','Eukarya':'#2ca02c'}
plt.figure(figsize=(8,6))
for i,idx in enumerate(scores.index):
    d=domains[idx]
    plt.scatter(scores.loc[idx,'PC1'], scores.loc[idx,'PC2'], color=colors[d], s=70, edgecolor='k', alpha=0.9)
# arrows
scale = max(scores['PC1'].ptp(), scores['PC2'].ptp()) * 0.45
for aa in loadings.index:
    x = loadings.loc[aa,'PC1']*scale
    y = loadings.loc[aa,'PC2']*scale
    plt.arrow(0,0,x,y, color='gray', alpha=0.7, linewidth=1)
    plt.text(x*1.08, y*1.08, aa, fontsize=10, color='gray')
plt.xlabel('PC1', fontsize=14)
plt.ylabel('PC2', fontsize=14)
plt.title('PCA (CLR) biplot — publication ready', fontsize=15)
# legend
from matplotlib.lines import Line2D
legend_elems = [Line2D([0],[0], marker='o', color='w', label=k, markerfacecolor=v, markersize=10, markeredgecolor='k') for k,v in colors.items()]
plt.legend(handles=legend_elems, loc='best', fontsize=12)
plt.grid(False)
plt.tight_layout()
os.makedirs('../analysis_outputs', exist_ok=True)
plt.savefig('../analysis_outputs/pca_clr_biplot_pub.svg')
plt.savefig('../analysis_outputs/pca_clr_biplot_pub.png', dpi=300)
print('OK -> analysis_outputs/pca_clr_biplot_pub.svg (and png)')

# -*- coding: utf-8 -*-
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy.cluster.hierarchy import dendrogram, linkage
from scipy.spatial.distance import pdist
import os

# Cargar datos
df = pd.read_csv('../analysis_outputs/expanded_dataset.csv')

# Matriz de frecuencias medias por organismo
pivot = df.pivot_table(index='organism', columns='aa', values='freq', aggfunc='mean').fillna(1e-9)
pivot = pivot.div(pivot.sum(axis=1), axis=0)  # normalizar a 1 (por si acaso)

# Transformación CLR (centered log-ratio)
mat = pivot.values
logm = np.log(mat)  # valores > 0 gracias a fillna
gm = np.exp(np.mean(logm, axis=1))
clr = (logm.T - np.log(gm)).T

# Distancia euclidiana entre organismos
dist_matrix = pdist(clr, metric='euclidean')

# Clustering UPGMA (method='average')
Z = linkage(dist_matrix, method='average')

# Determinar dominio de cada organismo para colorear etiquetas
def domain_of(n):
    n = n.lower()
    if any(x in n for x in ['homo','mus','danio','drosophila','caenor','arabidopsis','oryza','zea','saccharomyces']):
        return 'Eukarya'
    elif any(x in n for x in ['methano','pyro','sulfolobus','nano','thermococcus','halobacterium']):
        return 'Archaea'
    else:
        return 'Bacteria'

organisms = pivot.index.tolist()
domains = [domain_of(org) for org in organisms]
domain_colors = {'Bacteria': 'blue', 'Archaea': 'red', 'Eukarya': 'green'}
leaf_colors = [domain_colors[d] for d in domains]

# Dibujar dendrograma
plt.figure(figsize=(14, 8))
dendro = dendrogram(Z, labels=organisms, leaf_rotation=90, leaf_font_size=8, link_color_func=lambda k: 'black')
ax = plt.gca()
# Colorear las etiquetas según dominio
for lbl in ax.get_xticklabels():
    org = lbl.get_text()
    domain = domain_of(org)
    lbl.set_color(domain_colors[domain])
plt.title('Árbol de distancias composicionales de aminoácidos (UPGMA sobre CLR)')
plt.ylabel('Distancia euclidiana')
plt.tight_layout()
plt.savefig('../analysis_outputs/aa_tree_dendrogram.png', dpi=300)
plt.close()

# Exportar a Newick
def linkage_to_newick(Z, labels):
    """Convierte matriz linkage a formato Newick."""
    n = len(Z) + 1
    tree = {i: labels[i] for i in range(n)}
    for i, (left, right, dist, _) in enumerate(Z):
        left = int(left)
        right = int(right)
        parent = n + i
        # La distancia se asigna a las ramas hijas (dividida equitativamente)
        tree[parent] = f"({tree[left]}:{dist/2:.5f},{tree[right]}:{dist/2:.5f})"
    return tree[parent] + ";"

newick = linkage_to_newick(Z, organisms)
with open('../analysis_outputs/aa_tree.nwk', 'w') as f:
    f.write(newick)

print("OK -> analysis_outputs/aa_tree_dendrogram.png and analysis_outputs/aa_tree.nwk")

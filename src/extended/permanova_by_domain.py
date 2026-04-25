# -*- coding: utf-8 -*-
import os, json
import numpy as np
import pandas as pd
from sklearn.metrics import pairwise_distances
from sklearn.manifold import MDS
import matplotlib.pyplot as plt

DATA_PATH = '../analysis_outputs/expanded_dataset.csv'
if not os.path.exists(DATA_PATH):
    raise SystemExit(f'ERROR: no encontrado {DATA_PATH}')

df = pd.read_csv(DATA_PATH)

# Pivot: organisms x aminoacids
pivot = df.pivot_table(index='organism', columns='aa', values='freq', aggfunc='mean').fillna(1e-9)
pivot = pivot.div(pivot.sum(axis=1), axis=0)  # asegurar composiciones

# Heurística domain mapping (ajusta si tu naming es diferente)
domain_map = {}
for org in pivot.index:
    name = org.lower()
    if any(x in name for x in ['homo','mus','danio','drosophila','caenor','arabidopsis','oryza','zea','saccharomyces','schizosaccharomyces','caenorhabditis','c elegans']):
        domain_map[org] = 'Eukarya'
    elif any(x in name for x in ['methano','pyro','sulfolobus','nano','thermococcus','halobacterium']):
        domain_map[org] = 'Archaea'
    else:
        domain_map[org] = 'Bacteria'

# asegurarse de tener al menos una de cada dominio
domains_present = sorted(set(domain_map.values()))
print('Domains present:', domains_present)

# CLR transform
def clr_transform(mat):
    mat = np.where(mat <= 0, 1e-9, mat)
    logm = np.log(mat)
    gm = np.exp(np.mean(logm, axis=1))
    return (logm.T - np.log(gm)).T

clr = clr_transform(pivot.values)

# Aitchison distance (Euclidean on CLR)
D = pairwise_distances(clr, metric='euclidean')

# PERMANOVA using coordinates from MDS (robust small-sample)
def permanova_coords(D, groups, n_perm=999):
    coords = MDS(n_components=3, dissimilarity='precomputed', random_state=0).fit_transform(D)
    overall = coords.mean(axis=0)
    unique = np.unique(groups)

    ss_total = ((coords - overall)**2).sum()
    ss_between = 0.0
    for g in unique:
        idx = np.where(groups == g)[0]
        if len(idx) == 0: continue
        gm = coords[idx].mean(axis=0)
        ss_between += len(idx) * ((gm - overall)**2).sum()
    ss_within = ss_total - ss_between

    df_between = max(1, len(unique)-1)
    df_within = max(1, coords.shape[0] - len(unique))
    ms_between = ss_between / df_between
    ms_within = ss_within / df_within if df_within>0 else 1e-12
    F = ms_between / (ms_within + 1e-12)

    # permutations (shuffle group labels)
    rng = np.random.RandomState(42)
    permFs = []
    for i in range(n_perm):
        perm = rng.permutation(groups)
        ss_b_p = 0.0
        for g in np.unique(perm):
            idx = np.where(perm == g)[0]
            if len(idx) == 0: continue
            gm = coords[idx].mean(axis=0)
            ss_b_p += len(idx) * ((gm - overall)**2).sum()
        msb_p = ss_b_p / df_between
        msw_p = (ss_total - ss_b_p) / df_within if df_within>0 else 1e-12
        permFs.append(msb_p / (msw_p + 1e-12))
    permFs = np.array(permFs)
    pval = (np.sum(permFs >= F) + 1) / (len(permFs) + 1)
    return float(F), float(pval), float(ss_between), float(ss_within)

groups = np.array([domain_map[o] for o in pivot.index])
F, pval, ss_between, ss_within = permanova_coords(D, groups, n_perm=999)

# Save results and MDS plot
os.makedirs('../analysis_outputs', exist_ok=True)
out = {'F': F, 'p_value': pval, 'ss_between': ss_between, 'ss_within': ss_within, 'domains': domain_map}
with open('../analysis_outputs/permanova_by_domain_results.json', 'w', encoding='utf8') as f:
    json.dump(out, f, indent=2)

# MDS plot colored by domain
mds2 = MDS(n_components=2, dissimilarity='precomputed', random_state=0).fit_transform(D)
colors = {'Bacteria':'C0','Archaea':'C1','Eukarya':'C2'}
plt.figure(figsize=(6,5))
for i, org in enumerate(pivot.index):
    d = domain_map[org]
    plt.scatter(mds2[i,0], mds2[i,1], color=colors.get(d,'k'))
    plt.text(mds2[i,0], mds2[i,1], org, fontsize=7)
plt.title(f'MDS (Aitchison) by domain — p={pval:.3f}')
plt.tight_layout()
plt.savefig('../analysis_outputs/mds_by_domain.png', dpi=300)

print('OK -> analysis_outputs/permanova_by_domain_results.json and mds_by_domain.png')
print(f'F = {F}')
print(f'p = {pval}')

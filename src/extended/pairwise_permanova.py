# -*- coding: utf-8 -*-
import os, json, numpy as np, pandas as pd
from sklearn.metrics import pairwise_distances
from sklearn.manifold import MDS

DATA_PATH = '../analysis_outputs/expanded_dataset.csv'
df = pd.read_csv(DATA_PATH)

pivot = df.pivot_table(index='organism', columns='aa', values='freq', aggfunc='mean').fillna(1e-9)
pivot = pivot.div(pivot.sum(axis=1), axis=0)

# domain mapping heuristic (same as antes)
domain_map = {}
for org in pivot.index:
    name = org.lower()
    if any(x in name for x in ['homo','mus','danio','drosophila','caenor','arabidopsis','oryza','zea','saccharomyces','schizosaccharomyces','caenorhabditis']):
        domain_map[org] = 'Eukarya'
    elif any(x in name for x in ['methano','pyro','sulfolobus','nano','thermococcus','halobacterium']):
        domain_map[org] = 'Archaea'
    else:
        domain_map[org] = 'Bacteria'

groups = pd.Series([domain_map[o] for o in pivot.index], index=pivot.index)
unique_domains = sorted(groups.unique())

# CLR
mat = pivot.values
logm = np.log(mat)
gm = np.exp(np.mean(logm, axis=1))
clr = (logm.T - np.log(gm)).T

D = pairwise_distances(clr, metric='euclidean')

# compute coords once for stability
coords = MDS(n_components=3, dissimilarity='precomputed', random_state=0).fit_transform(D)
overall = coords.mean(axis=0)

def pair_permanova(coords, ids, grpA, grpB, n_perm=999, rng_seed=42):
    idxA = [i for i,name in enumerate(ids) if groups.loc[name]==grpA]
    idxB = [i for i,name in enumerate(ids) if groups.loc[name]==grpB]
    idx = np.array(idxA+idxB)
    sub_coords = coords[idx]
    sub_ids = np.array([grpA]*len(idxA)+[grpB]*len(idxB))
    # compute observed F using between/within MS
    overall_sub = sub_coords.mean(axis=0)
    ss_total = ((sub_coords - overall_sub)**2).sum()
    unique = np.unique(sub_ids)
    ss_between = 0.0
    for g in unique:
        ix = np.where(sub_ids==g)[0]
        gm = sub_coords[ix].mean(axis=0)
        ss_between += len(ix) * ((gm - overall_sub)**2).sum()
    df_between = max(1, len(unique)-1)
    df_within = max(1, sub_coords.shape[0] - len(unique))
    ms_between = ss_between/df_between
    ms_within = (ss_total - ss_between)/df_within if df_within>0 else 1e-12
    Fobs = ms_between/(ms_within+1e-12)
    # permutations
    rng = np.random.RandomState(rng_seed)
    permFs = []
    for _ in range(n_perm):
        perm = rng.permutation(sub_ids)
        ss_b = 0.0
        for g in np.unique(perm):
            ix = np.where(perm==g)[0]
            gm = sub_coords[ix].mean(axis=0)
            ss_b += len(ix) * ((gm - overall_sub)**2).sum()
        msb = ss_b/df_between
        msw = (ss_total - ss_b)/df_within if df_within>0 else 1e-12
        permFs.append(msb/(msw+1e-12))
    permFs = np.array(permFs)
    pval = (np.sum(permFs >= Fobs) + 1)/(len(permFs)+1)
    return float(Fobs), float(pval)

ids = list(pivot.index)
results = {}
for i in range(len(unique_domains)):
    for j in range(i+1, len(unique_domains)):
        a = unique_domains[i]; b = unique_domains[j]
        F, p = pair_permanova(coords, ids, a, b, n_perm=999)
        results[f"{a}_vs_{b}"] = {"F":F, "p":p}

# multiple test correction (Bonferroni + BH)
pvals = [v['p'] for v in results.values()]
m = len(pvals)
bonf = [min(1.0, pv * m) for pv in pvals]
# Benjamini-Hochberg
sorted_idx = np.argsort(pvals)
bh = [None]*m
for rank, idx in enumerate(sorted_idx, start=1):
    bh[idx] = min(1.0, pvals[idx] * m / rank)

out = {"pairwise": results, "bonferroni": dict(zip(results.keys(), bonf)), "bh": dict(zip(results.keys(), bh))}
os.makedirs('../analysis_outputs', exist_ok=True)
with open('../analysis_outputs/pairwise_permanova_by_domain.json', 'w', encoding='utf8') as f:
    json.dump(out, f, indent=2)

print('OK -> analysis_outputs/pairwise_permanova_by_domain.json')
print(json.dumps(out, indent=2))

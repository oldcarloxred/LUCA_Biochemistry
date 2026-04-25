import numpy as np, pandas as pd, json, os
from sklearn.decomposition import PCA
from scipy.stats import ttest_ind

df = pd.read_csv('../analysis_outputs/pca_clr_scores.csv', index_col=0)
# infer domain same heuristic as before:
domains = {}
for idx in df.index:
    name = idx.lower()
    if any(x in name for x in ['homo','mus','danio','drosophila','caenor','arabidopsis','oryza','zea','saccharomyces']):
        domains[idx] = 'Eukarya'
    elif any(x in name for x in ['methano','pyro','sulfolobus','nano','thermococcus','halobacterium']):
        domains[idx] = 'Archaea'
    else:
        domains[idx] = 'Bacteria'
df['domain'] = df.index.map(domains)
pc1 = df['PC1']
b = pc1[df['domain']=='Bacteria']
e = pc1[df['domain']=='Eukarya']
# t-test
tstat, p = ttest_ind(b, e, equal_var=False)
# cohen's d
def cohens_d(x,y):
    nx, ny = len(x), len(y)
    dof = nx+ny-2
    pooled_sd = np.sqrt(((nx-1)*np.var(x,ddof=1) + (ny-1)*np.var(y,ddof=1))/dof)
    return (np.mean(x)-np.mean(y))/pooled_sd
d = cohens_d(b.values, e.values)
# permutation p (two-sided)
rng = np.random.RandomState(42)
obs = abs(np.mean(b)-np.mean(e))
concat = np.concatenate([b.values, e.values])
count = 0
N=5000
for i in range(N):
    perm = rng.permutation(concat)
    m1 = perm[:len(b)].mean()
    m2 = perm[len(b):].mean()
    if abs(m1-m2) >= obs:
        count += 1
p_perm = (count+1)/(N+1)
out = {'t_stat': float(tstat), 'p_ttest': float(p), 'cohens_d': float(d), 'p_perm': float(p_perm), 'n_bacteria': len(b), 'n_eukarya': len(e)}
print(json.dumps(out, indent=2))

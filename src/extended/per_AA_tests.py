import pandas as pd, numpy as np, json
from scipy.stats import mannwhitneyu
from statsmodels.stats.multitest import multipletests

df = pd.read_csv('../analysis_outputs/expanded_dataset.csv')
# domain map
def domain_of(name):
    n=name.lower()
    if any(x in n for x in ['homo','mus','danio','drosophila','caenor','arabidopsis','oryza','zea','saccharomyces']): return 'Eukarya'
    elif any(x in n for x in ['methano','pyro','sulfolobus','nano','thermococcus','halobacterium']): return 'Archaea'
    else: return 'Bacteria'

df['domain'] = df['organism'].map(domain_of)
# only bacteria vs eukarya
df2 = df[df['domain'].isin(['Bacteria','Eukarya'])]
AAs = sorted(df2['aa'].unique())
rows=[]
for aa in AAs:
    a = df2[(df2['aa']==aa) & (df2['domain']=='Bacteria')]['freq'].values
    b = df2[(df2['aa']==aa) & (df2['domain']=='Eukarya')]['freq'].values
    if len(a)==0 or len(b)==0:
        continue
    stat, p = mannwhitneyu(a,b, alternative='two-sided')
    mean_diff = a.mean() - b.mean()
    rows.append((aa, stat, p, mean_diff, len(a), len(b)))
# adjust pvals
pvals = [r[2] for r in rows]
rej, p_adj, _, _ = multipletests(pvals, method='fdr_bh')
out=[]
for i, r in enumerate(rows):
    out.append({'aa': r[0], 'stat': float(r[1]), 'p': float(r[2]), 'p_adj_fdr': float(p_adj[i]), 'mean_diff': float(r[3]), 'n_bact': r[4], 'n_euka': r[5]})
print(json.dumps(sorted(out, key=lambda x: x['p_adj_fdr']) , indent=2))

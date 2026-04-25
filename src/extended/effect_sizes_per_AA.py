# -*- coding: utf-8 -*-
import pandas as pd, numpy as np, os, json
from math import sqrt

df = pd.read_csv('../analysis_outputs/expanded_dataset.csv')
def domain_of(n):
    n=n.lower()
    if any(x in n for x in ['homo','mus','danio','drosophila','caenor','arabidopsis','oryza','zea','saccharomyces']): return 'Eukarya'
    elif any(x in n for x in ['methano','pyro','sulfolobus','nano','thermococcus','halobacterium']): return 'Archaea'
    else: return 'Bacteria'
df['domain'] = df['organism'].map(domain_of)
df2 = df[df['domain'].isin(['Bacteria','Eukarya'])]
AAs = sorted(df2['aa'].unique())
rows=[]
for aa in AAs:
    a = df2[(df2['aa']==aa) & (df2['domain']=='Bacteria')]['freq'].values
    b = df2[(df2['aa']==aa) & (df2['domain']=='Eukarya')]['freq'].values
    if len(a)==0 or len(b)==0: continue
    nx, ny = len(a), len(b)
    mean_diff = a.mean() - b.mean()
    sdx = a.std(ddof=1); sdy = b.std(ddof=1)
    pooled = sqrt(((nx-1)*sdx*sdx + (ny-1)*sdy*sdy)/(nx+ny-2)) if (nx+ny-2)>0 else float('nan')
    d = mean_diff / pooled if pooled>0 else float('nan')
    rows.append({'aa':aa, 'mean_diff':mean_diff, 'cohens_d':d, 'n_bact':nx, 'n_euka':ny})
out = pd.DataFrame(rows).sort_values('cohens_d', key=lambda x: x.abs(), ascending=False)
os.makedirs('../analysis_outputs', exist_ok=True)
out.to_csv('../analysis_outputs/effect_sizes_per_AA.csv', index=False)
print('OK -> analysis_outputs/effect_sizes_per_AA.csv')
print(out.head(10).to_string(index=False))

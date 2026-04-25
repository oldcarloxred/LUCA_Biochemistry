# -*- coding: utf-8 -*-
import numpy as np, pandas as pd, os, json
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import cross_val_score, StratifiedKFold

df = pd.read_csv('../analysis_outputs/expanded_dataset.csv')
pivot = df.pivot_table(index='organism', columns='aa', values='freq', aggfunc='mean').fillna(1e-9)
pivot = pivot.div(pivot.sum(axis=1), axis=0)

mat = pivot.values
logm = np.log(np.where(mat<=0,1e-9,mat))
gm = np.exp(np.mean(logm, axis=1))
clr = (logm.T - np.log(gm)).T

def domain_of(n):
    n=n.lower()
    if any(x in n for x in ['homo','mus','danio','drosophila','caenor','arabidopsis','oryza','zea','saccharomyces']): return 'Eukarya'
    elif any(x in n for x in ['methano','pyro','sulfolobus','nano','thermococcus','halobacterium']): return 'Archaea'
    else: return 'Bacteria'

labels = np.array([domain_of(x) for x in pivot.index])
le = LabelEncoder()
y = le.fit_transform(labels)

scaler = StandardScaler()
Xs = scaler.fit_transform(clr)

# Eliminado multi_class (incompatible con versiones antiguas de sklearn)
clf = LogisticRegression(penalty='l2', C=1.0, solver='lbfgs', max_iter=2000)
cv = StratifiedKFold(5, shuffle=True, random_state=42)
scores = cross_val_score(clf, Xs, y, cv=cv, scoring='accuracy')
clf.fit(Xs, y)

coef_df = pd.DataFrame(clf.coef_.T, index=pivot.columns, columns=[f'class_{c}' for c in le.classes_])
os.makedirs('../analysis_outputs', exist_ok=True)
coef_df.to_csv('../analysis_outputs/logreg_clr_coeffs.csv')

print('OK -> analysis_outputs/logreg_clr_coeffs.csv')
print('CV acc mean:', float(scores.mean()))

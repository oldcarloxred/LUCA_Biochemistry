# -*- coding: utf-8 -*-
import os, json
import numpy as np, pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import cross_val_score, StratifiedKFold, cross_validate
from sklearn.metrics import confusion_matrix, classification_report
from sklearn.preprocessing import LabelEncoder
from sklearn.inspection import permutation_importance
from sklearn.pipeline import make_pipeline

# Load CLR PCA scores or compute CLR features directly
df = pd.read_csv('../analysis_outputs/expanded_dataset.csv')
pivot = df.pivot_table(index='organism', columns='aa', values='freq', aggfunc='mean').fillna(1e-9)
pivot = pivot.div(pivot.sum(axis=1), axis=0)

# CLR transform
mat = pivot.values
logm = np.log(np.where(mat<=0,1e-9,mat))
gm = np.exp(np.mean(logm, axis=1))
clr = (logm.T - np.log(gm)).T

# labels: domain heuristic
def domain_of(n):
    n=n.lower()
    if any(x in n for x in ['homo','mus','danio','drosophila','caenor','arabidopsis','oryza','zea','saccharomyces']): return 'Eukarya'
    elif any(x in n for x in ['methano','pyro','sulfolobus','nano','thermococcus','halobacterium']): return 'Archaea'
    else: return 'Bacteria'
labels = np.array([domain_of(x) for x in pivot.index])

le = LabelEncoder()
y = le.fit_transform(labels)

X = clr  # organisms x 20 features
feature_names = list(pivot.columns)

# CV
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
rf = RandomForestClassifier(n_estimators=500, random_state=42)

scores = cross_val_score(rf, X, y, cv=cv, scoring='accuracy')
print('CV accuracy (5-fold):', scores.mean(), '±', scores.std())

# fit final and compute permutation importance
rf.fit(X,y)
imp = rf.feature_importances_
perm = permutation_importance(rf, X, y, n_repeats=50, random_state=42, n_jobs=1)

# Save importances
os.makedirs('../analysis_outputs', exist_ok=True)
pd.DataFrame({'aa':feature_names, 'imp_md':imp, 'perm_mean':perm.importances_mean, 'perm_std':perm.importances_std}).sort_values('perm_mean', ascending=False).to_csv('../analysis_outputs/rf_feature_importances.csv', index=False)

# confusion matrix (train predictions)
pred = rf.predict(X)
cm = confusion_matrix(y, pred)
pd.DataFrame(cm, index=le.classes_, columns=le.classes_).to_csv('../analysis_outputs/rf_confusion_matrix.csv')

print('OK -> analysis_outputs/rf_feature_importances.csv and rf_confusion_matrix.csv')
print('mean_cv_acc:', float(scores.mean()))

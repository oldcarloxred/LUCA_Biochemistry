import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression

# ========================
# LOAD DATA
# ========================
df = pd.read_csv('analysis_outputs/expanded_dataset.csv')

# Pivot (long -> wide)
pivot = df.pivot(index='organism', columns='aa', values='freq').fillna(0)

# ========================
# METADATA (DOMINIO)
# ========================
def infer_domain(org):
    org = str(org).lower()
    if 'archaea' in org:
        return 'Archaea'
    elif 'bacteria' in org:
        return 'Bacteria'
    else:
        return 'Eukarya'

meta = pd.DataFrame({
    'organism': pivot.index,
    'domain': [infer_domain(o) for o in pivot.index]
}).set_index('organism')

# One-hot dominio
X_domain = pd.get_dummies(meta['domain'])

# ========================
# GC PROXY
# ========================
gc_proxy = pivot[['G','C']].sum(axis=1)
X_gc = pd.DataFrame({'gc': gc_proxy})

# ========================
# MATRICES
# ========================
Y = pivot.values
X = pd.concat([X_domain, X_gc], axis=1)

# Guardar columnas para interpretación
X_cols = X.columns

# Escalar
Y_scaled = StandardScaler().fit_transform(Y)
X_scaled = StandardScaler().fit_transform(X)

# ========================
# RDA (regresión multivariante)
# ========================
model = LinearRegression()
model.fit(X_scaled, Y_scaled)

Y_pred = model.predict(X_scaled)

# ========================
# VARIANZA EXPLICADA
# ========================
ss_total = np.sum(Y_scaled**2)
ss_explained = np.sum(Y_pred**2)

r2 = ss_explained / ss_total

# ========================
# OUTPUT
# ========================
results = {
    "R2_total": float(r2),
    "n_samples": int(Y.shape[0]),
    "n_features": int(Y.shape[1]),
    "predictors": list(X_cols)
}

print("\n===== RDA RESULTS =====")
print(results)

# Guardar coeficientes
coef_df = pd.DataFrame(model.coef_, columns=X_cols)
coef_df.to_csv('analysis_outputs/rda_coefficients.csv', index=False)

# Guardar resumen
pd.Series(results).to_json('analysis_outputs/rda_summary.json')

print("\nOK -> analysis_outputs/rda_summary.json + rda_coefficients.csv")

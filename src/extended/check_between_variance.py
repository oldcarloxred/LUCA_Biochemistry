import pandas as pd

df = pd.read_csv("../analysis_outputs/expanded_dataset.csv")

# media por organismo
org_means = df.groupby("organism")["freq"].mean()

print("Varianza entre organismos:", org_means.var())
print("Desviación estándar:", org_means.std())

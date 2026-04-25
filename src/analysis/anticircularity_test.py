"""
Anti-circularity test: predict LUCA amino-acid frequencies from
meteorite-only inputs.

Motivation
----------
A standard critique of "LUCA composition is set by thermodynamics" is that
the LUCA gene reconstruction itself (Weiss et al. 2016) is biased toward
ubiquitous, thermostable protein families. If so, observing a
thermodynamic/LUCA correlation could be circular.

This test breaks the loop: meteorite amino-acid inventories (Murchison,
Murray, Orgueil, Ryugu, GRA 95229, Bennu/OSIRIS-REx) are pre-biological
and causally independent of any biological reconstruction. If meteorite
abundance alone predicts LUCA frequency, the correlation cannot be an
artifact of LUCA's reconstruction method.

Two analyses:

(A) Non-parametric.  Spearman rho between mean meteorite log-abundance and
    LUCA frequency across proteinogenic AAs detected in meteorites.

(B) Predictive.  Ridge regression trained only on meteorite-detected AAs,
    using meteorite log-abundance + HKF Gibbs-energy (both independent of
    LUCA). Leave-one-out CV; then predict LUCA frequency for the AAs
    *not detected* in meteorites and compare to the observed LUCA value.

Outputs JSON to analysis_outputs/anticircularity_results.json and a PNG
scatter to figures/fig_anticircularity.png.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import LeaveOneOut
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
OUT_JSON = ROOT / "analysis_outputs" / "anticircularity_results.json"
OUT_FIG = ROOT / "figures" / "fig_anticircularity.png"

RNG_SEED = 20260421


def load_meteorite_abundance() -> pd.DataFrame:
    """Aggregate meteorite inventory: mean log10(ppb) per amino acid
    across all reporting meteorites. AAs absent from all meteorites are
    left out (caller decides how to handle them)."""
    df = pd.read_csv(DATA / "meteorite_aminoacids.csv")
    df = df[df["proteinogenic"].str.strip().str.lower() == "yes"]
    df["log_ppb"] = np.log10(df["abundance_ppb"].astype(float))
    agg = (
        df.groupby("aminoacid_code")
        .agg(
            log_ppb_mean=("log_ppb", "mean"),
            n_meteorites=("meteorite", "nunique"),
        )
        .reset_index()
        .rename(columns={"aminoacid_code": "AA"})
    )
    return agg


def load_luca_frequencies() -> pd.DataFrame:
    df = pd.read_csv(DATA / "luca_aminoacid_frequencies.csv")
    return df.rename(columns={"aminoacid": "AA"})[["AA", "frequency"]]


def load_hkf() -> pd.DataFrame:
    df = pd.read_csv(DATA / "hkf_parameters_complete.csv")
    return df[["AA", "dGf"]]


def spearman_ci(x, y, n_boot=10_000, seed=RNG_SEED):
    rho = stats.spearmanr(x, y).statistic
    rng = np.random.default_rng(seed)
    n = len(x)
    x_arr, y_arr = np.asarray(x), np.asarray(y)
    boots = np.empty(n_boot)
    for i in range(n_boot):
        idx = rng.integers(0, n, n)
        boots[i] = stats.spearmanr(x_arr[idx], y_arr[idx]).statistic
    lo, hi = np.nanpercentile(boots, [2.5, 97.5])
    return rho, (lo, hi)


def permutation_p(x, y, n_perm=10_000, seed=RNG_SEED):
    rho = stats.spearmanr(x, y).statistic
    rng = np.random.default_rng(seed + 1)
    y_arr = np.asarray(y).copy()
    null = np.empty(n_perm)
    for i in range(n_perm):
        rng.shuffle(y_arr)
        null[i] = stats.spearmanr(x, y_arr).statistic
    p = (np.abs(null) >= abs(rho)).mean()
    return rho, p


def main():
    meteorite = load_meteorite_abundance()
    luca = load_luca_frequencies()
    hkf = load_hkf()

    merged = meteorite.merge(luca, on="AA").merge(hkf, on="AA")
    merged = merged.sort_values("frequency", ascending=False).reset_index(drop=True)

    detected = merged["AA"].tolist()
    undetected = sorted(set(luca["AA"]) - set(detected))

    # (A) non-parametric
    rho_A, ci_A = spearman_ci(merged["log_ppb_mean"], merged["frequency"])
    _, p_A = permutation_p(merged["log_ppb_mean"], merged["frequency"])

    # Also report vs HKF dGf alone (sanity: independent physical-chem channel)
    rho_hkf, ci_hkf = spearman_ci(merged["dGf"], merged["frequency"])

    # (B) predictive ridge: meteorite log-ppb + HKF dGf  ->  LUCA frequency
    X = merged[["log_ppb_mean", "dGf"]].values
    y = merged["frequency"].values

    scaler = StandardScaler().fit(X)
    Xs = scaler.transform(X)

    loo = LeaveOneOut()
    preds = np.empty_like(y)
    for tr, te in loo.split(Xs):
        model = RidgeCV(alphas=np.logspace(-3, 3, 13)).fit(Xs[tr], y[tr])
        preds[te] = model.predict(Xs[te])

    loo_rho = stats.spearmanr(preds, y).statistic
    ss_res = np.sum((y - preds) ** 2)
    ss_tot = np.sum((y - y.mean()) ** 2)
    loo_r2 = 1 - ss_res / ss_tot

    # Fit on all detected, extrapolate to undetected
    full = RidgeCV(alphas=np.logspace(-3, 3, 13)).fit(Xs, y)
    hkf_full = pd.read_csv(DATA / "hkf_parameters_complete.csv")[["AA", "dGf"]]
    luca_freq_map = dict(zip(luca["AA"], luca["frequency"]))

    extrapolations = []
    for aa in undetected:
        dGf = hkf_full.loc[hkf_full["AA"] == aa, "dGf"].values[0]
        # Floor log_ppb at 0 (= 1 ppb detection limit, conservative)
        feat = scaler.transform([[0.0, dGf]])
        pred = float(full.predict(feat)[0])
        extrapolations.append({
            "AA": aa,
            "luca_frequency_observed": luca_freq_map[aa],
            "luca_frequency_predicted": pred,
            "residual": luca_freq_map[aa] - pred,
        })

    extr_obs = np.array([e["luca_frequency_observed"] for e in extrapolations])
    extr_pred = np.array([e["luca_frequency_predicted"] for e in extrapolations])
    extr_rho = stats.spearmanr(extr_pred, extr_obs).statistic if len(extrapolations) >= 3 else None

    results = {
        "title": "Anti-circularity test: meteorite -> LUCA",
        "n_meteorite_detected": len(detected),
        "detected_AAs": detected,
        "undetected_AAs": undetected,
        "analysis_A_nonparametric": {
            "x": "meteorite mean log10(ppb)",
            "y": "LUCA frequency",
            "spearman_rho": float(rho_A),
            "bootstrap_95CI": [float(ci_A[0]), float(ci_A[1])],
            "permutation_p": float(p_A),
            "n": len(merged),
        },
        "sanity_hkf_only": {
            "x": "HKF dGf",
            "y": "LUCA frequency (on meteorite-detected subset)",
            "spearman_rho": float(rho_hkf),
            "bootstrap_95CI": [float(ci_hkf[0]), float(ci_hkf[1])],
            "n": len(merged),
        },
        "analysis_B_ridge_LOO": {
            "features": ["meteorite log_ppb", "HKF dGf"],
            "n_train": len(y),
            "spearman_rho": float(loo_rho),
            "r2": float(loo_r2),
        },
        "extrapolation_to_undetected": {
            "n": len(extrapolations),
            "predictions": extrapolations,
            "spearman_rho_pred_vs_obs": (
                float(extr_rho) if extr_rho is not None else None
            ),
        },
        "interpretation": (
            "Meteorite inventories are pre-biological and causally disjoint "
            "from any LUCA reconstruction. A strong rho here falsifies the "
            "hypothesis that the thermodynamic/LUCA correlation is an "
            "artifact of the Weiss et al. (2016) gene-selection procedure."
        ),
        "seed": RNG_SEED,
    }

    OUT_JSON.parent.mkdir(exist_ok=True, parents=True)
    OUT_JSON.write_text(json.dumps(results, indent=2))

    # Figure
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.5))
    ax1.scatter(merged["log_ppb_mean"], merged["frequency"] * 100, s=70, c="tab:blue", edgecolors="k")
    for _, r in merged.iterrows():
        ax1.annotate(r["AA"], (r["log_ppb_mean"], r["frequency"] * 100),
                     xytext=(4, 4), textcoords="offset points", fontsize=9)
    ax1.set_xlabel("Meteorite mean log10(abundance / ppb)")
    ax1.set_ylabel("LUCA residue frequency (%)")
    ax1.set_title(f"(A) Meteorite → LUCA\nSpearman $\\rho$ = {rho_A:.3f}, p = {p_A:.1e} (N={len(merged)})")
    ax1.grid(alpha=0.3)

    ax2.scatter(preds * 100, y * 100, s=70, c="tab:orange", edgecolors="k", label="detected (LOO)")
    if len(extrapolations) > 0:
        ax2.scatter(extr_pred * 100, extr_obs * 100, s=70, c="tab:green",
                    marker="^", edgecolors="k", label="undetected (extrap.)")
        for e in extrapolations:
            ax2.annotate(e["AA"], (e["luca_frequency_predicted"] * 100,
                                   e["luca_frequency_observed"] * 100),
                         xytext=(4, 4), textcoords="offset points", fontsize=9, color="tab:green")
    for i, aa in enumerate(detected):
        ax2.annotate(aa, (preds[i] * 100, y[i] * 100),
                     xytext=(4, 4), textcoords="offset points", fontsize=9, color="tab:orange")
    lims = [0, max(y.max(), preds.max(), extr_pred.max() if len(extrapolations) else 0) * 100 * 1.1]
    ax2.plot(lims, lims, "k--", alpha=0.4, label="y = x")
    ax2.set_xlabel("Predicted LUCA frequency (%)")
    ax2.set_ylabel("Observed LUCA frequency (%)")
    ax2.set_title(f"(B) Ridge(meteorite + HKF) → LUCA\nLOO $\\rho$ = {loo_rho:.3f}, $R^2$ = {loo_r2:.3f}")
    ax2.legend(loc="upper left", fontsize=9)
    ax2.grid(alpha=0.3)

    plt.tight_layout()
    OUT_FIG.parent.mkdir(exist_ok=True, parents=True)
    plt.savefig(OUT_FIG, dpi=200)
    plt.savefig(OUT_FIG.with_suffix(".pdf"))

    print(f"Detected: {len(detected)} AAs, undetected: {len(undetected)} AAs")
    print(f"(A) meteorite log_ppb vs LUCA freq:  rho = {rho_A:+.3f}  "
          f"95%CI [{ci_A[0]:+.3f}, {ci_A[1]:+.3f}]  perm p = {p_A:.1e}")
    print(f"(B) Ridge LOO:  rho = {loo_rho:+.3f}  R^2 = {loo_r2:+.3f}")
    if extr_rho is not None:
        print(f"    Extrapolation to undetected:  rho(pred, obs) = {extr_rho:+.3f}")
    print(f"Results -> {OUT_JSON}")
    print(f"Figure  -> {OUT_FIG}")


if __name__ == "__main__":
    main()

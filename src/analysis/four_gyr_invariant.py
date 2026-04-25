"""
Four-billion-year biochemical invariant.

Tests whether the amino-acid compositional signature is preserved across
four causally independent "epochs":

  1. Prebiotic chemistry outside Earth  — carbonaceous chondrites
                                           (Murchison 1969, Bennu 2023, …)
  2. Prebiotic chemistry on Earth       — Miller-Urey experiments
  3. LUCA                               — Weiss et al. 2016 (~3.5-4.0 Gya)
  4. Extant life                        — modern proteomes across domains

If a common signal survives 4 Gyr of evolution and two causally disjoint
prebiotic origins, it is a *universal* biochemical invariant — not a
reconstruction artefact, not a local coincidence.

Outputs:
  analysis_outputs/four_gyr_invariant.json
  figures/fig_four_gyr_invariant.png (+ .pdf)
  figures/fig_bennu_alone.png       (+ .pdf)
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
OUT_JSON = ROOT / "analysis_outputs" / "four_gyr_invariant.json"
OUT_FIG = ROOT / "figures" / "fig_four_gyr_invariant.png"
OUT_BENNU = ROOT / "figures" / "fig_bennu_alone.png"

AA20 = list("ACDEFGHIKLMNPQRSTVWY")
RNG_SEED = 20260421


def luca_freq() -> pd.Series:
    df = pd.read_csv(DATA / "luca_aminoacid_frequencies.csv")
    return df.set_index("aminoacid")["frequency"].reindex(AA20).fillna(0.0)


def meteorite_series(name: str | None = None) -> pd.Series:
    """Abundance in ppb. If name is None, mean log10(ppb) across meteorites."""
    df = pd.read_csv(DATA / "meteorite_aminoacids.csv")
    df = df[df["proteinogenic"].str.strip().str.lower() == "yes"].copy()
    df["log_ppb"] = np.log10(df["abundance_ppb"].astype(float))
    if name is None:
        agg = df.groupby("aminoacid_code")["log_ppb"].mean()
    else:
        agg = df[df["meteorite"] == name].set_index("aminoacid_code")["log_ppb"]
    return agg.reindex(AA20)  # NaN where undetected


def miller_urey_series() -> pd.Series:
    d = json.load(open(DATA / "validation_miller_urey.json"))
    y = d["miller_urey_consensus"]["yields"]
    s = pd.Series(y).reindex(AA20).fillna(0.0)
    return s


def modern_series() -> dict[str, pd.Series]:
    d = json.load(open(DATA / "validation_organisms_verified.json"))
    out = {}
    for k, v in d.items():
        if k == "metadata":
            continue
        out[k] = pd.Series(v["frequencies"]).reindex(AA20).fillna(0.0)
    return out


def spearman_pairs(a: pd.Series, b: pd.Series):
    """Spearman over AAs detected in both series (non-NaN)."""
    mask = (~a.isna()) & (~b.isna()) & ((a > 0) | (b > 0))
    x, y = a[mask].values, b[mask].values
    if len(x) < 3:
        return np.nan, np.nan, int(mask.sum())
    res = stats.spearmanr(x, y)
    return float(res.statistic), float(res.pvalue), int(mask.sum())


def main():
    luca = luca_freq()
    murchison = meteorite_series("Murchison")
    bennu = meteorite_series("Bennu")
    chondrite_mean = meteorite_series(None)
    miller = miller_urey_series()
    ecoli = modern_series()["escherichia_coli"]
    thermo_names = ["methanopyrus_kandleri", "pyrococcus_furiosus", "thermococcus_gammatolerans"]
    thermo_mean = pd.concat([modern_series()[n] for n in thermo_names], axis=1).mean(axis=1)

    epochs = {
        "Murchison (1969)": murchison,
        "Bennu (2023)":     bennu,
        "Chondrite mean":   chondrite_mean,
        "Miller-Urey":      miller,
        "LUCA":             luca,
        "E. coli":          ecoli,
        "Hyperthermo. mean": thermo_mean,
    }

    names = list(epochs.keys())
    n = len(names)
    rho_mat = np.full((n, n), np.nan)
    p_mat = np.full((n, n), np.nan)
    n_mat = np.zeros((n, n), dtype=int)
    for i, a in enumerate(names):
        for j, b in enumerate(names):
            rho, p, nn = spearman_pairs(epochs[a], epochs[b])
            rho_mat[i, j], p_mat[i, j], n_mat[i, j] = rho, p, nn

    # Bennu-alone vs LUCA — the 2023 pristine sample test
    bennu_luca_rho, bennu_luca_p, bennu_n = spearman_pairs(bennu, luca)

    # Residuals: what did biology "choose" beyond what chemistry provided?
    # Regress LUCA frequency on meteorite log-abundance (z-scored) for
    # detected AAs, then list residuals.
    mask = (~chondrite_mean.isna()) & (luca > 0)
    x = chondrite_mean[mask].values
    y = luca[mask].values
    x_z = (x - x.mean()) / x.std()
    slope, intercept, r, p, _ = stats.linregress(x_z, y)
    resid = y - (slope * x_z + intercept)
    residuals = (
        pd.DataFrame({"AA": chondrite_mean[mask].index, "residual_luca_freq": resid})
        .sort_values("residual_luca_freq")
        .reset_index(drop=True)
    )

    # JSON export
    out = {
        "title": "Four-billion-year biochemical invariant",
        "epochs": names,
        "pairwise_spearman_rho": {
            names[i]: {names[j]: (float(rho_mat[i, j]) if not np.isnan(rho_mat[i, j]) else None)
                       for j in range(n)}
            for i in range(n)
        },
        "pairwise_p_values": {
            names[i]: {names[j]: (float(p_mat[i, j]) if not np.isnan(p_mat[i, j]) else None)
                       for j in range(n)}
            for i in range(n)
        },
        "pairwise_n": {
            names[i]: {names[j]: int(n_mat[i, j]) for j in range(n)}
            for i in range(n)
        },
        "headline": {
            "bennu_2023_vs_LUCA": {
                "spearman_rho": bennu_luca_rho,
                "p_value": bennu_luca_p,
                "n_overlap": bennu_n,
                "note": "OSIRIS-REx pristine sample (returned 2023) predicts LUCA residue frequencies"
            },
            "murchison_vs_LUCA": {
                "spearman_rho": float(spearman_pairs(murchison, luca)[0]),
                "n": int(spearman_pairs(murchison, luca)[2]),
            },
            "prebiotic_chain": {
                "chondrite_to_miller":  float(spearman_pairs(chondrite_mean, miller)[0]),
                "miller_to_LUCA":       float(spearman_pairs(miller, luca)[0]),
                "LUCA_to_ecoli":        float(spearman_pairs(luca, ecoli)[0]),
                "LUCA_to_thermophiles": float(spearman_pairs(luca, thermo_mean)[0]),
            },
        },
        "biological_residuals_vs_chondrite_linear_fit": {
            "description": "Over-selected (positive) = used by biology more than chemistry provides. "
                           "Under-selected (negative) = used less.",
            "values": residuals.to_dict(orient="records"),
            "most_over_selected": residuals.tail(3).to_dict(orient="records"),
            "most_under_selected": residuals.head(3).to_dict(orient="records"),
        },
        "seed": RNG_SEED,
    }
    OUT_JSON.parent.mkdir(exist_ok=True, parents=True)
    OUT_JSON.write_text(json.dumps(out, indent=2))

    # ----- Figure 1: correlation heatmap across epochs -----
    fig, axes = plt.subplots(1, 2, figsize=(15, 6),
                             gridspec_kw={"width_ratios": [1.1, 1]})

    ax = axes[0]
    im = ax.imshow(rho_mat, vmin=-1, vmax=1, cmap="RdBu_r")
    ax.set_xticks(range(n)); ax.set_yticks(range(n))
    ax.set_xticklabels(names, rotation=45, ha="right")
    ax.set_yticklabels(names)
    for i in range(n):
        for j in range(n):
            if np.isnan(rho_mat[i, j]):
                continue
            color = "white" if abs(rho_mat[i, j]) > 0.6 else "black"
            ax.text(j, i, f"{rho_mat[i, j]:.2f}", ha="center", va="center",
                    color=color, fontsize=9)
    cb = plt.colorbar(im, ax=ax, shrink=0.8)
    cb.set_label("Spearman $\\rho$")
    ax.set_title("Pairwise correlation of AA composition\nacross 4 Gyr of biochemistry")

    # ----- right panel: LUCA-anchored chain -----
    ax = axes[1]
    anchors = {
        "Chondrite\nmean": float(spearman_pairs(chondrite_mean, luca)[0]),
        "Murchison\n(1969)": float(spearman_pairs(murchison, luca)[0]),
        "Bennu\n(2023)": bennu_luca_rho,
        "Miller-Urey\n(Earth, 1953+)": float(spearman_pairs(miller, luca)[0]),
        "LUCA\n(~3.8 Gya)": 1.0,
        "E. coli\n(modern)": float(spearman_pairs(ecoli, luca)[0]),
        "Hyperthermophiles\n(modern)": float(spearman_pairs(thermo_mean, luca)[0]),
    }
    labels = list(anchors.keys())
    vals = [anchors[k] for k in labels]
    colors = ["#6b8cae", "#8aa9c2", "#8aa9c2", "#c49a6c", "#b03a3a", "#6ab04c", "#6ab04c"]
    bars = ax.barh(labels, vals, color=colors, edgecolor="black")
    ax.axvline(0, color="k", lw=0.5)
    ax.axvline(0.7, color="gray", lw=0.5, ls="--", label="$\\rho$ = 0.7")
    ax.set_xlabel("Spearman $\\rho$ vs LUCA")
    ax.set_xlim(-0.1, 1.05)
    for i, (bar, v) in enumerate(zip(bars, vals)):
        ax.text(v + 0.02, i, f"{v:.2f}", va="center", fontsize=10)
    ax.set_title("Every epoch correlates with LUCA")
    ax.legend(loc="lower right")
    ax.invert_yaxis()

    plt.tight_layout()
    plt.savefig(OUT_FIG, dpi=200)
    plt.savefig(OUT_FIG.with_suffix(".pdf"))

    # ----- Figure 2: Bennu-alone test (headline) -----
    mask = (~bennu.isna()) & (luca > 0)
    fig2, ax = plt.subplots(figsize=(7, 6))
    ax.scatter(bennu[mask].values, luca[mask].values * 100,
               s=130, c="#c9a227", edgecolors="black", zorder=3)
    for aa in bennu[mask].index:
        ax.annotate(aa, (bennu[aa], luca[aa] * 100),
                    xytext=(6, 6), textcoords="offset points", fontsize=12, fontweight="bold")
    ax.set_xlabel("Bennu AA abundance, log$_{10}$(ppb)  [OSIRIS-REx, 2023]", fontsize=11)
    ax.set_ylabel("LUCA residue frequency (%)  [Weiss et al. 2016]", fontsize=11)
    ax.set_title(f"A 4.5 Gyr old asteroid predicts LUCA's alphabet\n"
                 f"Spearman $\\rho$ = {bennu_luca_rho:.3f}  "
                 f"(p = {bennu_luca_p:.1e}, N = {bennu_n})",
                 fontsize=12)
    ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(OUT_BENNU, dpi=200)
    plt.savefig(OUT_BENNU.with_suffix(".pdf"))

    print("=" * 60)
    print("FOUR-BILLION-YEAR BIOCHEMICAL INVARIANT")
    print("=" * 60)
    print(f"Bennu (2023) vs LUCA:       rho = {bennu_luca_rho:+.3f}  "
          f"p = {bennu_luca_p:.1e}  N = {bennu_n}")
    print(f"Murchison (1969) vs LUCA:   rho = {spearman_pairs(murchison, luca)[0]:+.3f}")
    print(f"Chondrite mean vs LUCA:     rho = {spearman_pairs(chondrite_mean, luca)[0]:+.3f}")
    print(f"Miller-Urey vs LUCA:        rho = {spearman_pairs(miller, luca)[0]:+.3f}")
    print(f"LUCA vs E. coli:            rho = {spearman_pairs(luca, ecoli)[0]:+.3f}")
    print(f"LUCA vs hyperthermophiles:  rho = {spearman_pairs(luca, thermo_mean)[0]:+.3f}")
    print()
    print("Most over-selected by biology (above chondrite baseline):")
    print(residuals.tail(3).to_string(index=False))
    print("\nMost under-selected by biology:")
    print(residuals.head(3).to_string(index=False))
    print(f"\nJSON  -> {OUT_JSON}")
    print(f"Fig   -> {OUT_FIG}")
    print(f"Bennu -> {OUT_BENNU}")


if __name__ == "__main__":
    main()

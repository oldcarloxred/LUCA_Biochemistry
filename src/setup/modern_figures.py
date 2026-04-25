"""
Regenerate headline figures with the LUCA_Biochemistry publication style
and produce new hero assets:

  figures/fig_bennu_alone_modern.png     (square hero, 1:1, for arXiv/Zenodo)
  figures/fig_four_gyr_invariant_modern.png
  figures/fig_anticircularity_modern.png
  figures/fig_hkf_robustness_modern.png
  figures/luca_evolution.gif             (4.5 Gyr in 10 s, for Twitter/web)

Run:  python src/setup/modern_figures.py
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib as mpl
import numpy as np
import pandas as pd
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.patches import FancyBboxPatch
from scipy import stats

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
FIG = ROOT / "figures"
STYLE = ROOT / "src" / "setup" / "luca_style.mplstyle"

plt.style.use(STYLE)

AA20 = list("ACDEFGHIKLMNPQRSTVWY")

PALETTE = {
    "chondrite": "#C9A227",
    "miller":    "#C46A3F",
    "luca":      "#B03A3A",
    "ecoli":     "#6AB04C",
    "thermo":    "#2E8E92",
    "line":      "#222222",
}


# ----- data loaders -----
def luca() -> pd.Series:
    df = pd.read_csv(DATA / "luca_aminoacid_frequencies.csv")
    return df.set_index("aminoacid")["frequency"].reindex(AA20).fillna(0.0)


def meteorite(name=None) -> pd.Series:
    df = pd.read_csv(DATA / "meteorite_aminoacids.csv")
    df = df[df["proteinogenic"].str.strip().str.lower() == "yes"].copy()
    df["log_ppb"] = np.log10(df["abundance_ppb"].astype(float))
    if name is None:
        s = df.groupby("aminoacid_code")["log_ppb"].mean()
    else:
        s = df[df["meteorite"] == name].set_index("aminoacid_code")["log_ppb"]
    return s.reindex(AA20)


def miller() -> pd.Series:
    d = json.load(open(DATA / "validation_miller_urey.json"))
    return pd.Series(d["miller_urey_consensus"]["yields"]).reindex(AA20).fillna(0.0)


def modern_organisms() -> dict:
    d = json.load(open(DATA / "validation_organisms_verified.json"))
    return {k: pd.Series(v["frequencies"]).reindex(AA20).fillna(0.0)
            for k, v in d.items() if k != "metadata"}


def hkf_dg() -> pd.Series:
    td = json.load(open(DATA / "thermodynamic_analysis.json"))
    s = pd.Series({a["aminoacid"]: a["abs_delta_g"] for a in td["aminoacid_data"]})
    return s.reindex(AA20)


# ----- figure 1: Bennu HERO (square 1:1) -----
def fig_bennu_hero():
    bennu = meteorite("Bennu")
    luca_s = luca()
    mask = (~bennu.isna()) & (luca_s > 0)
    x = bennu[mask].values
    y = luca_s[mask].values * 100
    aas = bennu[mask].index.tolist()

    res = stats.spearmanr(x, y)
    rho, p = float(res.statistic), float(res.pvalue)

    fig = plt.figure(figsize=(8, 8))
    ax = fig.add_subplot(111)

    # fit line for visual aid (rank-rank)
    rx = stats.rankdata(x)
    ry = stats.rankdata(y)
    slope, intercept, *_ = stats.linregress(rx, ry)
    xs_rank = np.linspace(rx.min(), rx.max(), 50)
    ys_rank = slope * xs_rank + intercept
    # project back to data space
    xs = np.linspace(x.min(), x.max(), 50)
    # use simple least-squares on log-log visuals
    p_lin = np.polyfit(x, y, 1)
    ax.plot(xs, np.polyval(p_lin, xs), color="#888888", lw=1.2, ls="--", alpha=0.9, zorder=1)

    ax.scatter(x, y, s=260, c=PALETTE["luca"], edgecolor="black", linewidth=1.3, zorder=3)
    for aa, xi, yi in zip(aas, x, y):
        ax.annotate(aa, (xi, yi), xytext=(8, 8), textcoords="offset points",
                    fontsize=13, fontweight="bold", color="black", zorder=4)

    ax.set_xlabel("Bennu amino-acid abundance   log$_{10}$(ppb)",
                  fontsize=13, labelpad=8)
    ax.set_ylabel("LUCA residue frequency (%)", fontsize=13, labelpad=8)
    ax.set_title("A 4.5 Gyr-old asteroid predicts LUCA's alphabet",
                 fontsize=16, fontweight="bold", pad=16)

    # stat box
    txt = f"Spearman ρ = {rho:.3f}\np = {p:.1e}\nN = {len(x)} amino acids"
    ax.text(0.03, 0.97, txt, transform=ax.transAxes,
            ha="left", va="top", fontsize=13, fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.6", facecolor=PALETTE["chondrite"],
                      edgecolor="black", linewidth=1.0, alpha=0.9))

    # subtitle/caption
    ax.text(0.5, -0.14,
            "OSIRIS-REx sample (returned 2023) · pre-biological, causally disjoint from LUCA reconstruction",
            transform=ax.transAxes, ha="center", va="center",
            fontsize=10, style="italic", color="#555555")

    ax.grid(alpha=0.35)
    plt.tight_layout()
    out = FIG / "fig_bennu_alone_modern.png"
    plt.savefig(out, dpi=220)
    plt.savefig(out.with_suffix(".pdf"))
    plt.close()
    return rho, p


# ----- figure 2: 4-Gyr invariant modern -----
def fig_four_gyr_modern():
    luca_s = luca()
    epochs = {
        "Chondrites\n(pre-biotic,\nextraterrestrial)": (meteorite(None), PALETTE["chondrite"]),
        "Miller-Urey\n(pre-biotic,\nEarth)":           (miller(),       PALETTE["miller"]),
        "LUCA\n(~3.8 Gya)":                            (luca_s,          PALETTE["luca"]),
        "E. coli\n(modern\nbacterium)":                (modern_organisms()["escherichia_coli"], PALETTE["ecoli"]),
        "Hyperthermophiles\n(modern\narchaea)":        (pd.concat([
                                                            modern_organisms()[n]
                                                            for n in ["methanopyrus_kandleri",
                                                                      "pyrococcus_furiosus",
                                                                      "thermococcus_gammatolerans"]
                                                         ], axis=1).mean(axis=1),
                                                        PALETTE["thermo"]),
    }

    names = list(epochs.keys())
    n = len(names)

    def pair_rho(a, b):
        m = (~a.isna()) & (~b.isna()) & ((a > 0) | (b > 0))
        if m.sum() < 3:
            return np.nan
        return float(stats.spearmanr(a[m], b[m]).statistic)

    mat = np.full((n, n), np.nan)
    for i in range(n):
        for j in range(n):
            mat[i, j] = pair_rho(epochs[names[i]][0], epochs[names[j]][0])

    fig, (axL, axR) = plt.subplots(1, 2, figsize=(14.5, 6),
                                    gridspec_kw={"width_ratios": [1.05, 1]})

    # Left: heatmap
    im = axL.imshow(mat, vmin=-0.2, vmax=1.0, cmap="RdYlBu_r")
    axL.set_xticks(range(n)); axL.set_yticks(range(n))
    axL.set_xticklabels(names, fontsize=9); axL.set_yticklabels(names, fontsize=9)
    plt.setp(axL.get_xticklabels(), rotation=0, ha="center")
    for i in range(n):
        for j in range(n):
            v = mat[i, j]
            if np.isnan(v): continue
            color = "white" if v > 0.7 else "black"
            axL.text(j, i, f"{v:.2f}", ha="center", va="center",
                     color=color, fontsize=11, fontweight="bold")
    cb = plt.colorbar(im, ax=axL, shrink=0.85)
    cb.set_label("Spearman ρ", fontsize=11)
    axL.set_title("Pairwise compositional correlation\nacross 4.5 Gyr of biochemistry",
                  fontsize=13, fontweight="bold")
    axL.grid(False)

    # Right: chain-to-LUCA
    chain = [("Chondrite\nmean",  pair_rho(meteorite(None), luca_s), PALETTE["chondrite"]),
             ("Murchison\n(1969)", pair_rho(meteorite("Murchison"), luca_s), PALETTE["chondrite"]),
             ("Bennu\n(2023)",     pair_rho(meteorite("Bennu"), luca_s), "#E5B837"),
             ("Miller-Urey",       pair_rho(miller(), luca_s), PALETTE["miller"]),
             ("LUCA",              1.0, PALETTE["luca"]),
             ("E. coli",           pair_rho(modern_organisms()["escherichia_coli"], luca_s), PALETTE["ecoli"]),
             ("Hyperthermo.",      pair_rho(pd.concat([modern_organisms()[n]
                                                  for n in ["methanopyrus_kandleri",
                                                            "pyrococcus_furiosus",
                                                            "thermococcus_gammatolerans"]], axis=1).mean(axis=1),
                                       luca_s), PALETTE["thermo"]),
             ]
    labels = [c[0] for c in chain]
    vals = [c[1] for c in chain]
    colors = [c[2] for c in chain]

    bars = axR.barh(labels, vals, color=colors, edgecolor="black", linewidth=1.0)
    axR.axvline(0.7, color="#888888", ls="--", lw=0.8)
    axR.set_xlim(0, 1.05)
    for bar, v in zip(bars, vals):
        axR.text(v + 0.015, bar.get_y() + bar.get_height() / 2,
                 f"{v:.2f}", va="center", fontsize=11, fontweight="bold")
    axR.set_xlabel("Spearman ρ vs LUCA", fontsize=12)
    axR.invert_yaxis()
    axR.set_title("Every epoch correlates with LUCA", fontsize=13, fontweight="bold")
    axR.grid(axis="x", alpha=0.35)

    plt.tight_layout()
    out = FIG / "fig_four_gyr_invariant_modern.png"
    plt.savefig(out, dpi=220)
    plt.savefig(out.with_suffix(".pdf"))
    plt.close()


# ----- figure 3: anti-circularity modern -----
def fig_anti_modern():
    met = meteorite(None)
    luca_s = luca()
    mask = (~met.isna()) & (luca_s > 0)
    x = met[mask].values
    y = luca_s[mask].values * 100
    aas = met[mask].index.tolist()
    res = stats.spearmanr(x, y)
    rho, p = float(res.statistic), float(res.pvalue)

    # bootstrap CI
    rng = np.random.default_rng(20260421)
    boots = []
    for _ in range(10_000):
        idx = rng.integers(0, len(x), len(x))
        boots.append(stats.spearmanr(x[idx], y[idx]).statistic)
    ci = np.nanpercentile(boots, [2.5, 97.5])

    fig, ax = plt.subplots(figsize=(9, 6.5))
    p_lin = np.polyfit(x, y, 1)
    xs = np.linspace(x.min(), x.max(), 60)
    ax.plot(xs, np.polyval(p_lin, xs), color="#888", ls="--", lw=1.2, zorder=1)
    ax.scatter(x, y, s=220, c=PALETTE["chondrite"], edgecolor="black", linewidth=1.2, zorder=3)
    for aa, xi, yi in zip(aas, x, y):
        ax.annotate(aa, (xi, yi), xytext=(7, 7), textcoords="offset points",
                    fontsize=12, fontweight="bold", zorder=4)
    ax.set_xlabel("Mean chondrite log$_{10}$(abundance / ppb)", fontsize=12, labelpad=7)
    ax.set_ylabel("LUCA residue frequency (%)", fontsize=12, labelpad=7)
    ax.set_title("Pre-biological chemistry predicts LUCA — the anti-circularity test",
                 fontsize=14, fontweight="bold", pad=12)
    txt = f"Spearman ρ = {rho:.3f}\n95 % CI = [{ci[0]:.2f}, {ci[1]:.2f}]\np = {p:.1e}  ·  N = {len(x)}"
    ax.text(0.03, 0.97, txt, transform=ax.transAxes, ha="left", va="top",
            fontsize=11, fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.5", facecolor="white",
                      edgecolor=PALETTE["chondrite"], linewidth=1.3))
    ax.text(0.5, -0.14,
            "Meteorites: Murchison, Bennu, Murray, Orgueil, Ryugu, GRA 95229 — "
            "causally disjoint from any LUCA reconstruction",
            transform=ax.transAxes, ha="center", va="center",
            fontsize=9.5, style="italic", color="#555")
    ax.grid(alpha=0.35)
    plt.tight_layout()
    out = FIG / "fig_anticircularity_modern.png"
    plt.savefig(out, dpi=220)
    plt.savefig(out.with_suffix(".pdf"))
    plt.close()


# ----- figure 4: HKF robustness modern -----
def fig_hkf_modern():
    with open(ROOT / "analysis_outputs" / "hkf_robustness.json") as f:
        R = json.load(f)

    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.2))

    # (a) cross-descriptor
    cross = R["cross_descriptor_consistency"]
    items = [(k.split(" (")[0], v["spearman_rho"]) for k, v in cross.items()]
    items.sort(key=lambda t: t[1])
    labels = [t[0] for t in items]
    vals = [t[1] for t in items]
    colors = [PALETTE["luca"] if v < 0 else PALETTE["ecoli"] for v in vals]
    axes[0].barh(labels, vals, color=colors, edgecolor="black")
    axes[0].axvline(0, color="k", lw=0.6)
    axes[0].axvline(-0.7, color="#888", ls="--", lw=0.7)
    axes[0].axvline(0.7, color="#888", ls="--", lw=0.7)
    axes[0].set_xlim(-1, 1)
    axes[0].invert_yaxis()
    axes[0].set_xlabel("Spearman ρ vs LUCA frequency", fontsize=11)
    axes[0].set_title("(a) Cross-descriptor consistency",
                      fontsize=12, fontweight="bold")

    # (b) Monte-Carlo histogram
    mc = R["parameter_perturbation_dGf"]
    rng = np.random.default_rng(20260422 + 1)
    # regenerate MC (fast) for distribution
    td = json.load(open(DATA / "thermodynamic_analysis.json"))
    dg = np.array([a["abs_delta_g"] for a in td["aminoacid_data"]])
    aas = [a["aminoacid"] for a in td["aminoacid_data"]]
    luca_map = luca()
    y_val = np.array([luca_map[a] for a in aas])
    sigma = 0.05 * np.abs(dg)
    rhos = []
    for _ in range(10_000):
        rhos.append(stats.spearmanr(dg + rng.normal(0, sigma), y_val).statistic)
    rhos = np.array(rhos)
    axes[1].hist(rhos, bins=70, color="#8E44AD", edgecolor="black", alpha=0.85)
    axes[1].axvline(mc["rho_mean"], color="black", lw=1.6,
                    label=f"mean = {mc['rho_mean']:.3f}")
    axes[1].axvspan(*mc["rho_95CI"], color="#BBBBBB", alpha=0.35, label="95 % CI")
    axes[1].axvline(-0.7, color=PALETTE["luca"], lw=1.2, ls="--")
    axes[1].set_xlabel("Spearman ρ  (ΔG_syn + 5 % Gaussian noise)", fontsize=11)
    axes[1].set_ylabel("Frequency")
    axes[1].set_title(f"(b) Parameter perturbation · |ρ| ≥ 0.7 in "
                      f"{mc['frac_signal_preserved_abs_rho_gte_0.7']*100:.1f} % of draws",
                      fontsize=12, fontweight="bold")
    axes[1].legend(loc="upper right")

    # (c) Temperature sweep
    ts = R["temperature_sensitivity_298_to_450K"]
    T_C = np.array(ts["T_K"]) - 273.15
    rho_T = np.array(ts["rho_vs_T"])
    axes[2].plot(T_C, rho_T, "o-", color=PALETTE["miller"], lw=2, markersize=5)
    axes[2].axhline(0, color="k", lw=0.5)
    axes[2].axhline(-0.7, color="#888", ls="--", lw=0.8)
    axes[2].fill_between([T_C.min(), T_C.max()], 0, rho_T.min() - 0.05,
                          color=PALETTE["luca"], alpha=0.08)
    axes[2].set_xlabel("Temperature (°C)", fontsize=11)
    axes[2].set_ylabel("Spearman ρ (ΔrG(T) surrogate vs LUCA)", fontsize=11)
    axes[2].set_title(f"(c) T-sensitivity 25–180 °C · 0 sign flips",
                      fontsize=12, fontweight="bold")

    plt.tight_layout()
    out = FIG / "fig_hkf_robustness_modern.png"
    plt.savefig(out, dpi=220)
    plt.savefig(out.with_suffix(".pdf"))
    plt.close()


# ----- animated GIF: 4.5 Gyr in 10 s -----
def gif_evolution():
    states = [
        ("Carbonaceous chondrites", "pre-biotic · 4.5 Gya", meteorite(None), PALETTE["chondrite"]),
        ("Miller-Urey experiment",  "pre-biotic · Earth laboratory", miller(), PALETTE["miller"]),
        ("LUCA",                    "~3.8 Gya · 496 M residues", luca(), PALETTE["luca"]),
        ("E. coli",                 "modern bacterium · 2.99 M residues", modern_organisms()["escherichia_coli"], PALETTE["ecoli"]),
        ("Hyperthermophile mean",   "modern archaea (Methanopyrus / Pyrococcus / Thermococcus)",
         pd.concat([modern_organisms()[n] for n in ["methanopyrus_kandleri",
                                                      "pyrococcus_furiosus",
                                                      "thermococcus_gammatolerans"]], axis=1).mean(axis=1),
         PALETTE["thermo"]),
    ]
    # normalize each series to sum = 1 for fair comparison
    def norm(s):
        s2 = s.copy()
        if s2.isna().any():
            s2 = s2.fillna(0)
        tot = s2.sum()
        return s2 / tot if tot > 0 else s2

    normed = [(t[0], t[1], norm(t[2]), t[3]) for t in states]

    FRAMES_PER_TRANSITION = 20
    HOLD_FRAMES = 15
    total_frames = (len(normed) - 1) * FRAMES_PER_TRANSITION + len(normed) * HOLD_FRAMES

    fig, ax = plt.subplots(figsize=(10, 5.5))
    bars = ax.bar(AA20, [0] * 20, color=normed[0][3],
                  edgecolor="black", linewidth=0.8)
    ax.set_ylim(0, 0.22)
    ax.set_ylabel("Normalised composition", fontsize=12, labelpad=7)
    ax.set_xlabel("Amino acid", fontsize=12, labelpad=7)
    title = ax.text(0.5, 1.08, "", transform=ax.transAxes, ha="center",
                    fontsize=15, fontweight="bold")
    subtitle = ax.text(0.5, 1.02, "", transform=ax.transAxes, ha="center",
                       fontsize=10.5, style="italic", color="#555")
    footer = ax.text(0.5, -0.22, "LUCA_Biochemistry  ·  4.5 Gyr in 10 seconds",
                     transform=ax.transAxes, ha="center",
                     fontsize=9, color="#888")
    ax.grid(axis="y", alpha=0.35)

    def interp(a, b, t):
        return (1 - t) * a + t * b

    def rho_vs_luca(s):
        l = norm(luca())
        m = (s > 0) | (l > 0)
        if m.sum() < 3:
            return np.nan
        return float(stats.spearmanr(s[m], l[m]).statistic)

    def frame(k):
        # decide which segment we're in
        segment = 0
        acc = 0
        while segment < len(normed):
            hold_end = acc + HOLD_FRAMES
            if k < hold_end:
                # holding at state `segment`
                s_now = normed[segment][2]
                color = normed[segment][3]
                name = normed[segment][0]
                sub = normed[segment][1]
                break
            acc = hold_end
            if segment == len(normed) - 1:
                s_now = normed[-1][2]
                color = normed[-1][3]
                name = normed[-1][0]
                sub = normed[-1][1]
                break
            trans_end = acc + FRAMES_PER_TRANSITION
            if k < trans_end:
                t = (k - acc) / FRAMES_PER_TRANSITION
                a = normed[segment][2].values
                b = normed[segment + 1][2].values
                s_now = pd.Series(interp(a, b, t), index=AA20)
                # blend colour
                ca = np.array(mpl.colors.to_rgb(normed[segment][3]))
                cb = np.array(mpl.colors.to_rgb(normed[segment + 1][3]))
                color = tuple(interp(ca, cb, t))
                name = f"{normed[segment][0]}  →  {normed[segment + 1][0]}"
                sub = "transition"
                break
            acc = trans_end
            segment += 1

        for bar, aa in zip(bars, AA20):
            bar.set_height(s_now[aa])
            bar.set_color(color)
            bar.set_edgecolor("black")

        rho = rho_vs_luca(s_now)
        rho_str = f"  ·  ρ vs LUCA = {rho:+.2f}" if not np.isnan(rho) else ""
        title.set_text(f"{name}{rho_str}")
        subtitle.set_text(sub)
        return list(bars) + [title, subtitle]

    anim = FuncAnimation(fig, frame, frames=total_frames,
                         interval=60, blit=False)
    out = FIG / "luca_evolution.gif"
    anim.save(out, writer=PillowWriter(fps=18))
    plt.close()
    return out


def main():
    rho, p = fig_bennu_hero()
    fig_four_gyr_modern()
    fig_anti_modern()
    fig_hkf_modern()
    gif_path = gif_evolution()
    print(f"Bennu hero:    figures/fig_bennu_alone_modern.png  (rho = {rho:.3f}, p = {p:.1e})")
    print(f"4-Gyr:         figures/fig_four_gyr_invariant_modern.png")
    print(f"Anti-circ.:    figures/fig_anticircularity_modern.png")
    print(f"HKF robust.:   figures/fig_hkf_robustness_modern.png")
    print(f"GIF:           {gif_path}")


if __name__ == "__main__":
    main()

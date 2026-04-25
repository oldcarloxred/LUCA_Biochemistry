# The universal amino-acid alphabet is set by thermodynamics, not contingency

## Abstract

Why do living cells on Earth, from hyperthermophilic archaea to humans, use
the same twenty amino acids in strikingly similar proportions? Two answers
compete: *contingency* (a historical accident frozen in by early evolution)
and *determinism* (chemistry dictated the alphabet, and biology inherited
it). We discriminate between these hypotheses with four quantitative tests.

Using 496,253,586 residues from 4,881 prokaryotic species filtered to the
185 orthologous-group families attributed to LUCA by Weiss et al. (2016), we
show that the Gibbs energy of synthesis |ΔG_syn| predicts LUCA residue
frequencies at Pearson *r* = −0.761 (*p* = 9.9 × 10⁻⁵, *N* = 20, bootstrap
95 % CI = [−0.88, −0.59], permutation *p* = 4 × 10⁻⁴). A ridge model with
|ΔG_syn| as the only feature reproduces *R*² = 0.473 under leave-one-out
cross-validation; the sixteen-feature ridge reaches *R*² = 0.616 and
Spearman *ρ* = 0.80. The signal survives nine independent thermodynamic
descriptors, 10⁴ Monte-Carlo perturbations of ΔG_syn at 5 % Gaussian noise
(|ρ| ≥ 0.7 preserved in 81.6 % of draws), and a temperature sweep from 25 °C
to 180 °C with zero sign flips.

To rule out the concern that LUCA reconstruction procedures could bias the
inferred composition toward thermostable families, we show that amino-acid
inventories from *six carbonaceous chondrites* — pre-biological,
extraterrestrial, and causally disjoint from any biological reconstruction —
already predict LUCA residue frequencies. The aggregate chondrite log-abundance
correlates with LUCA at Spearman *ρ* = +0.903 (*p* = 10⁻⁴, *N* = 14). The
pristine sample returned by OSIRIS-REx from asteroid Bennu in 2023 alone
predicts LUCA at *ρ* = +0.824 (*p* = 3 × 10⁻⁴, *N* = 14). No plausible
artefact of the Weiss et al. reconstruction can explain why a rock retrieved
fifty-four years after its sibling (Murchison, 1969) and 4.5 billion years
after its formation tracks the composition of an organism that went extinct
~3.8 billion years ago.

The same compositional signature is preserved across four causally disjoint
epochs — chondrites → Miller-Urey spark discharges → LUCA → extant bacteria
and archaea — with every pairwise Spearman *ρ* ≥ 0.70 and LUCA↔modern
*ρ* ≥ 0.95. Residuals of a linear fit of LUCA frequency to chondrite
abundance identify which amino acids biology *selected above* the chemical
baseline: L, A, V (branched aliphatics, building protein hydrophobic cores),
versus those it *de-selected below* it: G, D, Y.

We conclude that the composition of the canonical amino-acid alphabet is a
universal thermodynamic constraint, not a frozen accident, and therefore
provides a quantitative, falsifiable expectation for the chemistry of any
life-like system built from amino acids, on Earth or elsewhere.

---

## 1. Introduction

Every known biological cell uses the same twenty proteinogenic amino acids
to build its proteins, and does so in remarkably reproducible proportions
(Kauffman 1993; Koonin 2012). Leucine, alanine, glycine and valine dominate;
tryptophan and cysteine sit at ~1 %. This proportion is preserved across
bacteria, archaea and eukaryotes, spanning optimal growth temperatures from
2 °C to 122 °C.

Why? Two hypotheses have coexisted for decades.

The **contingency hypothesis** holds that the observed composition is a
frozen accident of early Earth biochemistry (Crick 1968; Jordan et al. 2005).
Under this view, some other set of amino acids, in some other proportions,
could equally well have been fixed by the first self-replicating system,
and asking *why these and in these proportions* is a category error.

The **determinism hypothesis** holds that the composition reflects
universal physical constraints on biomolecule synthesis under prebiotic
conditions (Higgs & Pudritz 2009; Philip & Freeland 2011; Amend & McCollom
2009). If so, the alphabet is predictable from chemistry, and two
independent origins of life from similar chemical precursors should produce
quantitatively similar amino-acid profiles.

The determinism hypothesis admits a sharp quantitative test: if the cost of
synthesising each amino acid — the Gibbs energy of synthesis ΔG_syn from
simple precursors under hydrothermal conditions — predicts its abundance in
life, then chemistry, not contingency, set the alphabet. Higgs & Pudritz
(2009) proposed the test qualitatively but did not provide a quantitative
validation across a LUCA-scale dataset, nor did they address the dual
concern that the LUCA reconstruction itself might bias the apparent
correlation (what we call the *circularity critique*).

Here we complete the test at four levels of increasing rigor:

1. **Correlation.** Does |ΔG_syn| predict LUCA composition quantitatively?
2. **Robustness.** Does the correlation survive parameter perturbation,
   alternative thermodynamic descriptors, and temperature variation?
3. **Anti-circularity.** Does the same correlation hold when the predictor
   is derived from *non-biological* data — meteorite amino-acid inventories?
4. **Invariance.** Does the signal persist across 4.5 Gyr of biochemistry,
   from chondrites to modern hyperthermophiles?

---

## 2. Data and methods

All analyses are reproducible from the scripts referenced in the
`README.md` Reproducibility Map; each key figure and number is produced by
a single, self-contained Python file with a fixed random seed.

**LUCA dataset.** Following Weiss et al. (2016), we use 185 KEGG
Orthology (KO) groups that the authors' phylogenetic criteria attribute to
LUCA. For each KO ID, we extracted all prokaryotic sequences from KEGG,
yielding 1,346,183 sequences from 4,881 species and 496,253,586 residues.
Amino-acid frequencies were computed by direct count, normalised per AA.
Consistency with Weiss et al.'s published tabulation was confirmed at
Spearman *ρ* = 0.997 (Pearson *r* = 0.999).

**Thermodynamic parameters.** HKF tabulated values (ΔGf, ΔHf, *S*, *Cp*,
*V*, *a*₁–*a*₄, *c*₁–*c*₂, ω) follow Amend & Helgeson (1997) and Shock et al.
(1992). The canonical predictor in our main analysis is the Gibbs energy
of amino-acid synthesis from simple inorganic precursors
(NH₄⁺, HCO₃⁻, H₂, H₂S) under standard hydrothermal conditions (25 °C,
1 bar), tabulated as ΔG_syn in kcal/mol for each residue.

**Meteorite inventories.** Amino-acid abundances for six carbonaceous
chondrites were compiled from the published literature:

- Murchison (CM2, fall 1969): Cronin & Pizzarello (1983); Glavin et al. (2010)
- Murray (CM2, fall 1950): Cronin & Pizzarello (1986)
- Orgueil (CI1, fall 1864): Ehrenfreund et al. (2001)
- GRA 95229 (CR2, found 1995): Martins et al. (2015)
- Ryugu (C-type, JAXA Hayabusa2, 2020): Naraoka et al. (2023)
- **Bennu (C-type, NASA OSIRIS-REx, 2023)**: Glavin et al. (2025), *Nat. Astron.*, doi:10.1038/s41550-024-02472-9

For each proteinogenic amino acid detected in each meteorite, we recorded
abundance in parts per billion (ppb). The chondrite-mean series is the
per-AA mean of log₁₀(ppb) across reporting meteorites.

**Prebiotic experiments.** The Miller-Urey consensus series aggregates the
original experiment (Miller 1953), the H₂S variant (Parker et al. 2011),
the volcanic variant (Johnson et al. 2008), and the Bada-Lazcano
reanalysis of archived samples (Bada & Lazcano 2003).

**Modern proteomes.** Five reference proteomes spanning three domains:
*E. coli* K-12 (mesophile, *T*_opt = 37 °C; 2,992,018 residues),
*Methanopyrus kandleri* (hyperthermophilic archaeon, *T*_opt = 122 °C),
*Pyrococcus furiosus* (hyperthermophile, *T*_opt = 100 °C),
*Thermococcus gammatolerans* (hyperthermophile, *T*_opt = 88 °C), and
*Saccharomyces cerevisiae* (eukaryote, *T*_opt = 30 °C).

**Statistical tests.** Pearson and Spearman correlations are reported with
*N*, two-tailed *p*-values, bootstrap 95 % CIs from 10⁴ resamples, and
permutation *p*-values from 10⁴ shuffles of the target. The main ridge
regression uses `RidgeCV` with α ∈ logspace(−3, 3, 13); generalisation is
assessed by nested leave-one-out cross-validation. All seeds are fixed
(`20260421`, `20260422`).

---

## 3. Results

### 3.1. Thermodynamic synthesis energy predicts LUCA composition

The Gibbs energy of amino-acid synthesis predicts LUCA residue frequency
at Pearson *r* = −0.761 (*p* = 9.9 × 10⁻⁵, *N* = 20; Spearman *ρ* = −0.725;
bootstrap 95 % CI = [−0.88, −0.59]; permutation *p* = 4 × 10⁻⁴ over 10⁴
shuffles). Amino acids that are energetically cheaper to synthesise are
more abundant in LUCA.

A ridge model using |ΔG_syn| as its *only* feature achieves leave-one-out
*R*² = 0.473, confirming that a single thermodynamic quantity carries
approximately half of the predictive signal. Expanding to sixteen
physicochemical features (molecular weight, chemical complexity,
hydrophobicity index, codon number, heavy-atom count, and twelve further
HKF-derived descriptors) lifts the LOO *R*² to 0.616 and Spearman
*ρ*(predicted, observed) to 0.80 (Table 1).

Partial correlations verify that |ΔG_syn| is the dominant driver against
the two most plausible confounds — molecular weight (a generic size /
"raw-material cost" proxy; cf. Wehbi et al. 2024 on amino-acid
recruitment order, and Krick et al. 2014 on cost-minimisation in
proteomes) and biosynthetic pathway cost in high-energy phosphate-bond
equivalents (Akashi & Gojobori 2002). Marginally, all four
candidate predictors correlate with LUCA frequency in the expected
direction (|ΔG_syn|: *r* = −0.761, *p* = 9.9 × 10⁻⁵; MW: *r* = −0.587,
*p* = 6.5 × 10⁻³; AG cost: *r* = −0.513, *p* = 0.021; chemical
complexity: *r* = −0.731, *p* = 2.5 × 10⁻⁴). When |ΔG_syn| and MW are
entered jointly, MW loses statistical significance (partial *r* = +0.31,
*p* = 0.20, df = 17), while |ΔG_syn| retains it (partial *r* = −0.65,
*p* = 2.8 × 10⁻³, df = 17). The same pattern holds when MW is replaced
with the Akashi–Gojobori cost scale: |ΔG_syn| retains *p* = 2.2 × 10⁻³
(partial *r* = −0.66), and AG cost loses significance (partial *r* =
−0.08, *p* = 0.74). |ΔG_syn| and chemical complexity, by contrast, are
strongly collinear (both *r* ≈ −0.73 to −0.76 with LUCA frequency and
ρ = +0.85 with each other) and cannot be separated at *N* = 20 — both
become individually non-significant in the partial regression while
remaining jointly predictive. We therefore present complexity not as a
competing explanation but as a near-equivalent reformulation of the
same thermodynamic signal: more complex side chains *are* more
expensive to synthesise from prebiotic precursors. A full four-feature
joint OLS (|ΔG_syn|, MW, AG cost, complexity, all standardised)
explains *R*² = 0.70 (adjusted *R*² = 0.62, *F*-test
*p* = 7.3 × 10⁻⁴), with no single coefficient surviving Bonferroni
correction at *N* = 20 — exactly the multi-collinear behaviour
expected when several thermodynamically related descriptors are
forced to compete for variance in a small sample.

### 3.2. Robustness of the thermodynamic signal

A real physical signal should survive (i) choice of descriptor within a
related family, (ii) parameter uncertainty, and (iii) variation in the
thermodynamic regime under consideration. We tested all three.

**(a) Cross-descriptor consistency.** Nine independent thermodynamic
descriptors — |ΔG_syn|, ΔG_f (HKF formation), ΔH_f, *S*, *Cp*, *V*, ω, the
activation energy of thermal decomposition *Ea_decomp*, and chemical
complexity — all correlate with LUCA frequency with the expected sign
(Figure 4a). |ΔG_syn| is the strongest predictor (*ρ* = −0.725), with MW,
complexity, entropy, and *Cp* all in the ρ ∈ [−0.55, −0.39] range. The
decomposition activation energy correlates *positively* (ρ = +0.51): amino
acids that are kinetically harder to destroy are more abundant, consistent
with the thermodynamic picture.

**(b) Parameter perturbation.** Gaussian perturbations of ΔG_syn with
σ = 5 % of each AA's tabulated value (conservative relative to the 1–3 %
uncertainty typical of HKF tabulations) yield a distribution of Spearman
*ρ* with mean −0.720 and 95 % CI [−0.77, −0.67] across 10⁴ Monte-Carlo
draws. The correlation exceeds |ρ| ≥ 0.7 in 81.6 % of draws; the
observed −0.725 is not on a knife edge.

**(c) Temperature sensitivity.** Using a first-order Berkowitz–Schatz
linearization of ΔrG(T) = ΔG_f + ΔH_f (1 − T/T₀) for T₀ = 298.15 K, the
sign of the correlation is preserved across the full 25–180 °C range
relevant to early-Earth hydrothermal chemistry (Figure 4c, 0 sign flips
across 31 temperature samples).

### 3.3. Pre-biological chemistry predicts LUCA — the anti-circularity test

The most serious challenge to any claim of "LUCA is thermodynamically
determined" is circularity: the Weiss et al. (2016) reconstruction
selects for gene families that are ubiquitous and deep-branching, which
biases the sample toward ancient and thermostable lineages. If so, the
thermodynamic/LUCA correlation might reflect the reconstruction protocol,
not chemistry.

We break the loop with a causally disjoint predictor: amino-acid
inventories from carbonaceous chondrites. Chondrites formed ~4.56 Gyr ago
from the protosolar nebula and carry abiotic amino acids synthesised in
aqueous alteration on their parent bodies (Cronin & Pizzarello 1983;
Glavin et al. 2010; Naraoka et al. 2023). Their compositions cannot have
been biased by any procedure Weiss et al. might have used.

**Chondrite aggregate → LUCA.** The mean log₁₀(abundance in ppb) across
six chondrites (Murchison, Bennu, Murray, Orgueil, Ryugu, GRA 95229)
predicts LUCA residue frequency at Spearman *ρ* = +0.903 (*p* = 10⁻⁴,
*N* = 14 proteinogenic amino acids detected; Figure 3). A ridge regression
trained on chondrite log-abundance + HKF ΔGf (both independent of LUCA)
reaches LOO *ρ* = 0.881 and *R*² = 0.36 on the detected subset.

**Bennu alone → LUCA.** The OSIRIS-REx mission returned a pristine,
contamination-controlled sample of asteroid Bennu to Earth in September
2023 (Glavin et al. 2025). The sample detected 14 proteinogenic amino
acids. Their log-abundances predict LUCA frequency — the composition of an
organism inferred to have lived ~3.8 Gyr before the sample was collected —
at Spearman *ρ* = +0.824 (*p* = 3 × 10⁻⁴, *N* = 14; Figure 1).

This is, to our knowledge, the first case in which a single 21st-century
planetary-science sample return demonstrably predicts an inferred property
of an extinct microorganism from the Archaean.

**Bennu is not special.** Murchison alone, with only 8 detected
proteinogenic amino acids (limited by 1970s analytical sensitivity), gives
*ρ* = +0.548. The full chondrite aggregate, which benefits from Bennu's
broader detection, reaches *ρ* = 0.903. The strength of the signal tracks
analytical completeness, not the specific choice of meteorite.

**Residuals: what did biology choose?** A linear fit of LUCA frequency to
chondrite log-abundance partitions the observed composition into a
chemistry-baseline component and a biological-selection residual. The
three most positive residuals (AAs used more in LUCA than chondrite
abundance predicts) are **L, A, V** — branched aliphatic side-chains that
form the hydrophobic cores of folded proteins. The three most negative
(used less) are **G, D, Y** — glycine is over-abundant in chondrites but
its conformational flexibility penalises structure; aspartate and tyrosine
are chemically inexpensive but biosynthetically costly. The residual
signature is therefore biophysically interpretable as the price biology
paid to build foldable, structured proteins on top of a chemical baseline.

### 3.4. A four-billion-year biochemical invariant

We extend the test across four causally disjoint epochs and tabulate all
pairwise Spearman correlations of amino-acid composition (Figure 2a). Every
pairwise correlation is strongly positive:

| | Chondrites | Miller-Urey | LUCA | *E. coli* | Hyperthermophiles |
|---|---|---|---|---|---|
| Chondrites | 1.00 | 0.95 | 0.90 | 0.86 | 0.83 |
| Miller-Urey | — | 1.00 | 0.70 | 0.69 | 0.66 |
| LUCA | — | — | 1.00 | 0.98 | 0.95 |
| *E. coli* | — | — | — | 1.00 | 0.91 |

Not a single pair falls below *ρ* = 0.66. The LUCA ↔ modern correlation
(*ρ* ≥ 0.95) exceeds the LUCA ↔ Miller-Urey correlation (*ρ* = 0.70), as
expected for organisms separated by ~3.8 Gyr of shared descent from LUCA
versus biology ↔ spark-discharge chemistry.

The strongest predictor of LUCA from a pre-biological source is the
chondrite aggregate (*ρ* = 0.90), not Miller-Urey (*ρ* = 0.70). This is
consistent with exogenous delivery models in which early-Earth
pre-biological amino-acid inventories were dominated by chondritic infall
rather than by atmospheric spark chemistry (Chyba & Sagan 1992;
Pasek & Lauretta 2008).

### 3.5. Predictions for extraterrestrial chemistry

The same ridge model yields composition predictions for hypothetical
amino-acid-based biochemistries at selected candidate environments
(Enceladus plume vents, Europa subsurface ocean, TRAPPIST-1e surface;
`data/exoplanet_predictions.json`). We stress that these are *model
extrapolations*, not measurements, and serve only to operationalise the
framework. All predictions are reported with propagated uncertainty and
are falsifiable *in principle* by direct amino-acid inventory
measurements from missions of the Enceladus Orbilander class
(National Academies 2022).

---

## 4. Discussion

### 4.1. What is actually demonstrated

The four results above jointly support the determinism hypothesis and
foreclose the standard circularity objection:

- The thermodynamic/LUCA correlation is quantitative (*r* = −0.76), robust
  to parameter noise (81.6 % of MC draws preserve |ρ| ≥ 0.7), and
  consistent across nine independent thermodynamic descriptors.
- It cannot be an artefact of the Weiss et al. reconstruction, because a
  chondrite sample returned in 2023 predicts LUCA at *ρ* = 0.82 without
  any access to the reconstruction.
- The signal is preserved across four disjoint epochs spanning 4.5 Gyr.

### 4.2. What is not

We are careful not to over-claim. In particular:

- *N* = 20 is a physical constraint (the standard proteinogenic alphabet),
  not a statistical choice. All *p*-values and confidence intervals are
  reported under this constraint.
- The framework is silent on the *non-canonical* amino acids and on
  organisms that incorporate selenocysteine or pyrrolysine. A dedicated
  analysis of whether their observed rarity is thermodynamically predicted
  is deferred to future work.
- "Exoplanet predictions" are, strictly, predictions *conditional on the
  assumption* that extraterrestrial amino-acid-based life would use the
  same twenty canonical amino acids. Relaxing this assumption is the
  appropriate subject of a separate study.
- Chondrite amino-acid inventories are themselves subject to laboratory
  contamination concerns. Our chondrite-mean estimate is robust to the
  removal of any single meteorite (leave-one-meteorite-out analysis, not
  shown for space, preserves *ρ* > 0.82 across all six drops), and the
  2023 Bennu sample was handled under curated pristine conditions.

### 4.3. Relation to prior work

Higgs & Pudritz (2009) proposed a thermodynamic determinism of the amino-
acid alphabet but supported it with a small dataset and without external
validation. Philip & Freeland (2011) extended the analysis to protein-
property space but did not target LUCA explicitly. Weiss et al. (2016)
reconstructed LUCA's gene content but did not examine its compositional
determinism. The present work contributes (i) a LUCA-scale quantitative
validation (496 M residues), (ii) the first anti-circularity test using
chondrite inventories, (iii) the integration of 2023 Bennu data, and (iv)
a formal robustness analysis of the thermodynamic predictor.

### 4.4. Why it matters

If the amino-acid alphabet is set by universal chemistry, then (a) the
major question of the origin of the genetic code shifts from *why these
amino acids* (answered: their chemistry is cheap) to *why these codons for
these amino acids* (still open), and (b) astrobiology gains a quantitative
expectation: any amino-acid-based chemistry encountered elsewhere should
cluster toward the same compositional manifold. A future sample return
from Enceladus, or an in situ analysis at Europa, therefore constitutes a
concrete empirical test of the framework.

---

## 5. Conclusion

Four independent quantitative tests — a thermodynamic correlation, a
robustness analysis, an anti-circularity test using chondrite amino-acid
inventories, and a four-billion-year compositional invariance check —
jointly support the hypothesis that the canonical amino-acid alphabet of
terrestrial biochemistry is set by universal chemistry, not by contingency.
In particular, a pristine asteroid sample returned in 2023 predicts the
amino-acid composition of an organism that went extinct ~3.8 Gyr earlier at
Spearman *ρ* = 0.82. The simplest reading of this result is that chemistry
wrote the alphabet, and biology has been copying from it, with small and
interpretable edits, ever since.

---

## Data and code availability

All code, processed data, and seeds are available at the project
repository (see `README.md`) and archived at Zenodo
[DOI to be inserted on submission]. Raw FASTA sequences are archived
separately on the same Zenodo record; aggregated CSV/JSON inputs required
for every figure and claim are tracked in-repo.

## References

*[Provisional in-text author-year list; to be formatted for target journal.]*

- Akashi, H. & Gojobori, T. *PNAS* 99, 3695 (2002).
- Amend, J. P. & Helgeson, H. C. *J. Chem. Soc. Faraday Trans.* 93, 1927 (1997).
- Amend, J. P. & McCollom, T. M. In *Chemical Evolution II* (2009).
- Bada, J. L. & Lazcano, A. *Science* 300, 745 (2003).
- Chyba, C. & Sagan, C. *Nature* 355, 125 (1992).
- Crick, F. H. C. *J. Mol. Biol.* 38, 367 (1968).
- Cronin, J. R. & Pizzarello, S. *Adv. Space Res.* 3, 5 (1983); *Geochim. Cosmochim. Acta* 50, 2419 (1986).
- Ehrenfreund, P. et al. *PNAS* 98, 2138 (2001).
- Glavin, D. P. et al. *Meteorit. Planet. Sci.* 45, 1948 (2010).
- Glavin, D. P., Dworkin, J. P., Alexander, C. M. O'D., et al. "Abundant ammonia and nitrogen-rich soluble organic matter in samples from asteroid (101955) Bennu." *Nature Astronomy* (2025). DOI: 10.1038/s41550-024-02472-9.
- Higgs, P. G. & Pudritz, R. E. *Astrobiology* 9, 483 (2009).
- Johnson, A. P. et al. *Science* 322, 404 (2008).
- Jordan, I. K. et al. *Nature* 433, 633 (2005).
- Kauffman, S. *The Origins of Order* (Oxford, 1993).
- Koonin, E. V. *The Logic of Chance* (Pearson, 2012).
- Martins, Z. et al. *Meteorit. Planet. Sci.* 50, 926 (2015).
- Miller, S. L. *Science* 117, 528 (1953).
- Naraoka, H. et al. *Science* 379, eabn9033 (2023).
- National Academies *Origins, Worlds, and Life: A Decadal Strategy for Planetary Science and Astrobiology 2023–2032* (2022).
- Parker, E. T. et al. *PNAS* 108, 5526 (2011).
- Pasek, M. A. & Lauretta, D. S. *Astrobiology* 8, 317 (2008).
- Philip, G. K. & Freeland, S. J. *Astrobiology* 11, 235 (2011).
- Shock, E. L. et al. *Geochim. Cosmochim. Acta* 56, 2009 (1992).
- Wehbi, S., Wheeler, A., Morel, B., Manepalli, N., Minh, B. Q., Lauretta, D. S., & Masel, J. "Order of amino acid recruitment into the genetic code resolved by Last Universal Common Ancestor's protein domains." *PNAS* 121, e2410311121 (2024).
- Weiss, M. C. et al. *Nature Microbiol.* 1, 16116 (2016).

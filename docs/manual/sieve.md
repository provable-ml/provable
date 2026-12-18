# The sieve (workflow B): pipeline, parameters, vocabulary

```
raw X, y
  ├─ engine:      XGBoost on raw features (early-stopped on a carve of the training rows)
  └─ instrument:  atom dictionary ─► RS(ν,R) proposal on S1 ─► forward core ─► one OLS
                  pass on S2 + BH(q) ─► certified model ─► claim-free halo ─► two-tier
diagnostics:      penumbra · toll bounds · spotlight margin · completion · phase · ledger
report:           console tables + plotly figure + machine-readable dict + claims DataFrame
```

The gate is one selection-conditional OLS pass on the reserved half S2 with BH(q) over partial-t p-values; every quoted effect, CI, t, p comes from that single pass. On a 0/1 outcome the p-value is computed under each atom's own null instead ([Gate on a 0/1 outcome](#gate-on-a-01-outcome)). The halo is claim-free (using the two-tier predictor never touches the ledger's guarantee). The dark-mass ledger splits Var(y) into legible (certified), dark-to-certification-but-visible-to-engine, and engine MSE (noise + dark to both). Phases: I (refusal competitive or k = 0), II-a (engine ahead, frame-blind margin M_C > 0), II-b (engine ahead, M_C ≤ 0), III-like (certified core ahead on test).

## Key parameters (defaults)

`fdr_q=0.10`, `rounds=4`, `entry_t=2.0`, `entry_cap=300`, `core_cap=120`, `core_tmin=1.0`, `n_cuts=8`, `cart_cuts=True`, `n_harvest=40`, `interactions=True` (shadow rule `conj_shadow=0.5`), `prune_support=0.005`, `prune_dup_r=0.98`, `gate='auto'` (opt-in `'atom_scale'`), `halo='auto'`, `refit_scope='train'`, `test_frac=0.25`, `s2_frac=0.5`, `stability_reps=0`, `xgb_params=None` (600 trees, lr .05, depth 6, hist, early stop 50), `seed=0`. The keywords that have a section below are described there, and the notes in the constructor of `CertifiedDiscovery` (`src/provable/sieve.py`) carry the same meanings beside the code.

Binary `y ⊆ {0, 1}` runs as a linear probability model (the paper's Adult convention): MSE/Brier is the primary metric, AUC is also reported; predictions are not clipped to [0, 1]. The gate's p-value on such an outcome is described under [Gate on a 0/1 outcome](#gate-on-a-01-outcome).

## v0.2 vocabulary extensions

All default-off. When off they change nothing in the run (claims, report dict, printed report):

- **`le_cuts=False`** mirrors every `>=` cut as a `<=` twin, making low-side cells nameable and claimable (the duplicate prune switches from |r| to signed r so exact complements survive).
- **`band_conj=False`** admits same-column `(x>=a)&(x<=b)` pairs, making interior bands first-class atoms ([B2](../scenarios/b2-vocab.md) is the demonstration).
- **`n_path_harvest=0`** with `path_depth=3` harvests top-gain root-subpath conjunctions from the fitted engine's own trees (Yes branch → ≤; numeric features only; standard leaf grammar), diversified by `path_per_set=3` so dominant structures cannot monopolize the harvest.
- **`core_dedup_r=None`** applies the dictionary's duplicate principle at core admission (one representative per near-duplicate family), without which a densified vocabulary floods the core with shadows whose S2 partial t's split and BH kills the whole family ([B1's missing x23](../scenarios/b1-claims.md#where-is-x23) is that mechanism photographed in the wild).

## Gate basis

**`cert_basis_tol=1e-6`** (keyword-only, on by default). The partial-variance guard conditions the forward core on S1 only, so a member admitted there can be constant on S2, or an exact combination of the intercept and other members there: a `<=` twin whose tie rows all fell in S1, one-hots of a category whose remaining level fell in S1, a cut and a conjunction that coincide on S2. Such a member has no identified partial effect on S2. Before the single pass, walking the core in admission order, a member is dropped when its norm after projection on the intercept and the kept members falls below that share of its own centered norm. A dropped member is not tested. The BH family, the certificate's family record and the selective intervals count the kept members (`core_`). The drop is reported with the kept member nearest to it: `cert_dropped_` and `core_full_` on the object, a `gate_basis` entry in the report's certification block and a table in the printed report, each present only when a member was dropped. When the core has full column rank on S2 the reduction changes nothing in the run (claims, report dict, printed report). `cert_basis_tol=None` restores the unreduced pass.

## Harvest rows

**`harvest_rows='s1'`** (keyword-only, the default). The engine is fitted on S1 + S2, so a threshold harvested from its trees is a function of the S2 outcomes, the rows the gate then tests on, and a null atom built on it reaches the gate with an inflated statistic. The harvest (`n_harvest`, and `n_path_harvest` when on) is therefore taken from a second engine, same parameters, fitted on S1 only (`harvest_engine_` on the object). The engine itself, its predictions and its benchmark row are unchanged. Every atom's support is then fixed without the S2 outcomes, as it already was for the CART cuts, the sieve and the forward core: replace the S2 outcomes and the dictionary, the union, the forward core and the tested family do not move.

A run with `n_harvest=0` and `n_path_harvest=0` fits no second engine and is untouched. A run that harvests differs from 0.12.1 and earlier in its harvested atoms, and so can differ in its claims. **`harvest_rows='train'`** restores the earlier harvest (same atoms, same family, same numbers) and says so: a `harvest` entry in the report's setup block and a line in the printed report state that the FDR statement does not cover harvested atoms or the conjunctions built on them. When a 0/1 outcome has one class on the S1 fitting rows, no second engine is fitted, nothing is harvested, and the same entry says so. The simulation record is `validation/sieve_gate.py` ([tests](tests.md#validation-records)).

## Conjunctions and the shadow rule

**`conj_shadow=0.5`** (the default). With `interactions=True` the dictionary pairs its best-scoring atoms on S1 into conjunctions (`n_parents=12` by `n_children=30`). A pair is built only when its share of the S1 rows is under `conj_shadow` times the share of its smaller part. At 0.5 no conjunction covers half or more of either of its parts.

The reason is the shadow. A conjunction that covers most of an atom is nearly that atom. The forward core can take it in the atom's place, or both reach the gate, where each is tested for what it adds beyond the other and neither may pass. On 200 worlds with one planted atom on a 0/1 column, about 4 standard errors strong on S2, the atom is certified in 0.630 of them at 0.5 and in 0.120 at 0.9. For a planted cut of the same strength on a continuous column, a cut near it is certified in 0.305 of the worlds against 0.060.

The cost is the conjunction the rule does not build: one that covers half or more of one of its parts. The run then certifies the part, which is true on average and names the wrong shape. Two atoms on independent columns are paired only when both hold on fewer than half of the rows, so an atom that holds on more than half of the rows enters no conjunction with an atom on an independent column. That includes every cut `x>=t` with `t` below the median of `x`. On 200 worlds whose planted conjunction covers 0.6 of one of its parts, 0.9 certifies the conjunction by name in 0.900 of them. 0.5 builds it in none, and certifies the part it covers in every world and the other part in 0.665. At a little over half that strength 0.9 names the conjunction in 0.455 of the worlds, and 0.5 certifies one of its parts in 0.765.

The rule reads the columns on the S1 rows and never the outcome. It changes which atoms are proposed, not how they are tested. On 600 worlds of pure noise the share with a certified atom is 0.110 at 0.5 and 0.102 at 0.9 for q = 0.10, a difference of 0.008 with a paired standard error of 0.013.

**`conj_shadow=0.9`** restores the conjunctions of 0.14.0 and earlier (same atoms, same family, same numbers). A run at the default differs from 0.14.0 and earlier in its conjunctions, and so can differ in its claims. A run with `interactions=False` builds no conjunction and does not read the keyword. The simulation record is `validation/conj_shadow.py` ([tests](tests.md#validation-records)), and the property is locked by `tests/test_conj_shadow_default.py`.

## Gate on a 0/1 outcome

**`gate='auto'`** (keyword-only, the default). For every outcome the gate's estimate is the partial coefficient of the single S2 pass. What depends on the outcome is the p-value that goes to BH.

The classical p-value of an OLS pass assumes one noise variance for every row. A 0/1 outcome does not have one. Its variance is p(1 - p), which is larger where the rate is nearer one half. Two kinds of atom then pass the gate more often than q allows. An atom nested inside a cell with a higher rate is compared on rows that are noisier than the pooled variance says. An atom with few rows on a rare outcome has an event count that is far from normal, and its classical p-value is several times too small. On a fixed design of twelve cells of 8 to 300 rows among 1,500, with a rate of 0.04 and nothing to find, the classical gate certifies something in 0.175 of 400 draws at q = 0.10 (`tests/test_gate_binary_outcome.py`).

When every value of y is 0 or 1, `'auto'` computes the p-value in score form. For each tested atom, the rates under that atom's null are the fitted values of the model without it, clipped to [1/2n, 1 - 1/2n]. The atom's statistic is then a weighted sum of independent 0/1 outcomes, each row with its own variance. Its tail is a saddlepoint approximation (Lugannani and Rice 1980). The statistic moves in jumps, one event at a time, so it is read half the largest single-row weight toward its mean, the conservative end of its jump. On the design above this gate certifies something in 0.0225 of the 400 draws. On one cell against the rest, with 3 to 16 events in cells of 10 to 150 rows, its p-value is 1.05 to 1.36 times the exact two-sided p-value of the count given the total. The normal tail of the same statistic is at most 0.13 times the exact value there.

What does not change: the dictionary, the proposal, the forward core, the tested family, BH, and the reported effect, which stays the linear-probability partial effect. What changes in `claims_` on a 0/1 outcome:

- `p` is the gate's p-value.
- `t` is the gate's statistic on the normal scale: the z that has that p-value, with the sign of the effect. `core_t_` holds its absolute value, so a certified atom sits above the bar z(khat) in the report and the figure.
- `ci_lo, ci_hi, ci_lo_sel, ci_hi_sel` are withheld (NaN). They come from the classical fit, whose single noise variance is what this gate replaces. The reason is printed with the claims and kept in `intervals_note_` and in `intervals` of the report's certification block.

`gate_` on the object and `gate` in the certification block name the gate that ran (`'ols'`, `'score'` or `'atom_scale'`). `gate_p_` holds the p-values that went to BH, one per member of `core_`. The run record and the certificate's family record carry those p-values.

Every other outcome keeps the OLS gate, including an outcome in [0, 1] that is not 0/1. **`gate='ols'`** runs the gate of 0.13.0 and earlier on any outcome: same family, same p-values, same claims, intervals included. On a 0/1 outcome its FDR statement does not hold for the two kinds of atom described above. **`gate='score'`** refuses an outcome that is not 0/1.

A run on a 0/1 outcome differs from 0.13.0 and earlier in its p-values, and so can differ in its claims.

**Unequal variance on other outcomes.** The OLS gate still assumes one noise variance, and nothing here changes its p-values on a continuous outcome. When the OLS gate runs, the report carries one check of that assumption (`variance_warning_` on the object, `variance_warning` in the certification block): a studentized Breusch-Pagan test (Koenker 1981) of the squared S2 residuals on the tested atoms. At p <= 0.01 the printed report warns that certificates on atoms inside the cells where the noise is larger are suspect, and names up to three atoms whose cells differ most. The check changes no p-value and certifies nothing. The gate of the next section reads each atom against its own noise scale.

## Gate with a noise scale per atom

**`gate='atom_scale'`** (keyword-only, opt-in, never chosen by `'auto'`). For an outcome that is not 0/1 and whose noise differs from row to row.

The OLS gate reads every tested atom against one noise variance. When the noise is not the same on every row, that single number is wrong for most atoms, in both directions. An atom whose rows are noisier than average is read against too small a variance and passes more often than q allows. An atom whose rows are quieter is read against too large a variance and is under-credited. On a fixed design of 2,000 rows, a fifth of them at three times the noise, with nine cells of 25 to 80 rows and nothing to find, the OLS gate certifies something in 0.5055 of 2,000 draws at q = 0.10 (`tests/test_gate_atom_scale.py`).

`'atom_scale'` keeps the estimate, the partial coefficient of the single S2 pass, and gives each atom its own standard error. The atom's noise is read twice.

- **Its own reading.** The squared S2 residuals on the rows the atom leans on, each weighted by how much the coefficient leans on that row and corrected for leverage (the HC2 form). When the atom's cell is small this reading rests on few degrees of freedom. They are computed for each atom (the Bell-McCaffrey correction as in Imbens and Kolesar 2016).
- **A variance model fitted on S1 only.** The squared residuals of the same regression on the S1 rows are regressed on the tested atoms. The fitted variances are carried to the S2 rows, floored at a quarter of their mean, and scaled so that their mean is the residual mean square of the S2 pass.

The two readings are pooled as in the moderated t of Smyth (2004), with the model in the place of the prior. The model counts for the degrees of freedom that its own value for that atom rests on, cut down by how much the two readings disagree across the tested family beyond what their sampling noise explains. With fewer than five tested atoms the atom's own reading is used alone. The p-value is read on a Student t with the sum of the two degrees of freedom.

On the design above this gate certifies something in 0.081 of the 2,000 draws. An atom of 300 rows inside the quiet rows reads 1.60 times higher than under the OLS gate, and one inside the noisy rows 0.53 times as high. The ratio of the pooled noise to the atom's own is 1.61 and 0.54.

What does not change: the dictionary, the proposal, the forward core, the tested family, BH and the reported effect. The S2 outcomes are read once, as before. The S1 rows, which chose the family, also supply the variance model. They do not enter the estimate.

What changes in the outputs:

- `p` in `claims_` is the gate's p-value, and `t` is its statistic on the normal scale, as on a 0/1 outcome.
- `ci_lo, ci_hi, ci_lo_sel, ci_hi_sel` are withheld (NaN), for the same reason as on a 0/1 outcome: they come from the classical fit, whose single noise variance is what this gate replaces. The reason is printed with the claims and kept in `intervals_note_`.
- `gate_dof_` holds the degrees of freedom of each tested atom's t reference, one per member of `core_`. The certificate's family record carries `gate` (`'atom_scale'`) and those degrees of freedom as `dof`. A certificate issued under the other gates is unchanged.
- The variance check is not run. It belongs to the OLS gate, and its printed warning now names this gate.

What it costs, and where it does not help:

- **Atoms in noisy rows can stop certifying.** An atom that passes the OLS gate because its rows are noisier than the pooled variance says no longer passes. That is the correction, not a side effect.
- **Tail shape.** This gate corrects the scale of each statistic, not the shape of its tail. On a skewed outcome with one noise variance its small p-values are more frequent than those of the OLS gate: with centred exponential noise and cells of 30 to 60 rows among 1,500, 0.0171 of the null p-values fall at or under 0.01, against 0.0103 for the OLS gate. This is why `'auto'` does not choose it. On a heavy-tailed symmetric outcome it goes the other way: with Student t noise on 3 degrees of freedom, 0.0055 against 0.0142.
- **Very quiet cells.** The model's variances are floored at a quarter of their mean. An atom whose rows are quieter than that is read against a variance that is too large in the model's share of the pooling, so the gate is conservative for it.
- **Rows the fit passes through.** A row with leverage 1 has no residual to read. An atom with more than 1% of its weight on such rows gets p = 1.
- **Cost.** The degrees of freedom take one pass over the rows per tested atom, on each half.

`gate='atom_scale'` refuses an outcome whose values are all 0 or 1. That outcome has its own gate.

## Claims intervals

`claims_` carries two interval pairs for every certified atom. The marginal 95% pair `ci_lo, ci_hi` is the ordinary interval of the S2 pass. On a selected set it under-covers, because the atoms that pass are the ones whose estimates came out large. The selective pair `ci_lo_sel, ci_hi_sel` is quoted at `alpha_sel = khat*q/m` over the tested family (Benjamini and Yekutieli 2005) and holds the false coverage rate of the certified set at q. The printed report quotes the selective pair and states the level. `alpha_sel_` is on the object and `alpha_sel` in the report's certification block, and both are absent when nothing is certified. `certify` reads the same columns. On a 0/1 outcome under the default gate both pairs are withheld ([Gate on a 0/1 outcome](#gate-on-a-01-outcome)).

## Reproducibility

All stochastic steps are seeded (`seed`; house conventions: split rng 4000+seed, engine 9000+seed, stability replicates 31000+b). Given a seed, repeated runs reproduce the same report and the same certificate id up to timestamps. Runtime reference (single container CPU): full acceptance ledger ≈ 8 s; independent verification of the demo dossier ≈ 5 s; sieve on Adult (45,222 rows, P = 235, B = 8) ≈ 10 s.

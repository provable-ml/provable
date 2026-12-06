# The sieve (workflow B): pipeline, parameters, vocabulary

```
raw X, y
  ├─ engine:      XGBoost on raw features (early-stopped on a carve of the training rows)
  └─ instrument:  atom dictionary ─► RS(ν,R) proposal on S1 ─► forward core ─► one OLS
                  pass on S2 + BH(q) ─► certified model ─► claim-free halo ─► two-tier
diagnostics:      penumbra · toll bounds · spotlight margin · completion · phase · ledger
report:           console tables + plotly figure + machine-readable dict + claims DataFrame
```

The gate is one selection-conditional OLS pass on the reserved half S2 with BH(q) over partial-t p-values; every quoted effect, CI, t, p comes from that single pass. The halo is claim-free (using the two-tier predictor never touches the ledger's guarantee). The dark-mass ledger splits Var(y) into legible (certified), dark-to-certification-but-visible-to-engine, and engine MSE (noise + dark to both). Phases: I (refusal competitive or k = 0), II-a (engine ahead, frame-blind margin M_C > 0), II-b (engine ahead, M_C ≤ 0), III-like (certified core ahead on test).

## Key parameters (defaults)

`fdr_q=0.10`, `rounds=4`, `entry_t=2.0`, `entry_cap=300`, `core_cap=120`, `core_tmin=1.0`, `n_cuts=8`, `cart_cuts=True`, `n_harvest=40`, `interactions=True` (shadow rule `conj_shadow=0.9`), `prune_support=0.005`, `prune_dup_r=0.98`, `halo='auto'`, `refit_scope='train'`, `test_frac=0.25`, `s2_frac=0.5`, `stability_reps=0`, `xgb_params=None` (600 trees, lr .05, depth 6, hist, early stop 50), `seed=0`. Full table with meanings in the class docstring.

Binary `y ⊆ {0, 1}` runs as a linear probability model (the paper's Adult convention): MSE/Brier is the primary metric, AUC is also reported; predictions are not clipped to [0, 1].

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

## Claims intervals

`claims_` carries two interval pairs for every certified atom. The marginal 95% pair `ci_lo, ci_hi` is the ordinary interval of the S2 pass. On a selected set it under-covers, because the atoms that pass are the ones whose estimates came out large. The selective pair `ci_lo_sel, ci_hi_sel` is quoted at `alpha_sel = khat*q/m` over the tested family (Benjamini and Yekutieli 2005) and holds the false coverage rate of the certified set at q. The printed report quotes the selective pair and states the level. `alpha_sel_` is on the object and `alpha_sel` in the report's certification block, and both are absent when nothing is certified. `certify` reads the same columns.

## Reproducibility

All stochastic steps are seeded (`seed`; house conventions: split rng 4000+seed, engine 9000+seed, stability replicates 31000+b). Given a seed, repeated runs reproduce the same report and the same certificate id up to timestamps. Runtime reference (single container CPU): full acceptance ledger ≈ 8 s; independent verification of the demo dossier ≈ 5 s; sieve on Adult (45,222 rows, P = 235, B = 8) ≈ 10 s.

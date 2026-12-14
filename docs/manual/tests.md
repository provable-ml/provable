# Tests & guarantees

```
python tests/test_firewall.py     # verifier imports ⊆ stdlib+numpy, zero engine imports
python -m pytest tests/           # 308 tests: contracts, protocol, mutations, gate basis, harvest rows, the shadow rule, claims intervals, the gate on 0/1 outcomes, categorical refusal, certificate layer
python tests/selftest.py          # T1-T7 acceptance ledger (17/17)
```

| Suite | Locks |
|---|---|
| `test_contracts.py` | the identities certificates stand on: transport == stock margin across model shapes (depth 1–6, incl. single-split and constant models), float32 boundary routing at exact thresholds, base_score paths, append-tree on/off semantics |
| `test_protocol.py` | refusal codes (R-05, coded R-07), policy canonicalization, order-free bundle hashing, any-single-field mutation breaks the certificate id, limits always present and rendered, verdict grammar closed set, sieve determinism per seed; v0.2 vocabulary: flags-off schema stability, deterministic low-side (≤) claim recovery with the extended dictionary |
| `test_gate_basis.py` | the S2 gate tests a basis of the forward core: a member that is constant on S2, or an exact combination of the intercept and other members there, is dropped untested and reported, the tested family is what BH, the certificate and the selective intervals count, and a core of full column rank is passed through unchanged |
| `test_harvest_rows.py` | the harvest is taken from an engine fitted on S1 only: with the S2 outcomes replaced, the dictionary, the union, the forward core and the tested family do not move. Under `harvest_rows='train'` the harvested cuts do, and the report says so. The engine and its benchmark row do not depend on the setting |
| `test_conj_shadow_default.py` | the shadow rule: `conj_shadow` is 0.5 by default, and at the default no conjunction of the dictionary covers half or more of either of its parts on the S1 rows. On data whose planted conjunction covers 0.7 of one of its parts the default leaves the conjunction out and certifies the part. `conj_shadow=0.9` builds it on the same data and certifies it by name |
| `test_selective_claims.py` | the claims table carries the selective pair at alpha_sel = khat·q/m beside the marginal pair, wider or narrower as the level dictates. The printed report quotes it, a run that certifies nothing has no level, and `certify` reads the same columns |
| `test_gate_binary_outcome.py` | the gate's p-value on a 0/1 outcome: `gate='auto'` picks the score form on 0/1 and the OLS gate otherwise, `gate='ols'` is the classical pass, the score p-value sits between 0.9 and 1.6 times the exact one on rare counts in small cells, a rare outcome with nothing in it holds the level where the classical gate does not, the intervals are withheld with a stated reason, and the variance check fires when the noise differs by cell and changes no p-value |
| `test_categorical_refusal.py` | a model fitted on a native categorical feature is refused at load with code R-10, from a file or from a booster. The same data with one-hot columns loads and transports |
| `test_verifier_mutations.py` | each of the verifier's seven checks individually killed by a targeted tamper, incl. a resurrected-interaction attack with an attacker-re-hashed bundle |
| `selftest.py` | end-to-end: external artifact → audit → enforce → stock reload → independent verify → mutation → discover → refusal |
| `test_twin_suite.py` | the certificate layer, one lock per stated property (173 locks): lineage and the book, certify and grade, the mediated holdout and its bits, the watch, the route; each lock prints the value it measured |

Deferred by design: bundle-schema snapshots and renderer golden files (reporting layer), and a lightgbm adapter. xgboost 2.0.3, 2.1.4, 3.0.5 and the current release run in CI, and lock TH1 holds the released signatures.

## Validation records

`validation/null_result.py` runs the simulations that set looking at a mediated holdout against not looking: one stationary study where cross-validation on the training rows already finds the model and looking gains nothing, its repetition with 400 training rows, the twenty-question adversary that shows why the price is needed, the two designs where looking gains (a changed law, too few training rows), and the coverage of the Gaussian bar on skewed losses. Every look goes through `seal`, `ask` and `open` under the Gaussian bar, named with `tail="gaussian"`; for the Brier loss the default is now the exact betting bound. Its output is `validation/null_result.txt`; the run prints no timings and is seeded throughout, so a run on the same environment reproduces the file. It takes about fifteen minutes.

`validation/guarantee.py` checks when a look is sure not to hurt and when it is sure to buy something. A gated look, which leaves the default model only for a candidate whose gain is certified at level delta/K, is set against the bound that no look safe at level delta can beat; its expected harm is computed; the first-order cost of an ungated comparison loop is set against the loop run through `ask`; the gated look is run in three designs (nothing left to find, too few training rows, a changed law); and the value of looking at the latest rows when the effect of a choice persists across time blocks is simulated against its closed form, for a stationary and a random-walk effect. Its output is `validation/guarantee.txt`, seeded and without timings like the other; it takes about seven minutes.

`validation/sieve_gate.py` checks two statements about the sieve's gate. On 600 worlds of pure noise the default, which harvests from an engine fitted on S1 only, certifies something in 0.100 of them at q = 0.10 (standard error 0.012), and the harvested members of the tested family carry a mean squared t statistic of 1.055 on S2, where 1 is the null value. With the harvest read from the engine fitted on S1 + S2 (`harvest_rows='train'`) that mean is 1.284, and the share of worlds with a certified atom is 0.108. On 150 worlds with planted effects the default certifies as many atoms as the earlier harvest and its certified core predicts as well. On those worlds and on 200 worlds of twelve weak effects, the selective intervals of the claims table hold the false coverage rate at 0.064 and 0.087 for q = 0.10. The marginal 95% pair's rate is 0.13 and 0.22, and it misses 18% and 31% of the certified atoms, against 11% and 15% for the selective pair. The console is `validation/sieve_gate.txt`.

`validation/conj_shadow.py` checks three statements about the default of `conj_shadow`, each at 0.5 and at 0.9 on the same rows. What 0.5 gains: one planted atom on a 0/1 column, about 4 standard errors strong on S2, is certified in 0.630 of 200 worlds at 0.5 against 0.120 at 0.9, and a cut near a planted cut of a continuous column in 0.305 against 0.060. What it costs: a planted conjunction that covers 0.6 of one of its parts is certified by name in 0.900 of 200 worlds at 0.9 and is built in none at 0.5, where the part it covers is certified in every world. The error rate: on 600 worlds of pure noise the share with a certified atom is 0.110 at 0.5 and 0.102 at 0.9 for q = 0.10, a difference of 0.008 with a paired standard error of 0.013, and on the four planted worlds the mean share of certified atoms that use no planted column is between 0.050 and 0.090 at either value. The console is `validation/conj_shadow.txt`, seeded and without timings. It takes about twenty-five minutes on two cores.

## Guarantees, estimates, and caveats

- **Controlled:** the FDR of the claims ledger, by BH(q) over a single selection-conditional S2 pass. **Exact:** every `#exact` quantity is an arithmetic fact of the artifact (and sample): structural zeros, masses, prices, off-rule bit-identity.
- **Float32 is the write-back resolution:** appended-tree coefficients are stored as float32 by the native format; certification tolerances (structural ≤ 1e-4, behavioral ≤ 1e-3) state this rather than hide it. Measured values are orders of magnitude below the gates.
- **Estimates are labeled:** holdout deltas carry CIs; the sieve's penumbra, toll bounds, spotlight, and M_C are plug-in quantities with disclosed proxies; ridge* is a hindsight benchmark for the frame-blind class, not a deployable model.
- **The limits panel is non-removable:** no proxy claim, no causal claim, no off-distribution claim, no fairness-of-outcomes claim: certified absence of named rule families in the file at the stated hash, and nothing more.
- **`refit_scope='train'`** re-uses S2 in the sieve's refit and carries a residual selection-optimism term (measured small); `'s2'` avoids it; both rows print.
- **Verifier independence is a checked property,** not a promise (see the firewall and mutation suites above).

## Not in this release

lightgbm adapter; sealed PDF export (the HTML certificate binds to the same bundle); behavioral probe for `involving` clauses (structural only); refit surgery mode (excise only); vertical report packs; NaN-aware transported audit (R-07 declared instead).

# B1 · You screened 300 columns. Which effects survive?

The everyday disaster: scan hundreds of candidate features (signals, biomarkers, factors), keep what looks strong, publish the list, and half of it is selection noise, because the same data that *chose* the effects also *graded* them. The sieve is built to make that impossible: it proposes on one half (S1), certifies with **one** OLS pass on the reserved half (S2) under [BH(q)](../glossary.md#fdr-and-bhq), and every quoted effect, CI, t, p comes from that single [selection-conditional](../glossary.md#selection-conditional) pass.

Here: 300 columns, 296 pure noise, four planted effects: three thresholds and one conjunction.

```python
"""B1 -- you screened 300 candidate columns; which effects survive?
296 are pure noise; four effects are planted (three thresholds, one conjunction)."""
import numpy as np
import pandas as pd
from provable import CertifiedDiscovery

rng = np.random.default_rng(0)
n = 6000
X = pd.DataFrame(rng.normal(0, 1, (n, 300)), columns=[f'x{j}' for j in range(300)])
y = (0.50 * (X['x7'] >= 0.6) - 0.45 * (X['x23'] >= 0.0) + 0.40 * (X['x55'] >= 1.0)
     + 0.60 * ((X['x101'] >= 0.3) & (X['x148'] >= 0.3)) + rng.normal(0, 1.0, n)).values

cd = CertifiedDiscovery(stability_reps=8, seed=0)
report = cd.run(X, y)
```

Output (the report prints itself; halo, performance, theory panel and dark-mass ledger trimmed here; [B4](b4-darkmass.md) reads those):

```text
================ certified-discovery report ================
+------+------+------+--------+-----------+-------------------------------------------------------------------------------------+------------+--------+---------+
|    N |   S1 |   S2 |   test |   P atoms | pool composition                                                                    | task       |   seed | refit   |
|------+------+------+--------+-----------+-------------------------------------------------------------------------------------+------------+--------+---------|
| 6000 | 2250 | 2250 |   1500 |      3272 | {'guideline': 0, 'cut': 2400, 'cart': 715, 'onehot': 0, 'harvest': 40, 'conj': 117} | regression |      0 | train   |
+------+------+------+--------+-----------+-------------------------------------------------------------------------------------+------------+--------+---------+

-- sieve (RS proposal on S1: nu=0.50, R=4, entry |t|>=2.0) --
+---------+-------+---------+----------+-----------+
|   round |   new |   union |   S1 mse |   max |t| |
|---------+-------+---------+----------+-----------|
|       1 |   300 |     300 |  0.81938 |      9.11 |
|       2 |    90 |     390 |  0.63063 |      5.53 |
|       3 |    22 |     412 |  0.55548 |      3.16 |
|       4 |    14 |     426 |  0.51684 |      2.33 |
+---------+-------+---------+----------+-----------+

-- certification (one OLS pass on S2, BH q=0.10 over partial-t) --
+------+---------+--------+----------+---------+-----------+-----------+-------------+-------------+------------+----------+----------+----------+
|    P |   union |   core |   k cert |   entry |   use bar |   z(khat) |   zbar core |   zbar pool |   sqrt2lnP |   min|t| |   med|t| |   max|t| |
|------+---------+--------+----------+---------+-----------+-----------+-------------+-------------+------------+----------+----------+----------|
| 3272 |     426 |    120 |        3 |       2 |         1 |      3.02 |        3.34 |        4.17 |       4.02 |     3.75 |     6.89 |     8.39 |
+------+---------+--------+----------+---------+-----------+-----------+-------------+-------------+------------+----------+----------+----------+

-- certified claims (S2 one-pass partial effects; raw predicate scale; top 15 by p; selective intervals at alpha_sel = khat*q/m = 0.0025, FCR) --
+----------------+---------+----------+-------------+-------------+------+----------+-----------+-------+-------+
| atom           | src     |   effect |   ci_lo_sel |   ci_hi_sel |    t |        p | tier      |   f_A |   f_F |
|----------------+---------+----------+-------------+-------------+------+----------+-----------+-------+-------|
| x7>=0.586337   | harvest |   0.484  |      0.3095 |      0.6585 | 8.39 | 8.38e-17 | invariant |  1    |  1    |
| x55>=0.991179  | cart    |   0.4126 |      0.2313 |      0.5939 | 6.89 | 7.3e-12  | invariant |  1    |  1    |
| x101>=0.128156 | cut     |   0.1677 |      0.0323 |      0.3031 | 3.75 | 0.000182 | fragile   |  0.25 |  0.88 |
+----------------+---------+----------+-------------+-------------+------+----------+-----------+-------+-------+

-- residual scan on train after certified core (marginal |t|, sigma_r-studentized) --
+----------------+---------+--------------------+
| |t| band       |   atoms |   mass sum(t^2-1)+ |
|----------------+---------+--------------------|
| (0, 1]         |    2009 |                0   |
| (1, 2]         |     963 |             1033.3 |
| (2, 4.16924]   |     272 |             1488.4 |
| (4.16924, inf] |      28 |             1309.6 |
+----------------+---------+--------------------+
(… halo, performance, theory panel, dark-mass ledger, predicted-vs-observed trimmed …)

PHASE: II-b (estimated frame-blind margin M_C <= 0); engine lead 0.0601 vs in-span toll cap 0.536 (excess, if any, = off-span wall D_perp + proxy slack)
stability: B=8 replicates, certified-set sizes [5, 5, 5, 5, 4, 5, 6, 4]
elapsed: 23.6s
```

## Reading it

Out of 3,272 candidate atoms built from 300 columns, the ledger certifies **three claims**. `x7>=0.586` and `x55>=0.991` sit on the planted thresholds 0.6 and 1.0 to within the dictionary's grid, effects within a CI of the planted 0.50 and 0.40, **invariant** across all 8 replicates. `x101>=0.128` is the conjunction's footprint certified as a main effect: real family, [fragile](../glossary.md#stability-tiers) identity (`f_A=0.25`, `f_F=0.88`). The sieve knows *something* lives at x101, and says out loud that it hasn't pinned the exact cell. None of the 296 noise columns certified.

## Where is x23?

The fourth planted effect, `x23 >= 0.0` at −0.45, is missing, and the instrument does not hide it. Look inside the S2 pass:

```python
import numpy as np
tv = np.asarray(cd.core_res_.tvalues)[1:]
for pos, j in enumerate(cd.core_):
    if cd.atom_names_[j].startswith('x23>=') and '&' not in cd.atom_names_[j]:
        print(f"{cd.atom_names_[j]:18s} S2 partial t = {tv[pos]:+.2f}")
```

```text
x23>=0.143936      S2 partial t = -2.37
x23>=-0.117574     S2 partial t = -2.61
```

The dictionary carried two near-duplicate cuts straddling the true 0.0 threshold; **both** entered the core, and the effect's evidence split between them: two partial t's of −2.4 and −2.6 where one representative would have carried ≈ −7. BH grades *identities*, not families, and declined both. That is the conservative direction: the certified list stays clean; the miss is priced, not papered over.

And the report announces it, twice. The residual scan shows **28 atoms above the certification bar** (mass 1310) still uncertified, and the completion check in the theory panel reads `< entry: False | < zbar: False`, the instrument's own statement that signal remains beyond this ledger. The stability line agrees: replicate certified-set sizes run 4–6 against the primary 3: different splits resolve the split-evidence tie differently. A `PASS`-shaped silence would have been a lie; this is a refusal to overclaim, with the leftover located.

## What's guaranteed

The FDR of the three-claim ledger at q = 0.10, controlled by BH over one selection-conditional S2 pass, full stop. Not guaranteed: completeness. The diagnostics exist precisely because the guarantee is one-sided.

---

*What the papers add*: Paper 3 is the theory of this page's second half: why a procedure misses (search effort, data shortage, or geometry), what each miss would cost in rows to buy back (the naive quote overprices ~3×), and which misses can never be bought at any budget: [SSRN 7247305](https://doi.org/10.2139/ssrn.7247305) (archived: [Zenodo 21819925](https://doi.org/10.5281/zenodo.21819925)).

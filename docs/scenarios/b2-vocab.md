# B2 · The truth your vocabulary cannot say

A claims ledger can only certify what its vocabulary can *name*. The default dictionary speaks in `>=` cuts, and plenty of real effects live elsewhere: in a **low tail**, or in an **interior band** ("moderate values of b are penalized"). The world below has exactly one fact: a −0.8 effect on the middle quintile of `b`. Watch the same data through two vocabularies.

```python
"""B2 -- the truth is an INTERIOR band. Same data, two vocabularies:
default (>= cuts only) vs v0.2 (band_conj + le_cuts, with core dedup)."""
import numpy as np
import pandas as pd
from provable import CertifiedDiscovery

rng = np.random.default_rng(9)
n = 4000
X = pd.DataFrame(rng.normal(0, 1, (n, 15)), columns=[f'x{j}' for j in range(15)])
X['a'], X['b'] = rng.normal(0, 1, n), rng.normal(0, 1, n)
lo, hi = X['b'].quantile(0.4), X['b'].quantile(0.6)
y = (-0.8 * ((X['b'] > lo) & (X['b'] <= hi)) + 0.3 * rng.normal(size=n)).values   # one fact

off = CertifiedDiscovery(seed=3, verbose=False)
r_off = off.run(X, y)
print(f"-- default vocabulary: k = {r_off['certification']['k']} --")
print(off.claims_[['atom', 'src', 'effect', 'ci_lo', 'ci_hi', 't', 'p']].to_string(index=False))

on = CertifiedDiscovery(seed=3, verbose=False, le_cuts=True, band_conj=True, core_dedup_r=0.95)
r_on = on.run(X, y)
print(f"\n-- extended vocabulary (le_cuts, band_conj, core_dedup_r=0.95): k = {r_on['certification']['k']} --")
print(on.claims_[['atom', 'src', 'effect', 'ci_lo', 'ci_hi', 't', 'p']].to_string(index=False))
```

Output:

```text
-- default vocabulary: k = 4 --
        atom src    effect     ci_lo     ci_hi          t            p
  b>=0.16873 cut  0.441588  0.365578  0.517598  11.396030 6.823487e-29
b>=-0.128257 cut -0.427672 -0.505616 -0.349728 -10.762987 4.657011e-26
b>=-0.429925 cut -0.366749 -0.441809 -0.291689  -9.584423 3.790734e-21
 b>=0.437474 cut  0.326530  0.252575  0.400484   8.660871 1.208631e-17

-- extended vocabulary (le_cuts, band_conj, core_dedup_r=0.95): k = 2 --
                        atom  src    effect     ci_lo     ci_hi          t            p
 (b>=-0.429925)&(b<=0.16873) conj -0.339429 -0.402942 -0.275916 -10.483131 7.547007e-25
(b>=-0.128257)&(b<=0.437474) conj -0.325293 -0.386441 -0.264145 -10.435166 1.208951e-24
```

## Reading it

**Default:** four true claims that spell one fact as a staircase: step down at −0.128, back up at +0.169, plus the shoulders at −0.43 and +0.44. Every claim is correct; each is a *difference boundary* of the band, and reconstructing "the middle quintile is penalized" from them is left to the reader. The claims are certified; the *statement you cared about* isn't in the ledger's language.

**Extended:** `band_conj=True` makes same-column `(b>=a)&(b<=b)` cells first-class atoms, and the ledger now speaks in bands: `(b>=-0.430)&(b<=0.169)` at **−0.339** and `(b>=-0.128)&(b<=0.437)` at **−0.325**. Neither is the planted quintile by itself. They overlap on `(b>=-0.128)&(b<=0.169)`, a cell that lies inside the planted quintile (about −0.25 to +0.25), and the fact is where they overlap. Two claims, read together. (The S2 pass shares the −0.8 between the two bands: −0.339 + (−0.325) ≈ −0.66 on the cell they share. Partial effects of overlapping cells add; the decomposition is honest, not a discrepancy.)

The wider concentric band `(b>=-0.430)&(b<=0.437)` is not in this dictionary. It covers a little over half of each of its parts, and the default builds a conjunction only when it covers less than half ([the shadow rule (`conj_shadow`)](../manual/sieve.md#conjunctions-and-the-shadow-rule)). `conj_shadow=0.9` restores the conjunctions of 0.14.0 and earlier.

Two mechanics worth knowing before you flip flags on your own data:

- **Flags off changes nothing.** All v0.2 vocabulary extensions (`le_cuts`, `band_conj`, engine path harvest) default off. When off, claims, report dict, and printed report are those of a run without them. The harvest of a default run did change once, with [harvest rows](../manual/sieve.md#harvest-rows).
- **A denser vocabulary needs the dedup.** `le_cuts` mirrors every `>=` cut as a `<=` twin (exact complements), and dense near-duplicates are how a family's S2 evidence gets split and killed ([B1's missing x23](b1-claims.md#where-is-x23) is that failure mode in the wild). `core_dedup_r` admits one representative per near-duplicate family at the core; the flags are designed to be used together.

**The diagnosis this page trains:** when the honest model underperforms, there are two different diseases: the lawful [toll](../glossary.md#toll) of certification, and a vocabulary that cannot span the signal. They have different fixes (more data vs. a richer dictionary), and the report's theory panel and [dark-mass ledger](b4-darkmass.md) tell you which one you have. Here the disease was vocabulary, and two flags cured it.

## What's guaranteed

Same guarantee, either vocabulary: FDR at q = 0.10 over one selection-conditional S2 pass. Extending the dictionary changes what is *nameable*, never what "certified" means.

---

*What the papers add*: the toll theorems (honesty's cost bounded above and below), and the two-diagnoses result: lawful price vs. vocabulary failure, and how the instrument distinguishes them: Paper 2, [SSRN 7247302](https://doi.org/10.2139/ssrn.7247302) (archived: [Zenodo 21819895](https://doi.org/10.5281/zenodo.21819895)).

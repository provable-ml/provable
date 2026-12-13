# A→B · Found in the model. Is it in the world?

*Continues the running example from [A1](a1-read.md). This page is where the two workflows meet.*

[A2](a2-audit.md) found two rule families in the artifact: `age × group_A` (mass 0.1755) and `util × tenure` (mass 0.0077). An audit stops at the file: presence in the model. The sieve asks the data directly: which patterns does the *world* certify? Because both workflows speak the same [atom](../glossary.md#atoms) vocabulary, the audit's finding and the sieve's claim are comparable objects.

```python
from provable import CertifiedDiscovery

cd = CertifiedDiscovery(stability_reps=8, seed=0, verbose=False)
report = cd.run(X, y)
print(f"k certified = {report['certification']['k']} of P = {report['certification']['pool']} atoms  (FDR q = 0.10, B = 8 stability replicates)\n")
cols = ['atom', 'src', 'effect', 'ci_lo', 'ci_hi', 't', 'p', 'tier', 'f_A']
print(cd.claims_[cols].to_string(index=False))
```

Output:

```text
k certified = 11 of P = 293 atoms  (FDR q = 0.10, B = 8 stability replicates)

                     atom     src    effect     ci_lo     ci_hi          t             p        tier   f_A
               group_A>=1     cut -0.801641 -0.862006 -0.741276 -26.037841 4.664117e-136   invariant 1.000
(group_A>=1)&(age>=34.75)    conj  0.733760  0.620703  0.846817  12.725187  3.021682e-36   invariant 1.000
          income>=22.6678     cut  0.077026  0.045944  0.108108   4.858874  1.235719e-06   invariant 1.000
              util>=0.672     cut -0.089911 -0.129436 -0.050385  -4.460103  8.466084e-06     fragile 0.375
           income>=45.495    cart  0.085678  0.040439  0.130917   3.713310  2.079591e-04 span-stable 0.500
              util>=0.146 harvest -0.075087 -0.115597 -0.034577  -3.634226  2.830803e-04     fragile 0.125
          income>=60.5333     cut  0.087548  0.034062  0.141033   3.209361  1.343091e-03     fragile 0.000
 (age>=38.6)&(group_A>=1)    conj  0.184650  0.063847  0.305453   2.996959  2.747250e-03 span-stable 0.000
            income>=30.91     cut  0.043612  0.014289  0.072936   2.916070  3.568682e-03 span-stable 0.750
             util>=0.2655    cart -0.106901 -0.181202 -0.032599  -2.820916  4.817378e-03     fragile 0.000
            tenure>=25.35    cart  0.091437  0.027287  0.155587   2.794678  5.225240e-03     fragile 0.500
```

## Reading it

**The audited pattern is in the world.** The top two claims are `group_A>=1` at **−0.802** and `(group_A>=1)&(age>=34.75)` at **+0.734**, both [invariant](../glossary.md#stability-tiers), certified in the primary split and in all 8 replicates (`f_A = 1.000`). That is the `>=`-vocabulary spelling of the planted `−0.8 · (age<35 & group_A)`: penalize the group, refund the over-35 members. The sieve recovered the penalty at the world's own coefficient and most of the refund at the world's own threshold, from raw data: the same cell boundary the audit's profile located in the file (`age>=34.8`). The rest of the refund sits in a neighbouring cell of the same family, `(age>=38.6)&(group_A>=1)` at +0.185, which is not a stable identity (`f_A = 0.000`). Model and world agree, and now you hold both halves: certified presence in the artifact, certified presence in the data.

**The incidental pattern is not, certifiably so at this budget.** The audit gave `util × tenure` 7.2% of model variance; here, no util–tenure conjunction is certified at all. `util` and `tenure` appear only as separate cuts, and none of those is invariant. Which brings us to the honest part:

**The bottom of a q = 0.10 ledger is supposed to look like this.** [BH(q = 0.10)](../glossary.md#fdr-and-bhq) stamps a list on which at most ~10% of claims are expected to be flukes; with k = 11, that budget is ~1.1 claims, and they will live at the low-t end. Three rows are the sharpest lesson on the page: `income>=60.5333`, `(age>=38.6)&(group_A>=1)` and `util>=0.2655` are certified in the primary split and **replicated in zero of eight** (`f_A = 0.000`). The FDR guarantee held (it prices a fluke rate, it does not forbid flukes), and the stability tiers are the instrument telling you *which rows to lean on*. Invariant rows are load-bearing; fragile rows are the risk you paid for. (The income staircase, four cuts, all positive, is the sieve spelling a small linear effect in steps. Its lowest cut is invariant and the three above it are not: the family is real, the identities are not settled.)

## What's guaranteed

The FDR of the ledger, at q = 0.10, from one [selection-conditional](../glossary.md#selection-conditional) OLS pass on the reserved half. Tiers are descriptive replication frequencies (`f_A` identity, `f_F` family), not additional probability claims. And the standing limit from A2 applies with full force in reverse: certified association in the data is still not causation, and absence from this ledger is absence *at this budget and vocabulary*, not proof of absence; [B1](b1-claims.md) meets that head-on.

---

*What the papers add*: tier→truth calibration as a cross-instrument pedigree (graded on planted ground truth), and near-duplicate families as the geometry behind fragile identities: Papers 2–3, [SSRN 7247302](https://doi.org/10.2139/ssrn.7247302) (archived: [Zenodo 21819895](https://doi.org/10.5281/zenodo.21819895)), [10.5281/zenodo.21819925](https://doi.org/10.5281/zenodo.21819925).

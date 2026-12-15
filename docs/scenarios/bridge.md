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
k certified = 15 of P = 103 atoms  (FDR q = 0.10, B = 8 stability replicates)

           atom     src    effect     ci_lo     ci_hi          t            p        tier   f_A
     group_A>=1     cut -0.209947 -0.241893 -0.178002 -12.885547 4.099699e-37   invariant 1.000
     age>=34.75    cart  0.278824  0.227142  0.330506  10.577896 9.593326e-26   invariant 1.000
  tenure>=25.35    cart  0.131608  0.090488  0.172729   6.275260 3.939331e-10 span-stable 0.500
   tenure>=4.85    cart  0.104775  0.062803  0.146748   4.894432 1.032587e-06 span-stable 0.875
 income>=45.495    cart  0.105447  0.060954  0.149939   4.646765 3.502104e-06 span-stable 0.750
  income>=30.91     cut  0.065457  0.035316  0.095598   4.258025 2.119220e-05 span-stable 0.125
   util>=0.7325    cart -0.074820 -0.113711 -0.035928  -3.771933 1.647956e-04 span-stable 0.000
   tenure>=19.9     cut  0.078824  0.036384  0.121264   3.641581 2.750816e-04 span-stable 0.250
income>=60.5333     cut  0.097117  0.036882  0.157352   3.161197 1.585292e-03 span-stable 0.125
   util>=0.2655    cart -0.061997 -0.106450 -0.017545  -2.734549 6.279541e-03 span-stable 0.000
    util>=0.146 harvest -0.077571 -0.134052 -0.021090  -2.692792 7.121030e-03 span-stable 0.125
  income>=18.12     cut  0.054216  0.012607  0.095826   2.554699 1.067194e-02     fragile 0.000
tenure>=10.3667     cut  0.057154  0.011268  0.103041   2.442139 1.465204e-02 span-stable 0.375
   util>=0.4955    cart -0.078078 -0.145311 -0.010844  -2.276909 2.285462e-02 span-stable 0.750
     util>=0.89     cut -0.054324 -0.105826 -0.002821  -2.068062 3.871103e-02     fragile 0.625
```

## Reading it

**At the defaults, the audited pattern is in the world as its two parts.** The top two claims are `group_A>=1` at **−0.210** and `age>=34.75` at **+0.279**, both [invariant](../glossary.md#stability-tiers), certified in the primary split and in all 8 replicates (`f_A = 1.000`). These are the two ingredients of the planted `−0.8 · (age<35 & group_A)`, and the age cut sits on the cell boundary the audit's profile located in the file (`age>=34.8`). The interaction itself is not on the ledger. No claim joins the two columns, so the ledger reads as a penalty on the whole group and a premium above 35 for everyone.

The reason is the default dictionary. A conjunction is built only when it covers less than half of each of its parts ([the shadow rule (`conj_shadow`)](../manual/sieve.md#conjunctions-and-the-shadow-rule)). The over-35 members are about three quarters of group A, so the cell `(group_A>=1)&(age>=34.75)` is not built, and the run certifies its parts. Each part is true on average and names the wrong shape: −0.210 is the planted −0.8 spread over a group of which a little over a quarter is under 35. Model and world agree on the two columns and on the boundary, and not yet on the shape.

The audit named the shape, a cell that covers most of group A. `conj_shadow=0.9` restores the conjunctions of 0.14.0 and earlier, this cell among them:

```python
cd_09 = CertifiedDiscovery(stability_reps=8, seed=0, verbose=False, conj_shadow=0.9)
report_09 = cd_09.run(X, y)
print(f"k certified = {report_09['certification']['k']} of P = {report_09['certification']['pool']} atoms  (FDR q = 0.10, B = 8 stability replicates)\n")
print(cd_09.claims_[cols].to_string(index=False))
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

**With the keyword, the interaction is on the ledger.** The top two claims are now `group_A>=1` at **−0.802** and `(group_A>=1)&(age>=34.75)` at **+0.734**, both invariant (`f_A = 1.000`). That is the `>=`-vocabulary spelling of the planted `−0.8 · (age<35 & group_A)`: penalize the group, refund the over-35 members. The sieve recovered the penalty at the world's own coefficient and most of the refund at the world's own threshold, from raw data: the same cell boundary the audit's profile located in the file (`age>=34.8`). The rest of the refund sits in a neighbouring cell of the same family, `(age>=38.6)&(group_A>=1)` at +0.185, which is not a stable identity (`f_A = 0.000`). Model and world agree, and now you hold both halves: certified presence in the artifact, certified presence in the data.

**Two runs are two ledgers.** Each of the two holds its own q = 0.10. Reading them together, or keeping one after seeing both, is covered by the sum of the two levels, 0.20, the additive bound of [C3](c3-book.md). The same holds when the choice comes from a model fitted on these same rows, as the audit's does on this page. To stay at 0.10, set the keyword from what you knew before the panel, and certify once.

**The incidental pattern is on neither ledger.** The audit gave `util × tenure` 7.2% of model variance. No util–tenure conjunction is certified in either run. `util` and `tenure` appear only as separate cuts, and none of those is invariant. Which brings us to the honest part:

**The bottom of a q = 0.10 ledger is supposed to look like this.** [BH(q = 0.10)](../glossary.md#fdr-and-bhq) stamps a list on which at most ~10% of claims are expected to be flukes; with k = 15 on the default ledger, that budget is ~1.5 claims, and they will live at the low-t end. Three of its rows are the sharpest lesson on the page: `util>=0.7325`, `util>=0.2655` and `income>=18.12` are certified in the primary split and **replicated in zero of eight** (`f_A = 0.000`). The second ledger has three such rows of its own. The FDR guarantee held (it prices a fluke rate, it does not forbid flukes), and the stability tiers are the instrument telling you *which rows to lean on*. Invariant rows are load-bearing; fragile rows are the risk you paid for. (The income staircase of the default ledger, four cuts, all positive, is the sieve spelling a small linear effect in steps. None of the four is invariant: the family is real, the identities are not settled.)

## What's guaranteed

The FDR of each ledger, at q = 0.10, from one [selection-conditional](../glossary.md#selection-conditional) OLS pass on the reserved half, and 0.20 for the two read together. Tiers are descriptive replication frequencies (`f_A` identity, `f_F` family), not additional probability claims. And the standing limit from A2 applies with full force in reverse: certified association in the data is still not causation, and absence from this ledger is absence *at this budget and vocabulary*, not proof of absence; [B1](b1-claims.md) meets that head-on.

---

*What the papers add*: tier→truth calibration as a cross-instrument pedigree (graded on planted ground truth), and near-duplicate families as the geometry behind fragile identities: Papers 2–3, [SSRN 7247302](https://doi.org/10.2139/ssrn.7247302) (archived: [Zenodo 21819895](https://doi.org/10.5281/zenodo.21819895)), [10.5281/zenodo.21819925](https://doi.org/10.5281/zenodo.21819925).

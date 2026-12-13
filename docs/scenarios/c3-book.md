# C3 · What does my book guarantee?

*A fresh `batch_book`; [C1](c1-certify.md)'s single-entry book is the degenerate case.*

A book is an account. One rule always holds: the realized error level of the active book is at most the sum of its certificates' levels, the additive bound. A second, sharper discipline holds when you quote each batch's level from the book *before* running it: the online batch step-up, under which the union FDP sits at the account target at every step.

```python
import numpy as np, pandas as pd
import provable as pv
from provable import certificates as ct


def world(i, n=6000):
    """Batch i: a fresh panel with its own planted threshold rules."""
    rng = np.random.default_rng(100 + i)
    X = pd.DataFrame(rng.normal(size=(n, 6)), columns=[f"b{j}" for j in range(6)])
    y = 0.8 * (X["b0"] >= 0.4) - 0.6 * (X[f"b{i}"] >= -0.2) + rng.normal(size=n)
    return X, y


led = ct.Ledger("batch_book", budget=0.10)
for i in (1, 2, 3):
    lv = led.next_level(1)
    X, y = world(i)
    rep = pv.certify(X, y, q=lv, ledger=led, dataset_tag=f"batch{i}", seed=0)
    print(f"batch {i}: quoted level {lv:.4f} -> khat {rep.state['khat']}")
print()
print(led.statement().render())
print()
print("combine_batches:", led.combine_batches())
```

```text
batch 1: quoted level 0.0608 -> khat 1
batch 2: quoted level 0.0304 -> khat 2
batch 3: quoted level 0.1182 -> khat 3

-- ledger statement: batch_book --
+--------------------------------------------+---------+
| budget (target)                            |  0.1    |
| charged (additive, active book)            |  0.2094 |
| reserved (registered charges open)         |  0      |
| remaining                                  | -0.1094 |
| active certificates                        |  3      |
| voided                                     |  0      |
| unknown-lineage items (not budget-bearing) |  0      |
+--------------------------------------------+---------+
-- active certificates --
+---------------------+---------+-------------+---------+--------------------------------------------------+
| id                  | kind    | guarantee   |   level | claim                                            |
|---------------------+---------+-------------+---------+--------------------------------------------------|
| CD-E6F1FB228DFDFED6 | carrier | FDR         |  0.0608 | certified carrier: 1 of 35 core members at FDR q |
| CD-40DB03735FF7C689 | carrier | FDR         |  0.0304 | certified carrier: 2 of 44 core members at FDR q |
| CD-B0258E788E2EE1F5 | carrier | FDR         |  0.1182 | certified carrier: 3 of 38 core members at FDR q |
+---------------------+---------+-------------+---------+--------------------------------------------------+

combine_batches: {'target': 0.1, 'batches': [{'n': 35, 'level_used': 0.060792710185402665, 'level_prescribed': 0.060792710185402665, 'R': 1, 'R_plus': 2}, {'n': 44, 'level_used': 0.030396355092701333, 'level_prescribed': 0.01554359067240409, 'R': 2, 'R_plus': 3}, {'n': 38, 'level_used': 0.1182080475827274, 'level_prescribed': 0.031885065466393574, 'R': 3, 'R_plus': 4}], 'fdp_hat': 0.09794381085425985, 'conforms': False, 'guarantee': 'levels deviate from the batch step-up schedule; governing bound is additive: union FDP <= 0.2094 (M2 Prop 6.1)', 'additive_level': 0.2093971128608314}
```

Read the statement first: three active certificates, charged 0.2094 against a 0.10 target, remaining negative. This book *deviated*: the demo quoted levels without declaring the coming batch's test count, so the levels used drift from the schedule's prescription. `combine_batches` is the audit: it recomputes the prescribed level per batch from the realized history, reports `conforms: False`, and states the governing bound, which falls back to the additive sum (union FDP at most 0.2094). Deviation is detected, never papered over; a conforming book (quote with the upcoming batch's test count, levels match the prescription) carries the union guarantee at target with the FDP estimate alongside. The suite's simulation locks are the conformance witness.

Two more account objects, on a clean book:

```python
reg = ct.Ledger("reg_book", budget=0.05)
vocabulary = ["b0>=0.4 [batch1]", "b1>=-0.2 [batch1]"]
rid = reg.reserve(0.02, note="registered follow-up", vocabulary=vocabulary)
print(f"reserved 0.02 over a {len(vocabulary)}-member vocabulary; per-claim bar = 0.02/{len(vocabulary)} = {0.02 / len(vocabulary):g}")
print("claim in vocabulary, p=0.004     :", reg.claim_registered(rid, "b0>=0.4 [batch1]", 0.004))
print("claim outside vocabulary, p=1e-9 :", reg.claim_registered(rid, "b5>=1.0 [batch1]", 1e-9))
reg.note("registered follow-up validated on fresh 2026 rows")
print()
print(reg.statement().render())
```

```text
reserved 0.02 over a 2-member vocabulary; per-claim bar = 0.02/2 = 0.01
claim in vocabulary, p=0.004     : {'reservation': 'RES-0001', 'member': 'b0>=0.4 [batch1]', 'p': 0.004, 'bar': 0.01, 'vocabulary_size': 2, 'valid': True, 'lineage_free': True, 'source': 'M2 Prop 6.3', 'reason': 'valid at the per-pair bar'}
claim outside vocabulary, p=1e-9 : {'reservation': 'RES-0001', 'member': 'b5>=1.0 [batch1]', 'p': 1e-09, 'bar': 0.01, 'vocabulary_size': 2, 'valid': False, 'lineage_free': True, 'source': 'M2 Prop 6.3', 'reason': 'member not in the registered vocabulary'}

-- ledger statement: reg_book --
+--------------------------------------------+------+
| budget (target)                            | 0.05 |
| charged (additive, active book)            | 0    |
| reserved (registered charges open)         | 0.02 |
| remaining                                  | 0.03 |
| active certificates                        | 0    |
| voided                                     | 0    |
| unknown-lineage items (not budget-bearing) | 0    |
+--------------------------------------------+------+
-- notes --
  registered follow-up validated on fresh 2026 rows
```

The reservation with a vocabulary is the registered charge: fix the member/row-set pairs in advance, and any claim at p at most alpha over the vocabulary size is valid under arbitrary reuse, order, and lineage, the one guarantee re-testing cannot break. A claim outside the vocabulary is refused, whatever its p: the second claim line has p = 1e-9 and comes back `valid: False`. A `reserve` without a vocabulary is a plain hold. Notes are append-only provenance, rendered in the statement, inert to the account. Grades, the third statement section a working book accumulates, are [C5](c5-grade.md)'s subject.

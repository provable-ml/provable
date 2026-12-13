# C1 · From a panel to a citable claim

*Opens the C track: the certificate layer over the sieve of [B1](b1-claims.md). This page's `demo_book` is reused by C2 and C3.*

You ran a study. The sieve certified something. Now you want the result to be *citable*: a record that states exactly what was claimed, at what error rate, over which family, tested on which rows, so that a later reader, or a later you, can reuse it without silently re-spending the data. `certify` is the one-call form: it runs the instrument of [B1](b1-claims.md), issues a [certificate](../manual/certificates.md) into a book, and returns the standard report.

```python
import numpy as np, pandas as pd
import provable as pv

rng = np.random.default_rng(0)
X = pd.DataFrame(rng.normal(size=(6000, 8)), columns=[f"x{i}" for i in range(8)])
y = 0.8 * (X["x0"] >= 0.6) - 0.7 * ((X["x1"] >= 0) & (X["x2"] >= 0)) + rng.normal(size=6000)

rep = pv.certify(X, y, q=0.10, ledger="demo_book", dataset_tag="demo", seed=0)
print(rep.render())
```

Output (provable 0.14.0, xgboost 3.4.0, seed 0; the structure is what to read, the exact decimals depend on your xgboost build):

```text
-- certify: standard report --
+----------------+------------------+
| manifest       |                  |
|----------------+------------------|
| x_sha          | b7961df3aa784bf8 |
| y_sha          | 51eb99d5af5c0096 |
| dictionary_sha | 0d71bc88931cfd3c |
| config_sha     | 1e43e0092612370e |
| instrument_sha | 24c914d9984b3ca1 |
| seed           | 0                |
| provable       | 0.14.0           |
+----------------+------------------+
+------+-----+--------+----------+--------+-----+
|    n |   P |   core |   k cert |   khat |   q |
|------+-----+--------+----------+--------+-----|
| 6000 | 286 |     79 |        2 |      2 | 0.1 |
+------+-----+--------+----------+--------+-----+
engine vs certified core (test R2): engine 0.1405 vs core 0.1763; lead -0.03577
-- certified claims (selective intervals at alpha_sel = khat*q/m = 0.00253; FCR) --
+--------------------------------+----------+---------+---------+-------------+-------------+--------+-----------+
| atom                           |   effect |   ci_lo |   ci_hi |   ci_lo_sel |   ci_hi_sel |      t |         p |
|--------------------------------+----------+---------+---------+-------------+-------------+--------+-----------|
| (x1>=-0.152471)&(x2>=0.141445) |  -0.4637 | -0.7185 | -0.2089 |    -0.8565  |    -0.07091 | -3.569 | 0.0003664 |
| x0>=0.598249                   |   0.5617 |  0.2199 |  0.9035 |     0.03481 |     1.089   |  3.223 | 0.001288  |
+--------------------------------+----------+---------+---------+-------------+-------------+--------+-----------+
-- atom card (est; marginal per-atom effects on S2 and held-out test, never the proposal rows; net across cells via rep.core_fit()) --
+--------------------------------+-------------+-----------+-------------+----------+---------+------------+-----------+------------+--------------+
| atom                           |   direction |   fire_s2 |   fire_test |   eff_s2 |   se_s2 |   eff_test |   se_test |   agree_s2 |   agree_test |
|--------------------------------+-------------+-----------+-------------+----------+---------+------------+-----------+------------+--------------|
| x0>=0.598249                   |           1 |    0.2707 |       0.28  |   0.8109 | 0.05098 |     0.8747 |   0.06102 |     0.7143 |       0.7381 |
| (x1>=-0.152471)&(x2>=0.141445) |          -1 |    0.2453 |       0.246 |  -0.6233 | 0.05198 |    -0.593  |   0.0662  |     0.6612 |       0.6585 |
+--------------------------------+-------------+-----------+-------------+----------+---------+------------+-----------+------------+--------------+
-- penumbra (Thm 6a band; null floor subtracted, est) --
+-----------------+------------------+--------------+-------------+--------------------------------------+
|   raw band mass |   m0 (est nulls) |   null floor |   corrected | grade                                |
|-----------------+------------------+--------------+-------------+--------------------------------------|
|          192.55 |              236 |       113.08 |       79.47 | est: Storey null count at lambda=0.5 |
+-----------------+------------------+--------------+-------------+--------------------------------------+
ledger: 1 carrier certificate appended to demo_book (CD-D5B30DE107B075CE)
book after this run: charged 0.1000 of budget 0.1000, remaining 0.0000
```

## Reading it, block by block

**The manifest** pins what ran: content hashes of the data (`x_sha`, `y_sha`), the built [atom](../glossary.md#atoms) dictionary, the configuration, and the instrument's own source (`instrument_sha` is the sha of the facade module that produced this report). Two runs with the same manifest are the same experiment; any silent change to data, dictionary, config, or tooling moves a hash.

**The state line** is [B1](b1-claims.md)'s gate in six numbers: 6000 rows, a pool of 286 atoms, a core of 79 entering the one-pass S2 regression, and khat = 2 certified at BH q = 0.10.

**engine vs certified core** is one finding, printed every run: the free gradient-boosted engine against the frozen-dictionary certified core, on held-out test R2. Here the lead is *negative*: the certified two-atom core beats the engine, because this world really is two threshold rules and the engine spends capacity elsewhere. On real panels the lead is often positive; a large positive lead says mass is dark to the dictionary but visible to the engine, which is [B4](b4-darkmass.md)'s subject.

**The claims** are partial effects in one joint regression over the 79 core members, so they read jointly, not as standalone effects. The planted `x0` cut is recovered as one atom at the planted threshold. The planted `(x1>=0)&(x2>=0)` interaction is recovered as one conjunction cell next to the planted corner. Both partial effects (0.56 and −0.46) sit below the planted 0.8 and −0.7. That is normal: the dictionary proposes many near-duplicate shards of one true rule (the core holds five other `x0` cuts and eleven other `x1`, `x2` conjunction cells), and the joint pass shares the mass among them. Read families, not rows.

**Selective intervals** are the second CI pair, quoted when the outcome is not 0/1 (on a 0/1 outcome both pairs are withheld, see [the gate on a 0/1 outcome](../manual/sieve.md#gate-on-a-01-outcome)). The marginal `ci_lo, ci_hi` are ordinary 95% intervals and are biased for a *selected* set; `ci_lo_sel, ci_hi_sel` are at alpha_sel = khat·q/m, the FCR-calibrated level for claims that survived selection. Here khat·q/m = 2·0.10/79 ≈ 0.0025, so the selective intervals are *wider* than the marginal ones. When khat is large relative to m, alpha_sel can exceed 0.05 and the selective intervals come out *narrower*; both directions are correct, the level tracks the selection.

**The atom card** sits between the claims and the penumbra, labeled est and never budget-bearing. Its header is the contract: these are *marginal per-atom* effects (E[y | fired] minus E[y | not fired], with firing read on S2 and on held-out test, never on the proposal rows that selected the atoms), and the net across cells is `rep.core_fit()`, not a sum of card rows. The card is where the planted sizes show: read marginally, the `x0` cut is worth 0.81 on S2 and 0.87 on test against the planted 0.8, and the interaction cell −0.62 and −0.59 against the planted −0.7. When several certified cells overlap, a row firing more than one of them is one physical state, and only the certified tier's fitted value nets it. `rep.core_fit()` returns exactly that column (the certified tier is one OLS of the target on the certified atoms alone), and `rep.core_fit(X_new)` prices fresh rows through the stored dictionary. Declare `unit_cost=` in the certify call and the card adds a net line in the certified direction. Grading those committed directions later on fresh data is [C5](c5-grade.md).

**The corrected penumbra** takes [B4](b4-darkmass.md)'s raw evidence-band mass and subtracts the estimated null floor (a Storey null count times the exact per-null band mass). What remains is band mass above what pure noise would put there. With a data-adaptive dictionary part of that residue is selection mass from the dictionary build itself; the report's JSON carries that caveat in the block's `note` field.

**The book line** is the point of the exercise: one carrier [certificate](../manual/certificates.md) with a content-addressed id (`CD-…`), carrying the claim, the guarantee (FDR, q, the full core family with its p-vector), the fingerprinted test and proposal [lineage](../glossary.md#lineage), the certified support, and a Gram descriptor. The account is charged 0.10 of 0.10: the book's whole error budget is spent on this one family. [C3](c3-book.md) is about that account.

## The refusal you want

`certify` accepts the manifest you *expected*. On any mismatch it refuses before touching the book:

```python
try:
    pv.certify(X, y, q=0.10, ledger="demo_book", dataset_tag="demo", seed=0,
               expect_manifest={"x_sha": "0000000000000000"})
except pv.ManifestMismatch as e:
    print(f"ManifestMismatch: {e}")
print("register ops in demo_book/ledger.jsonl:",
      sum(1 for _ in open("demo_book/ledger.jsonl")))
```

```text
ManifestMismatch: refused before any ledger write: manifest mismatch (x_sha: expected 0000000000000000, saw b7961df3aa784bf8)
register ops in demo_book/ledger.jsonl: 1
```

The ledger still holds exactly the one certificate. Wire the previous run's manifest into the next run's `expect_manifest` and a changed input can never silently spend the book.

## What is guaranteed, and what is diagnostic

The guarantee is the gate's: expected false-discovery proportion at most q over the declared core family, on rows the selection never saw, plus FCR-calibrated intervals on the certified set. Everything else in the report, the engine comparison, the penumbra, the diagnostics inside `rep.engine`, is instrumentation: exact where marked `#exact`, estimated where marked `est`, and never part of the claim.

Two panels can be run against two books and reused later without either spending the other; when a certificate is consumed again, admission and pricing take over, which is [C2](c2-reuse.md). An empty run (khat = 0) issues nothing, charges nothing, and reports a refusal line; [B3](b3-refusal.md) is about what an empty run is worth.

# C5 · Did it work? Grade it.

*Synthetic world throughout; grading spends data, so what to grade on is a registration decision.*

A certificate pre-commits a family, effects, and directions. One later realization decides nothing; N firings against the committed direction at a quoted level decide something. `pv.grade` is that judgment as a verb: admission first, so spent rows refuse and the level is quoted by the book, then each certified cell is tested one-sided in its committed direction on its own firings on the new rows, and the scorecard is written to the book.

```python
import numpy as np, pandas as pd
import provable as pv
from provable import certificates as ct


def world(rng, n):
    """One world, drawn twice: a planted cut on g0 and a planted interaction of g1 and g2."""
    X = pd.DataFrame(rng.normal(size=(n, 8)), columns=[f"g{j}" for j in range(8)])
    y = 0.8 * (X["g0"] >= 0.5) - 0.7 * ((X["g1"] >= 0) & (X["g2"] >= 0)) + rng.normal(size=n)
    return X, y


rng = np.random.default_rng(1)
X, y = world(rng, 6000)
X_new, y_new = world(rng, 3200)

rep = pv.certify(X, y, q=0.10, ledger=ct.Ledger("grade_book", budget=0.10), dataset_tag="sim", seed=0)
print(f"certified: khat {rep.state['khat']}; committed directions {rep.certificate.guarantee.family['directions']}\n")
gr = pv.grade(rep.certificate, X_new, y_new, ledger="grade_book", level=0.05)
print(gr.render())
try:
    pv.grade(rep.certificate, X, y, ledger="grade_book", level=0.05)
except ct.FreshnessError as e:
    print(f"\ngrade on the certifying rows: REFUSED -- {str(e)[:92]} ...\n")
print(ct.Ledger("grade_book").statement().render())
```

```text
certified: khat 5; committed directions [1, -1, -1, -1, -1]

-- grade: CD-CA921F8D8DA47419 --
admission: FRESH; graded level 0.05 over k=5 cells; one-sided bar 0.01 per cell (bar = level/k)
+-------------------------------+-------------+-----------+-------------+--------------+---------+---------+-------------+-------------+---------------+
| atom                          |   direction |   n_fired |   fire_rate |   mean_fired |      se |   agree |   p_confirm |   p_reverse | verdict       |
|-------------------------------+-------------+-----------+-------------+--------------+---------+---------+-------------+-------------+---------------|
| g0>=0.422787                  |           1 |      1090 |     0.3406  |      0.5687  | 0.03375 |  0.7028 |   5.274e-64 |   1         | CONFIRMED     |
| (g1>=0.148753)&(g2>=0.130298) |          -1 |       596 |     0.1862  |     -0.4432  | 0.0431  |  0.6812 |   4.244e-25 |   1         | CONFIRMED     |
| g1>=-0.135271                 |          -1 |      1808 |     0.565   |     -0.05274 | 0.02627 |  0.5293 |   0.02236   |   0.9776    | NOT CONFIRMED |
| g2>=-0.133163                 |          -1 |      1732 |     0.5413  |     -0.04851 | 0.02766 |  0.5225 |   0.03973   |   0.9603    | NOT CONFIRMED |
| (g2>=0.745018)&(g0>=0.941366) |          -1 |       126 |     0.03938 |      0.4441  | 0.09716 |  0.3571 |   1         |   2.436e-06 | REVERSED      |
+-------------------------------+-------------+-----------+-------------+--------------+---------+---------+-------------+-------------+---------------+
scorecard: 2 CONFIRMED, 1 REVERSED, 2 NOT CONFIRMED. REVERSED is significant evidence against the original direction at the graded bar, not merely absence of confirmation.
book: entry appended to grade_book (see the grades section of the statement); this grade is budget-bearing.

grade on the certifying rows: REFUSED -- refused: certificate lineage meets the consuming rows. [certified carrier: 5 of 33 core memb ...

-- ledger statement: grade_book --
+--------------------------------------------+-------+
| budget (target)                            |  0.1  |
| charged (additive, active book)            |  0.15 |
| reserved (registered charges open)         |  0    |
| remaining                                  | -0.05 |
| active certificates                        |  1    |
| voided                                     |  0    |
| unknown-lineage items (not budget-bearing) |  0    |
+--------------------------------------------+-------+
-- active certificates --
+---------------------+---------+-------------+---------+--------------------------------------------------+
| id                  | kind    | guarantee   |   level | claim                                            |
|---------------------+---------+-------------+---------+--------------------------------------------------|
| CD-CA921F8D8DA47419 | carrier | FDR         |     0.1 | certified carrier: 5 of 33 core members at FDR q |
+---------------------+---------+-------------+---------+--------------------------------------------------+
-- grades (budget-bearing; each graded level charges the account unless it consumed a reservation) --
+---------------------+---------+-------+-----+-------------+------------+------------+---------------+
| certificate         |   level |   bar |   k |   confirmed |   reversed |   not conf | reservation   |
|---------------------+---------+-------+-----+-------------+------------+------------+---------------|
| CD-CA921F8D8DA47419 |    0.05 |  0.01 |   5 |           2 |          1 |          2 |               |
+---------------------+---------+-------+-----+-------------+------------+------------+---------------+
```

The graded object is deliberately the marginal when-fired mean, not the joint partial that certified the cell: the certificate committed a direction, and the grade asks whether fresh firings move that way. The bar is the graded level over the number of cells (or alpha over the vocabulary size under a registered reservation, the pre-registered form). Three verdicts: CONFIRMED, NOT CONFIRMED, and REVERSED, and the third is not the second: REVERSED means significant evidence *against* the original direction at the graded bar, a finding in its own right, and the render says so.

All three verdicts appear on this scorecard. The planted interaction comes back as a conjunction cell and two cuts, as on [C1](c1-certify.md). The planted `g0` cut and the conjunction cell inside the planted corner are CONFIRMED. The two cuts `g1>=-0.135` and `g2>=-0.133` move the committed way, at −0.05 each, and fall short of the bar: p of 0.022 and 0.040 against 0.01 per cell, so NOT CONFIRMED. The fifth cell, `(g2>=0.745)&(g0>=0.941)`, names nothing planted: the world above has no term in `g0` and `g2` together. It reads REVERSED. Its committed direction is negative, and its when-fired mean is +0.44, because every one of its firings also fires the planted `g0` cut.

Grading is budget-bearing. The admission step charges the account (or consumes the named reservation), the entry lands in the grades section of the statement, exactly as printed above, and grading the certifying rows refuses before any write. That cost is the point: a scorecard you can generate for free is a scorecard you can generate until it flatters you. Choose the grading data the way you would choose a holdout, once, and the book keeps you honest about it.

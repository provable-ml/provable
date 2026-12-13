# C2 · Can I use this certificate again?

*Continues [C1](c1-certify.md)'s `demo_book`. Run it in the same session as C1: it uses C1's report `rep`, its panel `X`, and its imports.*

A certificate is only worth issuing if reuse is priced. `pv.reuse` is the ledger's admit: hand it certificates and the lineage of the rows about to consume them, and it returns a verdict, the inflation of the pattern, and the pass level for the next test. Rows are declared as a lineage (source fingerprint, dataset tag, row ids, clock window); the [reference](../manual/certificates.md#lineage-and-freshness) has the fields. The helper `rows_of` below builds one for every row of a frame.

```python
from datetime import datetime, timezone
from provable import certificates as ct

EPOCH = datetime(1970, 1, 1, tzinfo=timezone.utc)


def rows_of(frame, tag, window=(EPOCH, EPOCH)):
    """The lineage of every row of a frame: source fingerprint, dataset tag, row ids, clock window."""
    sid, aliases = ct.source_identity(frame)
    return ct.Lineage.of(ct.Slice(source_id=sid, dataset_tag=tag, rows=frozenset(range(len(frame))), t0=window[0], t1=window[1], aliases=aliases))


cert = rep.certificate                                              # the certificate C1 issued into demo_book
rng = np.random.default_rng(2)
X2 = pd.DataFrame(rng.normal(size=(2000, 8)), columns=X.columns)    # rows the certificate never met

adm = pv.reuse([cert], rows_of(X2, "demo"), ledger="demo_book")
print(f"fresh rows          : {adm.verdict.label} | inflation {adm.inflation:g} | pass level {adm.level:g}")
try:
    pv.reuse([cert], rows_of(X, "demo"), ledger="demo_book")
except ct.FreshnessError as e:
    print(f"spent rows          : REFUSED -- {str(e)[:92]} ...")
adm3 = pv.reuse([cert], rows_of(X, "demo"), ledger="demo_book", on_stale="demote")
d = adm3.demotion[0]
print(f"spent rows, demote  : {adm3.verdict.label} | guarantee marked {d.status} (was {d.original_kind} at {d.original_level:g}) | rows shared: {sum(len(o['rows']) for o in d.overlap):,}")
adm4 = pv.reuse([cert], rows_of(X2, "demo_2"), ledger="demo_book")
print(f"new tag, same clock : {adm4.verdict.label} | named overlap: {adm4.overlap}")

day = lambda k: datetime(2025, 6, k, tzinfo=timezone.utc)
X1 = pd.DataFrame(rng.normal(size=(6000, 8)), columns=X.columns)    # a second panel, with a clock
y1 = 0.8 * (X1["x0"] >= 0.6) - 0.7 * ((X1["x1"] >= 0) & (X1["x2"] >= 0)) + rng.normal(size=6000)
clock_1 = (pd.Series(pd.date_range(day(1), day(30), periods=6000)),) * 2
cert_1 = pv.certify(X1, y1, q=0.10, ledger="book_1", dataset_tag="dataset_1", clock=clock_1, seed=0).certificate
rows_2 = rows_of(X2, "dataset_2", window=(day(17), day(24)))        # another dataset, overlapping dates
adm5 = pv.reuse([cert_1], rows_2, ledger="book_1")
flag = adm5.flagged()[0].dependence_flags[0]
print(f"clocked, cross-tag  : {adm5.verdict.label} | admitted: {adm5.admitted}")
print(f"                      tags {flag['tags']} | shared window {flag['window'][0]:%Y-%m-%d} to {flag['window'][1]:%Y-%m-%d}")
```

```text
fresh rows          : FRESH | inflation 1 | pass level 0.1
spent rows          : REFUSED -- refused: certificate lineage meets the consuming rows. [certified carrier: 2 of 79 core memb ...
spent rows, demote  : NOT FRESH | guarantee marked MISCALIBRATED (was FDR at 0.1) | rows shared: 4,500
new tag, same clock : FRESH | named overlap: []
clocked, cross-tag  : FRESH WITH DEPENDENCE FLAG | admitted: True
                      tags ('dataset_1', 'dataset_2') | shared window 2025-06-17 to 2025-06-24
```

Five lines, four verdicts. Fresh rows admit at inflation 1 with the pass level quoted by the book. The certifying rows refuse before anything is written: identity freshness is exact (row sets, not file names), so re-testing on spent data is a hard stop by default. Under `on_stale="demote"` the same call returns instead of raising: the verdict is NOT FRESH, and the guarantee travels marked MISCALIBRATED with the overlap recorded (here 4,500 rows, the proposal and test rows of the certifying run). You may proceed, and the record says what you did. The same fresh rows under a new dataset tag, with no clock window declared, are plain FRESH. The clocked pair is the cross-dataset case: identity-disjoint rows on a *different* dataset tag whose clock windows overlap admit as FRESH WITH DEPENDENCE FLAG, with the tags and window named. The flag reports and does not block: contemporaneous panels can share shocks, and the record carries that fact forward without pretending to price it. A certificate carries more than one slice, so more than one flag can be raised. The line prints the first, and here they all name the same window.

Two more verdicts exist. PEEKED is for rows a certificate's proposal saw through a counted holdout transcript, which is [C17](c17-peeked.md). UNKNOWN LINEAGE belongs to history: results that predate instrumentation enter through the unknown-lineage sentinel, are listed in the statement, and never bear budget or pass silently. [C4](c4-lint.md) shows the declared-record intake that produces them.

What reuse never does: recompute anything about the claim. Admission prices the *pattern* of data contact; the claim's own evidence is frozen in the certificate. Judging the claim on the new rows is a different verb with a different price, [C5](c5-grade.md).

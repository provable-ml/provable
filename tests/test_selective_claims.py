"""Selective intervals in the claims table of the sieve.

The claims are the atoms BH selected out of the tested family. A marginal 95% interval on a
selected atom under-covers: the atoms that pass are the ones whose estimates came out large.
Benjamini and Yekutieli (2005) restore the level on the selected set: with khat atoms
selected by BH at level q out of m, each interval is quoted at alpha_sel = khat*q/m, and the
expected share of the certified atoms whose interval misses its own partial effect, the
false coverage rate, is at most q.

The claims table of CertifiedDiscovery carries both pairs, the marginal one (ci_lo, ci_hi)
and the selective one (ci_lo_sel, ci_hi_sel), the level alpha_sel_ is on the object and in
the report, the printed report quotes the selective pair, and the front door reads the same
columns instead of computing them a second time. Checked here:

  values     the selective pair equals the S2 pass at alpha_sel, on the raw predicate scale.
  order      alpha_sel below 0.05 gives a pair that contains the marginal one, above 0.05 a
             pair inside it. Both happen: a small share of the family certified, or more
             than half of it.
  nothing    a run that certifies nothing has an empty claims table, no level and an
             unchanged report.
"""
import numpy as np
import pandas as pd
import pytest
import provable as pv
from provable.sieve import CertifiedDiscovery

N = 2400
FAST = dict(n_estimators=150, max_depth=3)
Q = 0.10
# every fixture fixes its dictionary without the engine (no harvest, no CART cuts, no
# conjunctions), so the family and the claims do not move with the xgboost version


def _small_share(seed=0):
    rng = np.random.default_rng(500 + seed)
    X = pd.DataFrame(rng.normal(size=(N, 30)), columns=[f'x{j+1}' for j in range(30)])
    y = 0.8 * (X['x1'] >= 0.3).values + rng.normal(size=N)
    return X, y, dict(seed=seed, verbose=False, xgb_params=FAST, forced_cuts={'x1': [0.3]}, interactions=False, n_harvest=0, cart_cuts=False)


def _large_share(seed=0):
    beta = np.array([0.9, 0.8, 0.7, 0.6, 0.5, 0.5])
    rng = np.random.default_rng(600 + seed)
    Xm = rng.normal(size=(N, 6)); X = pd.DataFrame(Xm, columns=[f'x{j+1}' for j in range(6)])
    y = (Xm >= 0).astype(float) @ beta + 0.5 * rng.normal(size=N)
    return X, y, dict(seed=seed, verbose=False, xgb_params=FAST, forced_cuts={f'x{j+1}': [0.0] for j in range(6)}, n_cuts=2, interactions=False, n_harvest=0, cart_cuts=False)


def _noise(seed=0):
    rng = np.random.default_rng(800 + seed)
    X = pd.DataFrame(rng.normal(size=(N, 6)), columns=[f'x{j+1}' for j in range(6)])
    return X, rng.normal(size=N), dict(seed=seed, verbose=False, xgb_params=FAST, interactions=False, n_harvest=0, cart_cuts=False)


@pytest.mark.parametrize('world', [_small_share, _large_share])
def test_selective_pair_is_the_s2_pass_at_alpha_sel(world):
    X, y, kw = world()
    cd = CertifiedDiscovery(**kw); cd.run(X, y)
    m = len(cd.core_)
    assert cd.khat_ >= 1 and cd.alpha_sel_ == pytest.approx(cd.khat_ * Q / m)
    assert cd.report_['certification']['alpha_sel'] == cd.alpha_sel_
    cols = list(cd.claims_.columns)
    assert cols[cols.index('ci_hi') + 1:cols.index('ci_hi') + 3] == ['ci_lo_sel', 'ci_hi_sel']
    ci = np.asarray(cd.core_res_.conf_int(alpha=cd.alpha_sel_))[1:]
    for _, row in cd.claims_.iterrows():
        pos = cd.core_.index(int(row['atom_id'])); sd = float(cd._sd[int(row['atom_id'])])
        assert row['ci_lo_sel'] == pytest.approx(ci[pos, 0] / sd) and row['ci_hi_sel'] == pytest.approx(ci[pos, 1] / sd)
        assert row['ci_lo_sel'] < row['effect'] < row['ci_hi_sel']
    assert [set(r) >= {'ci_lo', 'ci_hi', 'ci_lo_sel', 'ci_hi_sel'} for r in cd.report_['claims']] == [True] * len(cd.claims_)


def test_small_certified_share_gives_the_wider_pair():
    X, y, kw = _small_share()
    cd = CertifiedDiscovery(**kw); cd.run(X, y)
    assert cd.alpha_sel_ < 0.05
    c = cd.claims_
    assert (c['ci_lo_sel'] < c['ci_lo']).all() and (c['ci_hi_sel'] > c['ci_hi']).all()


def test_large_certified_share_gives_the_narrower_pair():
    X, y, kw = _large_share()
    cd = CertifiedDiscovery(**kw); cd.run(X, y)
    assert cd.alpha_sel_ > 0.05
    c = cd.claims_
    assert (c['ci_lo_sel'] > c['ci_lo']).all() and (c['ci_hi_sel'] < c['ci_hi']).all()


def test_nothing_certified_no_level_and_no_new_report_entry():
    X, y, kw = _noise()
    cd = CertifiedDiscovery(**kw); cd.run(X, y)
    assert cd.khat_ == 0 and len(cd.claims_) == 0 and cd.alpha_sel_ is None
    assert 'alpha_sel' not in cd.report_['certification'] and cd.report_['claims'] == []


def test_printed_report_quotes_the_selective_pair(capsys):
    X, y, kw = _small_share()
    cd = CertifiedDiscovery(**dict(kw, verbose=True)); cd.run(X, y)
    out = capsys.readouterr().out
    assert 'selective intervals at alpha_sel = khat*q/m = %.3g, FCR' % cd.alpha_sel_ in out
    head = next(line for line in out.splitlines() if line.startswith('| atom'))
    assert 'ci_lo_sel' in head and 'ci_hi_sel' in head and ' ci_lo ' not in head


def test_front_door_reads_the_same_columns():
    X, y, kw = _small_share()
    rep = pv.certify(X, y, q=Q, **{k: v for k, v in kw.items() if k != 'verbose'})
    cd = rep.cd
    assert rep.alpha_sel == cd.alpha_sel_
    assert list(rep.claims.columns) == list(cd.claims_.columns) and sum(c.startswith('ci_lo_sel') for c in rep.claims.columns) == 1
    pd.testing.assert_frame_equal(rep.claims, cd.claims_)
    assert 'ci_lo_sel' in rep.render()

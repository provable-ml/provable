"""The gate's p-value on a 0/1 outcome.

The gate tests every member of the forward core once on S2 and passes the p-values to BH. The
classical p-value of that OLS pass assumes one noise variance for every row. A 0/1 outcome has
variance p(1 - p): its noise is larger where its rate is higher. The classical p-value is then
too small for an atom nested in a cell with a higher rate, and for an atom with few rows on a
rare outcome, and such atoms pass above the stated level.

With gate='auto' (the default) an outcome whose values are all 0 or 1 is gated in score form:
the estimate is the same partial coefficient, the variance of its statistic is computed under
the atom's own null from the fitted rates of the model without the atom, and the tail is a
saddlepoint approximation read at the conservative end of the statistic's jump. Any other
outcome keeps the OLS gate, and the report then carries one check of its assumption. Checked
here:

  choice     'auto' picks the score gate on 0/1 and the OLS gate otherwise, an outcome in
             [0, 1] that is not 0/1 stays on OLS, 'score' refuses an outcome that is not 0/1.
  ols        gate='ols' returns the classical p-values of the S2 pass and their BH set, on a
             0/1 outcome as on any other.
  tail       on one cell against the rest, the score p-value sits between 0.9 and 1.6
             times the exact two-sided p-value of the count in the cell given the total, on
             rare counts in small cells where the normal tail is several times too small.
  nested     an atom nested in a high-rate cell: the score statistic is smaller than the
             classical one by about the ratio of the two standard deviations.
  level      a rare outcome with nothing in it: over repeated draws on a fixed design with
             small cells, the score gate certifies in at most its share of draws.
  claims     with the score gate the intervals are withheld with a stated reason, t and p
             agree, and the certificate records the gate's p-values.
  warning    the variance check fires on a continuous outcome whose noise differs by cell,
             stays silent when it does not, and is absent when the score gate ran.
"""
import numpy as np
import pandas as pd
import pytest
from scipy.stats import binom, norm
import statsmodels.api as sm
import provable as pv
from provable.sieve import CertifiedDiscovery

N = 4000
Q = 0.10
FAST = dict(n_estimators=150, max_depth=3)
# every fixture fixes its dictionary without the engine (no harvest, no CART cuts, no
# conjunctions unless stated), so the family does not move with the xgboost version
PLAIN = dict(verbose=False, xgb_params=FAST, interactions=False, n_harvest=0, cart_cuts=False)


def _frame(seed, n=N, k=8):
    rng = np.random.default_rng(700 + seed)
    X = pd.DataFrame(rng.normal(size=(n, k)), columns=[f'x{j+1}' for j in range(k)])
    X['g'] = (rng.random(n) < 0.2).astype(float)
    return rng, X


def _binary_lift(seed=0):
    rng, X = _frame(seed)
    y = (rng.random(N) < 0.05 + 0.20 * X['g'].values).astype(float)
    return X, y


def _continuous(seed=0, by_cell=True):
    rng, X = _frame(seed)
    y = X['g'].values + rng.normal(size=N) * (1.0 + (2.0 * X['g'].values if by_cell else 0.0))
    return X, y


def _run(X, y, **kw):
    cd = CertifiedDiscovery(fdr_q=Q, seed=0, **{**PLAIN, **kw}); cd.run(X, y)
    return cd


# ------------------------------------------------------------------ choice
def test_auto_picks_score_on_binary_and_ols_otherwise():
    X, y = _binary_lift()
    assert _run(X, y).gate_ == 'score'
    Xc, yc = _continuous()
    assert _run(Xc, yc).gate_ == 'ols'


def test_outcome_in_unit_interval_that_is_not_binary_stays_on_ols():
    rng, X = _frame(1)
    y = np.clip(0.3 + 0.2 * X['g'].values + 0.1 * rng.normal(size=N), 0.0, 1.0)
    cd = _run(X, y)
    assert not cd.binary_ and cd.gate_ == 'ols' and cd.variance_warning_ is not None


def test_score_refuses_an_outcome_that_is_not_binary():
    Xc, yc = _continuous()
    with pytest.raises(ValueError, match="0 or 1"): _run(Xc, yc, gate='score')


def test_unknown_gate_is_refused():
    with pytest.raises(ValueError, match="gate must be"): CertifiedDiscovery(gate='robust')


# ------------------------------------------------------------------ ols
@pytest.mark.parametrize('world', [_binary_lift, _continuous])
def test_ols_gate_is_the_classical_pass(world):
    X, y = world()
    cd = _run(X, y, gate='ols')
    assert cd.gate_ == 'ols'
    Z2 = cd.Z[np.ix_(cd.idx_s2, np.array(cd.core_, int))].astype(np.float64)
    want = np.asarray(sm.OLS(cd.y[cd.idx_s2], sm.add_constant(Z2, has_constant='add')).fit().pvalues)[1:]
    assert np.array_equal(cd.gate_p_, want)
    sel, khat = CertifiedDiscovery._bh(want, Q)
    assert np.array_equal(cd.cert_sel_, sel) and cd.khat_ == khat
    assert np.array_equal(cd.core_t_, np.abs(np.asarray(cd.core_res_.tvalues)[1:]))
    assert cd.intervals_note_ is None


def test_same_family_under_both_gates():
    X, y = _binary_lift()
    a, b = _run(X, y, gate='ols'), _run(X, y)
    assert list(a.core_) == list(b.core_) and np.array_equal(a.idx_s2, b.idx_s2)
    assert np.allclose(np.asarray(a.core_res_.params), np.asarray(b.core_res_.params))


# ------------------------------------------------------------------ tail
def _one_cell(n, n1, rate, k1):
    """A design with an intercept and one cell of n1 rows. k1 events fall in the cell and the
    count outside is at its expectation. Returns the score p-value, the normal-tail p-value
    of the same statistic and the exact two-sided p-value of the count in the cell given the
    total (hypergeometric, doubled on the observed side)."""
    from scipy.stats import hypergeom
    d = np.zeros(n); d[:n1] = 1.0
    k0 = int(round(rate * (n - n1))); y = np.zeros(n); y[:k1] = 1.0; y[n1:n1 + k0] = 1.0
    D = sm.add_constant(d, has_constant='add')
    p_score = float(CertifiedDiscovery._score_pvalues(y, D)[0])
    zt = d - d.mean(); mu = np.full(n, y.mean()); u = float(zt @ (y - mu)); v = float((zt ** 2 * mu * (1 - mu)).sum())
    p_normal = float(2 * norm.sf(abs(u) / np.sqrt(v)))
    K = k1 + k0; exp = K * n1 / n
    tail = hypergeom.sf(k1 - 1, n, K, n1) if k1 >= exp else hypergeom.cdf(k1, n, K, n1)
    return p_score, p_normal, float(min(1.0, 2 * tail))


@pytest.mark.parametrize('n1,k1', [(10, 3), (10, 4), (20, 4), (20, 5), (30, 6), (60, 9), (150, 16)])
def test_score_tail_is_not_below_the_exact_tail_on_rare_counts(n1, k1):
    p_score, p_normal, p_exact = _one_cell(1500, n1, 0.04, k1)
    assert p_score >= 0.9 * p_exact, (p_score, p_exact)
    assert p_score <= 1.6 * p_exact, (p_score, p_exact)
    assert p_normal < p_exact, 'the normal tail is the one that is too small here'


def test_score_tail_is_close_to_the_normal_tail_on_a_large_balanced_cell():
    p_score, p_normal, _ = _one_cell(4000, 2000, 0.5, 1060)
    assert p_normal < p_score < 1.15 * p_normal


def test_no_evidence_gives_p_one():
    p_score, _, _ = _one_cell(1000, 100, 0.1, 10)
    assert p_score == 1.0


# ------------------------------------------------------------------ nested
def test_nested_atom_in_a_high_rate_cell_is_read_with_that_cell_variance():
    rng = np.random.default_rng(11)
    n = 6000; g = (rng.random(n) < 0.2).astype(float); h = g * (rng.random(n) < 0.5)
    y = (rng.random(n) < 0.04 + 0.26 * g).astype(float)
    D = sm.add_constant(np.column_stack([g, h]), has_constant='add')
    res = sm.OLS(y, D).fit()
    z_ols = abs(float(res.tvalues[2])); z_score = float(norm.isf(CertifiedDiscovery._score_pvalues(y, D)[1] / 2))
    # the nested atom h contrasts two halves of the cell g = 1, where the variance is
    # 0.30 * 0.70. The pooled residual variance is about 0.04*0.96*0.8 + 0.30*0.70*0.2.
    ratio = np.sqrt((0.0384 * 0.8 + 0.21 * 0.2) / 0.21)
    assert z_score == pytest.approx(ratio * z_ols, abs=0.25 + 0.1 * z_ols)
    assert z_score < z_ols


# ------------------------------------------------------------------ level
def test_rare_null_outcome_on_small_cells_holds_the_level():
    rng = np.random.default_rng(23)
    n, sizes = 1500, [8, 10, 12, 15, 20, 25, 30, 40, 60, 100, 150, 300]
    cols = []
    for s in sizes: c = np.zeros(n); c[rng.choice(n, s, replace=False)] = 1.0; cols.append(c)
    D = sm.add_constant(np.column_stack(cols), has_constant='add'); m = len(sizes)
    draws, fired_score, fired_ols, tail_score = 400, 0, 0, 0
    for _ in range(draws):
        y = (rng.random(n) < 0.04).astype(float)
        ps = CertifiedDiscovery._score_pvalues(y, D); po = np.asarray(sm.OLS(y, D).fit().pvalues)[1:]
        fired_score += int(CertifiedDiscovery._bh(ps, Q)[1] > 0); fired_ols += int(CertifiedDiscovery._bh(po, Q)[1] > 0); tail_score += int((ps <= 1e-3).sum())
    assert fired_score / draws <= Q, fired_score / draws
    assert fired_ols / draws > 1.5 * Q, 'the classical gate is the one that breaks here'
    assert tail_score / (draws * m) <= 2e-3


# ------------------------------------------------------------------ claims
def test_score_gate_withholds_the_intervals_and_says_why(capsys):
    X, y = _binary_lift()
    cd = _run(X, y, forced_cuts={'g': [1.0]})
    assert cd.gate_ == 'score' and len(cd.claims_) >= 1 and 'g>=1' in set(cd.claims_['atom'])
    for c in ('ci_lo', 'ci_hi', 'ci_lo_sel', 'ci_hi_sel'): assert cd.claims_[c].isna().all()
    assert 'withheld' in cd.intervals_note_ and cd.report_['certification']['intervals'] == cd.intervals_note_
    assert cd.report_['certification']['gate'] == 'score' and 'variance_warning' not in cd.report_['certification']
    assert cd.variance_warning_ is None
    cd._print_report(); out = capsys.readouterr().out
    assert 'intervals withheld' in out and 'ci_lo_sel' not in out


def test_score_gate_t_and_p_agree_and_effect_is_the_linear_one():
    X, y = _binary_lift()
    cd = _run(X, y, forced_cuts={'g': [1.0]})
    row = cd.claims_.loc[cd.claims_['atom'] == 'g>=1'].iloc[0]; pos = list(cd.core_).index(int(row['atom_id']))
    assert row['p'] == pytest.approx(float(cd.gate_p_[pos]))
    assert 2 * norm.sf(abs(row['t'])) == pytest.approx(max(row['p'], 1e-300), rel=1e-6)
    assert row['effect'] == pytest.approx(float(np.asarray(cd.core_res_.params)[1:][pos]) / float(cd._sd[cd.core_[pos]]))
    assert 0.12 < row['effect'] < 0.28
    assert np.all(cd.core_t_[cd.cert_sel_] >= norm.isf(Q * cd.khat_ / (2 * len(cd.core_))) - 1e-9)


def test_front_door_and_certificate_carry_the_gate_p_values(tmp_path):
    X, y = _binary_lift()
    rep = pv.certify(X, y, q=Q, profile='fast', seed=0, ledger=str(tmp_path / 'ledger.json'), forced_cuts={'g': [1.0]}, interactions=False, n_harvest=0, cart_cuts=False)
    cd = rep.cd
    assert cd.gate_ == 'score'
    assert rep.runrecord().pvalues == [float(x) for x in cd.gate_p_]
    text = rep.render()
    assert 'intervals withheld' in text and 'ci_lo_sel' not in text
    ols = pv.certify(X, y, q=Q, profile='fast', seed=0, gate='ols', forced_cuts={'g': [1.0]}, interactions=False, n_harvest=0, cart_cuts=False)
    assert ols.cd.gate_ == 'ols' and 'ci_lo_sel' in ols.render()


def test_ols_gate_keeps_the_intervals():
    Xc, yc = _continuous(by_cell=False)
    cd = _run(Xc, yc, forced_cuts={'g': [1.0]})
    assert len(cd.claims_) >= 1 and cd.claims_[['ci_lo', 'ci_hi', 'ci_lo_sel', 'ci_hi_sel']].notna().all().all()
    assert 'intervals' not in cd.report_['certification'] and cd.report_['certification']['gate'] == 'ols'


# ------------------------------------------------------------------ warning
def test_variance_warning_fires_when_the_noise_differs_by_cell(capsys):
    Xc, yc = _continuous(by_cell=True)
    cd = _run(Xc, yc, forced_cuts={'g': [1.0]})
    w = cd.variance_warning_
    assert w['fired'] and w['p'] <= 0.01 and w['level'] == 0.01 and w['df'] == len(cd.core_)
    assert 'g>=1' in w['atoms'] and w['direction'][w['atoms'].index('g>=1')] == 'larger'
    assert cd.report_['certification']['variance_warning'] == w
    cd._print_report(); out = capsys.readouterr().out
    assert 'WARNING, unequal noise variance' in out and 'suspect' in out


def test_variance_warning_is_silent_on_constant_variance(capsys):
    fired = 0
    for seed in range(6):
        Xc, yc = _continuous(seed=seed, by_cell=False)
        cd = _run(Xc, yc, forced_cuts={'g': [1.0]}); fired += int(cd.variance_warning_['fired'])
    assert fired == 0
    cd._print_report(); assert 'unequal noise variance' not in capsys.readouterr().out


def test_variance_warning_changes_no_p_value():
    Xc, yc = _continuous(by_cell=True)
    cd = _run(Xc, yc, forced_cuts={'g': [1.0]})
    assert np.array_equal(cd.gate_p_, np.asarray(cd.core_res_.pvalues)[1:])

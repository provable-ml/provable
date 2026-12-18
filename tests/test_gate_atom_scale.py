"""The gate with a noise scale per atom (gate='atom_scale').

On an outcome that is not 0/1 the OLS gate reads every tested atom against one noise variance.
When the noise differs from row to row, an atom whose rows are noisier than average passes above
the stated level and an atom whose rows are quieter is under-credited. gate='atom_scale' keeps
the estimate, the partial coefficient of the one S2 pass, and reads each atom against its own
noise scale: the squared S2 residuals on the rows the atom leans on, pooled with a variance
model fitted on S1 only, with a t reference on the atom's own degrees of freedom. It is never
chosen by gate='auto'. Checked here:

  choice     'auto' still runs the OLS gate on such an outcome, with the p-values of 'ols'.
             'atom_scale' tests the same family, refuses a 0/1 outcome, and an unknown gate is
             refused.
  formula    the p-values and degrees of freedom equal a direct computation of the definitions
             with explicit matrices. With fewer than five atoms the reading is the atom's own
             (HC2 variance, t on its degrees of freedom). The degrees of freedom of one 0/1
             column have their closed form. An atom leaning on a row the fit passes through
             gets p = 1. The p-values do not move with the unit or the origin of the outcome.
  level      a fifth of the rows at three times the noise and nothing to find: over repeated
             draws on a fixed design the OLS gate certifies in several times its share of
             draws, this gate in about its share.
  reading    an atom inside the quiet rows reads higher than under the OLS gate and an atom
             inside the noisy rows lower, each by the ratio of the pooled to its own noise.
  limits     with one noise variance and a skewed outcome its small p-values are more frequent
             than those of the OLS gate. With a heavy-tailed symmetric outcome they are rarer.
  claims     the intervals are withheld with a stated reason, t and p agree, gate_dof_ lines up
             with the tested family, the certificate records the gate and the degrees of
             freedom, and a certificate of the OLS gate is unchanged.
  warning    the variance warning of the OLS gate names this gate, and is absent when it ran.
  resamples  the stability resamples run under this gate, and a rerun gives the same p-values.
"""
import numpy as np
import pandas as pd
import pytest
from scipy.optimize import brentq
from scipy.special import digamma, polygamma
from scipy.stats import norm, t as student_t
import statsmodels.api as sm
import provable as pv
from provable.sieve import CertifiedDiscovery

N = 4000
Q = 0.10
FAST = dict(n_estimators=150, max_depth=3)
# every fixture fixes its dictionary without the engine (no harvest, no CART cuts, no
# conjunctions), so the family does not move with the xgboost version
PLAIN = dict(verbose=False, xgb_params=FAST, interactions=False, n_harvest=0, cart_cuts=False)


def _world(seed=0, by_cell=True, binary=False):
    rng = np.random.default_rng(900 + seed)
    X = pd.DataFrame(rng.normal(size=(N, 8)), columns=[f'x{j+1}' for j in range(8)])
    X['g'] = (rng.random(N) < 0.2).astype(float); g = X['g'].values
    y = (rng.random(N) < 0.05 + 0.20 * g).astype(float) if binary else g + rng.normal(size=N) * (1.0 + (2.0 * g if by_cell else 0.0))
    return X, y


def _run(X, y, **kw):
    cd = CertifiedDiscovery(fdr_q=Q, seed=0, **{**PLAIN, **kw}); cd.run(X, y)
    return cd


def _cells(rng, n, spec):
    cols = []
    for pool, size in spec: c = np.zeros(n); c[rng.choice(pool, size, replace=False)] = 1.0; cols.append(c)
    return cols


def _stratum_design(seed, n, spec):
    """Two halves with their own rows. In each, a fifth of the rows carries three times the noise,
    its 0/1 column is tested, and spec lists the cells as (kind, rows) with kind 'noisy', 'quiet'
    or 'across'. Returns the generator, the two designs and the two noise scales."""
    rng = np.random.default_rng(seed); out = []
    for _ in range(2):
        s = np.zeros(n, bool); s[rng.choice(n, n // 5, replace=False)] = True; pools = dict(noisy=np.where(s)[0], quiet=np.where(~s)[0], across=np.arange(n))
        out.append((sm.add_constant(np.column_stack([s.astype(float)] + _cells(rng, n, [(pools[k], z) for k, z in spec])), has_constant='add'), np.where(s, 3.0, 1.0)))
    return rng, out[0][0], out[1][0], out[0][1], out[1][1]


def _direct(y2, D2, y1, D1):
    """The definitions written out with explicit n x n matrices and a root finder."""
    n2, k = D2.shape; A = np.linalg.inv(D2.T @ D2) @ D2.T; H = D2 @ A; h = np.diag(H); M = np.eye(n2) - H; b = A @ y2; e = y2 - D2 @ b
    A1 = np.linalg.inv(D1.T @ D1) @ D1.T; H1 = D1 @ A1; h1 = np.diag(H1); M1 = np.eye(len(y1)) - H1; e1 = y1 - H1 @ y1; u = e1 ** 2 / (1 - h1)
    s2 = np.maximum(D2 @ (A1 @ u), 0.25 * u.mean()); s2 = s2 * (e @ e / (n2 - k)) / s2.mean(); vC, K, vD, Kp = [], [], [], []
    for j in range(1, k):
        a2 = A[j] ** 2; lam = np.linalg.eigvalsh(M @ np.diag(a2 / (1 - h)) @ M); lam1 = np.linalg.eigvalsh(M1 @ np.diag((A1.T @ (D2.T @ a2)) / (1 - h1)) @ M1)
        vC.append(float((a2 * e ** 2 / (1 - h)).sum())); K.append(lam.sum() ** 2 / (lam ** 2).sum()); vD.append(float((a2 * s2).sum())); Kp.append(lam1.sum() ** 2 / (lam1 ** 2).sum())
    vC, K, vD, Kp = map(np.array, (vC, K, vD, Kp)); d = np.zeros(k - 1)
    if k - 1 >= 5:
        g = np.log(vC / vD) - (digamma(K / 2) - np.log(K / 2)) + (digamma(Kp / 2) - np.log(Kp / 2)); tau2 = max(0.0, float(np.mean(g ** 2 - polygamma(1, K / 2) - polygamma(1, Kp / 2))))
        d = np.array([2 * brentq(lambda x: polygamma(1, x) - polygamma(1, kp / 2) - tau2, 1e-9, 1e9) for kp in Kp])
    return 2 * student_t.sf(np.abs(b[1:]) / np.sqrt((d * vD + K * vC) / (d + K)), d + K), d + K, K, d


# ------------------------------------------------------------------ choice
def test_auto_still_runs_the_ols_gate_on_an_outcome_that_is_not_binary():
    X, y = _world()
    auto, ols = _run(X, y, forced_cuts={'g': [1.0]}), _run(X, y, forced_cuts={'g': [1.0]}, gate='ols')
    assert auto.gate_ == 'ols' and auto.gate_dof_ is None and list(auto.core_) == list(ols.core_)
    assert np.array_equal(auto.gate_p_, ols.gate_p_) and np.array_equal(auto.gate_p_, np.asarray(auto.core_res_.pvalues)[1:])


def test_atom_scale_tests_the_same_family_with_its_own_p_values():
    X, y = _world()
    ols, cd = _run(X, y, forced_cuts={'g': [1.0]}, gate='ols'), _run(X, y, forced_cuts={'g': [1.0]}, gate='atom_scale')
    assert cd.gate_ == 'atom_scale' and cd.report_['certification']['gate'] == 'atom_scale'
    assert list(cd.core_) == list(ols.core_) and list(cd.union_) == list(ols.union_)
    assert len(cd.gate_p_) == len(cd.core_) == len(cd.gate_dof_) and not np.array_equal(cd.gate_p_, ols.gate_p_)
    assert np.allclose(np.asarray(cd.core_res_.params), np.asarray(ols.core_res_.params)), 'the estimate is the same'


def test_a_run_sends_to_bh_the_p_values_of_its_own_s2_and_s1_rows():
    rng = np.random.default_rng(951); X = pd.DataFrame(rng.normal(size=(N, 6)), columns=[f'x{j+1}' for j in range(6)]); X['g'] = (rng.random(N) < 0.2).astype(float)
    y = X['g'].values + sum(0.5 * (X[f'x{j}'].values >= 0.0) for j in (1, 2, 3, 4)) + rng.normal(size=N) * (1.0 + 2.0 * X['g'].values)
    cd = _run(X, y, forced_cuts={'g': [1.0], 'x1': [0.0], 'x2': [0.0], 'x3': [0.0], 'x4': [0.0]}, gate='atom_scale'); core = np.array(cd.core_, int)
    D2, D1 = [sm.add_constant(cd.Z[np.ix_(rows, core)].astype(np.float64), has_constant='add') for rows in (cd.idx_s2, cd.idx_s1)]
    p, det = CertifiedDiscovery._atom_scale_pvalues(y[cd.idx_s2], D2, y[cd.idx_s1], D1, detail=True)
    assert len(core) >= 5 and np.array_equal(cd.gate_p_, p) and np.array_equal(cd.gate_dof_, det['dof'])
    assert np.all(det['d'] > 0) and np.all(det['dof'] > det['K']), 'with five atoms or more the S1 model counts'
    assert 'g>=1' in set(cd.claims_['atom']) and len(cd.claims_) >= 3


def test_atom_scale_refuses_a_binary_outcome():
    Xb, yb = _world(binary=True)
    with pytest.raises(ValueError, match="not 0/1"): _run(Xb, yb, gate='atom_scale')


def test_unknown_gate_is_refused_and_the_message_names_the_four():
    with pytest.raises(ValueError, match="'auto', 'ols', 'score' or 'atom_scale'"): CertifiedDiscovery(gate='robust')


# ------------------------------------------------------------------ formula
@pytest.mark.parametrize('seed,spec', [(1, [('noisy', 12), ('quiet', 12), ('across', 12), ('noisy', 30), ('quiet', 30), ('across', 30)]), (2, [('noisy', 8), ('quiet', 20), ('across', 40), ('across', 15), ('quiet', 9)])])
def test_p_values_equal_a_direct_computation_of_the_definitions(seed, spec):
    rng, D2, D1, sd2, sd1 = _stratum_design(seed, 240, spec)
    y2, y1 = rng.standard_normal(240) * sd2, rng.standard_normal(240) * sd1
    p, det = CertifiedDiscovery._atom_scale_pvalues(y2, D2, y1, D1, detail=True); pd_, dof, K, d = _direct(y2, D2, y1, D1)
    assert np.allclose(p, pd_, rtol=1e-8, atol=0) and np.allclose(det['dof'], dof, rtol=1e-8) and np.allclose(det['K'], K, rtol=1e-8) and np.allclose(det['d'], d, rtol=1e-8)
    assert np.all(det['d'] > 0) and np.all(det['dof'] > det['K']), 'with five atoms or more the model counts'


def test_fewer_than_five_atoms_is_the_own_reading_alone():
    rng, D2, D1, sd2, sd1 = _stratum_design(3, 300, [('noisy', 20), ('quiet', 20), ('across', 20)])
    y2, y1 = rng.standard_normal(300) * sd2, rng.standard_normal(300) * sd1
    p, det = CertifiedDiscovery._atom_scale_pvalues(y2, D2, y1, D1, detail=True); res = sm.OLS(y2, D2).fit()
    assert D2.shape[1] - 1 == 4 and np.all(det['d'] == 0) and det['tau2'] == 0.0 and np.allclose(det['dof'], det['K'])
    assert np.allclose(p, 2 * student_t.sf(np.abs(np.asarray(res.params)[1:]) / np.sqrt(np.diag(res.cov_HC2)[1:]), det['K']), rtol=1e-9)
    assert np.allclose(det['K'], _direct(y2, D2, y1, D1)[2], rtol=1e-8)


@pytest.mark.parametrize('nc,n0', [(24, 276), (60, 1440)])
def test_degrees_of_freedom_of_one_binary_column_have_their_closed_form(nc, n0):
    D = np.column_stack([np.ones(nc + n0), np.r_[np.ones(nc), np.zeros(n0)]]); Qd, Pd, hd, rd, _ = CertifiedDiscovery._frame(D)
    K = CertifiedDiscovery._sat_dof(Qd, hd, Pd[1:] ** 2 * rd)[0]
    assert K == pytest.approx((1 / nc + 1 / n0) ** 2 / (1 / (nc ** 2 * (nc - 1)) + 1 / (n0 ** 2 * (n0 - 1))), rel=1e-9)


def test_degrees_of_freedom_hold_their_digits_at_high_leverage():
    rng = np.random.default_rng(4); n = 90; D = np.column_stack([np.ones(n)] + [(rng.random(n) < p).astype(float) for p in (0.2, 0.4, 0.5)] + [0.05 * rng.standard_normal(n)]); D[7, 4] = 30.0
    Qd, Pd, hd, rd, dead = CertifiedDiscovery._frame(D); K = CertifiedDiscovery._sat_dof(Qd, hd, Pd[1:] ** 2 * rd); M = np.eye(n) - D @ np.linalg.pinv(D)
    assert hd.max() > 0.99 and not dead.any()
    for j in range(1, D.shape[1]): lam = np.linalg.eigvalsh(M @ np.diag(Pd[j] ** 2 * rd) @ M); assert K[j - 1] == pytest.approx(lam.sum() ** 2 / (lam ** 2).sum(), rel=1e-6)
    assert K.min() >= 1 - 1e-9


def test_an_atom_leaning_on_a_row_the_fit_passes_through_gets_p_one():
    rng, D2, D1, sd2, sd1 = _stratum_design(5, 300, [('noisy', 20), ('quiet', 20), ('across', 20), ('across', 30), ('quiet', 30)])
    one = np.zeros(300); one[11] = 1.0; D2 = np.column_stack([D2, one]); D1 = np.column_stack([D1, np.roll(one, 5)])
    y2, y1 = rng.standard_normal(300) * sd2, rng.standard_normal(300) * sd1
    p, det = CertifiedDiscovery._atom_scale_pvalues(y2, D2, y1, D1, detail=True)
    assert p[-1] == 1.0 and np.isnan(det['dof'][-1]) and np.all(p[:-1] < 1.0) and np.all(np.isfinite(p)) and np.all(np.isfinite(det['dof'][:-1]))


def test_p_values_do_not_move_with_the_unit_or_the_origin_of_the_outcome():
    rng, D2, D1, sd2, sd1 = _stratum_design(6, 400, [('noisy', 20), ('quiet', 20), ('across', 20), ('noisy', 40), ('quiet', 40), ('across', 40)])
    y2, y1 = rng.standard_normal(400) * sd2, rng.standard_normal(400) * sd1
    assert np.allclose(CertifiedDiscovery._atom_scale_pvalues(y2, D2, y1, D1), CertifiedDiscovery._atom_scale_pvalues(250.0 * y2 - 40.0, D2, 250.0 * y1 - 40.0, D1), rtol=1e-8)


# ------------------------------------------------------------------ level
def test_unequal_noise_with_nothing_to_find_holds_the_level():
    spec = [(k, z) for k in ('noisy', 'quiet', 'across') for z in (25, 40, 80)]
    rng, D2, D1, sd2, sd1 = _stratum_design(41, 2000, spec); draws, fired_as, fired_ols, tail_as = 2000, 0, 0, 0
    for _ in range(draws):
        y2, y1 = rng.standard_normal(2000) * sd2, rng.standard_normal(2000) * sd1
        pa = CertifiedDiscovery._atom_scale_pvalues(y2, D2, y1, D1); po = np.asarray(sm.OLS(y2, D2).fit().pvalues)[1:]
        fired_as += int(CertifiedDiscovery._bh(pa, Q)[1] > 0); fired_ols += int(CertifiedDiscovery._bh(po, Q)[1] > 0); tail_as += int((pa[1:] <= 0.01).sum())
    assert fired_as / draws <= Q + 0.015, fired_as / draws
    assert fired_ols / draws > 3 * Q, 'the classical gate is the one that breaks here'
    assert 0.005 <= tail_as / (draws * len(spec)) <= 0.014, tail_as / (draws * len(spec))


# ------------------------------------------------------------------ reading
def test_quiet_rows_read_higher_and_noisy_rows_lower_than_under_the_ols_gate():
    rng = np.random.default_rng(47); n = 4000; s = np.zeros(n, bool); s[rng.choice(n, n // 5, replace=False)] = True; sd = np.where(s, 3.0, 1.0); ratios = []
    def half(): return sm.add_constant(np.column_stack([s.astype(float)] + _cells(rng, n, [(np.where(~s)[0], 300), (np.where(s)[0], 300)] + [(np.arange(n), 200)] * 4)), has_constant='add')
    D2, D1 = half(), half()
    for _ in range(20):
        y2, y1 = 0.3 * D2[:, 2] + 0.9 * D2[:, 3] + rng.standard_normal(n) * sd, 0.3 * D1[:, 2] + 0.9 * D1[:, 3] + rng.standard_normal(n) * sd
        za, zo = norm.isf(CertifiedDiscovery._atom_scale_pvalues(y2, D2, y1, D1) / 2), norm.isf(np.asarray(sm.OLS(y2, D2).fit().pvalues)[1:] / 2); ratios.append([za[1] / zo[1], za[2] / zo[2]])
    quiet, noisy = np.mean(ratios, axis=0); pooled = np.sqrt(0.8 * 1.0 + 0.2 * 9.0)
    assert quiet == pytest.approx(pooled / 1.0, rel=0.08) and noisy == pytest.approx(pooled / 3.0, rel=0.08)


def test_planted_atom_in_noisy_rows_reads_lower_in_a_run():
    X, y = _world()
    ols, cd = _run(X, y, forced_cuts={'g': [1.0]}, gate='ols'), _run(X, y, forced_cuts={'g': [1.0]}, gate='atom_scale')
    pos = [cd.atom_names_[j] for j in cd.core_].index('g>=1')
    assert 1.4 < ols.core_t_[pos] / cd.core_t_[pos] < 2.0
    assert 'g>=1' in set(cd.claims_['atom']), 'a strong atom still certifies'


# ------------------------------------------------------------------ limits
@pytest.mark.parametrize('law', ['exponential', 't3'])
def test_tail_shape_is_not_what_this_gate_corrects(law):
    rng = np.random.default_rng(43); n, sizes, draws, small = 1500, (30, 30, 40, 40, 50, 50, 60, 60), 1500, np.zeros(2)
    D2, D1 = [sm.add_constant(np.column_stack(_cells(rng, n, [(np.arange(n), z) for z in sizes])), has_constant='add') for _ in range(2)]
    draw = (lambda: rng.standard_exponential(n) - 1.0) if law == 'exponential' else (lambda: rng.standard_t(3, n))
    for _ in range(draws):
        y2, y1 = draw(), draw()
        small += [(np.asarray(sm.OLS(y2, D2).fit().pvalues)[1:] <= 0.01).sum(), (CertifiedDiscovery._atom_scale_pvalues(y2, D2, y1, D1) <= 0.01).sum()]
    ols, own = small / (draws * len(sizes))
    if law == 'exponential': assert own > 1.3 * ols and own > 0.013, 'on a skewed outcome this gate is the one with more small p-values: %.4f against %.4f' % (own, ols)
    else: assert own < 0.01 < ols, 'on a heavy-tailed symmetric outcome it is the OLS gate: %.4f against %.4f' % (own, ols)


# ------------------------------------------------------------------ claims
def test_atom_scale_withholds_the_intervals_and_says_why(capsys):
    X, y = _world()
    cd = _run(X, y, forced_cuts={'g': [1.0]}, gate='atom_scale')
    assert len(cd.claims_) >= 1
    for c in ('ci_lo', 'ci_hi', 'ci_lo_sel', 'ci_hi_sel'): assert cd.claims_[c].isna().all()
    assert 'withheld' in cd.intervals_note_ and 'atom_scale' in cd.intervals_note_ and cd.report_['certification']['intervals'] == cd.intervals_note_
    cd._print_report(); out = capsys.readouterr().out
    assert 'intervals withheld' in out and 'ci_lo_sel' not in out and 'noise scale per atom' in out


def test_atom_scale_t_and_p_agree_and_the_effect_is_the_ols_one():
    X, y = _world()
    cd = _run(X, y, forced_cuts={'g': [1.0]}, gate='atom_scale')
    row = cd.claims_.loc[cd.claims_['atom'] == 'g>=1'].iloc[0]; pos = list(cd.core_).index(int(row['atom_id']))
    assert row['p'] == pytest.approx(float(cd.gate_p_[pos])) and 2 * norm.sf(abs(row['t'])) == pytest.approx(max(row['p'], 1e-300), rel=1e-6)
    assert row['effect'] == pytest.approx(float(np.asarray(cd.core_res_.params)[1:][pos]) / float(cd._sd[cd.core_[pos]])) and 0.8 < row['effect'] < 1.2
    assert np.all(cd.core_t_[cd.cert_sel_] >= norm.isf(Q * cd.khat_ / (2 * len(cd.core_))) - 1e-9)
    assert np.all(np.isfinite(cd.gate_dof_)) and np.all(cd.gate_dof_ > 1)


def test_certificate_records_the_gate_and_the_degrees_of_freedom(tmp_path):
    X, y = _world()
    kw = dict(q=Q, profile='fast', seed=0, forced_cuts={'g': [1.0]}, interactions=False, n_harvest=0, cart_cuts=False)
    rep = pv.certify(X, y, gate='atom_scale', ledger=str(tmp_path / 'ledger.json'), **kw); fam = rep.certificate.guarantee.family
    assert fam['gate'] == 'atom_scale' and len(fam['dof']) == fam['m'] == len(fam['p']) and fam['dof'] == [float(x) for x in rep.cd.gate_dof_]
    assert rep.runrecord().pvalues == [float(x) for x in rep.cd.gate_p_] and 'intervals withheld' in rep.render()
    ols = pv.certify(X, y, gate='ols', ledger=str(tmp_path / 'ledger_ols.json'), **kw)
    assert 'gate' not in ols.certificate.guarantee.family and 'dof' not in ols.certificate.guarantee.family and 'ci_lo_sel' in ols.render()


# ------------------------------------------------------------------ warning
def test_variance_warning_of_the_ols_gate_names_this_gate(capsys):
    X, y = _world()
    cd = _run(X, y, forced_cuts={'g': [1.0]})
    assert cd.variance_warning_['fired']
    cd._print_report(); out = capsys.readouterr().out
    assert 'WARNING, unequal noise variance' in out and "gate='atom_scale'" in out


def test_no_variance_warning_when_this_gate_ran(capsys):
    X, y = _world()
    cd = _run(X, y, forced_cuts={'g': [1.0]}, gate='atom_scale')
    assert cd.variance_warning_ is None and 'variance_warning' not in cd.report_['certification']
    cd._print_report(); assert 'unequal noise variance' not in capsys.readouterr().out


# ------------------------------------------------------------------ resamples
def test_stability_resamples_run_under_this_gate():
    X, y = _world()
    cd = _run(X, y, forced_cuts={'g': [1.0]}, gate='atom_scale', stability_reps=2)
    assert cd.stab_ is not None and cd.stab_['B'] == 2


def test_a_rerun_gives_the_same_p_values():
    X, y = _world(seed=1)
    a, b = _run(X, y, forced_cuts={'g': [1.0]}, gate='atom_scale'), _run(X, y, forced_cuts={'g': [1.0]}, gate='atom_scale')
    assert np.array_equal(a.gate_p_, b.gate_p_) and np.array_equal(a.gate_dof_, b.gate_dof_)

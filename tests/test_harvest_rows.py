"""Harvest rows: the harvested cuts are taken from an engine fitted on S1 only.

The engine is fitted on S1 + S2. A threshold taken from its trees is a function of the S2
outcomes, the rows the gate then tests on, so an atom built on it reaches the gate with a
support that has already seen its own test. With harvest_rows='s1', the default, the
harvest is taken from a second engine, same parameters, fitted on S1 only. The whole
proposal is then a function of the S1 outcomes: the dictionary, the union, the forward core
and the tested family.

That is the property checked here, without a simulation. Two outcome vectors agree on S1
and on the test rows and differ on S2 (the S2 outcomes are shuffled among the S2 rows).

  's1'       the atom names, the union, the forward core and the tested family are the same
             for both vectors. Only the S2 pass differs.
  'train'    the harvest of 0.12.1 and earlier. The harvested thresholds differ between the
             two vectors: they were read from the S2 outcomes.

The engine itself, its predictions and its benchmark row do not depend on harvest_rows, a
run that harvests nothing fits no second engine, and 'train' says in the report that the
FDR statement does not cover the harvested atoms.
"""
import inspect
import numpy as np
import pandas as pd
import pytest
import provable as pv
from provable.sieve import CertifiedDiscovery

N = 1600
FAST = dict(n_estimators=150, max_depth=3)


def _split(seed, n=N, test_frac=0.25, s2_frac=0.5):
    rng = np.random.default_rng(4000 + seed); perm = rng.permutation(n)
    n_test = int(round(test_frac * n)); tr = perm[n_test:]
    n2 = int(round(s2_frac * len(tr)))
    return tr[:n2], tr[n2:], perm[:n_test]


def _world(seed, binary=False):
    rng = np.random.default_rng(700 + seed)
    X = pd.DataFrame(rng.normal(size=(N, 6)), columns=[f'x{j+1}' for j in range(6)])
    step, cell = (X['x1'] >= 0.4).values.astype(float), ((X['x2'] >= 0.0) & (X['x3'] >= 0.2)).values.astype(float)
    y = (rng.random(N) < 0.15 + 0.30 * step + 0.25 * cell).astype(float) if binary else 0.9 * step + 0.7 * cell + rng.normal(size=N)
    return X, y


def _other_s2(y, seed):
    i2, _, _ = _split(seed)
    y2 = y.copy(); y2[i2] = y[np.random.default_rng(900 + seed).permutation(i2)]
    assert not np.array_equal(y, y2)
    return y2


def _pair(seed, binary, **kw):
    X, y = _world(seed, binary)
    a = CertifiedDiscovery(seed=seed, verbose=False, xgb_params=FAST, **kw); a.run(X, y)
    b = CertifiedDiscovery(seed=seed, verbose=False, xgb_params=FAST, **kw); b.run(X, _other_s2(y, seed))
    return a, b


def _harvested(cd):
    return sorted(n for n, s in zip(cd.atom_names_, cd.atom_src_) if s == 'harvest')


def test_new_parameter_is_keyword_only():
    p = inspect.signature(CertifiedDiscovery.__init__).parameters['harvest_rows']
    assert p.kind is inspect.Parameter.KEYWORD_ONLY and p.default == 's1'
    with pytest.raises(ValueError):
        CertifiedDiscovery(harvest_rows='s2')


@pytest.mark.parametrize('seed,binary', [(0, False), (1, False), (2, True), (3, True)])
def test_proposal_does_not_read_the_s2_outcomes(seed, binary):
    a, b = _pair(seed, binary)
    assert len(_harvested(a)) > 0
    assert a.atom_names_ == b.atom_names_
    assert a.union_ == b.union_ and a.core_full_ == b.core_full_ and a.core_ == b.core_
    assert np.array_equal(a.Z, b.Z)
    assert not np.array_equal(np.asarray(a.core_res_.pvalues), np.asarray(b.core_res_.pvalues))
    assert 'harvest' not in a.report_['setup'] and a.harvest_engine_ is not a.engine_


@pytest.mark.parametrize('seed,binary', [(0, False), (2, True)])
def test_path_harvest_does_not_read_the_s2_outcomes(seed, binary):
    a, b = _pair(seed, binary, le_cuts=True, band_conj=True, n_path_harvest=20, core_dedup_r=0.95)
    assert a.dict_counts_['path'] > 0
    assert a.atom_names_ == b.atom_names_ and a.core_full_ == b.core_full_ and a.core_ == b.core_


@pytest.mark.parametrize('seed,binary', [(0, False), (2, True)])
def test_train_harvest_reads_the_s2_outcomes(seed, binary):
    a, b = _pair(seed, binary, harvest_rows='train')
    assert a.harvest_engine_ is a.engine_
    assert _harvested(a) != _harvested(b)
    h = a.report_['setup']['harvest']
    assert h['rows'] == 'train' and 'S2 outcomes' in h['note'] and 'FDR statement does not cover' in h['note']


def test_train_harvest_says_so_in_the_printed_report(capsys):
    X, y = _world(0)
    CertifiedDiscovery(seed=0, verbose=True, xgb_params=FAST, harvest_rows='train').run(X, y)
    assert "harvest: harvest_rows='train'" in capsys.readouterr().out
    CertifiedDiscovery(seed=0, verbose=True, xgb_params=FAST).run(X, y)
    assert 'harvest: ' not in capsys.readouterr().out


def test_engine_and_its_benchmark_row_do_not_depend_on_harvest_rows():
    X, y = _world(1)
    s1 = CertifiedDiscovery(seed=1, verbose=False, xgb_params=FAST); s1.run(X, y)
    tr = CertifiedDiscovery(seed=1, verbose=False, xgb_params=FAST, harvest_rows='train'); tr.run(X, y)
    assert np.array_equal(s1.engine_pred_, tr.engine_pred_)
    assert s1.perf_['xgboost [raw features]'] == tr.perf_['xgboost [raw features]']
    assert _harvested(s1) != _harvested(tr)


def test_no_harvest_fits_no_second_engine():
    X, y = _world(1)
    runs = [CertifiedDiscovery(seed=1, verbose=False, xgb_params=FAST, n_harvest=0, harvest_rows=hr) for hr in ('s1', 'train')]
    reps = [cd.run(X, y) for cd in runs]
    for cd in runs:
        assert cd.harvest_engine_ is None and cd.harvest_note_ is None and cd.dict_counts_['harvest'] == 0
        assert 'harvest' not in cd.report_['setup']
    for r in reps: r.pop('elapsed_s')
    assert reps[0] == reps[1]
    pd.testing.assert_frame_equal(runs[0].claims_, runs[1].claims_)


def test_one_class_on_s1_harvests_nothing():
    i2, i1, te = _split(0)
    rng = np.random.default_rng(5)
    X = pd.DataFrame(rng.normal(size=(N, 4)), columns=[f'x{j+1}' for j in range(4)])
    y = np.zeros(N); y[i2[:60]] = 1.0; y[te[:30]] = 1.0
    cd = CertifiedDiscovery(seed=0, verbose=False, xgb_params=FAST); cd.run(X, y)
    assert cd.harvest_engine_ is None and cd.dict_counts_['harvest'] == 0 and cd.khat_ == 0
    assert cd.report_['setup']['harvest']['rows'] == 's1' and cd.report_['setup']['harvest']['note'].startswith('no harvest')


def test_front_door_passes_the_parameter_through():
    X, y = _world(0)
    rep = pv.certify(X, y, q=0.10, seed=0, xgb_params=FAST, stability_reps=0, harvest_rows='train')
    assert rep.cd.harvest_rows == 'train' and rep.engine['setup']['harvest']['rows'] == 'train'
    assert pv.certify(X, y, q=0.10, seed=0, xgb_params=FAST, stability_reps=0).cd.harvest_rows == 's1'

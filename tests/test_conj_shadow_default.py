"""The shadow rule: at the default no conjunction covers half or more of either of its parts.

With interactions=True the dictionary pairs its best-scoring atoms into conjunctions. A pair
is built only when its share of the S1 rows is under conj_shadow times the share of its
smaller part. The default is 0.5. A conjunction that covers most of an atom is nearly that
atom, and tested side by side the two split the evidence. The cost is stated with it: a real
conjunction that covers half or more of one of its parts is not built, and the run certifies
the part in its place.

The rule reads the columns on the S1 rows and never the outcome, so the property is exact and
is checked here without a simulation, on one dataset whose planted conjunction covers 0.7 of
one of its parts.

  default    conj_shadow is 0.5. Every conjunction of the dictionary holds on less than half
             the S1 share of its smaller part. The planted conjunction is not in the
             dictionary, and the part it covers is certified.
  0.9        the conjunctions of 0.14.0 and earlier. On the same data the planted conjunction
             is in the dictionary and is certified by name, and every conjunction holds on
             less than 0.9 of the S1 share of its smaller part.
"""
import inspect
import numpy as np
import pandas as pd
import pytest
from provable.sieve import CertifiedDiscovery
from provable.certificates.records import eval_atom_spec

N = 1600
FAST = dict(n_estimators=150, max_depth=3)


def _world(seed=7):
    rng = np.random.default_rng(seed)
    X = pd.DataFrame({**{f"x{j}": rng.normal(size=N) for j in range(6)}, "c0": (rng.random(N) < 0.25).astype(float), "c1": (rng.random(N) < 0.7).astype(float)})
    return X, 2.0 * (X["c0"] * X["c1"]).to_numpy() + rng.normal(size=N)


def _run(**kw):
    X, y = _world(); cd = CertifiedDiscovery(seed=0, verbose=False, xgb_params=FAST, **kw); cd.run(X, y)
    return cd


def _shares(cd):
    """(share of the conjunction, share of its smaller part) on the S1 rows, one pair per conjunction of the dictionary."""
    X1 = cd.X_.iloc[cd.idx_s1]; out = []
    for s in cd.atom_spec_:
        if s["kind"] != "conj": continue
        a, b = (eval_atom_spec(p, X1) for p in s["parts"]); out.append((float((a * b).mean()), float(min(a.mean(), b.mean()))))
    return out


def _is_planted(s): return s["kind"] == "conj" and {p["col"] for p in s["parts"]} == {"c0", "c1"}


@pytest.fixture(scope="module")
def at_default(): return _run()


@pytest.fixture(scope="module")
def at_point_nine(): return _run(conj_shadow=0.9)


def test_the_default_is_one_half():
    assert inspect.signature(CertifiedDiscovery.__init__).parameters["conj_shadow"].default == 0.5
    assert CertifiedDiscovery().conj_shadow == 0.5


def test_at_the_default_no_conjunction_covers_half_of_a_part(at_default):
    shares = _shares(at_default)
    assert shares, "the dictionary holds no conjunction: the check would be empty"
    assert all(pab < 0.5 * pmin for pab, pmin in shares)


def test_point_nine_builds_the_conjunctions_the_default_leaves_out(at_default, at_point_nine):
    shares = _shares(at_point_nine)
    assert all(pab < 0.9 * pmin for pab, pmin in shares)
    assert any(pab >= 0.5 * pmin for pab, pmin in shares)
    assert any(_is_planted(s) for s in at_point_nine.atom_spec_)
    assert not any(_is_planted(s) for s in at_default.atom_spec_)


def test_a_conjunction_left_out_is_read_as_its_part(at_default, at_point_nine):
    cert_default = [at_default.atom_spec_[j] for j in at_default.certified_]
    cert_nine = [at_point_nine.atom_spec_[j] for j in at_point_nine.certified_]
    assert any(s["kind"] == "ge" and s["col"] == "c0" for s in cert_default)
    assert not any(s["kind"] == "conj" and {p["col"] for p in s["parts"]} == {"c0", "c1"} for s in cert_default)
    assert any(_is_planted(s) for s in cert_nine)

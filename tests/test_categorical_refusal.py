"""Categorical splits: a model fitted on a native categorical feature is refused at load.

The adapter reads every split as a numeric threshold: a row goes left when its feature is
below `split_conditions`. A model fitted with enable_categorical=True splits a categorical
feature by membership instead: a row goes one way when its category is in a set the tree
stores in its `categories` arrays, and `split_conditions` holds no threshold for that node.
Read as thresholds, such a model loads without an error and its transported spectrum is not
the model: every audit, price and edit built on it is wrong, and nothing says so.

The adapter refuses such a model with code R-10, from a file or from a booster, before
anything is transported. The same data with the category written as one-hot columns loads,
and its spectrum equals the stock margin.
"""
import json
import numpy as np
import pandas as pd
import pytest
import xgboost as xgb
import provable as pv
from provable.adapters_xgb import XGBAdapter
from provable.evidence import REFUSAL_CODES

N = 600


def _data(seed=3):
    rng = np.random.default_rng(seed)
    X = pd.DataFrame({'a': rng.normal(size=N), 'g': pd.Categorical(rng.choice(list('ABCD'), N))})
    y = 0.8 * (X['a'] > 0).values + 1.5 * X['g'].isin(['B', 'D']).values + 0.3 * rng.normal(size=N)
    return X, y


def _categorical_model(one_hot_splits):
    X, y = _data()
    return xgb.XGBRegressor(n_estimators=20, max_depth=3, tree_method='hist', enable_categorical=True, max_cat_to_onehot=(8 if one_hot_splits else 1), random_state=0).fit(X, y)


@pytest.mark.parametrize('one_hot_splits', [False, True])
def test_categorical_model_is_refused_from_a_file(tmp_path, one_hot_splits):
    path = str(tmp_path / 'cat.json'); _categorical_model(one_hot_splits).save_model(path)
    trees = json.load(open(path))['learner']['gradient_booster']['model']['trees']
    assert any(any(t != 0 for t in tr['split_type']) for tr in trees)
    for opener in (pv.load, lambda p: XGBAdapter(path=p)):
        with pytest.raises(ValueError) as ei:
            opener(path)
        assert str(ei.value).startswith('R-10') and 'category set' in str(ei.value)


def test_categorical_model_is_refused_from_a_booster():
    with pytest.raises(ValueError, match='R-10'):
        XGBAdapter(booster=_categorical_model(False).get_booster())


def test_code_is_registered():
    assert 'R-10' in REFUSAL_CODES and 'categorical' in REFUSAL_CODES['R-10']


def test_same_data_with_one_hot_columns_loads_and_transports(tmp_path):
    X, y = _data()
    Xn = pd.get_dummies(X, columns=['g'], dtype=float)
    path = str(tmp_path / 'num.json')
    xgb.XGBRegressor(n_estimators=20, max_depth=3, tree_method='hist', random_state=0).fit(Xn, y).save_model(path)
    ad, spec = pv.load(path)
    assert float(np.max(np.abs(spec.evaluate(Xn.values) - ad.predict_margin(Xn.values)))) < 1e-4

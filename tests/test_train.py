import numpy as np
import pandas as pd
from src.train import features, metrics, policy, run, NUM_RAW, CAT


def test_metrics():
    m = metrics([0,0,1,1], [.1,.2,.8,.9])
    assert m['auc_roc'] == m['gini'] == m['ks'] == 1
    assert policy([0,1], [.05,.2], .1)['approval_rate'] == .5


def test_feature_sentinel_and_zero():
    raw = pd.DataFrame({'AMT_INCOME_TOTAL':[0], 'AMT_CREDIT':[100], 'DAYS_EMPLOYED':[365243]})
    x = features(raw)
    assert pd.isna(x.loc[0,'CREDIT_INCOME_RATIO'])
    assert pd.isna(x.loc[0,'DAYS_EMPLOYED'])
    assert 'TARGET' not in x


def test_pipeline_smoke(tmp_path):
    rng = np.random.default_rng(42)
    n = 400
    raw = pd.DataFrame({c: rng.uniform(1, 100, n) for c in NUM_RAW})
    for c in CAT:
        raw[c] = rng.choice(['A','B'], n)
    raw['SK_ID_CURR'] = np.arange(n)
    raw['TARGET'] = (rng.random(n) < .2).astype(int)
    raw['CODE_GENDER'] = rng.choice(['F','M'], n)
    raw['DAYS_BIRTH'] = -rng.integers(8000, 25000, n)
    p = tmp_path/'synthetic.csv'; raw.to_csv(p, index=False)
    result = run(p, tmp_path/'out')
    assert sum(result['split'].values()) == n
    assert (tmp_path/'out'/'baseline.joblib').exists()
    assert 0 <= result['test']['auc_roc'] <= 1

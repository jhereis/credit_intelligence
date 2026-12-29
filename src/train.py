"""Local credit risk baseline. Research only; not a credit decision service."""
import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (roc_auc_score, roc_curve, average_precision_score,
                             brier_score_loss, confusion_matrix)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

NUM_RAW = ['AMT_INCOME_TOTAL', 'AMT_CREDIT', 'AMT_ANNUITY', 'AMT_GOODS_PRICE',
           'DAYS_EMPLOYED', 'EXT_SOURCE_1', 'EXT_SOURCE_2', 'EXT_SOURCE_3']
CAT = ['NAME_INCOME_TYPE', 'NAME_CONTRACT_TYPE']
NUM = NUM_RAW + ['CREDIT_INCOME_RATIO', 'ANNUITY_INCOME_RATIO']
FEATURES = NUM + CAT
SEED = 42


def features(raw):
    x = raw.reindex(columns=NUM_RAW + CAT).copy()
    for col in NUM_RAW:
        x[col] = pd.to_numeric(x[col], errors='coerce')
    x['DAYS_EMPLOYED'] = x['DAYS_EMPLOYED'].replace(365243, np.nan)
    income = x['AMT_INCOME_TOTAL'].where(x['AMT_INCOME_TOTAL'] > 0)
    x['CREDIT_INCOME_RATIO'] = x['AMT_CREDIT'] / income
    x['ANNUITY_INCOME_RATIO'] = x['AMT_ANNUITY'] / income
    return x.replace([np.inf, -np.inf], np.nan)[FEATURES]


def make_model():
    numeric = Pipeline([('impute', SimpleImputer(strategy='median', keep_empty_features=True)),
                        ('scale', StandardScaler())])
    categorical = Pipeline([('impute', SimpleImputer(strategy='constant', fill_value='UNKNOWN')),
                            ('encode', OneHotEncoder(handle_unknown='ignore'))])
    pre = ColumnTransformer([('numeric', numeric, NUM), ('categorical', categorical, CAT)])
    return Pipeline([('preprocess', pre), ('model', LogisticRegression(max_iter=1000, random_state=SEED))])


def metrics(y, p):
    auc = roc_auc_score(y, p)
    fpr, tpr, _ = roc_curve(y, p)
    return {'auc_roc': float(auc), 'gini': float(2 * auc - 1),
            'ks': float(np.max(tpr-fpr)), 'average_precision': float(average_precision_score(y, p)),
            'brier_score': float(brier_score_loss(y, p)), 'event_rate': float(np.mean(y)),
            'mean_predicted_risk': float(np.mean(p))}


def policy(y, p, cutoff):
    y, p = np.asarray(y), np.asarray(p)
    approved = p < cutoff
    tn, fp, fn, tp = confusion_matrix(y, ~approved, labels=[0,1]).ravel()
    return {'cutoff': float(cutoff), 'approval_rate': float(approved.mean()),
            'observed_event_rate_approved': float(y[approved].mean()) if approved.any() else None,
            'approved_count': int(approved.sum()), 'false_positive': int(fp),
            'false_negative': int(fn), 'true_positive': int(tp), 'true_negative': int(tn)}


def audit_groups(raw, y, p, cutoff):
    """Descriptive audit only; no protected characteristics in model input."""
    result = {}
    groups = {}
    if 'CODE_GENDER' in raw:
        groups['gender'] = raw['CODE_GENDER'].fillna('UNKNOWN').astype(str).to_numpy()
    if 'DAYS_BIRTH' in raw:
        age = -pd.to_numeric(raw['DAYS_BIRTH'], errors='coerce') / 365.25
        groups['age_band'] = pd.cut(age, [0, 25, 35, 45, 55, 65, 120], right=False).astype('string').fillna('UNKNOWN').to_numpy()
    y, p = np.asarray(y), np.asarray(p)
    for name, group in groups.items():
        result[name] = {}
        for value in np.unique(group):
            mask = group == value
            n = int(mask.sum())
            if n < 30:
                continue
            result[name][str(value)] = {'n': n, **policy(y[mask], p[mask], cutoff),
                                         'auc_roc': float(roc_auc_score(y[mask], p[mask])) if len(np.unique(y[mask])) == 2 else None}
    return result


def run(path, output):
    raw = pd.read_csv(path)
    required = set(NUM_RAW + CAT + ['SK_ID_CURR', 'TARGET'])
    missing = required - set(raw.columns)
    if missing:
        raise ValueError(f'Missing columns: {sorted(missing)}')
    if raw.SK_ID_CURR.isna().any() or raw.SK_ID_CURR.duplicated().any():
        raise ValueError('Missing or duplicate application IDs')
    if raw.TARGET.isna().any() or set(raw.TARGET.unique()) != {0, 1}:
        raise ValueError('TARGET must contain both classes 0 and 1, without nulls')
    y = raw.TARGET.astype(int)
    x = features(raw)
    idx_train, idx_hold = train_test_split(np.arange(len(raw)), test_size=.30, stratify=y, random_state=SEED)
    idx_val, idx_test = train_test_split(idx_hold, test_size=.5, stratify=y.iloc[idx_hold], random_state=SEED)
    model = make_model().fit(x.iloc[idx_train], y.iloc[idx_train])
    val_p = model.predict_proba(x.iloc[idx_val])[:,1]
    test_p = model.predict_proba(x.iloc[idx_test])[:,1]
    cutoff = .10  # illustrative, specified before test evaluation
    report = {'rows': len(raw), 'split': {'train': len(idx_train), 'validation': len(idx_val), 'test': len(idx_test)},
              'missing_rate_raw': {k: float(v) for k,v in raw[NUM_RAW+CAT].isna().mean().items()},
              'validation': metrics(y.iloc[idx_val], val_p), 'test': metrics(y.iloc[idx_test], test_p),
              'validation_policy_scenarios': [policy(y.iloc[idx_val], val_p, c) for c in [.05,.10,.15,.20]],
              'test_policy_illustrative': policy(y.iloc[idx_test], test_p, cutoff),
              'test_group_audit': audit_groups(raw.iloc[idx_test], y.iloc[idx_test], test_p, cutoff),
              'limitations': ['Random stratified split, not out-of-time validation', 'TARGET is a dataset-specific payment difficulty event', 'Policy cutoff is illustrative, not optimized or approved', 'Group audit is descriptive; no claim of fairness or regulatory compliance']}
    output = Path(output); output.mkdir(parents=True, exist_ok=True)
    (output/'metrics.json').write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding='utf-8')
    joblib.dump(model, output/'baseline.joblib')
    print(json.dumps({'validation': report['validation'], 'test': report['test'], 'policy': report['test_policy_illustrative']}, indent=2))
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--data', default='data/raw/application_train.csv')
    parser.add_argument('--output', default='artifacts')
    args = parser.parse_args()
    run(args.data, args.output)

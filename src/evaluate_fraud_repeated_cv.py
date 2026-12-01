from pathlib import Path
import json
import numpy as np
import pandas as pd
from scipy.special import expit, logit
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

import argparse
ROOT = Path("data")
REPEAT = Path("outputs/repeated_cv")
REF = Path("outputs/reference")
OUT = Path("outputs/eval")


def to_logit(values):
    values = np.asarray(values, dtype=np.float64)
    if values.min() >= 0 and values.max() <= 1:
        values = np.clip(values, 1e-6, 1 - 1e-6)
        return logit(values)
    return values


def rank_logit(values):
    ranks = rankdata(values, method='average') / (len(values) + 1.0)
    return logit(np.clip(ranks, 1e-6, 1 - 1e-6))


def delong_parts(labels, scores):
    positive, negative = scores[labels == 1], scores[labels == 0]
    m, n = len(positive), len(negative)
    ranks = rankdata(np.r_[positive, negative])
    return ((ranks[:m] - rankdata(positive)) / n,
            1 - (ranks[m:] - rankdata(negative)) / m)


def paired_delong(labels, candidate, reference):
    a10, a01 = delong_parts(labels, candidate)
    b10, b01 = delong_parts(labels, reference)
    delta = float(a10.mean() - b10.mean())
    se = float(np.sqrt(np.var(a10 - b10, ddof=1) / len(a10)
                       + np.var(a01 - b01, ddof=1) / len(a01)))
    return delta, se, delta - 1.6448536269514722 * se


def auc_by_fold(labels, candidate, reference, splits):
    return [float(roc_auc_score(labels[va], candidate[va]) -
                  roc_auc_score(labels[va], reference[va])) for _, va in splits]


def export(name, ids, values):
    frame = pd.DataFrame({'id': ids, 'is_fraud': expit(np.clip(values, -30, 30))})
    frame.to_csv(OUT / f'{name}.csv', index=False, float_format='%.11g')


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    train = pd.read_csv(ROOT / 'train.csv', usecols=['is_fraud'])
    test = pd.read_csv(ROOT / 'test.csv', usecols=['id'])
    y = train['is_fraud'].to_numpy(dtype=np.int8)
    ids = test['id'].to_numpy()
    splits = list(StratifiedKFold(5, shuffle=True, random_state=42).split(y, y))

    reference = np.load(REF / 'current.npy').astype(np.float64)
    ref_test_frame = pd.read_csv(REF / 'current.csv')
    ref_test_frame = ref_test_frame.set_index('id').loc[ids]
    reference_test = ref_test_frame['is_fraud'].to_numpy(dtype=np.float64)
    baseline_frame = pd.read_csv(REF / 'baseline_current.csv').set_index('id').loc[ids]
    baseline_test = baseline_frame['is_fraud'].to_numpy(dtype=np.float64)

    names = ['main', 'main_boost120', 'main_boost320']
    seeds = [42, 2026, 7]
    arrays = {(name, seed): np.load((ROOT / 'nov23' if seed == 42 else REPEAT) /
                                    f'{name}_{seed}_oof.npy').astype(np.float64)
              for name in names for seed in seeds}
    tests = {(name, seed): np.load((ROOT / 'nov23' if seed == 42 else REPEAT) /
                                   f'{name}_{seed}_test.npy').astype(np.float64)
             for name in names for seed in seeds}
    np.save(OUT / 'reference_oof.npy', reference.astype(np.float32))

    report = {'reference_auc': float(roc_auc_score(y, reference)),
              'reference_range': [float(reference.min()), float(reference.max())],
              'models': {}, 'candidates': []}
    for name in names:
        mean3 = np.mean([arrays[name, seed] for seed in seeds], axis=0)
        extra = np.mean([arrays[name, 2026], arrays[name, 7]], axis=0)
        report['models'][name] = {
            'auc_42': float(roc_auc_score(y, arrays[name, 42])),
            'auc_2026': float(roc_auc_score(y, arrays[name, 2026])),
            'auc_7': float(roc_auc_score(y, arrays[name, 7])),
            'auc_mean3': float(roc_auc_score(y, mean3)),
            'auc_extra2': float(roc_auc_score(y, extra)),
            'corr_extra_reference': float(np.corrcoef(extra, reference)[0, 1]),
        }

    weights = [0.0, 0.02, 0.05, 0.10, 0.15, 0.20, 0.30, 0.40, 0.50, 0.65, 0.80, 1.0]
    for name in names:
        extra_oof = np.mean([arrays[name, 2026], arrays[name, 7]], axis=0)
        extra_test = np.mean([tests[name, 2026], tests[name, 7]], axis=0)
        for domain in ('logit', 'rank'):
            if domain == 'logit':
                base = to_logit(reference)
                signal = to_logit(extra_oof)
                base_t = to_logit(reference_test)
                signal_t = to_logit(extra_test)
                baseline_t = to_logit(baseline_test)
            else:
                base = rank_logit(reference)
                signal = rank_logit(extra_oof)
                base_t = rank_logit(reference_test)
                signal_t = rank_logit(extra_test)
                baseline_t = rank_logit(baseline_test)
            for weight in weights:
                candidate = (1 - weight) * base + weight * signal
                candidate_test = (1 - weight) * base_t + weight * signal_t
                baseline_candidate = (1 - weight) * baseline_t + weight * signal_t
                delta, se, lower = paired_delong(y, candidate, reference)
                folds = auc_by_fold(y, candidate, reference, splits)
                item = {'model': name, 'domain': domain, 'weight': weight,
                        'auc': float(roc_auc_score(y, candidate)),
                        'delta': delta, 'se': se, 'delong_lower_90': lower,
                        'fold_deltas': folds, 'folds_improved': int(sum(d > 0 for d in folds)),
                        'mean_fold_delta': float(np.mean(folds))}
                report['candidates'].append(item)
                if (weight == 0.30 and domain == 'logit') or (
                        item['delta'] > 0 and item['folds_improved'] >= 4 and lower > 0):
                    tag = f'{name}_{domain}_w{weight:.2f}'
                    export(tag + '_robust', ids, candidate_test)
                    export(tag + '_baseline', ids, baseline_candidate)

    for domain in ('logit', 'rank'):
        if domain == 'logit':
            base, signal = to_logit(reference), np.mean(
                [to_logit(arrays['main_boost320', 2026]), to_logit(arrays['main_boost320', 7])], axis=0)
        else:
            base, signal = rank_logit(reference), np.mean(
                [rank_logit(arrays['main_boost320', 2026]), rank_logit(arrays['main_boost320', 7])], axis=0)
        selected = np.zeros(len(y), dtype=np.float64)
        chosen = []
        for fold, (_, va) in enumerate(splits, 1):
            fit = np.concatenate([other for j, (_, other) in enumerate(splits, 1) if j != fold])
            scored = []
            for weight in weights[1:]:
                candidate = (1 - weight) * base + weight * signal
                scored.append((roc_auc_score(y[fit], candidate[fit]), weight))
            _, weight = max(scored)
            chosen.append(weight)
            selected[va] = ((1 - weight) * base + weight * signal)[va]
        delta, se, lower = paired_delong(y, selected, reference)
        folds = auc_by_fold(y, selected, reference, splits)
        report[f'nested_{domain}'] = {'weights': chosen, 'auc': float(roc_auc_score(y, selected)),
                                      'delta': delta, 'se': se, 'delong_lower_90': lower,
                                      'fold_deltas': folds, 'folds_improved': int(sum(d > 0 for d in folds))}

    report['candidates'].sort(key=lambda x: x['delta'], reverse=True)
    (OUT / 'summary.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(json.dumps({k: v for k, v in report.items() if k != 'candidates'}, indent=2))
    print('TOP CANDIDATES')
    for item in report['candidates'][:15]:
        print(item)


if __name__ == '__main__':
    main()

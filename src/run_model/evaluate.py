"""Nested grouped validation. Outer predictions are never used for model selection."""
import argparse
import csv
from pathlib import Path

import numpy as np
from sklearn.metrics import confusion_matrix, roc_auc_score, f1_score, balanced_accuracy_score
from sklearn.model_selection import StratifiedGroupKFold, cross_val_predict

from . import acoustic
from .chen import dataset
from .parse_sound import default_data_dir


def folds(y, groups, seed):
    cv = StratifiedGroupKFold(5, shuffle=True, random_state=seed)
    for a, b in cv.split(np.zeros(len(y)), y, groups):
        if set(groups[a]) & set(groups[b]):
            raise ValueError('Overlapping IDs')
        yield a, b


def select(x, y, groups):
    inner = list(folds(y, groups, 17))
    best = None
    for k in (5, 15, 40, 'all'):
        for c in (.1, 1., 10.):
            model = acoustic.classifier().set_params(selectkbest__k=k, logisticregression__C=c)
            p = cross_val_predict(model, x, y, cv=inner, method='predict_proba')[:, 1]
            for threshold in np.arange(35, 81, 5)/100:
                pred = p >= threshold
                healthy = np.mean(~pred[y == 0])
                pathological = np.mean(pred[y == 1])
                # Require useful recall for both classes before maximizing accuracy.
                key = (min(healthy/.30, pathological/.65, 1.), np.mean(pred == y),
                       (healthy+pathological)/2)
                if best is None or key > best[0]:
                    best = key, model, threshold
    return best[1].fit(x, y), best[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', type=Path, default=default_data_dir())
    parser.add_argument('--output', type=Path, default=Path('artifacts/acoustic/nested.csv'))
    args = parser.parse_args()
    names, groups, y = dataset(args.data_dir)
    x = acoustic.inputs(args.data_dir, names)
    p = np.zeros(len(y))
    pred = np.zeros_like(y)
    rows = []
    for fold, (a, b) in enumerate(folds(y, groups, 42), 1):
        model, threshold = select(x[a], y[a], groups[a])
        p[b] = model.predict_proba(x[b])[:, 1]
        pred[b] = p[b] >= threshold
        k = model.named_steps['selectkbest'].k
        c = model.named_steps['logisticregression'].C
        rows.extend((names[i], groups[i], fold, k, c, threshold, y[i], p[i], pred[i]) for i in b)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('w', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['name','group','fold','k','C','threshold','actual','score','prediction'])
        writer.writerows(rows)
    print(f'Nested accuracy: {np.mean(pred == y):.4f}, majority: {y.mean():.4f}')
    print(f'Balanced accuracy: {balanced_accuracy_score(y, pred):.4f}')
    print(f'Macro F1: {f1_score(y, pred, average="macro"):.4f}')
    print(f'Pooled ROC AUC: {roc_auc_score(y, p):.4f}')
    print(confusion_matrix(y, pred))


if __name__ == '__main__':
    main()

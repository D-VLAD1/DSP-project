"""Nested grouped validation. Outer predictions are never used for model selection."""
import argparse
import csv
from pathlib import Path

import numpy as np
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import StratifiedGroupKFold

from .dataset import dataset, split
from .parse_sound import default_data_dir
from .train import variant_folder


def folds(y, groups, seed):
    cv = StratifiedGroupKFold(5, shuffle=True, random_state=seed)
    for a, b in cv.split(np.zeros(len(y)), y, groups):
        if set(groups[a]) & set(groups[b]):
            raise ValueError('Overlapping IDs')
        yield a, b


def evaluate_verma(directory, output, variant, train_only=False):
    from . import verma
    from .train import metrics
    names, groups, y = dataset(directory)
    if train_only:
        train, _ = split(groups, y)
        names, groups, y = names[train], groups[train], y[train]
    x = verma.inputs(directory, names)
    scores = np.empty((len(y), 3))
    assignment = np.zeros(len(y), dtype=int)
    partitions = folds if variant == "paper" else verma.even_folds
    for fold, (a, b) in enumerate(partitions(y, groups, 42), 1):
        print(f'Outer fold {fold}/5', flush=True)
        scaling, models, meta, *_ = verma.fit_stack([x[i] for i in a], y[a], groups[a], variant)
        scores[b, :2] = verma.probabilities(scaling, models, [x[i] for i in b])
        scores[b, 2] = meta.predict_proba(scores[b, :2])[:, 1]
        assignment[b] = fold
    if not assignment.all() or not np.isfinite(scores).all():
        raise ValueError('Incomplete outer predictions')
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open('w', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['name', 'group', 'fold', 'actual', 'lstm', 'ann', 'xgb', 'prediction'])
        writer.writerows(zip(names, groups, assignment, y, *scores.T, (scores[:, 2] >= .5).astype(int)))
    for label, p in zip(('LSTM', 'ANN', 'XGBoost'), scores.T):
        print(label, metrics(y, np.column_stack((1-p, p))))
    print(confusion_matrix(y, scores[:, 2] >= .5))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', type=Path, default=default_data_dir())
    parser.add_argument('--output', type=Path)
    parser.add_argument('--train-only', action='store_true', help='Evaluate only the training records')
    parser.add_argument('--variant', choices=['paper', 'even', 'weighted'], default='weighted',
                        help='Original folds, even folds, or even folds with neural class weights')
    args = parser.parse_args()
    filename = 'nested-train.csv' if args.train_only else 'nested.csv'
    output = args.output or Path('artifacts') / variant_folder(args.variant) / filename
    evaluate_verma(args.data_dir, output, args.variant, args.train_only)


if __name__ == '__main__':
    main()

"""Evaluate a trusted saved classifier on held-out VOICED IDs."""
import argparse
import csv
import pickle
from pathlib import Path

import numpy as np
from sklearn.metrics import classification_report, confusion_matrix

from . import acoustic, chen
from .chen import CLASSES, dataset
from .parse_sound import default_data_dir
from .train import metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', type=Path, default=default_data_dir())
    parser.add_argument('--model', type=Path, default=Path('artifacts/acoustic'))
    args = parser.parse_args()
    with (args.model / 'model.pkl').open('rb') as stream:
        bundle = pickle.load(stream)
    names, groups, labels = dataset(args.data_dir)
    test = np.isin(names, list(bundle['test']))
    if (dict(zip(names[test], groups[test])) != bundle['test']
            or set(groups[test]) & bundle['train_groups']):
        raise ValueError('Test partition changed or overlaps training IDs')
    y = labels[test]
    extractor = acoustic if bundle.get('method', 'chen') == 'acoustic' else chen
    threshold = bundle.get('threshold', .5)
    print(f'Majority baseline (pathological): {y.mean():.4f}, threshold: {threshold}')
    probabilities = bundle['model'].predict_proba(extractor.inputs(args.data_dir, names[test]))
    pred = (probabilities[:, 1] >= threshold).astype(int)
    for name, value in metrics(y, probabilities, threshold).items():
        print(f'{name}: {value:.4f}')
    print(classification_report(y, pred, labels=[0, 1], target_names=CLASSES, digits=4, zero_division=0))
    print(confusion_matrix(y, pred, labels=[0, 1]))
    with (args.model / 'predictions.csv').open('w', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['name', 'true_class', 'predicted_class', 'probability_pathological'])
        writer.writerows(zip(names[test], y, pred, probabilities[:, 1]))


if __name__ == '__main__':
    main()

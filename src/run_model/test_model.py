"""Evaluate a trusted saved model on the original held-out recordings."""
import argparse
import csv
import pickle
from pathlib import Path

import numpy as np

from .network import predict
from .parse_sound import default_data_dir
from .peng import CLASSES, dataset, inputs, report, vote


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', type=Path, default=default_data_dir())
    parser.add_argument('--model', type=Path, default=Path('artifacts/peng'))
    args = parser.parse_args()
    with (args.model / 'svm.pkl').open('rb') as stream:
        bundle = pickle.load(stream)
    names, groups, labels = dataset(args.data_dir)
    test = np.isin(names, list(bundle['test']))
    if (dict(zip(names[test], groups[test])) != bundle['test']
            or set(groups[test]) & bundle['train_groups']):
        raise ValueError('Test partition changed or overlaps training IDs')
    import tensorflow as tf
    prefix = tf.keras.models.load_model(args.model / 'prefix.keras', compile=False)
    tail = tf.keras.models.load_model(args.model / 'tail.keras', compile=False)
    images, owners = inputs(args.data_dir, names[test])
    pred = predict(bundle, tail.predict(prefix.predict(images)))
    four = vote(pred, owners, test.sum())
    binary = vote((pred != 0).astype(int), owners, test.sum())
    print('Four classes per recording')
    report(labels[test], four, CLASSES)
    print('Binary per recording')
    report((labels[test] != 0).astype(int), binary, ('healthy', 'pathological'))
    with (args.model / 'predictions.csv').open('w', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['name', 'true_class', 'predicted_class', 'true_binary', 'predicted_binary'])
        writer.writerows(zip(names[test], labels[test], four, (labels[test] != 0).astype(int), binary))


if __name__ == '__main__':
    main()

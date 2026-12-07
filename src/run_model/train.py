"""Train a recording-level VOICED classifier with grouped validation."""
import argparse
from pathlib import Path

import numpy as np
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, roc_auc_score

from .parse_sound import default_data_dir


def metrics(y, probabilities, threshold=.5):
    pred = (probabilities[:, 1] >= threshold).astype(int)
    return dict(accuracy=accuracy_score(y, pred), balanced_accuracy=balanced_accuracy_score(y, pred),
                macro_f1=f1_score(y, pred, average='macro'), roc_auc=roc_auc_score(y, probabilities[:, 1]))


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', type=Path, default=default_data_dir())
    parser.add_argument('--output', type=Path)
    parser.add_argument('--variant', choices=['paper', 'even', 'weighted'], default='weighted',
                        help='Original folds, even folds, or even folds with neural class weights')
    args = parser.parse_args(argv)
    if args.output is None:
        args.output = Path('artifacts') / variant_folder(args.variant)
    return args


def variant_folder(variant):
    return 'verma' if variant == 'paper' else f'verma-{variant}'


def main():
    from .verma import train
    args = parse_args()
    train(args.data_dir, args.output, args.variant)


if __name__ == '__main__':
    main()

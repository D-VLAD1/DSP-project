"""Train a recording-level VOICED classifier with grouped validation."""
import argparse
import pickle
from pathlib import Path

import numpy as np
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold

from . import acoustic, chen
from .chen import dataset, split
from .network import VoiceDNN
from .parse_sound import default_data_dir


def metrics(y, probabilities, threshold=.5):
    pred = (probabilities[:, 1] >= threshold).astype(int)
    return dict(accuracy=accuracy_score(y, pred), balanced_accuracy=balanced_accuracy_score(y, pred),
                macro_f1=f1_score(y, pred, average='macro'), roc_auc=roc_auc_score(y, probabilities[:, 1]))


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', type=Path, default=default_data_dir())
    parser.add_argument('--method', choices=['verma', 'acoustic', 'chen'], default='verma')
    parser.add_argument('--output', type=Path)
    parser.add_argument('--repeats', type=int, default=1, help='CV repeats for acoustic and chen only')
    args = parser.parse_args(argv)
    if args.repeats < 1:
        parser.error('Expected a positive repeat count')
    if args.output is None:
        args.output = Path("artifacts") / args.method
    return args


def validate(x, y, ids, method, threshold, run):
    cv = StratifiedGroupKFold(5, shuffle=True, random_state=42+run)
    out = np.empty((len(y), 2))
    for fold, (a, b) in enumerate(cv.split(x, y, ids), 1):
        if set(ids[a]) & set(ids[b]):
            raise ValueError('Overlapping validation IDs')
        model = acoustic.classifier() if method == 'acoustic' else VoiceDNN(seed=42+run*5+fold)
        model.fit(x[a], y[a])
        out[b] = model.predict_proba(x[b])
    return metrics(y, out, threshold)


def main():
    args = parse_args()
    if args.method == 'verma':
        if args.repeats != 1:
            raise SystemExit('--repeats applies only to acoustic and chen')
        from .verma import train as train_verma
        return train_verma(args.data_dir, args.output)
    names, groups, labels = dataset(args.data_dir)
    train, test = split(groups, labels)
    if set(groups[train]) & set(groups[test]):
        raise ValueError('Overlapping test IDs')
    print(f'{len(train)} training and {len(test)} held-out recordings')
    extractor = acoustic if args.method == 'acoustic' else chen
    threshold = .60 if args.method == 'acoustic' else .50
    x = extractor.inputs(args.data_dir, names[train])
    y, ids = labels[train], groups[train]
    results = [validate(x, y, ids, args.method, threshold, run) for run in range(args.repeats)]
    for key in results[0]:
        values = [r[key] for r in results]
        print(f'CV {key}: {np.mean(values):.4f} ± {np.std(values):.4f}')
    model = (acoustic.classifier() if args.method == 'acoustic' else VoiceDNN()).fit(x, y)
    args.output.mkdir(parents=True, exist_ok=True)
    np.savetxt(args.output / 'cv_metrics.csv', [list(r.values()) for r in results],
               delimiter=',', header=','.join(results[0]), comments='')
    bundle = dict(method=args.method, threshold=threshold, model=model, train_groups=set(ids), test=dict(zip(names[test], groups[test])))
    with (args.output / 'model.pkl').open('wb') as stream:
        pickle.dump(bundle, stream)
    print(f'Saved {args.output / "model.pkl"}')


if __name__ == '__main__':
    main()

"""Run five-fold window validation, or train for held-out recordings."""
import argparse
import pickle
from pathlib import Path

import numpy as np
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold

from .network import backbone, fit, predict
from .parse_sound import default_data_dir
from .peng import CLASSES, balanced, dataset, inputs, report, split


def validate(template, x, y, groups, paper, repeats):
    results = []
    for run in range(repeats):
        seed = 42 + run
        if paper:
            pool = balanced(y, seed, 260)
            folds = StratifiedKFold(5, shuffle=True, random_state=seed).split(pool, y[pool])
        else:
            pool = np.arange(len(y))
            folds = StratifiedGroupKFold(5, shuffle=True, random_state=seed).split(x, y, groups)
        predictions = np.empty(len(pool), dtype=int)
        for fold, (a, b) in enumerate(folds):
            train, valid = pool[a], pool[b]
            if not paper:
                train = train[balanced(y[train], seed+fold)]
                assert not set(groups[train]).intersection(groups[valid])
            tail, bundle = fit(template, x[train], y[train], 100*seed+fold)
            predictions[b] = predict(bundle, tail.predict(x[valid], verbose=0))
            print(f'Run {run+1}, fold {fold+1}, window accuracy {(predictions[b]==y[valid]).mean():.4f}',
                  flush=True)
        truth = y[pool]
        report(truth, predictions, CLASSES)
        results.append(np.mean(truth == predictions))
    print(f'Four-class window accuracy {np.mean(results):.4f} ± {np.std(results):.4f}')
    return results


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', type=Path, default=default_data_dir())
    parser.add_argument('--output', type=Path, default=Path('artifacts/peng'))
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--paper', dest='paper', action='store_true',
                      help='Full dataset, overlapping windows, CV only (default)')
    mode.add_argument('--grouped', dest='paper', action='store_false',
                      help='Group by participant ID and save a model for held-out testing')
    parser.set_defaults(paper=True)
    parser.add_argument('--repeats', type=int, default=1,
                        help='Number of five-fold CV repetitions (default: 1)')
    args = parser.parse_args(argv)
    if args.repeats < 1:
        parser.error('Expected a positive repeat count')
    return args


def main():
    args = parse_args()
    if args.paper:
        print(f'Window-level cross-validation: {args.repeats} repeat(s), 5 folds each. '
              'Participant IDs may overlap between folds.', flush=True)
    else:
        print(f'Grouped cross-validation: {args.repeats} repeat(s), 5 folds each. '
              'Participant IDs are kept separate.', flush=True)
    names, groups, labels = dataset(args.data_dir)
    train, test = split(groups, labels)
    selected = np.arange(len(names)) if args.paper else train
    try:
        prefix, template = backbone()
    except ImportError as exc:
        parser.error(f'{exc}. Install requirements-openl3.txt as described in README.md')
    images, owners = inputs(args.data_dir, names[selected])
    x = prefix.predict(images, batch_size=32, verbose=1)
    del images
    y = labels[selected][owners]
    scores = validate(template, x, y, groups[selected][owners], args.paper, args.repeats)
    args.output.mkdir(parents=True, exist_ok=True)
    mode = 'paper' if args.paper else 'grouped'
    np.savetxt(args.output / f'{mode}_accuracy.csv', scores, header='accuracy', comments='')
    if args.paper:
        return
    chosen = balanced(y, 42)
    tail, bundle = fit(template, x[chosen], y[chosen], 42)
    prefix.save(args.output / 'prefix.keras')
    tail.save(args.output / 'tail.keras')
    bundle.update(train_groups=set(groups[train]), test=dict(zip(names[test], groups[test])))
    with (args.output / 'svm.pkl').open('wb') as stream:
        pickle.dump(bundle, stream)


if __name__ == '__main__':
    main()

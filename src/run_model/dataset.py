"""VOICED labels and grouped train/test partition."""
from pathlib import Path

import numpy as np
from sklearn.model_selection import train_test_split

from .parse_sound import parse_voice_info

CLASSES = ('healthy', 'pathological')


def dataset(directory: Path):
    rows = []
    for path in sorted(directory.glob('voice*.dat')):
        info = parse_voice_info(directory / f'{path.stem}-info.txt')
        diagnosis = info['diagnosis'].strip().lower()
        if not info['record_id'] or not diagnosis.startswith(
            ('healthy', 'hyperkinetic dysphonia', 'hypokinetic dysphonia', 'reflux laryngitis')
        ):
            raise ValueError(f'Unknown diagnosis or missing ID for {path.stem}')
        rows.append((path.stem, info['record_id'], int(not diagnosis.startswith('healthy'))))
    if not rows:
        raise ValueError(f'No VOICED recordings in {directory}')
    names, groups, labels = map(np.asarray, zip(*rows))
    return names, groups, labels


def split(groups, labels, seed=42):
    ids, first, inverse = np.unique(groups, return_index=True, return_inverse=True)
    if not np.array_equal(labels[first][inverse], labels):
        raise ValueError('Conflicting group labels')
    train, test = train_test_split(ids, stratify=labels[first], test_size=.3, random_state=seed)
    return np.flatnonzero(np.isin(groups, train)), np.flatnonzero(np.isin(groups, test))

"""VOICED loading and 12-dimensional MFCC representations."""
from pathlib import Path

import numpy as np
from scipy.fft import dct
from sklearn.model_selection import train_test_split

from .parse_sound import load_samples, parse_hea, parse_voice_info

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


def mel_bank(rate=8000, nfft=256, nfilters=26):
    mel_max = 2595 * np.log10(1 + rate / 1400)
    edges = 700 * (10 ** (np.linspace(0, mel_max, nfilters + 2) / 2595) - 1)
    frequencies = np.fft.rfftfreq(nfft, 1 / rate)
    rising = (frequencies - edges[:-2, None]) / np.diff(edges)[:-1, None]
    falling = (edges[2:, None] - frequencies) / np.diff(edges)[1:, None]
    return np.maximum(0, np.minimum(rising, falling))


BANK = mel_bank()


def mfcc(samples, rate):
    """Return one 12-MFCC vector per active 25 ms frame, excluding c0."""
    samples = np.asarray(samples, dtype=float)
    if rate != 8000 or samples.ndim != 1 or len(samples) < 1400 or not np.isfinite(samples).all():
        raise ValueError('Expected finite mono VOICED audio at 8 kHz')
    samples = samples[1200:]
    peak = np.max(np.abs(samples))
    if peak == 0:
        raise ValueError('Silent recording')
    samples = samples / peak
    frames = np.lib.stride_tricks.sliding_window_view(samples, 200)[::80]
    energy = np.mean(frames**2, axis=1)
    active = energy > energy.max() * 1e-3
    emphasized = np.r_[samples[0], samples[1:] - .97 * samples[:-1]]
    frames = np.lib.stride_tricks.sliding_window_view(emphasized, 200)[::80][active]
    power = np.abs(np.fft.rfft(frames * np.hamming(200), n=256))**2 / 256
    log_mel = np.log(np.maximum(power @ BANK.T, 1e-12))
    return dct(log_mel, type=2, norm='ortho', axis=1)[:, 1:13]


def inputs(directory, names):
    """One recording = one 12-dimensional vector (mean over active frames)."""
    features = []
    for name in names:
        header = parse_hea(directory / f'{name}.hea')
        features.append(mfcc(load_samples(header, directory), header.sampling_frequency).mean(axis=0))
    return np.stack(features)

"""Signal processing and linear local tangent space alignment."""
from pathlib import Path

import numpy as np
from scipy.linalg import eigh
from scipy.signal import resample_poly
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.neighbors import NearestNeighbors

from .parse_sound import parse_voice_info, parse_hea, load_samples

CLASSES = ('healthy', 'hyperkinetic dysphonia', 'hypokinetic dysphonia', 'reflux laryngitis')


def dataset(directory: Path):
    rows = []
    for path in sorted(directory.glob('voice*.dat')):
        info = parse_voice_info(directory / f'{path.stem}-info.txt')
        diagnosis = info['diagnosis'].strip().lower()
        label = next((i for i, name in enumerate(CLASSES) if diagnosis.startswith(name)), None)
        if label is None or not info['record_id']:
            raise ValueError(f'Unknown diagnosis or missing ID for {path.stem}')
        rows.append((path.stem, info['record_id'], label))
    if not rows:
        raise ValueError(f'No VOICED files in {directory}')
    names, groups, labels = map(np.asarray, zip(*rows))
    return names, groups, labels


def split(groups, labels):
    ids, first, inverse = np.unique(groups, return_index=True, return_inverse=True)
    binary = labels != 0
    if not np.array_equal(binary[first][inverse], binary):
        raise ValueError('Conflicting group labels')
    train, test = train_test_split(ids, stratify=binary[first], test_size=.3, random_state=42)
    return np.flatnonzero(np.isin(groups, train)), np.flatnonzero(np.isin(groups, test))


def windows(samples, rate):
    if rate != 8000 or samples.ndim != 1 or not np.isfinite(samples).all() or len(samples) < 9392:
        raise ValueError('Expected at least 9392 finite mono samples at 8 kHz')
    return np.lib.stride_tricks.sliding_window_view(samples[1200:], 8192)[::4096]


def mel_bank():
    # Slaney scale, linear below 1 kHz and logarithmic above.
    step = np.log(6.4) / 27
    mel = np.linspace(0, 15 + np.log(24) / step, 130)
    edges = np.where(mel < 15, mel * 1000 / 15, 1000 * np.exp(step * (mel - 15)))
    freq = np.fft.rfftfreq(2048, 1 / 48000)
    left = (freq - edges[:-2, None]) / np.diff(edges)[:-1, None]
    right = (edges[2:, None] - freq) / np.diff(edges)[1:, None]
    return np.maximum(0, np.minimum(left, right)) * (2 / (edges[2:] - edges[:-2]))[:, None]


BANK = mel_bank()


def spectrum(window):
    x = resample_poly(window, 6, 1)
    frames = np.lib.stride_tricks.sliding_window_view(np.pad(x, (1024, 1024)), 2048)[::248]
    power = abs(np.fft.rfft(frames * np.hanning(2049)[:-1])) ** 2
    db = 10 * np.log10(np.maximum(BANK @ power.T, 1e-10))
    return np.maximum(db - db.max(), -80).astype('float32')[..., None]


def inputs(directory, names):
    images, owners = [], []
    for i, name in enumerate(names):
        header = parse_hea(directory / f'{name}.hea')
        for window in windows(load_samples(header, directory), header.sampling_frequency):
            images.append(spectrum(window))
            owners.append(i)
    return np.stack(images), np.asarray(owners)


def balanced(y, seed, count=None):
    rng = np.random.default_rng(seed)
    size = min(np.bincount(y, minlength=4)) if count is None else count
    if size < 1:
        raise ValueError('All four classes are required')
    return rng.permutation(np.concatenate([
        rng.choice(np.flatnonzero(y == c), size, replace=False) for c in range(4)
    ]))


class LLTSA:
    """Learn a linear map minimizing local tangent reconstruction residuals."""

    def __init__(self, dimensions=40, neighbors=60):
        self.dimensions = dimensions
        self.neighbors = neighbors

    def fit(self, x):
        x = np.asarray(x, dtype=float)
        self.mean = x.mean(axis=0)
        x = x - self.mean
        k = min(self.neighbors, len(x))
        d = self.dimensions
        if k <= d + 1 or x.shape[1] < d:
            raise ValueError('Insufficient samples or embedding dimensions for LLTSA')
        gram = x @ x.T
        alignment = np.zeros_like(gram)
        neighborhoods = NearestNeighbors(n_neighbors=k).fit(x).kneighbors(x, return_distance=False)
        center = np.eye(k) - np.ones((k, k)) / k
        for idx in neighborhoods:
            block = np.ix_(idx, idx)
            local = center @ gram[block] @ center
            _, tangent = eigh(local, subset_by_index=(k-d, k-1))
            residual = center - tangent @ tangent.T
            alignment[block] += residual.T @ residual
        # Solve only on the identifiable range of the centered training matrix.
        # Directions in its null space have zero alignment cost and carry no
        # training information. Diagonal ridge alone makes those false optima.
        u, singular, vt = np.linalg.svd(x, full_matrices=False)
        keep = singular > singular[0] * np.sqrt(1e-7)
        if np.count_nonzero(keep) < d:
            raise ValueError('Training embeddings have insufficient effective rank')
        u = u[:, keep]
        whitening = vt[keep].T / singular[keep]
        cost = u.T @ alignment @ u
        _, directions = eigh((cost + cost.T) / 2, subset_by_index=(0, d-1))
        self.projection = whitening @ directions
        return self

    def transform(self, x):
        return (x - self.mean) @ self.projection


def report(y, pred, names):
    labels = np.arange(len(names))
    print(classification_report(y, pred, labels=labels, target_names=names, digits=4, zero_division=0))
    print(confusion_matrix(y, pred, labels=labels))


def vote(pred, owners, size):
    return np.array([np.bincount(pred[owners == i], minlength=4).argmax() for i in range(size)])

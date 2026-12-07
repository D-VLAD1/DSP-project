"""Recording-level acoustic features. No statistics are shared across recordings."""
import numpy as np

from .chen import mfcc
from .parse_sound import load_samples, parse_hea


def summary(x):
    return np.concatenate([np.atleast_1d(v) for v in
                           (x.mean(0), x.std(0), *np.percentile(x, [10, 50, 90], axis=0))])


def periodicity(frames, rate):
    """Normalized autocorrelation with parabolic peak refinement, 65–400 Hz."""
    n = frames.shape[1]
    spectrum = np.fft.rfft(frames, 2*n)
    ac = np.fft.irfft(abs(spectrum)**2, 2*n)[:, :n]
    energy = np.cumsum(np.c_[np.zeros(len(frames)), frames**2], axis=1)
    lags = np.arange(n)
    norm = np.sqrt(energy[:, n-lags] * np.maximum(energy[:, -1:] - energy[:, lags], 0))
    corr = ac / np.maximum(norm, 1e-12)
    peaks = (corr > np.roll(corr, 1, axis=1)) & (corr >= np.roll(corr, -1, axis=1))
    valid = (lags >= rate/400) & (lags <= rate/65)
    # Prefer the first strong peak over integer multiples of the period.
    score = np.where(peaks & valid, corr - .04*np.log2(np.maximum(lags, 1)), -np.inf)
    k = score.argmax(1)
    k[k == 0] = round(rate/150)
    rows = np.arange(len(k))
    a, b, c = (corr[rows, k+i] for i in (-1, 0, 1))
    shift = np.clip(.5*(a-c)/np.minimum(a-2*b+c, -1e-12), -.5, .5)
    strength = np.clip(b-.25*(a-c)*shift, 1e-5, 1-1e-5)
    return rate/(k+shift), strength


def features(samples, rate):
    cep = mfcc(samples, rate)
    x = np.asarray(samples[1200:], float)
    if len(x) < 480:
        raise ValueError('Need at least 60 ms after trimming')
    x = x / np.max(np.abs(x))
    frames = np.lib.stride_tricks.sliding_window_view(x, 480)[::80]
    frames = frames - frames.mean(1, keepdims=True)
    rms = np.sqrt(np.mean(frames**2, axis=1))
    active = rms > max(rms.max()*.032, 1e-10)
    if not active.any():
        raise ValueError('No active speech')
    frames, rms = frames[active], rms[active]
    pitch, strength = periodicity(frames, rate)
    hnr = 10*np.log10(strength/(1-strength))
    mag = abs(np.fft.rfft(frames*np.hanning(480), 512)) + 1e-12
    freq = np.fft.rfftfreq(512, 1/rate)
    p = mag/mag.sum(1, keepdims=True)
    centroid = p @ freq
    entropy = -(p*np.log(p)).sum(1)
    flatness = np.exp(np.log(mag).mean(1))/mag.mean(1)
    high = p[:, freq >= 1500].sum(1)
    log_pitch = np.log2(pitch)
    log_amp = np.log(rms)
    changes = np.abs(np.diff(np.c_[log_pitch, log_amp, hnr, centroid], axis=0,
                             prepend=[[log_pitch[0], log_amp[0], hnr[0], centroid[0]]]))
    acoustic = np.c_[log_pitch, strength, hnr, centroid, entropy, flatness, high, changes]
    delta = np.diff(cep, axis=0, prepend=cep[:1])
    return np.r_[summary(acoustic), cep.mean(0), cep.std(0), delta.std(0)]


def inputs(directory, names):
    rows = []
    for name in names:
        header = parse_hea(directory / f'{name}.hea')
        rows.append(features(load_samples(header, directory), header.sampling_frequency))
    return np.stack(rows)


def classifier():
    from sklearn.feature_selection import SelectKBest
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import QuantileTransformer

    return make_pipeline(QuantileTransformer(n_quantiles=50, random_state=42),
                         SelectKBest(k=15), LogisticRegression(C=1., max_iter=1000))

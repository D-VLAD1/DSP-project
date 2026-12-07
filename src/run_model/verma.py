"""Verma et al. (2023), Algorithm 1, with grouped out-of-fold stacking."""
import csv
import json
import pickle

import librosa
import numpy as np
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler

from .chen import dataset, split
from .parse_sound import load_samples, parse_hea


def features(signal, rate, age, sex):
    if rate != 8000 or sex.lower() not in ('f', 'm') or not 0 < age < 130:
        raise ValueError('Expected VOICED audio at 8 kHz, age and sex')
    if not np.isfinite(signal).all() or not np.any(signal):
        raise ValueError('Invalid or silent audio')
    x, _ = librosa.effects.trim(signal, top_db=60)
    mfcc = librosa.feature.mfcc(y=x, sr=rate, n_mfcc=20).T
    pitch, _, _ = librosa.pyin(x, sr=rate, fmin=librosa.note_to_hz('C2'),
                                fmax=librosa.note_to_hz('C7'))
    if not np.isfinite(pitch).any():
        raise ValueError('No voiced frames for F0')
    centroid = librosa.feature.spectral_centroid(y=x, sr=rate).mean()
    return mfcc, np.array([np.nanmean(pitch), centroid, age, int(sex.lower() == 'm')])


def inputs(directory, names):
    rows = []
    for name in names:
        h = parse_hea(directory / f'{name}.hea')
        if h.age is None or h.sex is None:
            raise ValueError(f'Missing age or sex in {name}.hea')
        rows.append(features(load_samples(h, directory), h.sampling_frequency, h.age, h.sex))
    return rows


def pad(rows, length):
    out = np.zeros((len(rows), length, 20), dtype=np.float32)
    for i, (seq, _) in enumerate(rows):
        part = seq[-length:]
        out[i, -len(part):] = part
    return out


class Scaling:
    def fit(self, rows):
        self.length = max(len(seq) for seq, _ in rows)
        self.audio = StandardScaler().fit(pad(rows, self.length).reshape(-1, 20))
        self.static = StandardScaler().fit([v for _, v in rows])
        return self

    def transform(self, rows):
        seq = pad(rows, self.length)
        return (self.audio.transform(seq.reshape(-1, 20)).reshape(seq.shape),
                self.static.transform([v for _, v in rows]).astype('float32'))


def networks():
    from tensorflow import keras
    L = keras.layers
    lstm = keras.Sequential([
        keras.Input((None, 20)), L.LSTM(64, return_sequences=True), L.LSTM(32),
        L.Dense(16, activation='relu'), L.Dense(1, activation='sigmoid')])
    ann = keras.Sequential([
        keras.Input((4,)), L.Dense(128, activation='relu'), L.Dense(64, activation='relu'),
        L.Dropout(.2), L.Dense(16, activation='relu'), L.Dense(1, activation='sigmoid')])
    for model in (lstm, ann):
        model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
    return lstm, ann


def fit_base(rows, y, seed):
    import tensorflow as tf
    tf.keras.backend.clear_session()
    tf.keras.utils.set_random_seed(seed)
    tf.config.experimental.enable_op_determinism()
    scaling = Scaling().fit(rows)
    models = networks()
    histories = {}
    for name, model, x, epochs in zip(('lstm', 'ann'), models, scaling.transform(rows), (25, 10)):
        histories[name] = model.fit(x, y, epochs=epochs, batch_size=32, verbose=0).history
    return scaling, models, histories


def probabilities(scaling, models, rows):
    return np.column_stack([model(x, training=False).numpy().ravel()
                            for model, x in zip(models, scaling.transform(rows))])


def stack_inputs(rows, y, groups, seed):
    scores = np.full((len(y), 2), np.nan)
    folds = np.zeros(len(y), dtype=int)
    cv = StratifiedGroupKFold(5, shuffle=True, random_state=seed)
    for fold, (a, b) in enumerate(cv.split(np.zeros(len(y)), y, groups), 1):
        if set(groups[a]) & set(groups[b]) or folds[b].any():
            raise ValueError('Overlapping stacking fold')
        print(f'Stacking fold {fold}/5', flush=True)
        scaling, models, _ = fit_base([rows[i] for i in a], y[a], seed+fold)
        scores[b] = probabilities(scaling, models, [rows[i] for i in b])
        folds[b] = fold
    if not np.isfinite(scores).all() or not folds.all():
        raise ValueError('Incomplete stacking predictions')
    return scores, folds


def fit_stack(rows, y, groups):
    from xgboost import XGBClassifier
    scores, folds = stack_inputs(rows, y, groups, 42)
    meta = XGBClassifier(max_depth=2, learning_rate=1., objective='binary:logistic',
                         n_estimators=10, random_state=42, n_jobs=1)
    meta.fit(scores, y)
    print('Training final LSTM and ANN', flush=True)
    scaling, models, histories = fit_base(rows, y, 42)
    return scaling, models, meta, histories, scores, folds


def train(directory, output):
    names, groups, labels = dataset(directory)
    a, b = split(groups, labels)
    if set(groups[a]) & set(groups[b]):
        raise ValueError('Overlapping test IDs')
    print(f'Extracting features for {len(a)} training recordings', flush=True)
    rows = inputs(directory, names[a])
    y = labels[a]
    scaling, models, meta, histories, scores, folds = fit_stack(rows, y, groups[a])
    output.mkdir(parents=True, exist_ok=True)
    for name, model in zip(('lstm', 'ann'), models):
        model.save(output / f'{name}.keras')
    meta.save_model(output / 'xgb.json')
    (output / 'history.json').write_text(json.dumps(histories, indent=2))
    with (output / 'stacking.csv').open('w', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['name', 'group', 'fold', 'actual', 'lstm', 'ann'])
        writer.writerows(zip(names[a], groups[a], folds, y, *scores.T))
    bundle = dict(method='verma', threshold=.5, scaling=scaling, train_groups=set(groups[a]),
                  test=dict(zip(names[b], groups[b])))
    with (output / 'model.pkl').open('wb') as stream:
        pickle.dump(bundle, stream)
    print(f'Saved {output}')


def predict(output, scaling, rows):
    from tensorflow import keras
    from xgboost import XGBClassifier
    models = [keras.models.load_model(output / f'{name}.keras', compile=False)
              for name in ('lstm', 'ann')]
    meta = XGBClassifier()
    meta.load_model(output / 'xgb.json')
    scores = probabilities(scaling, models, rows)
    return meta.predict_proba(scores), scores

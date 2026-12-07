"""Two layer-wise pretrained sparse autoencoders and a fine-tuned softmax.

Uses full-batch L-BFGS and explicit gradients; only NumPy/SciPy are needed.
"""
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, logsumexp
from sklearn.preprocessing import StandardScaler


def optimize(objective, initial, iterations):
    result = minimize(objective, initial, jac=True, method='L-BFGS-B',
                      options={'maxiter': iterations, 'ftol': 1e-9})
    if not np.isfinite(result.fun) or not np.isfinite(result.x).all():
        raise FloatingPointError('Non-finite optimization result')
    if not result.success and result.status != 1:
        raise RuntimeError(f'Optimization failed: {result.message}')
    return result.x


def initialize(rng, n_in, n_out):
    limit = np.sqrt(6 / (n_in + n_out))
    return rng.uniform(-limit, limit, size=(n_in, n_out))


def unpack(theta, shapes):
    offsets = np.cumsum([0] + [int(np.prod(shape)) for shape in shapes])
    return [theta[a:b].reshape(shape) for a, b, shape in zip(offsets[:-1], offsets[1:], shapes)]


def pack(*arrays):
    return np.concatenate([a.ravel() for a in arrays])


def autoencoder_loss(theta, x, hidden, rho=.1, beta=1., l2=1e-3):
    """Mean squared reconstruction + KL sparsity + L2; exact gradient."""
    n, d = x.shape
    w, b, v, c = unpack(theta, [(d, hidden), (hidden,), (hidden, d), (d,)])
    h = expit(x @ w + b)
    error = h @ v + c - x
    mean = np.clip(h.mean(axis=0), 1e-12, 1-1e-12)
    kl = rho * np.log(rho / mean) + (1-rho) * np.log((1-rho) / (1-mean))
    loss = .5 * np.sum(error**2) / n + beta * kl.sum() + .5*l2*(np.sum(w*w)+np.sum(v*v))
    out_grad = error / n
    sparsity_grad = beta * ((1-rho)/(1-mean) - rho/mean) / n
    h_grad = (out_grad @ v.T + sparsity_grad) * h * (1-h)
    return loss, pack(x.T @ h_grad + l2*w, h_grad.sum(axis=0),
                      h.T @ out_grad + l2*v, out_grad.sum(axis=0))


def pretrain(x, hidden, rng, iterations):
    d = x.shape[1]
    initial = pack(initialize(rng, d, hidden), np.zeros(hidden),
                   initialize(rng, hidden, d), np.zeros(d))
    theta = optimize(lambda p: autoencoder_loss(p, x, hidden), initial, iterations)
    w, b, _, _ = unpack(theta, [(d, hidden), (hidden,), (hidden, d), (d,)])
    return w, b


def classification_loss(theta, x, y, weights, shapes, l2=1e-3):
    w1, b1, w2, b2, w3, b3 = unpack(theta, shapes)
    h1 = expit(x @ w1 + b1)
    h2 = expit(h1 @ w2 + b2)
    logits = h2 @ w3 + b3
    log_probs = logits - logsumexp(logits, axis=1, keepdims=True)
    loss = -np.sum(weights * log_probs[np.arange(len(y)), y])
    loss += .5*l2*sum(np.sum(w*w) for w in (w1, w2, w3))
    grad3 = np.exp(log_probs)
    grad3[np.arange(len(y)), y] -= 1
    grad3 *= weights[:, None]
    grad2 = (grad3 @ w3.T) * h2 * (1-h2)
    grad1 = (grad2 @ w2.T) * h1 * (1-h1)
    return loss, pack(x.T @ grad1 + l2*w1, grad1.sum(axis=0),
                      h1.T @ grad2 + l2*w2, grad2.sum(axis=0),
                      h2.T @ grad3 + l2*w3, grad3.sum(axis=0))


class VoiceDNN:
    def __init__(self, hidden=(24, 12), pretrain_iterations=250, iterations=250, seed=42):
        self.hidden = hidden
        self.pretrain_iterations = pretrain_iterations
        self.iterations = iterations
        self.seed = seed

    def fit(self, x, y):
        x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=int)
        if x.ndim != 2 or x.shape[1] != 12 or y.shape != (len(x),) or set(y) != {0, 1}:
            raise ValueError('Expected 12 MFCCs and both binary classes')
        self.scaler = StandardScaler().fit(x)
        x = self.scaler.transform(x)
        h1, h2 = self.hidden
        rng = np.random.default_rng(self.seed)
        w1, b1 = pretrain(x, h1, rng, self.pretrain_iterations)
        w2, b2 = pretrain(expit(x @ w1 + b1), h2, rng, self.pretrain_iterations)
        self.shapes = [(12, h1), (h1,), (h1, h2), (h2,), (h2, 2), (2,)]
        weights = 1 / (2 * np.bincount(y)[y])  # equal total weight for both classes
        # Train the softmax on fixed representations, then fine-tune every layer.
        features = expit(expit(x @ w1 + b1) @ w2 + b2)
        from sklearn.linear_model import LogisticRegression
        softmax = LogisticRegression(C=1., max_iter=500).fit(features, y, sample_weight=weights*len(y))
        w3 = np.column_stack((-softmax.coef_[0], softmax.coef_[0])) / 2
        b3 = np.array([-softmax.intercept_[0], softmax.intercept_[0]]) / 2
        initial = pack(w1, b1, w2, b2, w3, b3)
        self.theta = optimize(lambda p: classification_loss(p, x, y, weights, self.shapes),
                              initial, self.iterations)
        return self

    def predict_proba(self, x):
        w1, b1, w2, b2, w3, b3 = unpack(self.theta, self.shapes)
        h1 = expit(self.scaler.transform(x) @ w1 + b1)
        logits = expit(h1 @ w2 + b2) @ w3 + b3
        return np.exp(logits - logsumexp(logits, axis=1, keepdims=True))

    def predict(self, x):
        return self.predict_proba(x).argmax(axis=1)

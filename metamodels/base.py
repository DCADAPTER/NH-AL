"""Numerical validation, preprocessing and reproducible fitted-state identity."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import math
import os
import numpy as np


def positive(value, name, allow_zero=False):
    result = float(value)
    if not math.isfinite(result) or result < 0 or (not allow_zero and result == 0):
        raise ValueError(f"{name} must be finite and {'nonnegative' if allow_zero else 'positive'}")
    return result


def integer(value, name, minimum=1):
    if isinstance(value, bool) or int(value) != value or int(value) < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return int(value)


def additive_rbf(x, z, theta, block=256):
    """Mean 1D Gaussian RBF kernel: (1/d) * sum_j exp(-theta_j * (x_j - z_j)^2)."""
    n, d = x.shape
    m = len(z)
    out = np.zeros((n, m), dtype=float)

    def _compute_block(start):
        stop = min(start + block, n)
        sub = out[start:stop]
        buf = np.empty((stop - start, m), dtype=float)
        xs = x[start:stop]
        for j in range(d):
            np.subtract(xs[:, j:j+1], z[:, j:j+1].T, out=buf)
            np.square(buf, out=buf)
            buf *= -theta[j]
            np.exp(buf, out=buf)
            sub += buf

    starts = range(0, n, block)
    workers = min(os.cpu_count() or 1, len(starts))
    if workers > 1 and n * m * d >= 2_000_000:
        with ThreadPoolExecutor(max_workers=workers) as executor:
            list(executor.map(_compute_block, starts))
    else:
        for start in starts:
            _compute_block(start)
    out /= d
    return out


def additive_rbf_grad(x, z, theta):
    """Gradient d/dx_j of additive_rbf(x, z, theta) for single point x, shape (m, d)."""
    diff = x - z
    return (-2.0 * theta / len(theta)) * diff * np.exp(-theta * (diff * diff))


def additive_kernel_backend(cfg):
    """Use CUDA for the additive kernel matrix, retaining the existing SciPy solvers."""
    device = cfg.get('kernel_device', 'cpu')
    if device == 'cpu':
        return additive_rbf
    if device != 'cuda' or cfg.get('kernel') not in ('additive', 'additive_gaussian'):
        raise ValueError('kernel_device must be cpu, or cuda with an additive kernel')
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError('kernel_device=cuda requires CUDA-enabled PyTorch and a visible GPU')

    def cuda_kernel(x, z, theta):
        return torch_additive_rbf(x, z, theta, 'cuda')
    return cuda_kernel


def torch_additive_rbf(x, z, theta, device):
    import torch
    centers = torch.as_tensor(z, dtype=torch.float64, device=device)
    scales = torch.as_tensor(theta, dtype=torch.float64, device=device)
    result = np.empty((len(x), len(z)))
    # Bound the (query, training, dimension) scratch tensor to about 64 MiB.
    block = max(1, 8_000_000 // max(1, centers.numel()))
    for start in range(0, len(x), block):
        query = torch.as_tensor(x[start:start+block], dtype=torch.float64, device=device)
        delta = query[:, None, :] - centers
        result[start:start+block] = delta.square_().mul_(scales).neg_().exp_().mean(dim=2).cpu().numpy()
    return result


class ArrayModel:
    snapshot = None

    def __init__(self, cfg):
        self.cfg = dict(cfg)
        self.snapshot = None
        self.training_log = {}
        self.seed = integer(cfg.get("seed", 0), "seed", 0)

    def _training_data(self, X, Y):
        self.snapshot = None
        self.training_log = {}
        x, y = np.asarray(X, dtype=float), np.asarray(Y, dtype=float)
        if x.ndim != 2 or min(x.shape) < 1 or y.ndim != 1 or len(x) != len(y):
            raise ValueError("Expected X shape (n,d), Y shape (n,), with n,d >= 1")
        if len(x) < 2 or not np.isfinite(x).all() or not np.isfinite(y).all():
            raise ValueError("Training requires >= 2 finite observations")
        self.dimension = x.shape[1]
        self.X, self.Y = x.copy(), y.copy()
        return x, y

    def _input(self, x):
        if self.snapshot is None:
            raise RuntimeError("Model is not fitted; call fit(X,Y) first")
        x = np.asarray(x, dtype=float)
        if x.shape != (self.dimension,) or not np.isfinite(x).all():
            raise ValueError(f"Expected a finite input of shape ({self.dimension},)")
        return x

    def _scale_inputs(self, x):
        self.x_center = x.mean(axis=0)
        self.x_scale = x.std(axis=0)
        self.x_scale = np.where(self.x_scale > 1e-12, self.x_scale, 1.0)
        return (x - self.x_center) / self.x_scale

    def _scale_targets(self, y):
        self.y_center = float(y.mean())
        self.y_scale = max(float(y.std()), 1e-8)
        return (y - self.y_center) / self.y_scale

    def _finish(self, state, **log):
        def encode(value):
            if isinstance(value, np.ndarray):
                return value.tolist()
            if isinstance(value, np.generic):
                return value.item()
            raise TypeError(type(value).__name__)
        payload = [type(self).__name__, self.cfg, self.X, self.Y, state]
        raw = json.dumps(payload, sort_keys=True, default=encode, allow_nan=False)
        self.snapshot = hashlib.sha256(raw.encode()).hexdigest()[:20]
        self.training_log = {"n_samples": len(self.X), "dimension": self.dimension, **log}

    def predict_many(self, X, gradient=False):
        return [self.predict(x, gradient=gradient) for x in X]

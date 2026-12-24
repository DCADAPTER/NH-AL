"""Batched ordinary-Kriging moments with float64 tensors on one device."""
from functools import lru_cache

import numpy as np
import torch


def additive_tensor(query, centers, theta):
    delta = query[:, None, :] - centers
    return (-(delta.square() * theta)).exp().mean(dim=2)


@lru_cache(maxsize=1)
def compiled_kernel():
    # Fuse the coordinate operations and reduction without materializing the 3-D array.
    return torch.compile(additive_tensor, dynamic=True, fullgraph=True)


@torch.inference_mode()
def predict_moments(model, points, device, kernel):
    def tensor(value):
        return torch.as_tensor(value, dtype=torch.float64, device=device)

    center, scale = tensor(model.x_center), tensor(model.x_scale)
    z, theta = tensor(model.z), tensor(model.theta)
    lower = tensor(np.tril(model.factor[0]))
    alpha, ri_one = tensor(model.alpha), tensor(model.ri_one)
    output = np.empty((len(points), 2))
    for start in range(0, len(points), model.batch_size):
        end = start + model.batch_size
        query = (tensor(points[start:end]) - center) / scale
        r = kernel(query, z, theta)
        # r R^-1 r^T = ||L^-1 r^T||² needs only the forward triangular solve.
        projected = torch.linalg.solve_triangular(lower, r.T, upper=False)
        mu = model.y_center + model.y_scale * (model.beta + r @ alpha)
        correction = 1 - r @ ri_one
        raw = model.y_scale**2 * model.sigma2 * (
            1 - projected.square().sum(dim=0) + correction.square() / model.denominator)
        output[start:end] = torch.stack((mu, raw.clamp_min(1e-12)), dim=1).cpu().numpy()
    return output[:, 0], output[:, 1]

"""One-hidden-layer tanh BNN, diagonal Gaussian variational weight posterior.

Gaussian likelihood and Gaussian prior; reparameterized Monte Carlo likelihood
plus analytic KL(q||p), optimized by Adam. Posterior weight draws are frozen
after each fit. Includes P31 (AL-BNN-PDD) orthonormal Legendre PDD moment
projection and vectorized moment prediction.
"""
import math
import numpy as np
from scipy.special import ndtr, ndtri
from scipy.stats import qmc
from .base import ArrayModel, positive, integer
from .contracts import Prediction


class BayesianNeuralNetwork(ArrayModel):
    capabilities = frozenset({"mean", "epistemic_variance", "observation_noise_variance",
                              "posterior_responses", "input_gradient",
                              "mean_gradient", "epistemic_variance_gradient"})

    def __init__(self, cfg):
        super().__init__(cfg)
        self.hidden = integer(cfg.get("hidden_units", 16), "hidden_units")
        self.epochs = integer(cfg.get("epochs", 800), "epochs")
        self.train_samples = integer(cfg.get("train_samples", 4), "train_samples")
        self.posterior_samples = integer(cfg.get("posterior_samples", 64), "posterior_samples", 2)
        self.learning_rate = positive(cfg.get("learning_rate", .01), "learning_rate")
        self.prior_std = positive(cfg.get("prior_std", 1.0), "prior_std")
        self.noise_std = positive(cfg.get("noise_std", .1), "noise_std")
        self.initial_std = positive(cfg.get("initial_weight_std", .03), "initial_weight_std")
        if not math.exp(-12) <= self.initial_std <= math.exp(2):
            raise ValueError("initial_weight_std must be between exp(-12) and exp(2)")
        self.batch_size = integer(cfg.get("batch_size", 4096), "batch_size")
        self.pdd_order = integer(cfg.get("pdd_order", 3), "pdd_order")
        self.pdd_sobol_size = integer(cfg.get("pdd_sobol_size", 128), "pdd_sobol_size", 8)
        self.pdd_truncation_sigma = positive(cfg.get("pdd_truncation_sigma", 3.0), "pdd_truncation_sigma")
        self.pre_retrain_error_history = []
        self.last_pre_retrain_rel_error = None
        self.pdd_mean = None
        self.pdd_variance = None
        self.pdd_std = None
        self.pdd_coefficients = None
        self.pdd_moment_history = []
        self._sobol_cache = {}

    def _unpack(self, weights):
        cut = self.dimension * self.hidden
        w = weights[:cut].reshape(self.dimension, self.hidden)
        b = weights[cut:cut + self.hidden]
        v = weights[cut + self.hidden:cut + 2*self.hidden]
        c = weights[-1]
        return w, b, v, c

    def _forward(self, weights, x):
        w, b, v, c = self._unpack(weights)
        h = np.tanh(x @ w + b)
        return h @ v + c, h

    def _nll_gradient(self, weights, x, y):
        prediction, h = self._forward(weights, x)
        _, _, v, _ = self._unpack(weights)
        residual = prediction - y
        output_grad = residual / (len(y) * self.noise_std**2)
        hidden_grad = output_grad[:, None] * v * (1 - h**2)
        grad = np.concatenate([(x.T @ hidden_grad).ravel(), hidden_grad.sum(axis=0),
                               h.T @ output_grad, [output_grad.sum()]])
        nll = .5 * np.mean(residual**2) / self.noise_std**2 + math.log(self.noise_std)
        return float(nll), grad

    def _objective_gradient(self, mean, log_std, x, y, epsilon):
        std = np.exp(log_std)
        g_mean, g_log = np.zeros_like(mean), np.zeros_like(mean)
        nll = 0.0
        for eps in epsilon:
            value, grad = self._nll_gradient(mean + std * eps, x, y)
            nll += value / len(epsilon)
            g_mean += grad / len(epsilon)
            g_log += grad * std * eps / len(epsilon)
        prior_var = self.prior_std**2
        kl = np.sum(np.log(self.prior_std) - log_std +
                    (std**2 + mean**2) / (2 * prior_var) - .5)
        g_mean += mean / (prior_var * len(y))
        g_log += (std**2 / prior_var - 1) / len(y)
        return nll + float(kl) / len(y), g_mean, g_log

    @staticmethod
    def _compute_basis_legendre(u, order):
        """Univariate (S=1) orthonormal Legendre basis Psi(u) on [-1, 1]^d (P31 Sec. 2.3)."""
        u_arr = np.asarray(u, dtype=float)
        n_pts, dim = u_arr.shape
        n_cols = 1 + dim * order
        basis = np.ones((n_pts, n_cols), dtype=float)
        col = 1
        for j in range(dim):
            uj = u_arr[:, j]
            p_prev = np.ones(n_pts, dtype=float)
            p_curr = uj.copy()
            for k in range(1, order + 1):
                if k == 1:
                    pk = p_curr
                else:
                    pk = ((2 * k - 1) * uj * p_curr - (k - 1) * p_prev) / k
                    p_prev, p_curr = p_curr, pk
                basis[:, col] = math.sqrt(2 * k + 1) * pk
                col += 1
        return basis

    def _pdd_sobol_basis(self):
        key = (self.dimension, self.pdd_order, self.pdd_sobol_size, self.seed)
        if key not in self._sobol_cache:
            sampler = qmc.Sobol(d=self.dimension, scramble=True, seed=self.seed + 17)
            raw = sampler.random(self.pdd_sobol_size)
            u = 2.0 * np.clip(raw, 1e-6, 1.0 - 1e-6) - 1.0
            basis = self._compute_basis_legendre(u, self.pdd_order)
            basis_pinv = np.linalg.pinv(basis)
            self._sobol_cache[key] = (u, basis, basis_pinv)
        return self._sobol_cache[key]

    def estimate_pdd_moments(self, center=None, std=None):
        """Compute PDD expansion coefficients and analytical moments (P31 Eq. 4)."""
        if self.snapshot is None:
            raise RuntimeError("Model is not fitted; call fit(X,Y) first")
        center_arr = (np.zeros(self.dimension, dtype=float) if center is None
                      else np.asarray(center, dtype=float))
        std_arr = (np.ones(self.dimension, dtype=float) if std is None
                   else np.asarray(std, dtype=float))
        if center_arr.shape != (self.dimension,) or std_arr.shape != (self.dimension,):
            raise ValueError(f"Expected center and std of shape ({self.dimension},)")
        if np.any(std_arr <= 0) or not (np.isfinite(center_arr).all() and np.isfinite(std_arr).all()):
            raise ValueError("PDD center must be finite and std must be finite and positive")
        u, _, basis_pinv = self._pdd_sobol_basis()
        tau = self.pdd_truncation_sigma
        p_low = float(ndtr(-tau))
        p_high = float(ndtr(tau))
        prob = p_low + 0.5 * (u + 1.0) * (p_high - p_low)
        x_sobol = center_arr[None, :] + std_arr[None, :] * ndtri(prob)
        b_mean, _ = self.predict_moments(x_sobol)
        coeffs = basis_pinv @ b_mean
        pdd_mean = float(coeffs[0])
        pdd_var = float(np.sum(coeffs[1:] ** 2))
        return pdd_mean, pdd_var, coeffs

    def fit(self, X, Y):
        pre_rel_error = None
        if self.snapshot is not None and getattr(self, "X", None) is not None:
            x_in, y_in = np.asarray(X, dtype=float), np.asarray(Y, dtype=float)
            prev_n = len(self.X)
            if (x_in.ndim == 2 and y_in.ndim == 1 and len(x_in) == len(y_in)
                    and x_in.shape[1] == self.dimension and len(x_in) > prev_n
                    and np.isfinite(x_in).all() and np.isfinite(y_in).all()
                    and np.allclose(x_in[:prev_n], self.X) and np.allclose(y_in[:prev_n], self.Y)):
                pred_new, _ = self.predict_moments(x_in[prev_n:])
                denom = np.maximum(np.abs(y_in[prev_n:]), 1e-8)
                rel_errors = np.abs(pred_new - y_in[prev_n:]) / denom
                pre_rel_error = float(np.max(rel_errors))
                self.pre_retrain_error_history.append(pre_rel_error)
            else:
                self.pre_retrain_error_history = []
                self.pdd_moment_history = []
        else:
            self.pre_retrain_error_history = []
            self.pdd_moment_history = []
        self.last_pre_retrain_rel_error = pre_rel_error

        x, y = self._training_data(X, Y)
        z, t = self._scale_inputs(x), self._scale_targets(y)
        rng = np.random.default_rng(self.seed)
        size = self.dimension*self.hidden + 2*self.hidden + 1
        mean = np.zeros(size)
        cut = self.dimension*self.hidden
        mean[:cut] = rng.normal(0, 1 / math.sqrt(self.dimension), cut)
        mean[cut+self.hidden:-1] = rng.normal(0, 1 / math.sqrt(self.hidden), self.hidden)
        log_std = np.full(size, math.log(self.initial_std))
        parameters = np.stack([mean, log_std])
        moment, square = np.zeros_like(parameters), np.zeros_like(parameters)
        for step in range(1, self.epochs + 1):
            epsilon = rng.normal(size=(self.train_samples, size))
            loss, gm, gs = self._objective_gradient(*parameters, z, t, epsilon)
            grad = np.stack([gm, gs])
            if not np.isfinite(loss) or not np.isfinite(grad).all():
                raise FloatingPointError("BNN variational training diverged")
            norm = np.linalg.norm(grad)
            grad *= min(1.0, 10.0 / max(norm, 1e-12))
            moment = .9 * moment + .1 * grad
            square = .999 * square + .001 * grad**2
            parameters -= self.learning_rate * (moment / (1 - .9**step)) / (
                np.sqrt(square / (1 - .999**step)) + 1e-8)
            parameters[1] = np.clip(parameters[1], -12, 2)
        self.weight_mean, self.weight_log_std = parameters
        prediction_rng = np.random.default_rng(self.seed + 1)
        self.weight_draws = self.weight_mean + np.exp(self.weight_log_std) * prediction_rng.normal(
            size=(self.posterior_samples, size))
        final_epsilon = (self.weight_draws - self.weight_mean) / np.exp(self.weight_log_std)
        final_loss, _, _ = self._objective_gradient(*parameters, z, t, final_epsilon)
        self._finish([parameters, self.weight_draws], epochs=self.epochs,
                     negative_elbo_per_observation=float(final_loss),
                     objective_constant="Gaussian log(sqrt(2*pi)) omitted",
                     inference="mean_field_gaussian_variational",
                     noise_std_standardized_y=self.noise_std,
                     posterior_samples=self.posterior_samples,
                     posterior_draws_frozen=True)
        pdd_mean, pdd_var, pdd_coeffs = self.estimate_pdd_moments()
        self.pdd_mean = pdd_mean
        self.pdd_variance = pdd_var
        self.pdd_std = math.sqrt(max(pdd_var, 0.0))
        self.pdd_coefficients = pdd_coeffs
        self.pdd_moment_history.append((self.pdd_mean, self.pdd_std))
        self.training_log.update(
            pdd_mean=self.pdd_mean,
            pdd_variance=self.pdd_variance,
            pdd_std=self.pdd_std,
            pdd_order=self.pdd_order,
            pdd_n_terms=int(len(pdd_coeffs)),
        )

    def predict_moments(self, X):
        """Vectorized batch evaluation of (mean, epistemic_variance) across frozen posterior draws."""
        if self.snapshot is None:
            raise RuntimeError("Model is not fitted; call fit(X,Y) first")
        points = np.asarray(X, dtype=float)
        if points.ndim != 2 or points.shape[1] != self.dimension or not np.isfinite(points).all():
            raise ValueError(f"Expected finite input array of shape (n, {self.dimension})")
        n = len(points)
        if n == 0:
            return np.empty(0, dtype=float), np.empty(0, dtype=float)
        cut = self.dimension * self.hidden
        w = self.weight_draws[:, :cut].reshape(-1, self.dimension, self.hidden)
        b = self.weight_draws[:, cut:cut + self.hidden]
        v = self.weight_draws[:, cut + self.hidden:-1]
        c = self.weight_draws[:, -1]
        means = np.empty(n, dtype=float)
        variances = np.empty(n, dtype=float)
        for start in range(0, n, self.batch_size):
            stop = min(start + self.batch_size, n)
            z = (points[start:stop] - self.x_center) / self.x_scale
            h = np.tanh(np.einsum("bd,sdh->bsh", z, w) + b[None, :, :])
            responses = self.y_center + self.y_scale * (np.einsum("bsh,sh->bs", h, v) + c[None, :])
            means[start:stop] = responses.mean(axis=1)
            variances[start:stop] = np.maximum(responses.var(axis=1, ddof=1), 1e-12)
        return means, variances

    def predict(self, x, gradient=False):
        z = (self._input(x) - self.x_center) / self.x_scale
        cut = self.dimension*self.hidden
        w = self.weight_draws[:, :cut].reshape(-1, self.dimension, self.hidden)
        b = self.weight_draws[:, cut:cut+self.hidden]
        v = self.weight_draws[:, cut+self.hidden:-1]
        h = np.tanh(np.einsum("d,sdh->sh", z, w) + b)
        responses = self.y_center + self.y_scale * ((h * v).sum(axis=1) + self.weight_draws[:, -1])
        mu = float(responses.mean())
        raw_var = float(responses.var(ddof=1))
        dm = dv = None
        if gradient:
            derivatives = self.y_scale * np.einsum("sh,sdh->sd", v * (1-h**2), w) / self.x_scale
            dm = tuple(derivatives.mean(axis=0))
            dv = tuple(2 * ((responses-mu)[:, None] * derivatives).sum(axis=0) /
                       (self.posterior_samples-1)) if raw_var > 1e-12 else (0.0,) * self.dimension
        return Prediction(mean=mu, epistemic_variance=max(raw_var, 1e-12),
                          observation_noise_variance=(self.y_scale*self.noise_std)**2,
                          posterior_responses=tuple(responses), mean_gradient=dm,
                          epistemic_variance_gradient=dv)

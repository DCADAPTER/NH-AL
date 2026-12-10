"""Constant-trend Gaussian ordinary Kriging: GLS, profile MLE and BLUP MSE.

P01 Section 2, Eqs.(6)-(11); numerical scaling and boxmin search follow DACE
(https://omicron.dk/dace.html).
Also provides closed-form Leave-One-Out (LOO) predictors and Jackknife+ /
Jackknife-minmax conformal prediction intervals from P15 (AK-MCS-C2),
Section 3.1-3.2, Eqs. (12)-(17).
"""
import math
import sys
from importlib.util import find_spec
import numpy as np
from scipy.linalg import cho_factor, cho_solve, solve_triangular
from scipy.spatial.distance import cdist
from .base import ArrayModel, additive_kernel_backend, additive_rbf_grad, integer, positive
from .contracts import Prediction


class OrdinaryKriging(ArrayModel):
    capabilities = frozenset({'mean', 'epistemic_variance', 'input_gradient',
                              'mean_gradient', 'epistemic_variance_gradient'})

    def __init__(self, cfg):
        super().__init__(cfg)
        self.theta0 = np.atleast_1d(np.asarray(cfg.get('theta', 1.0), dtype=float))
        if self.theta0.ndim != 1 or not len(self.theta0) or not np.isfinite(self.theta0).all() or (self.theta0 <= 0).any():
            raise ValueError('theta must be a positive scalar or vector')
        self.bounds = np.asarray(cfg.get('theta_bounds', [1e-3, 1e3]), dtype=float)
        if self.bounds.shape != (2,) or not np.isfinite(self.bounds).all() or not 0 < self.bounds[0] < self.bounds[1]:
            raise ValueError('theta_bounds must be [positive lower, larger upper]')
        if ((self.theta0 < self.bounds[0]) | (self.theta0 > self.bounds[1])).any():
            raise ValueError('theta must lie within theta_bounds')
        self.nugget = positive(cfg.get('nugget', 1e-12), 'nugget', allow_zero=True)
        self.optimize = cfg.get('optimize', True)
        if not isinstance(self.optimize, bool):
            raise ValueError('optimize must be boolean')
        self.optimize_every = integer(cfg.get('optimize_every', 1), 'optimize_every')
        kernel_aliases = {'gaussian': 'product', 'additive_gaussian': 'additive'}
        raw_kernel = str(cfg.get('kernel', 'product'))
        self.kernel = kernel_aliases.get(raw_kernel, raw_kernel)
        if self.kernel not in ('product', 'additive'):
            raise ValueError('kernel must be product or additive')
        self.isotropic = bool(cfg.get('isotropic', False))
        self.additive_kernel = additive_kernel_backend(cfg)
        self.cuda_bulk_moments = (cfg.get('kernel_device') == 'cuda' and self.kernel == 'additive'
                                  and sys.platform == 'linux' and find_spec('triton') is not None)
        self.restarts = integer(cfg.get('optimizer_restarts', 2), 'optimizer_restarts', 0)
        self.batch_size = integer(cfg.get('batch_size', 4096), 'batch_size')
        self.conformal_alpha = float(cfg.get('conformal_alpha', 0.1))
        if not math.isfinite(self.conformal_alpha) or not 0.0 < self.conformal_alpha < 1.0:
            raise ValueError('conformal_alpha must lie in (0, 1)')
        self.conformal_variant = str(cfg.get('conformal_variant', 'J+GP'))
        if self.conformal_variant not in ('J+GP', 'J-minmax-GP', 'J-mm-GP'):
            raise ValueError('conformal_variant must be J+GP or J-minmax-GP')
        self.conformal_varepsilon = positive(cfg.get('conformal_varepsilon', 1e-12), 'conformal_varepsilon')

    def validate_problem(self, problem):
        if len(self.theta0) not in (1, problem.d):
            raise ValueError('theta vector must match problem dimension')

    def _corr(self, a, b, theta):
        if self.kernel == 'additive':
            return self.additive_kernel(a, b, theta)
        return np.exp(-cdist(a * np.sqrt(theta), b * np.sqrt(theta), 'sqeuclidean'))

    def _corr_grad(self, z, r_vec):
        if self.kernel == 'additive':
            return additive_rbf_grad(z, self.z, self.theta) / self.x_scale
        return -2 * self.theta * (z - self.z) / self.x_scale * r_vec[:, None]

    def _state(self, log_theta):
        raw_theta = np.exp(log_theta)
        theta = np.full(self.dimension, float(raw_theta[0])) if len(raw_theta) == 1 else raw_theta
        r = self._corr(self.z, self.z, theta)
        r.flat[::len(r)+1] += self.nugget
        factor = cho_factor(r, lower=True, check_finite=False)
        ri_one = cho_solve(factor, np.ones(len(r)), check_finite=False)
        denominator = ri_one.sum()
        if not np.isfinite(denominator) or denominator <= 0:
            raise np.linalg.LinAlgError('invalid GLS denominator')
        beta = (ri_one @ self.t) / denominator
        residual = self.t - beta
        alpha = cho_solve(factor, residual, check_finite=False)
        raw_sigma2 = float(residual @ alpha / len(r))
        if not np.isfinite(raw_sigma2) or raw_sigma2 < 0:
            raise np.linalg.LinAlgError('invalid process variance')
        sigma2 = max(raw_sigma2, np.finfo(float).tiny)
        objective = len(r) * np.log(sigma2) + 2 * np.log(np.diag(factor[0])).sum()
        if not np.isfinite(objective) or not np.isfinite(beta) or not np.isfinite(alpha).all():
            raise np.linalg.LinAlgError('non-finite Kriging state')
        return float(objective), (theta, factor, ri_one, denominator, float(beta), alpha, sigma2)

    def _boxmin(self, start, score):
        """DACE-style multiplicative coordinate search with pattern moves."""
        theta = np.asarray(start, dtype=float).copy()
        value = score(theta)
        if not np.isfinite(value):
            return theta, np.inf
        lo, hi = self.bounds
        step = 2 ** (np.arange(1, len(theta) + 1) / (len(theta) + 2))
        for _ in range(2 if len(theta) <= 2 else min(len(theta), 4)):
            before = theta.copy()
            for j in range(len(theta)):
                at_bound = theta[j] == lo or theta[j] == hi
                trial = theta.copy()
                trial[j] = (theta[j] / np.sqrt(step[j]) if theta[j] == hi else
                            theta[j] * np.sqrt(step[j]) if theta[j] == lo else
                            min(hi, theta[j] * step[j]))
                trial_value = score(trial)
                if trial_value < value:
                    theta, value = trial, trial_value
                elif not at_bound:
                    trial[j] = max(lo, theta[j] / step[j])
                    trial_value = score(trial)
                    if trial_value < value:
                        theta, value = trial, trial_value
            ratio = theta / before
            if np.array_equal(theta, before):
                step = np.roll(step, -1) ** .2
                continue
            while True:
                trial = np.clip(theta * ratio, lo, hi)
                trial_value = score(trial)
                if trial_value >= value:
                    break
                theta, value = trial, trial_value
                if ((trial == lo) | (trial == hi)).any():
                    break
                ratio *= ratio
            step = np.roll(step, -1) ** .25
        return theta, value

    def fit(self, X, Y):
        x, y = self._training_data(X, Y)
        if len(self.theta0) not in (1, self.dimension):
            raise ValueError('theta vector must match problem dimension')
        # DACE convention: sample standard deviations (ddof=1).
        self.x_center = x.mean(axis=0)
        self.x_scale = x.std(axis=0, ddof=1)
        self.x_scale[self.x_scale < 1e-12] = 1.0
        self.y_center = float(y.mean())
        self.y_scale = max(float(y.std(ddof=1)), 1e-8)
        self.z = (x - self.x_center) / self.x_scale
        self.t = (y - self.y_center) / self.y_scale
        n_theta = 1 if self.isotropic else self.dimension
        configured = (np.array([float(np.mean(self.theta0))], dtype=float)
                      if self.isotropic else np.broadcast_to(self.theta0, (self.dimension,)).copy())
        previous = getattr(self, 'theta', None) if self.optimize else None
        previous_opt = (np.array([float(previous[0])], dtype=float)
                        if (previous is not None and len(previous) == self.dimension and self.isotropic)
                        else previous)
        has_previous = previous_opt is not None and len(previous_opt) == n_theta
        should_optimize = self.optimize and (
            not has_previous or self.optimize_every == 1 or len(x) % self.optimize_every == 0)

        def evaluate(theta):
            theta = np.asarray(theta)
            if theta.shape != (n_theta,) or not np.isfinite(theta).all() or \
                    ((theta < self.bounds[0]) | (theta > self.bounds[1])).any():
                return np.inf, None
            try:
                return self._state(np.log(theta))
            except (np.linalg.LinAlgError, FloatingPointError, ValueError):
                return np.inf, None

        best_objective, best = np.inf, None
        rejected = 0
        if self.optimize and not should_optimize:
            value, state = evaluate(previous_opt)
            if state is not None:
                best_objective, best = value, state
            else:
                rejected += 1
                should_optimize = True
        if best is None:
            starts = [previous_opt.copy()] if has_previous else []
            if not starts or not np.array_equal(starts[0], configured):
                starts.append(configured)
            if should_optimize:
                for i in range(self.restarts):
                    power = (i // 2 + 1) * (1 if i % 2 == 0 else -1)
                    starts.append(np.clip(configured * 4.0 ** power, *self.bounds))
            for start in starts:
                value, state = evaluate(start)
                if state is None:
                    rejected += 1
                    continue
                if value < best_objective:
                    best_objective, best = value, state
                if should_optimize:
                    result, result_value = self._boxmin(start, lambda theta: evaluate(theta)[0])
                    value, state = evaluate(result) if np.isfinite(result_value) else (np.inf, None)
                    if state is None:
                        rejected += 1
                        continue
                    if value < best_objective:
                        best_objective, best = value, state
        if best is None:
            raise np.linalg.LinAlgError('No valid theta state within bounds')
        self.theta, self.factor, self.ri_one, self.denominator, self.beta, self.alpha, self.sigma2 = best
        # P15 Section 3.1, Eqs. (12)-(15): closed-form LOO state from Cholesky factor of R.
        inv_l = solve_triangular(self.factor[0], np.eye(len(self.z)), lower=True, check_finite=False)
        self.loo_diag_r_inv = np.maximum(np.sum(inv_l**2, axis=0), 1e-12)
        self.loo_mean_shift = self.y_scale * self.alpha / self.loo_diag_r_inv
        self.loo_var_scale = (self.y_scale**2 * self.sigma2) / self.loo_diag_r_inv
        self.loo_train_residual = np.abs(self.loo_mean_shift)
        self.loo_train_std = np.sqrt(np.maximum(self.loo_var_scale, 1e-24))
        self._finish([self.theta, self.beta, self.sigma2, self.alpha],
                     trend='constant_GLS',
                     correlation=('mean(exp(-theta_j*delta_j**2))'
                                  if self.kernel == 'additive' else 'exp(-sum(theta_j*delta_j**2))'),
                     kernel=self.kernel, isotropic=self.isotropic,
                     kernel_device=self.cfg.get('kernel_device', 'cpu'),
                     bulk_moment_backend=('torch_compiled_cuda' if self.cuda_bulk_moments else 'scipy'),
                     theta=self.theta.tolist(), beta=self.y_center+self.y_scale*self.beta,
                     process_variance=self.sigma2*self.y_scale**2,
                     estimation='profile_maximum_likelihood', objective=best_objective,
                     optimizer=('DACE_boxmin' if should_optimize
                                else ('cached_theta' if self.optimize else 'fixed_theta')),
                     optimization_skipped=self.optimize and not should_optimize,
                     theta_warm_start=previous.tolist() if previous is not None else None,
                     optimizer_rejected_results=rejected,
                     input_scaling='training_mean_sample_std', nugget=self.nugget,
                     warnings=[], variance_kind='ordinary_kriging_MSE_including_trend_uncertainty')

    def _moments(self, z):
        r = self._corr(z, self.z, self.theta)
        solved = cho_solve(self.factor, r.T, check_finite=False).T
        correction = 1 - r @ self.ri_one
        mu = self.y_center + self.y_scale*(self.beta + r @ self.alpha)
        raw = self.y_scale**2*self.sigma2*(1 - np.sum(r*solved, axis=1) + correction**2/self.denominator)
        return mu, raw, r, solved, correction

    def _conformal_config(self, alpha=None, variant=None, varepsilon=None):
        if self.snapshot is None:
            raise RuntimeError('Model is not fitted; call fit first')
        alpha_val = self.conformal_alpha if alpha is None else float(alpha)
        if not math.isfinite(alpha_val) or not 0.0 < alpha_val < 1.0:
            raise ValueError('conformal_alpha must lie in (0, 1)')
        variant_val = self.conformal_variant if variant is None else str(variant)
        if variant_val not in ('J+GP', 'J-minmax-GP', 'J-mm-GP'):
            raise ValueError('conformal_variant must be J+GP or J-minmax-GP')
        eps_val = self.conformal_varepsilon if varepsilon is None else positive(varepsilon, 'conformal_varepsilon')
        n = len(self.z)
        # P15 Section 2, Eqs. (4)-(5): empirical order-statistic indices (0-based).
        k_plus = min(n, max(1, int(math.ceil((1.0 - alpha_val) * (n + 1)))))
        k_minus = min(n, max(1, int(math.floor(alpha_val * (n + 1)))))
        r_loo = self.loo_train_residual / np.maximum(eps_val, self.loo_train_std)
        return variant_val, eps_val, k_minus - 1, k_plus - 1, r_loo

    def conformal_intervals(self, X, alpha=None, variant=None, varepsilon=None,
                           return_moments=False):
        """Vectorized conformal bounds [m(x), M(x)] from P15 Eqs. (13)-(17)."""
        variant_val, eps_val, idx_minus, idx_plus, r_loo = self._conformal_config(alpha, variant, varepsilon)
        x = np.asarray(X, dtype=float)
        if x.ndim != 2 or x.shape[1] != self.dimension or not np.isfinite(x).all():
            raise ValueError('Expected finite X with shape (n,d)')
        lower = np.empty(len(x), dtype=float)
        upper = np.empty(len(x), dtype=float)
        if return_moments:
            means, variances = np.empty(len(x)), np.empty(len(x))
        for start in range(0, len(x), self.batch_size):
            end = start + self.batch_size
            mu, raw, _, solved, _ = self._moments((x[start:end] - self.x_center) / self.x_scale)
            var = np.maximum(raw, 1e-12)
            if return_moments:
                means[start:end], variances[start:end] = mu, var
            loo_mean = mu[:, None] - solved * self.loo_mean_shift[None, :]
            loo_var = np.maximum(var[:, None] + (solved**2) * self.loo_var_scale[None, :], 1e-12)
            width = r_loo[None, :] * np.maximum(eps_val, np.sqrt(loo_var))
            if variant_val == 'J+GP':
                lo_cand = loo_mean - width
                hi_cand = loo_mean + width
                lower[start:end] = np.partition(lo_cand, idx_minus, axis=1)[:, idx_minus]
                upper[start:end] = np.partition(hi_cand, idx_plus, axis=1)[:, idx_plus]
            else:
                # Barber et al. (2021) / P15 Eq. (7): J-minmax-GP subtracts and adds q_plus
                # so that J+GP is always a subset of J-minmax-GP.
                q_plus = np.partition(width, idx_plus, axis=1)[:, idx_plus]
                lower[start:end] = np.min(loo_mean, axis=1) - q_plus
                upper[start:end] = np.max(loo_mean, axis=1) + q_plus
        if return_moments:
            return means, variances, lower, upper
        return lower, upper

    def predict_population(self, X, conformal=False, variant=None):
        """Compute reusable population outputs for one fitted model only."""
        if conformal:
            mean, variance, lower, upper = self.conformal_intervals(
                X, variant=variant, return_moments=True)
            return dict(mean=mean, variance=variance, lower=lower, upper=upper)
        mean, variance = self.predict_moments(X)
        return dict(mean=mean, variance=variance)

    def conformal_interval(self, x, alpha=None, variant=None, varepsilon=None, gradient=False):
        """Single-point conformal bounds [m(x), M(x)] and optional piecewise gradients."""
        variant_val, eps_val, idx_minus, idx_plus, r_loo = self._conformal_config(alpha, variant, varepsilon)
        z = (self._input(x) - self.x_center) / self.x_scale
        mu, raw, r, solved, correction = self._moments(z[None, :])
        mu0 = float(mu[0])
        var0 = max(float(raw[0]), 1e-12)
        c = solved[0]
        loo_mean = mu0 - c * self.loo_mean_shift
        raw_loo_var = var0 + (c**2) * self.loo_var_scale
        loo_var = np.maximum(raw_loo_var, 1e-12)
        loo_std = np.sqrt(loo_var)
        width = r_loo * np.maximum(eps_val, loo_std)

        if variant_val == 'J+GP':
            lo_cand = loo_mean - width
            hi_cand = loo_mean + width
            i_lo = int(np.argsort(lo_cand, kind='mergesort')[idx_minus])
            i_hi = int(np.argsort(hi_cand, kind='mergesort')[idx_plus])
            lower = float(lo_cand[i_lo])
            upper = float(hi_cand[i_hi])
        else:
            i_mean_min = int(np.argmin(loo_mean))
            i_mean_max = int(np.argmax(loo_mean))
            order_w = np.argsort(width, kind='mergesort')
            i_w_plus = int(order_w[idx_plus])
            lower = float(loo_mean[i_mean_min] - width[i_w_plus])
            upper = float(loo_mean[i_mean_max] + width[i_w_plus])

        if not gradient:
            return lower, upper

        dr = self._corr_grad(z, r[0])
        dm = self.y_scale * (dr.T @ self.alpha)
        dv = (self.y_scale**2 * self.sigma2 * (
            -2 * dr.T @ c - 2 * correction[0] / self.denominator * (dr.T @ self.ri_one)
        )) if raw[0] > 1e-12 else np.zeros(self.dimension, dtype=float)
        dc = cho_solve(self.factor, dr, check_finite=False)

        def grad_loo_mean(idx):
            return dm - self.loo_mean_shift[idx] * dc[idx]

        def grad_width(idx):
            if loo_std[idx] <= eps_val or raw_loo_var[idx] <= 1e-12:
                return np.zeros(self.dimension, dtype=float)
            d_loo_var = dv + 2.0 * c[idx] * self.loo_var_scale[idx] * dc[idx]
            return r_loo[idx] * d_loo_var / (2.0 * loo_std[idx])

        if variant_val == 'J+GP':
            d_lower = grad_loo_mean(i_lo) - grad_width(i_lo)
            d_upper = grad_loo_mean(i_hi) + grad_width(i_hi)
        else:
            d_lower = grad_loo_mean(i_mean_min) - grad_width(i_w_plus)
            d_upper = grad_loo_mean(i_mean_max) + grad_width(i_w_plus)
        return lower, upper, d_lower, d_upper

    def predict_moments(self, X):
        if self.snapshot is None:
            raise RuntimeError('Model is not fitted; call fit first')
        x = np.asarray(X, dtype=float)
        if x.ndim != 2 or x.shape[1] != self.dimension or not np.isfinite(x).all():
            raise ValueError('Expected finite X with shape (n,d)')
        if self.cuda_bulk_moments and len(x) >= 256:
            from .kriging_bulk import compiled_kernel, predict_moments
            return predict_moments(self, x, 'cuda', compiled_kernel())
        means, variances = np.empty(len(x)), np.empty(len(x))
        for start in range(0, len(x), self.batch_size):
            end = start + self.batch_size
            mu, raw, *_ = self._moments((x[start:end]-self.x_center)/self.x_scale)
            means[start:end], variances[start:end] = mu, np.maximum(raw, 1e-12)
        return means, variances

    def predict(self, x, gradient=False):
        z = (self._input(x)-self.x_center)/self.x_scale
        mu, raw, r, solved, correction = self._moments(z[None, :])
        dm = dv = None
        if gradient:
            dr = self._corr_grad(z, r[0])
            dm = tuple(self.y_scale*(dr.T @ self.alpha))
            dv = tuple(self.y_scale**2*self.sigma2*(-2*dr.T @ solved[0]
                       - 2*correction[0]/self.denominator*(dr.T @ self.ri_one))) if raw[0] > 1e-12 else (0.,)*self.dimension
        return Prediction(mean=float(mu[0]), epistemic_variance=max(float(raw[0]), 1e-12),
                          mean_gradient=dm, epistemic_variance_gradient=dv)

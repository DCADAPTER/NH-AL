"""P32 Bayesian LS/epsilon-squared SVR: Eqs. (19), (21), (27), (28).

This is not sklearn's linear epsilon-loss SVR. Kernels have unit amplitude
in the paper's fixed initial-mean response units; inputs are not rescaled.
"""
import numpy as np
from scipy.linalg import cho_factor, cho_solve, cholesky, solve_triangular
from scipy.optimize import minimize
from scipy.spatial.distance import cdist
from threadpoolctl import threadpool_limits

from .base import ArrayModel, additive_kernel_backend, additive_rbf_grad, integer, positive
from .contracts import Prediction


class BayesianSVR(ArrayModel):
    capabilities = frozenset({'mean', 'epistemic_variance', 'mean_gradient',
                              'epistemic_variance_gradient', 'input_gradient'})

    def __init__(self, cfg):
        super().__init__(cfg)
        self.loss = cfg.get('loss', 'least_squares')
        if self.loss not in ('least_squares', 'epsilon_squared'):
            raise ValueError('loss must be least_squares or epsilon_squared')
        kernel_aliases = {'gaussian': 'product', 'additive_gaussian': 'additive'}
        raw_kernel = str(cfg.get('kernel', 'product'))
        self.kernel = kernel_aliases.get(raw_kernel, raw_kernel)
        if self.kernel not in ('product', 'additive'):
            raise ValueError('kernel must be product or additive')
        self.isotropic = bool(cfg.get('isotropic', False))
        self.additive_kernel = additive_kernel_backend(cfg)
        self.regularization = positive(cfg.get('lambda', 1000), 'lambda')
        self.epsilon = positive(cfg.get('epsilon', .01), 'epsilon', allow_zero=True)
        self.jitter = positive(cfg.get('jitter', 1e-10), 'jitter')
        self.batch_size = integer(cfg.get('batch_size', 4096), 'batch_size')
        self.optimizer_maxfev = integer(cfg.get('optimizer_maxfev', 150), 'optimizer_maxfev')
        lbfgs_iters = cfg.get('map_lbfgs_maxiter', (10000, 50000))
        self.map_lbfgs_maxiter = tuple(integer(v, 'map_lbfgs_maxiter') for v in lbfgs_iters)
        if not self.map_lbfgs_maxiter:
            raise ValueError('map_lbfgs_maxiter must be nonempty')
        self.restart_on_underfit = bool(cfg.get('restart_on_underfit', False))
        self.restart_every = int(cfg.get('restart_every', 0))
        if self.restart_every < 0:
            raise ValueError('restart_every must be nonnegative')
        self.optimize_every = integer(cfg.get('optimize_every', 1), 'optimize_every')
        scale = cfg.get('response_scale')  # Saved initial mean for iteration replay.
        self.response_scale = None if scale is None else positive(scale, 'response_scale')

    def _kernel(self, x, z, theta):
        if self.kernel == 'additive':
            return self.additive_kernel(x, z, theta)
        return np.exp(-cdist(x*np.sqrt(theta), z*np.sqrt(theta), 'sqeuclidean'))

    def _fit_parameters(self, parameters, y):
        n_theta = 1 if self.isotropic else self.dimension
        raw_theta = np.exp(parameters[:n_theta])
        theta = np.full(self.dimension, float(raw_theta[0])) if self.isotropic else raw_theta
        lam = np.exp(parameters[n_theta])
        eps = np.exp(parameters[-1]) if self.loss == 'epsilon_squared' else 0.
        K = self._kernel(self.X, self.X, theta)
        K.flat[::len(K)+1] += self.jitter
        A = K + np.eye(len(K))/lam
        factor = cho_factor(A, lower=True)
        ones = np.ones(len(y))
        inv_one = cho_solve(factor, ones)
        b = float(inv_one @ y / inv_one.sum())
        coef = cho_solve(factor, y-b)
        if eps > 0:
            ls_coef, ls_bias = coef.copy(), b
            def solve_active(active, signs, bias, steps):
                for _ in range(steps):
                    values = np.zeros(len(y))
                    if active.any():
                        sub = cho_factor(A[np.ix_(active, active)], lower=True)
                        rhs = y[active]-eps*signs[active]
                        one = cho_solve(sub, np.ones(active.sum()))
                        bias = float(one@rhs/one.sum())
                        values[active] = cho_solve(sub, rhs-bias)
                    residual = y-K@values-bias
                    updated = np.abs(residual) > eps
                    updated_signs = np.sign(residual)
                    expected = lam*updated_signs*np.maximum(np.abs(residual)-eps, 0.)
                    if np.allclose(values, expected, atol=2e-5, rtol=2e-5):
                        return values, bias, updated, True
                    active, signs = updated, updated_signs
                return values, bias, active, False

            residual = y-K@coef-b
            coef, b, active, fast = solve_active(
                np.abs(residual) > eps, np.sign(residual), b, 8)
            if not fast:
                # Globalize the active-set Newton step when full steps cycle.
                coef, b = ls_coef.copy(), ls_bias
                def primal_value(values, bias):
                    excess = np.maximum(np.abs(y-K@values-bias)-eps, 0.)
                    return .5*values@K@values + .5*lam*(excess@excess)
                current = primal_value(coef, b)
                for _ in range(1000):
                    residual = y-K@coef-b
                    target, target_b, _, _ = solve_active(
                        np.abs(residual) > eps, np.sign(residual), b, 1)
                    step = 1.
                    while step > 1e-7:
                        trial = coef+step*(target-coef)
                        trial_b = b+step*(target_b-b)
                        value = primal_value(trial, trial_b)
                        if value < current:
                            coef, b, current = trial, trial_b, value
                            break
                        step *= .5
                    else:
                        break
                    residual = y-K@coef-b
                    expected = lam*np.sign(residual)*np.maximum(np.abs(residual)-eps, 0.)
                    if np.allclose(coef, expected, atol=2e-5, rtol=2e-5):
                        active, fast = np.abs(residual) > eps, True
                        break
            if not fast:
                # Whitened primal (13) identifies support vectors when the
                # least-squares solution cannot certify a full active set.
                L = cholesky(K, lower=True)
                def objective(v):
                    residual = y - L @ v[:-1] - v[-1]
                    excess = np.sign(residual)*np.maximum(np.abs(residual)-eps, 0.)
                    value = .5*(v[:-1]@v[:-1]+lam*(excess@excess))
                    gradient = np.r_[v[:-1]-lam*L.T@excess, -lam*excess.sum()]
                    return value, gradient
                start = np.r_[L.T@ls_coef, ls_bias]
                prev_fun = np.inf
                for maxiter in self.map_lbfgs_maxiter:
                    result = minimize(objective, start, jac=True, method='L-BFGS-B',
                                      options={'maxiter': maxiter, 'ftol': 1e-12, 'gtol': 1e-10})
                    residual = y-L@result.x[:-1]-result.x[-1]
                    coef, b, active, valid = solve_active(
                        np.abs(residual) > eps, np.sign(residual), float(result.x[-1]),
                        2*len(y))
                    if valid:
                        break
                    if abs(prev_fun - result.fun) <= 1e-12*max(1., abs(prev_fun)):
                        break
                    prev_fun = float(result.fun)
                    start = result.x
            residual = y-K@coef-b
            expected = lam*np.sign(residual)*np.maximum(np.abs(residual)-eps, 0.)
            if not np.allclose(coef, expected, atol=2e-5, rtol=2e-5):
                raise RuntimeError('Bayesian epsilon-SVR MAP failed KKT validation')
        else:
            active = np.ones(len(y), dtype=bool)
        residual = y-K@coef-b
        excess = np.maximum(np.abs(residual)-eps, 0.)
        map_gap = None
        if eps > 0:
            norm = .5*coef@K@coef
            primal = norm+.5*lam*(excess@excess)
            dual = y@coef-norm-.5*(coef@coef)/lam-eps*np.abs(coef).sum()
            map_gap = float(primal-dual)
            if (not np.isfinite(map_gap) or
                    abs(map_gap) > 1e-6*max(1., abs(primal), abs(dual)) or
                    abs(coef.sum()) > 1e-8*max(1., np.linalg.norm(coef))):
                raise RuntimeError('Bayesian epsilon-SVR MAP failed duality-gap validation')
        sub = cho_factor(A[np.ix_(active, active)], lower=True) if active.any() else None
        logdet = (2*np.log(np.diag(sub[0])).sum() + active.sum()*np.log(lam)
                  if sub is not None else 0.)
        evidence = (.5*lam*(excess@excess) + .5*coef@K@coef + .5*logdet
                    + len(y)*np.log(2*eps+np.sqrt(2*np.pi/lam)))
        return float(evidence), (theta, lam, eps, b, coef, active, sub, map_gap)

    @threadpool_limits.wrap(limits=1, user_api='blas')
    def fit(self, X, Y):
        x, y = self._training_data(X, Y)
        if self.response_scale is None:
            self.response_scale = float(y.mean())
            if not np.isfinite(self.response_scale) or self.response_scale <= 1e-12:
                self.response_scale = None
                raise ValueError('P32 initial-mean normalization requires positive initial mean')
        y = y/self.response_scale
        theta = np.broadcast_to(self.cfg.get('theta', 1.), (self.dimension,)).astype(float)
        if not np.isfinite(theta).all() or (theta <= 0).any():
            raise ValueError('theta must be finite and positive')
        n_theta = 1 if self.isotropic else self.dimension
        theta_param = np.array([float(np.mean(theta))]) if self.isotropic else theta
        start = np.log(np.r_[theta_param, self.cfg.get('lambda', 1000)])
        if self.loss == 'epsilon_squared':
            configured_epsilon = self.cfg.get('epsilon', .01)
            if configured_epsilon == 0:
                raise ValueError('epsilon_squared requires epsilon > 0; use least_squares for zero')
            start = np.r_[start, np.log(configured_epsilon)]
        configured_start = start.copy()
        prev = getattr(self, '_previous_parameters', None)
        has_previous = prev is not None
        if prev is not None:
            if len(prev) == len(configured_start):
                start = prev
            elif self.isotropic and len(prev) == self.dimension + len(configured_start) - 1:
                start = np.r_[prev[0], prev[self.dimension:]]
        optimize_enabled = bool(self.cfg.get('optimize', True))
        should_optimize = optimize_enabled and (
            not has_previous or self.optimize_every == 1 or len(x) % self.optimize_every == 0)
        ranges = [self.cfg.get('theta_bounds', [1e-3, 100.])]*n_theta
        ranges += [self.cfg.get('lambda_bounds', [1., 1e8])]
        if self.loss == 'epsilon_squared':
            ranges += [self.cfg.get('epsilon_bounds', [1e-5, .5])]
        ranges = np.asarray(ranges, dtype=float)
        if not np.isfinite(ranges).all() or (ranges <= 0).any() or (ranges[:, 0] >= ranges[:, 1]).any():
            raise ValueError('Hyperparameter bounds must be finite, positive, and increasing')
        bounds = np.log(ranges)
        start = np.clip(start, bounds[:, 0], bounds[:, 1])
        warm_start_rejected = False
        try:
            best_value, state = self._fit_parameters(start, y)
        except RuntimeError:
            if not optimize_enabled or np.array_equal(start, configured_start):
                raise
            # A stale MAP active set can fail KKT at the previous optimum.
            # Retry from the configured hyperparameters and re-optimize immediately.
            start = np.clip(configured_start, bounds[:, 0], bounds[:, 1])
            best_value, state = self._fit_parameters(start, y)
            warm_start_rejected = True
            should_optimize = True
        best_parameters = start.copy()
        initial_evidence = best_value
        evaluations = 0
        def objective(parameters):
            nonlocal best_value, state, best_parameters, evaluations
            evaluations += 1
            try:
                value, candidate = self._fit_parameters(parameters, y)
            except (np.linalg.LinAlgError, RuntimeError):
                return 1e100
            if np.isfinite(value) and value < best_value:
                best_value, state, best_parameters = value, candidate, parameters.copy()
            return value
        result = None
        configured_restart_used = False
        if should_optimize:
            result = minimize(objective, start, method='Powell', bounds=bounds,
                              options={'maxfev': self.optimizer_maxfev, 'xtol': 1e-4, 'ftol': 1e-6})
            clipped_configured = np.clip(configured_start, bounds[:, 0], bounds[:, 1])
            if not np.allclose(start, clipped_configured):
                cur_theta, cur_lam, cur_eps = state[0], state[1], state[2]
                underfit = self.restart_on_underfit and (
                    cur_lam < 50.0
                    or (self.loss == 'epsilon_squared' and cur_eps > 0.05)
                    or float(np.min(cur_theta)) < 0.2
                )
                periodic = self.restart_every > 0 and (len(x) % self.restart_every == 0)
                if underfit or periodic:
                    configured_restart_used = True
                    prev_best = best_value
                    restart_result = minimize(
                        objective, clipped_configured, method='Powell', bounds=bounds,
                        options={'maxfev': self.optimizer_maxfev, 'xtol': 1e-4, 'ftol': 1e-6})
                    if best_value < prev_best:
                        result = restart_result
        self._previous_parameters = best_parameters
        self.theta, self.regularization, self.epsilon, self.bias, self.coef, active, self.factor, map_gap = state
        self.support_X = x[active]
        self.support_coef = self.coef[active]
        self._finish([self.theta, self.regularization, self.epsilon, self.bias, self.coef,
                      self.response_scale], loss=self.loss, kernel=self.kernel,
                     isotropic=self.isotropic, theta=self.theta.tolist(),
                     kernel_device=self.cfg.get('kernel_device', 'cpu'),
                     regularization_lambda=float(self.regularization), epsilon=float(self.epsilon),
                     response_scale=self.response_scale, support_vectors=int(active.sum()),
                     negative_log_evidence=best_value, initial_negative_log_evidence=initial_evidence,
                     map_duality_gap=map_gap,
                     optimizer_evaluations=evaluations,
                     optimization_skipped=optimize_enabled and not should_optimize,
                     warm_start_rejected=warm_start_rejected,
                     configured_restart_used=configured_restart_used,
                     optimizer_success=bool(result.success) if result is not None else None,
                     replay_parameters={'theta': self.theta.tolist(),
                                        'lambda': float(self.regularization),
                                        'epsilon': float(self.epsilon),
                                        'response_scale': self.response_scale, 'optimize': False})

    def predict_moments(self, X):
        if self.snapshot is None:
            raise RuntimeError('Model is not fitted; call fit(X,Y) first')
        points = np.asarray(X, dtype=float)
        if points.ndim != 2 or points.shape[1] != self.dimension or not np.isfinite(points).all():
            raise ValueError('Expected finite prediction points of shape (n,d)')
        mean, variance = np.empty(len(points)), np.empty(len(points))
        for start in range(0, len(points), self.batch_size):
            stop = start+self.batch_size
            k = self._kernel(points[start:stop], self.support_X, self.theta)
            mean[start:stop] = (self.bias+k@self.support_coef)*self.response_scale
            if self.factor is None:
                variance[start:stop] = self.response_scale**2
            else:
                v = solve_triangular(self.factor[0], k.T, lower=True)
                variance[start:stop] = np.maximum(1-np.sum(v*v, axis=0), 1e-14)*self.response_scale**2
        return mean, variance

    def predict(self, x, gradient=False):
        x = self._input(x)
        mean, variance = self.predict_moments(x[None, :])
        fields = {}
        if gradient:
            k = self._kernel(x[None, :], self.support_X, self.theta)[0]
            dk = (additive_rbf_grad(x, self.support_X, self.theta)
                  if self.kernel == 'additive'
                  else -2*self.theta*(x-self.support_X)*k[:, None])
            dm = dk.T@self.support_coef*self.response_scale
            dv = (-2*dk.T@cho_solve(self.factor, k)*self.response_scale**2
                  if self.factor is not None else np.zeros(self.dimension))
            if variance[0] <= 1e-14*self.response_scale**2:
                dv = np.zeros(self.dimension)
            fields.update(mean_gradient=tuple(dm), epistemic_variance_gradient=tuple(dv))
        return Prediction(mean=float(mean[0]), epistemic_variance=float(variance[0]), **fields)

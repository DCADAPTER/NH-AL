"""Reference selection and acquisition. Never evaluates true g."""
import math

def distance2(x, z):
    return sum((a-b)**2 for a,b in zip(x,z))

class UAcquisition:
    direction = "min"
    kind = "u"
    capabilities = frozenset({"score", "energy", "energy_gradient"})
    required_capabilities = frozenset({"mean", "epistemic_variance"})
    gradient_required_capabilities = frozenset({"mean_gradient", "epistemic_variance_gradient"})
    gradient_kind = "analytic_energy_U_squared"
    def __init__(self, model):
        self.model = model
        self.score_points = 0
        self.energy_points = 0
        self.gradient_points = 0
    def score(self, x):
        self.score_points += 1
        prediction = self.model.predict(x)
        mu, var = prediction.require('mean'), prediction.require('epistemic_variance')
        return abs(mu)/math.sqrt(var)
    def score_many(self, X):
        import numpy as np
        if callable(getattr(self.model, "predict_moments", None)) and type(self).score is UAcquisition.score:
            mu, variance = self.model.predict_moments(X)
            return self.score_from_moments(mu, variance)
        return np.asarray([self.score(x) for x in X])

    def score_from_moments(self, mean, variance):
        import numpy as np
        self.score_points += len(mean)
        return np.abs(mean)/np.sqrt(variance)

    def energy(self, x):
        self.energy_points += 1
        prediction = self.model.predict(x)
        mu, var = prediction.require('mean'), prediction.require('epistemic_variance')
        return mu*mu/var
    def energy_gradient(self, x):
        self.gradient_points += 1
        prediction = self.model.predict(x, gradient=True)
        mu, var = prediction.require('mean'), prediction.require('epistemic_variance')
        dm, dv = prediction.require('mean_gradient'), prediction.require('epistemic_variance_gradient')
        return [2*mu*a/var - mu*mu*b/(var*var) for a,b in zip(dm,dv)]


class EFFAcquisition:
    """Expected Feasibility Function acquisition from P01, Eq. (14).

    For reliability problems the paper uses limit state zero and epsilon equal
    to twice the Kriging standard deviation. EFF is maximized; NH minimizes
    its negative.
    """
    direction = "max"
    kind = "eff"
    capabilities = frozenset({"score", "score_many", "energy", "energy_gradient"})
    required_capabilities = frozenset({"mean", "epistemic_variance"})
    gradient_required_capabilities = frozenset({"mean_gradient", "epistemic_variance_gradient"})
    gradient_kind = "analytic_energy_negative_eff"

    def __init__(self, model):
        self.model = model
        self.limit_state = 0.0
        self.epsilon_multiplier = 2.0
        self.score_points = 0
        self.energy_points = 0
        self.gradient_points = 0

    def _terms(self, mean, variance):
        import numpy as np
        from scipy.special import ndtr

        sigma = np.sqrt(variance)
        d = (mean-self.limit_state)/sigma
        c = self.epsilon_multiplier
        z0, zlo, zhi = -d, -c-d, c-d
        root_two_pi = math.sqrt(2*math.pi)
        phi0 = np.exp(-.5*z0*z0)/root_two_pi
        philo = np.exp(-.5*zlo*zlo)/root_two_pi
        phihi = np.exp(-.5*zhi*zhi)/root_two_pi
        cdf0, cdflo, cdfhi = ndtr(z0), ndtr(zlo), ndtr(zhi)
        mean_derivative = 2*cdf0-cdflo-cdfhi
        normalized_eff = (c*(cdfhi-cdflo) + d*mean_derivative
                          + philo+phihi-2*phi0)
        eff = np.maximum(sigma*normalized_eff, 0.0)
        sigma_derivative = normalized_eff-d*mean_derivative
        return eff, mean_derivative, sigma_derivative, sigma

    def score(self, x):
        self.score_points += 1
        prediction = self.model.predict(x)
        mean = prediction.require("mean")
        variance = prediction.require("epistemic_variance")
        return float(self._terms(mean, variance)[0])

    def score_many(self, X):
        import numpy as np
        if callable(getattr(self.model, "predict_moments", None)):
            mean, variance = self.model.predict_moments(X)
            return self.score_from_moments(mean, variance)
        return np.asarray([self.score(x) for x in X])

    def score_from_moments(self, mean, variance):
        self.score_points += len(mean)
        return self._terms(mean, variance)[0]

    def energy(self, x):
        self.energy_points += 1
        prediction = self.model.predict(x)
        mean = prediction.require("mean")
        variance = prediction.require("epistemic_variance")
        return -float(self._terms(mean, variance)[0])

    def energy_gradient(self, x):
        import numpy as np
        self.gradient_points += 1
        prediction = self.model.predict(x, gradient=True)
        mean = prediction.require("mean")
        variance = prediction.require("epistemic_variance")
        dmean = np.asarray(prediction.require("mean_gradient"), dtype=float)
        dvariance = np.asarray(prediction.require("epistemic_variance_gradient"), dtype=float)
        _, mean_derivative, sigma_derivative, sigma = self._terms(mean, variance)
        gradient = -(mean_derivative*dmean + sigma_derivative*dvariance/(2*sigma))
        return gradient.tolist()


class ABSVRERFAcquisition(EFFAcquisition):
    """P32 Eq. (31) AS PRINTED (plus sign), in fixed normalized g units.

    The printed formula differs from the usual expected sign-loss formula.
    See docs/ABSVR.md for the paper's internal inconsistencies.
    """
    kind = 'absvr_erf'
    gradient_kind = 'analytic_negative_printed_erf'

    def _terms(self, mean, variance):
        import numpy as np
        from scipy.special import ndtr
        scale = getattr(self.model, 'response_scale', None) or 1.
        sigma = np.sqrt(variance)
        z = np.abs(mean)/sigma
        phi = np.exp(-.5*z*z)/np.sqrt(2*np.pi)
        tail = ndtr(-z)
        erf = (np.abs(mean)*tail+sigma*phi)/scale
        dm = np.sign(mean)*(tail-2*z*phi)/scale
        ds = phi*(1+2*z*z)/scale
        return erf, dm, ds, sigma


class ALSPCEAcquisition:
    """P26 learning function: input density times epistemic Var[s_hat(x)]."""
    direction = "max"
    kind = "al_spce"
    capabilities = frozenset({"score", "score_many", "energy", "energy_gradient"})
    required_capabilities = frozenset({"mean", "epistemic_variance"})
    gradient_required_capabilities = frozenset({
        "mean_gradient", "epistemic_variance_gradient"})
    gradient_kind = "analytic_energy_negative_al_spce"

    def __init__(self, model):
        self.model = model
        self.score_points = self.energy_points = self.gradient_points = 0

    def _score(self, x):
        draws = self.model.conditional_failure_draws(x)
        variance = float(draws.var(ddof=1))
        density = float(self.model.input_pdf([x])[0])
        return density * variance

    def score(self, x):
        self.score_points += 1
        return self._score(x)

    def score_many(self, X):
        import numpy as np
        points = np.asarray(X, dtype=float)
        draws = self.model.conditional_failure_draws_many(points)
        self.score_points += len(points)
        return self.model.input_pdf(points) * draws.var(axis=1, ddof=1)

    def energy(self, x):
        self.energy_points += 1
        return -self._score(x)

    def energy_gradient(self, x):
        import numpy as np
        self.gradient_points += 1
        draws, draw_gradients = self.model.conditional_failure_draws(
            x, gradient=True)
        mean = float(draws.mean())
        variance = float(draws.var(ddof=1))
        variance_gradient = (
            2.0 * np.sum((draws-mean)[:, None] * draw_gradients, axis=0)
            / (len(draws)-1))
        density = float(self.model.input_pdf([x])[0])
        score_gradient = density * (
            variance_gradient - np.asarray(x, dtype=float) * variance)
        return (-score_gradient).tolist()


class MeanBoundaryAcquisition:
    """Minimal |predicted g| baseline; no uncertainty-based convergence claim."""
    direction = "min"
    kind = "mean_boundary"
    capabilities = frozenset({"score", "energy", "energy_gradient"})
    required_capabilities = frozenset({"mean"})
    gradient_required_capabilities = frozenset({"mean_gradient"})
    value_field = "mean"
    gradient_field = "mean_gradient"

    def __init__(self, model):
        self.model = model
        self.score_points = self.energy_points = self.gradient_points = 0

    def score(self, x):
        self.score_points += 1
        return abs(self.model.predict(x).require(self.value_field))

    def energy(self, x):
        self.energy_points += 1
        return self.model.predict(x).require(self.value_field)**2

    def energy_gradient(self, x):
        self.gradient_points += 1
        prediction = self.model.predict(x, gradient=True)
        value = prediction.require(self.value_field)
        return [2*value*v for v in prediction.require(self.gradient_field)]


class SVMMarginAcquisition(MeanBoundaryAcquisition):
    """Unnormalized decision margin baseline, not a paper-specific ASVM policy."""
    kind = "svm_margin"
    required_capabilities = frozenset({"decision_function"})
    gradient_required_capabilities = frozenset({"decision_gradient"})
    value_field = "decision_function"
    gradient_field = "decision_gradient"


class ASVMAcquisition:
    """P16 ASVM-MCS learning function from Pan & Dias (2017), Eq. (15)-(17).

    Balances distance to the SVM decision boundary with distance to existing
    training samples:
        L(x) = \\tilde{s}(x) / \\tilde{d}(x)
    subject to x in U and |f(x)| < 1 (inside the SVM margin), where
        \\tilde{s}(x) = s(x) / max[s(x)]
        \\tilde{d}(x) = d(x) / max[d(x)]
        d(x) = ||x - x_nearest||, x_nearest in T.
    """
    direction = "min"
    kind = "asvm"
    capabilities = frozenset({"score", "score_many", "energy", "energy_gradient"})
    required_capabilities = frozenset({"decision_function"})
    gradient_required_capabilities = frozenset({"decision_gradient"})
    gradient_kind = "analytic_energy_asvm_ratio"

    def __init__(self, model):
        self.model = model
        self.score_points = 0
        self.energy_points = 0
        self.gradient_points = 0
        self.margin_threshold = 1.0
        self.penalty = 1e6
        self.max_s = None
        self.max_d = None

    def score(self, x):
        import numpy as np
        self.score_points += 1
        prediction = self.model.predict(x)
        f = prediction.require("decision_function")
        abs_f = abs(f)

        T = getattr(self.model, "X", None)
        if T is not None and len(T) > 0:
            diffs = np.asarray(x, dtype=float) - T
            d = float(np.min(np.sqrt(np.sum(diffs**2, axis=1))))
        else:
            d = 1.0

        max_s = self.max_s or 1.0
        max_d = self.max_d or 1.0
        s_norm = abs_f / max_s
        d_norm = d / max_d

        ratio = s_norm / max(d_norm, 1e-12)
        if abs_f < self.margin_threshold:
            return float(ratio)
        return float(self.penalty + (abs_f - self.margin_threshold))

    def score_many(self, X):
        import numpy as np
        from scipy.spatial import cKDTree

        points = np.asarray(X, dtype=float)
        self.score_points += len(points)
        if callable(getattr(self.model, "predict_decision_function", None)):
            decision_values = np.asarray(self.model.predict_decision_function(points), dtype=float)
        else:
            decision_values = np.asarray([
                self.model.predict(x).require("decision_function") for x in points
            ], dtype=float)

        abs_f = np.abs(decision_values)
        T = getattr(self.model, "X", None)
        if T is not None and len(T) > 0:
            distances, _ = cKDTree(T).query(points)
        else:
            distances = np.ones(len(points), dtype=float)

        in_margin = abs_f < self.margin_threshold
        mask = in_margin if np.any(in_margin) else np.ones(len(points), dtype=bool)

        max_s = float(np.max(abs_f[mask]))
        max_d = float(np.max(distances[mask]))
        self.max_s = max_s if max_s > 0 else 1.0
        self.max_d = max_d if max_d > 0 else 1.0

        s_norm = abs_f / self.max_s
        d_norm = distances / self.max_d

        scores = np.full(len(points), self.penalty, dtype=float)
        ratio = s_norm[mask] / np.maximum(d_norm[mask], 1e-12)
        scores[mask] = ratio
        if not np.any(in_margin):
            scores = ratio + (abs_f - self.margin_threshold)
        else:
            scores[~mask] = self.penalty + (abs_f[~mask] - self.margin_threshold)

        return scores

    def energy(self, x):
        import numpy as np
        self.energy_points += 1
        prediction = self.model.predict(x)
        f = prediction.require("decision_function")
        x_arr = np.asarray(x, dtype=float)
        T = getattr(self.model, "X", None)
        if T is not None and len(T) > 0:
            diffs = x_arr - T
            sq_dists = np.sum(diffs**2, axis=1)
            min_sq = float(np.min(sq_dists))
        else:
            min_sq = 1.0

        max_s = self.max_s or 1.0
        max_d = self.max_d or 1.0
        u = (f / max_s)**2
        v = (min_sq / (max_d**2)) + 1e-6
        return float(u / v)

    def energy_gradient(self, x):
        import numpy as np
        self.gradient_points += 1
        prediction = self.model.predict(x, gradient=True)
        f = prediction.require("decision_function")
        df = np.asarray(prediction.require("decision_gradient"), dtype=float)
        x_arr = np.asarray(x, dtype=float)
        T = getattr(self.model, "X", None)
        if T is not None and len(T) > 0:
            diffs = x_arr - T
            sq_dists = np.sum(diffs**2, axis=1)
            idx = int(np.argmin(sq_dists))
            delta = diffs[idx]
            min_sq = sq_dists[idx]
        else:
            delta = np.zeros_like(x_arr)
            min_sq = 1.0

        max_s = self.max_s or 1.0
        max_d = self.max_d or 1.0
        u = (f / max_s)**2
        du = (2.0 * f / (max_s**2)) * df
        v = (min_sq / (max_d**2)) + 1e-6
        dv = (2.0 * delta) / (max_d**2)
        grad = (du * v - u * dv) / (v**2)
        return grad.tolist()


class C2Acquisition:
    r"""P15 AK-MCS-C2 conformal learning function from Jaber et al. (2026), Eqs. (27)-(29).

    Given a Jackknife+ (J+GP) or Jackknife-minmax (J-minmax-GP) conformal prediction
    interval C_t(x) = [m_t(x), M_t(x)], defines the ambiguous set
        U_t = {x in D : m_t(x) <= 0 <= M_t(x)}
    and maximizes the conformal half-diameter
        r_t(x) = 0.5 * (M_t(x) - m_t(x))
    over x in U_t (returning 0 outside U_t).
    For continuous NH refinement, minimizes the smooth penalized energy
        E(x) = -0.5 * (M_t(x) - m_t(x)) + 0.5 * (max(0, m_t(x))^2 + max(0, -M_t(x))^2).
    """
    direction = "max"
    kind = "c2"
    variant = None
    capabilities = frozenset({"score", "score_many", "energy", "energy_gradient"})
    required_capabilities = frozenset({"mean", "epistemic_variance"})
    gradient_required_capabilities = frozenset({"mean_gradient", "epistemic_variance_gradient"})
    gradient_kind = "analytic_energy_conformal_c2"

    def __init__(self, model):
        self.model = model
        self.score_points = 0
        self.energy_points = 0
        self.gradient_points = 0

    def _interval(self, x, gradient=False):
        if callable(getattr(self.model, "conformal_interval", None)):
            return self.model.conformal_interval(x, variant=self.variant, gradient=gradient)
        import numpy as np
        prediction = self.model.predict(x, gradient=gradient)
        mean = float(prediction.require("mean"))
        variance = max(float(prediction.require("epistemic_variance")), 1e-12)
        sigma = math.sqrt(variance)
        z_crit = 1.6448536269514722
        lower = mean - z_crit * sigma
        upper = mean + z_crit * sigma
        if not gradient:
            return lower, upper
        dmean = np.asarray(prediction.require("mean_gradient"), dtype=float)
        dvar = np.asarray(prediction.require("epistemic_variance_gradient"), dtype=float)
        dsigma = dvar / (2.0 * sigma)
        return lower, upper, dmean - z_crit * dsigma, dmean + z_crit * dsigma

    def conformal_bounds(self, X):
        import numpy as np
        points = np.asarray(X, dtype=float)
        if callable(getattr(self.model, "conformal_intervals", None)):
            return self.model.conformal_intervals(points, variant=self.variant)
        pairs = [self._interval(x, gradient=False) for x in points]
        lower = np.asarray([p[0] for p in pairs], dtype=float)
        upper = np.asarray([p[1] for p in pairs], dtype=float)
        return lower, upper

    def score(self, x):
        self.score_points += 1
        lower, upper = self._interval(x, gradient=False)
        if lower <= 0.0 <= upper:
            return float(max(0.0, 0.5 * (upper - lower)))
        return 0.0

    def score_many(self, X):
        import numpy as np
        points = np.asarray(X, dtype=float)
        if callable(getattr(self.model, "conformal_intervals", None)):
            lower, upper = self.model.conformal_intervals(points, variant=self.variant)
            self.score_points += len(points)
            ambiguous = (lower <= 0.0) & (upper >= 0.0)
            radius = np.maximum(0.0, 0.5 * (upper - lower))
            return np.where(ambiguous, radius, 0.0)
        return np.asarray([self.score(x) for x in points], dtype=float)

    def energy(self, x):
        self.energy_points += 1
        lower, upper = self._interval(x, gradient=False)
        radius = 0.5 * (upper - lower)
        pos_violation = max(0.0, lower)
        neg_violation = max(0.0, -upper)
        return float(-radius + 0.5 * (pos_violation**2 + neg_violation**2))

    def energy_gradient(self, x):
        import numpy as np
        self.gradient_points += 1
        lower, upper, d_lower, d_upper = self._interval(x, gradient=True)
        d_lower = np.asarray(d_lower, dtype=float)
        d_upper = np.asarray(d_upper, dtype=float)
        grad = -0.5 * (d_upper - d_lower)
        if lower > 0.0:
            grad = grad + lower * d_lower
        if upper < 0.0:
            grad = grad + upper * d_upper
        return grad.tolist()


class C2MinMaxAcquisition(C2Acquisition):
    """P15 AK-MCS-C2 acquisition using the conservative J-minmax-GP interval (Eq. 17)."""
    variant = "J-minmax-GP"


class BNNUncertaintyAcquisition:
    """P31 AL-BNN-PDD uncertainty-ranking acquisition from Jang & Lee (2026), Sec. 3.2.1, Eq. (6).

    Selects candidates maximizing the BNN epistemic predictive standard deviation:
        score(x) = sqrt(Var_epistemic(x))
    NH minimizes the negative epistemic variance:
        E(x) = -Var_epistemic(x),   grad E(x) = -grad Var_epistemic(x).
    """
    direction = "max"
    kind = "bnn_std"
    capabilities = frozenset({"score", "score_many", "energy", "energy_gradient"})
    required_capabilities = frozenset({"mean", "epistemic_variance"})
    gradient_required_capabilities = frozenset({"epistemic_variance_gradient"})
    gradient_kind = "analytic_energy_negative_bnn_variance"

    def __init__(self, model):
        self.model = model
        self.score_points = 0
        self.energy_points = 0
        self.gradient_points = 0

    def score(self, x):
        self.score_points += 1
        prediction = self.model.predict(x)
        var = float(prediction.require("epistemic_variance"))
        return math.sqrt(max(var, 0.0))

    def score_many(self, X):
        import numpy as np
        if callable(getattr(self.model, "predict_moments", None)):
            _, variance = self.model.predict_moments(X)
            self.score_points += len(X)
            return np.sqrt(np.maximum(np.asarray(variance, dtype=float), 0.0))
        return np.asarray([self.score(x) for x in X], dtype=float)

    def energy(self, x):
        self.energy_points += 1
        prediction = self.model.predict(x)
        return -float(prediction.require("epistemic_variance"))

    def energy_gradient(self, x):
        self.gradient_points += 1
        prediction = self.model.predict(x, gradient=True)
        dv = prediction.require("epistemic_variance_gradient")
        return [-float(v) for v in dv]



class PoolSelector:
    def __init__(self, cfg):
        self.min_distance = float(cfg.get("min_distance",1e-6))
    def valid(self, x, X, problem):
        return problem.admissible(x) and all(distance2(x,z)>self.min_distance**2 for z in X)
    def select(self, candidates, acquisition, X, problem):
        eligible = [x for x in candidates if self.valid(x, X, problem)]
        if not eligible:
            raise RuntimeError("No eligible candidate; not convergence")
        scored = [(acquisition.score(x), i, x) for i,x in enumerate(eligible)]
        best = min(scored) if acquisition.direction=="min" else max(scored,key=lambda v:(v[0],-v[1]))
        return list(best[2]), best[0]

def accept_refinement(x_ref, score_ref, candidates, acquisition, valid):
    """Reference retained on ties; original score, not NH energy, decides."""
    x_best, score_best = list(x_ref), score_ref
    for x in candidates:
        if not valid(x):
            continue
        score = acquisition.score(x)
        better = score < score_best if acquisition.direction=="min" else score > score_best
        if math.isfinite(score) and better:
            x_best, score_best = list(x), score
    return x_best, score_best



class BatchedPoolSelector(PoolSelector):
    """Same min/max and distance policy as PoolSelector, for large MC populations."""
    def select(self, candidates, acquisition, X, problem):
        point, score, _ = self.select_with_index(candidates, acquisition, X, problem)
        return point, score

    def select_with_index(self, candidates, acquisition, X, problem):
        import numpy as np
        from scipy.spatial import cKDTree
        points = np.asarray(candidates, dtype=float)
        check_many = getattr(problem, 'admissible_many', None)
        valid = (check_many(points) if callable(check_many) else
                 np.asarray([problem.admissible(x) for x in points], dtype=bool))
        if len(X):
            # Beyond the exclusion radius the actual distance is immaterial.
            # Use a strictly wider bound to include equality and zero-distance duplicates.
            upper = max(1e-100, 2.0 * self.min_distance)
            distances, _ = cKDTree(X).query(points, distance_upper_bound=upper)
            valid &= distances > self.min_distance
        eligible_indices = None if valid.all() else np.flatnonzero(valid)
        eligible = points if eligible_indices is None else points[eligible_indices]
        if not len(eligible):
            raise RuntimeError("No eligible candidate; not convergence")
        score_many = getattr(acquisition, "score_many", None)
        scores = score_many(eligible) if callable(score_many) else np.asarray([acquisition.score(x) for x in eligible])
        if not np.isfinite(scores).all():
            raise ValueError("Acquisition scores must be finite")
        selected = np.argmin(scores) if acquisition.direction == "min" else np.argmax(scores)
        return (eligible[selected].tolist(), float(scores[selected]),
                int(selected if eligible_indices is None else eligible_indices[selected]))


class WeightedKMedoidsBatchSelector(PoolSelector):
    """Weighted K-medoids candidate clustering for AL-SPCE batch enrichment."""
    def __init__(self, cfg):
        super().__init__(cfg)
        self.batch_size = int(cfg.get("batch_size", 5))
        self.max_iterations = int(cfg.get("max_iterations", 20))
        if self.batch_size < 1 or self.max_iterations < 1:
            raise ValueError("batch_size and max_iterations must be positive")

    def select(self, candidates, acquisition, X, problem):
        return self.select_batch(candidates, acquisition, X, problem, 1)[0]

    def select_batch(self, candidates, acquisition, X, problem, batch_size=None):
        import numpy as np
        from scipy.spatial.distance import cdist

        points = np.asarray(candidates, dtype=float)
        valid = np.asarray([problem.admissible(x) for x in points])
        if len(X):
            from scipy.spatial import cKDTree
            distances, _ = cKDTree(X).query(points)
            valid &= distances > self.min_distance
        eligible = points[valid]
        if not len(eligible):
            raise RuntimeError("No eligible candidate; not convergence")
        scores = np.asarray(acquisition.score_many(eligible), dtype=float)
        if scores.shape != (len(eligible),) or not np.isfinite(scores).all() or np.any(scores < 0):
            raise ValueError("Batch acquisition scores must be finite and nonnegative")
        count = min(batch_size or self.batch_size, len(eligible))
        if count == 1:
            index = int(np.argmax(scores) if acquisition.direction == "max"
                        else np.argmin(scores))
            return [(eligible[index].tolist(), float(scores[index]))]

        weights = scores.copy()
        if not np.isfinite(weights.sum()) or weights.sum() <= 0:
            weights.fill(1.0)
        weights /= weights.sum()
        distances = cdist(eligible, eligible)
        medoids = [int(np.argmax(weights))]
        while len(medoids) < count:
            nearest = np.min(distances[:, medoids], axis=1)
            potential = weights * nearest**2
            potential[medoids] = -1
            next_medoid = int(np.argmax(potential))
            if potential[next_medoid] <= 0:
                next_medoid = next(i for i in range(len(eligible)) if i not in medoids)
            medoids.append(next_medoid)

        for _ in range(self.max_iterations):
            assignments = np.argmin(distances[:, medoids], axis=1)
            updated = list(medoids)
            for cluster in range(count):
                members = np.flatnonzero(assignments == cluster)
                if not len(members):
                    continue
                costs = distances[np.ix_(members, members)] @ weights[members]
                updated[cluster] = int(members[int(np.argmin(costs))])
            if updated == medoids:
                break
            medoids = updated

        assignments = np.argmin(distances[:, medoids], axis=1)
        chosen = []
        for cluster in range(count):
            members = np.flatnonzero(assignments == cluster)
            if not len(members):
                continue
            local = scores[members]
            index = int(members[np.argmax(local) if acquisition.direction == "max"
                                 else np.argmin(local)])
            chosen.append((eligible[index].tolist(), float(scores[index])))
        if len(chosen) != count:
            raise RuntimeError("Weighted K-medoids produced an empty batch cluster")
        return chosen

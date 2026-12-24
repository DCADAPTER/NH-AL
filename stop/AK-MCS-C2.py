"""P15 AK-MCS-C2: conformal failure probability gap check followed by MC precision check.

Implements the certified failure probability bounds and stopping criterion from
Jaber, Chabridon, & Mougeot (2026), Section 3.3.3, Eqs. (30)-(31):
    P_f^lower = (1/N) * sum_{i=1}^N 1{M_t(x^(i)) <= 0}
    P_f^upper = (1/N) * sum_{i=1}^N 1{m_t(x^(i)) <= 0}
    Delta P_f = P_f^upper - P_f^lower <= epsilon_stop.
"""
import math
import numpy as np
from metamodels.base import positive
from stop import unobserved_population


class Stop:
    required_capabilities = frozenset({"mean", "epistemic_variance"})
    supported_acquisition_kinds = frozenset({"c2"})
    requires_shared_population = True

    def __init__(self, cfg):
        self.population_mode = cfg.get("population_mode", "shared")
        if self.population_mode not in ("shared", "holdout"):
            raise ValueError("stop.population_mode must be shared or holdout")
        self.requires_shared_population = self.population_mode == "shared"
        self.requires_independent_population = self.population_mode == "holdout"
        self.epsilon_stop = positive(cfg.get("epsilon_stop", 1e-3), "stop.epsilon_stop")
        self.max_mc_cov = positive(cfg.get("max_mc_cov", 0.05), "stop.max_mc_cov")
        self.budget_only = bool(cfg.get("budget_only", False))

    def _bounds(self, model, acquisition, points):
        if callable(getattr(acquisition, "conformal_bounds", None)):
            lower, upper = acquisition.conformal_bounds(points)
        elif callable(getattr(model, "conformal_intervals", None)):
            lower, upper = model.conformal_intervals(points)
        else:
            z_crit = 1.6448536269514722
            lowers, uppers = [], []
            for x in points:
                pred = model.predict(x)
                mean = float(pred.require("mean"))
                sigma = math.sqrt(max(float(pred.require("epistemic_variance")), 1e-12))
                lowers.append(mean - z_crit * sigma)
                uppers.append(mean + z_crit * sigma)
            lower = np.asarray(lowers, dtype=float)
            upper = np.asarray(uppers, dtype=float)
        lower = np.asarray(lower, dtype=float)
        upper = np.asarray(upper, dtype=float)
        if lower.shape != (len(points),) or upper.shape != (len(points),):
            raise ValueError("Conformal bounds must have shape (N,)")
        if not (np.isfinite(lower).all() and np.isfinite(upper).all()):
            raise ValueError("Conformal bounds must be finite")
        if np.any(lower > upper + 1e-12):
            raise ValueError("Conformal lower bound exceeds upper bound")
        return lower, np.maximum(lower, upper)

    def evaluate(self, model, acquisition, population, metrics):
        if len(population) == 0:
            raise ValueError("AK-MCS-C2 requires a nonempty MC population")
        unobserved, predictions = unobserved_population(
            model, population, metrics, self.requires_independent_population)
        if len(unobserved):
            if predictions is None:
                lower, upper = self._bounds(model, acquisition, unobserved)
            else:
                lower, upper = predictions["lower"], predictions["upper"]
            pf_lower = float(np.mean(upper <= 0.0))
            pf_upper = float(np.mean(lower <= 0.0))
            pf_gap = float(max(0.0, pf_upper - pf_lower))
            ambiguous = (lower <= 0.0) & (upper >= 0.0)
            ambiguous_points = int(np.sum(ambiguous))
            ambiguous_fraction = float(np.mean(ambiguous))
            radii = np.where(ambiguous, np.maximum(0.0, 0.5 * (upper - lower)), 0.0)
            max_c2 = float(np.max(radii))
        else:
            pf_lower = 0.0
            pf_upper = 0.0
            pf_gap = 0.0
            ambiguous_points = 0
            ambiguous_fraction = 0.0
            max_c2 = None

        learning = bool(pf_gap <= self.epsilon_stop)
        cov = metrics["mc_cov"]
        precision = cov is not None and math.isfinite(cov) and cov <= self.max_mc_cov
        converged = learning and precision and not self.budget_only
        reason = "converged_holdout_c2" if self.requires_independent_population else "converged_ak_mcs_c2"
        return {
            "population_mode": self.population_mode,
            "pf_lower_bound": pf_lower,
            "pf_upper_bound": pf_upper,
            "pf_certified_gap": pf_gap,
            "epsilon_stop": self.epsilon_stop,
            "ambiguous_points": ambiguous_points,
            "ambiguous_fraction": ambiguous_fraction,
            "population_max_c2": max_c2,
            "c2_scored_points": len(unobserved),
            "learning_converged": learning,
            "mc_precision_met": precision,
            "converged": converged,
            "stop": converged,
            "expand_population": learning and not precision and not self.budget_only,
            "stop_reason": reason if converged else "continue",
        }


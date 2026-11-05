"""P31 AL-BNN-PDD: BNN pre-retraining relative error & PDD moment check followed by MC precision check.

Implements the active learning stopping criterion from Jang & Lee (2026),
Section 3.2.1 (Fig. 3) and PDD moment tracking from Section 3.2.2 (Eq. 4):
    e_l = |y_hat^(k-1)(x_new) - y(x_new)| / max(|y(x_new)|, 1e-8) <= error_threshold
over a consecutive window of newly added samples, coupled with the standard
Monte Carlo CoV check (CoV <= max_mc_cov).
"""
import math
import numpy as np
from metamodels.base import integer, positive


class Stop:
    required_capabilities = frozenset({"mean", "epistemic_variance"})
    supported_acquisition_kinds = frozenset({"bnn_std"})
    requires_shared_population = True

    def __init__(self, cfg):
        self.population_mode = cfg.get("population_mode", "holdout")
        if self.population_mode not in ("shared", "holdout"):
            raise ValueError("stop.population_mode must be shared or holdout")
        self.requires_shared_population = self.population_mode == "shared"
        self.requires_independent_population = self.population_mode == "holdout"
        self.error_threshold = positive(
            cfg.get("error_threshold", cfg.get("adaptive_error_threshold", 0.10)),
            "stop.error_threshold",
        )
        self.min_window = integer(cfg.get("min_window", 3), "stop.min_window", 1)
        self.max_mc_cov = positive(cfg.get("max_mc_cov", 0.05), "stop.max_mc_cov")
        max_std = cfg.get("max_std_threshold")
        self.max_std_threshold = (
            None if max_std is None else positive(max_std, "stop.max_std_threshold")
        )

    def evaluate(self, model, acquisition, population, metrics):
        if not population:
            raise ValueError("AL-BNN-PDD requires a nonempty MC population")
        max_std = None
        mean_std = None
        scored_points = 0
        if self.max_std_threshold is not None:
            observed = {tuple(x) for x in getattr(model, "X", ())}
            unobserved = (
                population
                if self.requires_independent_population
                else [x for x in population if tuple(x) not in observed]
            )
            scored_points = len(unobserved)
        else:
            unobserved = ()

        if unobserved:
            score_many = getattr(acquisition, "score_many", None)
            scores = (
                 np.asarray(score_many(unobserved), dtype=float)
                if callable(score_many)
                else np.asarray([acquisition.score(x) for x in unobserved], dtype=float)
            )
            if not np.isfinite(scores).all() or np.any(scores < 0):
                raise ValueError("BNN uncertainty scores must be finite and nonnegative")
            max_std = float(np.max(scores))
            mean_std = float(np.mean(scores))

        error_history = list(getattr(model, "pre_retrain_error_history", ()))
        last_rel_error = getattr(model, "last_pre_retrain_rel_error", None)
        if last_rel_error is not None and not math.isfinite(last_rel_error):
            raise ValueError("pre_retrain_rel_error must be finite")

        window_max_error = None
        learning = False
        if len(error_history) >= self.min_window:
            window_max_error = float(max(error_history[-self.min_window:]))
            learning = bool(window_max_error <= self.error_threshold)
            if self.max_std_threshold is not None and max_std is not None:
                learning = learning and bool(max_std <= self.max_std_threshold)
        elif self.max_std_threshold is not None and max_std is not None and not hasattr(model, "pre_retrain_error_history"):
            learning = bool(max_std <= self.max_std_threshold)

        pdd_mean = getattr(model, "pdd_mean", None)
        pdd_std = getattr(model, "pdd_std", None)
        pdd_history = list(getattr(model, "pdd_moment_history", ()))
        pdd_mean_rel_change = None
        pdd_std_rel_change = None
        if len(pdd_history) >= 2:
            prev_mean, prev_std = pdd_history[-2]
            curr_mean, curr_std = pdd_history[-1]
            pdd_mean_rel_change = float(abs(curr_mean - prev_mean) / max(abs(prev_mean), 1e-8))
            pdd_std_rel_change = float(abs(curr_std - prev_std) / max(abs(prev_std), 1e-8))

        cov = metrics.get("mc_cov")
        precision = cov is not None and math.isfinite(cov) and cov <= self.max_mc_cov
        converged = learning and precision
        reason = (
            "converged_holdout_al_bnn_pdd"
            if self.requires_independent_population
            else "converged_al_bnn_pdd"
        )
        return {
            "population_mode": self.population_mode,
            "pre_retrain_rel_error": float(last_rel_error) if last_rel_error is not None else None,
            "window_max_rel_error": window_max_error,
            "error_threshold": self.error_threshold,
            "error_window_count": len(error_history),
            "population_max_bnn_std": max_std,
            "population_mean_bnn_std": mean_std,
            "bnn_scored_points": scored_points,
            "pdd_mean": float(pdd_mean) if pdd_mean is not None else None,
            "pdd_std": float(pdd_std) if pdd_std is not None else None,
            "pdd_mean_rel_change": pdd_mean_rel_change,
            "pdd_std_rel_change": pdd_std_rel_change,
            "learning_converged": learning,
            "mc_precision_met": precision,
            "converged": converged,
            "stop": converged,
            "expand_population": learning and not precision,
            "stop_reason": reason if converged else "continue",
        }

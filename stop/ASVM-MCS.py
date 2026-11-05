r"""P16 ASVM-MCS stopping criterion from Pan & Dias (2017), Section 3.2, Eq. (12)-(14).

Measures convergence using the ratio of Monte Carlo population samples
inside the SVM margin (|f(x)| < 1). Fits an exponential decay curve
\hat{\delta}_k = A * exp(B * k) to the history of margin ratios, and checks
that both the raw and fitted ratios fall below \epsilon_1 and the magnitude
of the fitted slope falls below \epsilon_2.
Once learning converges, checks if MC CoV <= max_mc_cov (default 0.05); if not,
requests population expansion.
"""
import math
import warnings
import numpy as np
from scipy.optimize import curve_fit
from metamodels.base import integer, positive


class Stop:
    required_capabilities = frozenset({"decision_function"})
    supported_acquisition_kinds = frozenset({"asvm"})
    requires_shared_population = True
    requires_independent_population = False

    def __init__(self, cfg):
        self.epsilon1 = positive(cfg.get("epsilon1", cfg.get("epsilon_1", 4.0e-4)), "stop.epsilon1")
        self.epsilon2 = positive(cfg.get("epsilon2", cfg.get("epsilon_2", 1.0e-5)), "stop.epsilon2")
        self.max_mc_cov = positive(cfg.get("max_mc_cov", 0.05), "stop.max_mc_cov")
        self.min_history = integer(cfg.get("min_history", 3), "stop.min_history", minimum=2)
        self.margin_threshold = positive(cfg.get("margin_threshold", 1.0), "stop.margin_threshold")
        self.delta_history = []

    def _fit_exponential(self, history):
        k_vals = np.arange(1, len(history) + 1, dtype=float)
        y_vals = np.asarray(history, dtype=float)

        if np.all(y_vals <= 0):
            return 0.0, 0.0, 0.0, -1.0

        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                popt, _ = curve_fit(
                    lambda t, a, b: a * np.exp(b * t),
                    k_vals,
                    y_vals,
                    p0=[max(float(y_vals[0]), 1e-4), -0.1],
                    bounds=([0.0, -np.inf], [np.inf, 0.0]),
                    maxfev=2000,
                )
            A, B = float(popt[0]), float(popt[1])
        except Exception:
            try:
                p = np.polyfit(k_vals, np.log(np.maximum(y_vals, 1e-12)), 1)
                B = float(p[0])
                A = float(np.exp(p[1]))
            except Exception:
                return None, None, None, None

        current_k = float(len(history))
        delta_hat = float(A * np.exp(B * current_k))
        slope = float(-B * delta_hat)
        return delta_hat, slope, A, B

    def evaluate(self, model, acquisition, population, metrics):
        if not population:
            raise ValueError("ASVM-MCS requires a nonempty MC population")

        # Step 5: delta_k = sum_{i=1}^{nMC} J(x_i) / nMC where J(x)=1 if |f(x)| < 1
        if callable(getattr(model, "predict_decision_function", None)):
            decision_values = model.predict_decision_function(population)
            n_margin = int(np.sum(np.abs(decision_values) < self.margin_threshold))
        else:
            n_margin = sum(
                abs(model.predict(x).require("decision_function")) < self.margin_threshold
                for x in population
            )

        n_mc = len(population)
        delta_k = n_margin / n_mc
        self.delta_history.append(delta_k)
        k = len(self.delta_history)

        delta_hat = None
        slope = None
        learning_converged = False

        if k >= self.min_history:
            delta_hat, slope, A, B = self._fit_exponential(self.delta_history)
            if delta_hat is not None and slope is not None and B < 0:
                # Eq. (14): max(delta_hat_k, delta_k) < epsilon1 AND 0 < -B * A * exp(B*k) < epsilon2
                if max(delta_hat, delta_k) < self.epsilon1 and 0 < slope < self.epsilon2:
                    learning_converged = True

        cov = metrics.get("mc_cov")
        precision = cov is not None and math.isfinite(cov) and cov <= self.max_mc_cov
        converged = learning_converged and precision

        return {
            "delta": float(delta_k),
            "delta_fitted": float(delta_hat) if delta_hat is not None else None,
            "delta_slope": float(slope) if slope is not None else None,
            "margin_points": n_margin,
            "learning_converged": learning_converged,
            "mc_precision_met": precision,
            "converged": converged,
            "stop": converged,
            "expand_population": learning_converged and not precision,
            "stop_reason": "converged_asvm_mcs" if converged else "continue",
        }


"""Surrogate Pf integration and explicit stopping contracts; no true g calls."""
import math
import importlib
import time
from metamodels.contracts import CompatibilityError


def _mc_metrics(model, integration, moments=None):
    field = "mean" if "mean" in model.capabilities else "decision_function"
    if field == "mean" and (moments is not None or callable(getattr(model, "predict_moments", None))):
        mean, _ = moments if moments is not None else model.predict_moments(integration)
        failures = int((mean <= 0).sum())
    elif field == "decision_function" and callable(getattr(model, "predict_decision_function", None)):
        decision = model.predict_decision_function(integration)
        failures = int((decision <= 0).sum())
    else:
        failures = sum(model.predict(x).require(field) <= 0 for x in integration)
    n = len(integration)
    pf = failures / n
    se = math.sqrt(pf * (1 - pf) / n)
    return {"pf_surrogate": pf, "mc_se_conditional_on_model": se,
            "mc_cov": se / pf if failures > 0 else None}


class BudgetMCEvaluation:
    """Plug-in sign estimate; stop only at budget, with no convergence claim."""
    required_capabilities = frozenset()
    required_any_capabilities = frozenset({"mean", "decision_function"})

    def __init__(self, cfg, integration, audit):
        self.cfg = cfg
        self.integration = integration
        self.audit = audit
        if int(cfg["max_true_calls"]) < 2:
            raise ValueError("max_true_calls must be >= 2")

    def evaluate(self, model, acquisition, n_calls):
        start = time.perf_counter()
        metrics = _mc_metrics(model, self.integration)
        budget = n_calls >= self.cfg["max_true_calls"]
        return {**metrics, "converged": False, "stop": budget,
                "stop_reason": "budget_exhausted" if budget else "continue",
                "evaluation_seconds": time.perf_counter() - start}


class MCEvaluation(BudgetMCEvaluation):
    """U audit heuristic, explicitly restricted to U acquisition."""
    required_capabilities = frozenset({"mean", "epistemic_variance"})
    supported_acquisition_kinds = frozenset({"u"})

    def __init__(self, cfg, integration, audit):
        super().__init__(cfg, integration, audit)
        for name in ("max_mc_cov", "min_audit_u"):
            if not math.isfinite(cfg[name]) or cfg[name] <= 0:
                raise ValueError(f"{name} must be finite and positive")

    def evaluate(self, model, acquisition, n_calls):
        if getattr(acquisition, "kind", None) != "u":
            raise CompatibilityError("MCEvaluation audit threshold requires U acquisition")
        start = time.perf_counter()
        metrics = _mc_metrics(model, self.integration)
        audit_min = min(acquisition.score(x) for x in self.audit)
        cov = metrics["mc_cov"]
        precision = cov is not None and cov <= self.cfg["max_mc_cov"]
        converged = audit_min >= self.cfg["min_audit_u"] and precision
        budget = n_calls >= self.cfg["max_true_calls"]
        reason = "converged_audit_heuristic" if converged else ("budget_exhausted" if budget else "continue")
        return {**metrics, "audit_min_u": audit_min, "converged": converged,
                "stop": converged or budget, "stop_reason": reason,
                "evaluation_seconds": time.perf_counter() - start}


class PluginMCEvaluation(BudgetMCEvaluation):
    """Compute Pf and route method-specific convergence to stop.<name>:Stop.

    A plugin declares capabilities and implements evaluate(model, acquisition,
    population, metrics). It returns stop/converged/stop_reason and optionally
    expand_population. Resource budgets remain the evaluator's responsibility.
    """
    reuse_population_predictions = False

    def __init__(self, cfg, integration, audit):
        super().__init__(cfg, integration, audit)
        from metamodels.base import integer
        spec = cfg["stop"]
        module, name = spec["factory"].split(":")
        self.stop_plugin = getattr(importlib.import_module(module), name)(spec)
        if not callable(getattr(self.stop_plugin, "evaluate", None)):
            raise CompatibilityError("Stop plugin must implement evaluate()")
        self.required_capabilities = self.stop_plugin.required_capabilities
        self.supported_acquisition_kinds = self.stop_plugin.supported_acquisition_kinds
        self.requires_shared_population = getattr(self.stop_plugin, "requires_shared_population", False)
        self.requires_independent_population = getattr(self.stop_plugin, "requires_independent_population", False)
        self.population_increment = integer(cfg["population_increment"], "population_increment")
        self.max_population_size = integer(cfg["max_population_size"], "max_population_size")
        if len(self.integration) == 0 or len(self.integration) > self.max_population_size:
            raise ValueError("Require 0 < integration_size <= max_population_size")

    def evaluate(self, model, acquisition, n_calls):
        if acquisition.kind not in self.supported_acquisition_kinds:
            raise CompatibilityError("Stop plugin does not support this acquisition")
        start = time.perf_counter()
        predictions = None
        predictor = getattr(model, "predict_population", None)
        if self.reuse_population_predictions and callable(predictor) and (
                acquisition.kind == "c2" or
                callable(getattr(acquisition, "score_from_moments", None))):
            predictions = predictor(self.integration, conformal=acquisition.kind == "c2",
                                    variant=getattr(acquisition, "variant", None))
        moments = None
        if predictions is not None:
            moments = (predictions["mean"], predictions["variance"])
        elif getattr(self.stop_plugin, 'uses_prediction_moments', False):
            moments = model.predict_moments(self.integration)
        metrics = _mc_metrics(model, self.integration, moments)
        stop_metrics = (dict(metrics, _population_predictions=predictions)
                        if predictions is not None else metrics)
        decision = (self.stop_plugin.evaluate(model, acquisition, self.integration, stop_metrics,
                                              moments=moments) if moments is not None else
                    self.stop_plugin.evaluate(model, acquisition, self.integration, stop_metrics))
        decision.setdefault("expand_population", False)
        if not decision["converged"]:
            if n_calls >= self.cfg["max_true_calls"]:
                decision.update(stop=True, expand_population=False, stop_reason="budget_exhausted")
            elif decision["expand_population"] and len(self.integration) >= self.max_population_size:
                decision.update(stop=True, expand_population=False, stop_reason="mc_population_limit")
        return {**metrics, **decision, "population_size": len(self.integration),
                "stop_plugin": self.cfg["stop"]["factory"],
                "evaluation_seconds": time.perf_counter() - start}


class ALSPCEEvaluation(BudgetMCEvaluation):
    """Estimate Pf from conditional failure probabilities; budget-only stopping."""
    supported_acquisition_kinds = frozenset({"al_spce"})

    def __init__(self, cfg, integration, audit):
        super().__init__(cfg, integration, audit)
        spec = cfg["stop"]
        module, name = spec["factory"].split(":")
        self.stop_plugin = getattr(importlib.import_module(module), name)(spec)
        self.required_capabilities = self.stop_plugin.required_capabilities
        self.supported_acquisition_kinds = self.stop_plugin.supported_acquisition_kinds
        self.requires_shared_population = getattr(
            self.stop_plugin, "requires_shared_population", False)
        self.requires_independent_population = getattr(
            self.stop_plugin, "requires_independent_population", False)
        self.pf_history = []

    def evaluate(self, model, acquisition, n_calls):
        if acquisition.kind not in self.supported_acquisition_kinds:
            raise CompatibilityError("ALSPCEEvaluation requires AL-SPCE acquisition")
        start = time.perf_counter()
        point_probabilities = model.conditional_failure_probability_many(
            self.integration)
        coefficient_draws = model.conditional_failure_draws_many(self.integration)
        pf = float(point_probabilities.mean())
        integration_se = (
            float(point_probabilities.std(ddof=1) / math.sqrt(len(point_probabilities)))
            if len(point_probabilities) > 1 else None)
        pf_draws = coefficient_draws.mean(axis=0)
        epistemic_sd = (
            float(pf_draws.std(ddof=1)) if len(pf_draws) > 1 else None)
        self.pf_history.append(pf)
        smoothed = float(sum(self.pf_history[-3:]) / len(self.pf_history[-3:]))
        cov = integration_se / pf if integration_se is not None and pf > 0 else None
        metrics = {
            "pf_surrogate": pf,
            "pf_surrogate_smoothed_3": smoothed,
            "mc_se_conditional_on_model": integration_se,
            "mc_cov": cov,
            "pf_epistemic_sd": epistemic_sd,
        }
        decision = self.stop_plugin.evaluate(
            model, acquisition, self.integration, metrics)
        budget = n_calls >= self.cfg["max_true_calls"]
        decision.update(
            converged=False,
            stop=bool(budget),
            stop_reason="budget_exhausted" if budget else "continue",
        )
        return {
            **metrics,
            **decision,
            "stop_plugin": self.cfg["stop"]["factory"],
            "evaluation_seconds": time.perf_counter() - start,
        }

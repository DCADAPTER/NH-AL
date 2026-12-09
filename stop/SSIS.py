"""P33 hierarchical stopping criteria for intermediate and final SS levels."""
import numpy as np
from adaptive_ssis import ErrorPortfolio


class Stop:
    def __init__(self, cfg):
        self.intermediate_tolerance = float(cfg.get('intermediate_tolerance', .05))
        self.strict_error = float(cfg.get('strict_error', .001))
        self.stable_change = float(cfg.get('stable_change', .005))
        self.stable_error = float(cfg.get('stable_error', .1))
        self.confidence = float(cfg.get('confidence', .95))
        self.budget_only = cfg.get('budget_only', False)
        self.prediction_errors = []
        self.probabilities = []
        if min(self.intermediate_tolerance, self.strict_error,
               self.stable_change, self.stable_error) <= 0:
            raise ValueError('SSIS tolerances must be positive')

    def record_prediction(self, predicted, observed):
        self.prediction_errors.append(abs(predicted-observed)/max(abs(observed), 1e-12))

    def evaluate(self, threshold, mean, variance):
        fraction = float(np.mean(mean <= (threshold if threshold > 0 else 0.)))
        self.probabilities.append(fraction)
        if threshold > 0:
            done = len(self.prediction_errors) >= 3 and all(
                error < self.intermediate_tolerance for error in self.prediction_errors[-3:])
            return {'stop': done, 'reason': 'intermediate_accuracy' if done else 'continue',
                    'maximum_error': None, 'fraction': fraction}
        error = ErrorPortfolio.error(mean, variance, 0., self.confidence)
        stable = len(self.probabilities) >= 4 and all(
            abs(a-b)/max(abs(b), 1e-12) < self.stable_change
            for a, b in zip(self.probabilities[-3:], self.probabilities[-4:-1]))
        done = not self.budget_only and (error <= self.strict_error or
                                         (stable and error <= self.stable_error))
        reason = ('strict_error' if error <= self.strict_error else 'stable_error') if done else 'continue'
        return {'stop': done, 'reason': reason, 'maximum_error': error,
                'fraction': fraction}

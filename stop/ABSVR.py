"""P32 Eq. (34) numerical-experiment stop; optional combined Eq. (35)."""
import numpy as np
from metamodels.base import positive


class Stop:
    uses_prediction_moments = True
    required_capabilities = frozenset({'mean', 'epistemic_variance'})
    supported_acquisition_kinds = frozenset({'absvr_erf'})
    def __init__(self, cfg):
        self.population_mode = cfg.get('population_mode', 'shared')
        if self.population_mode not in ('shared', 'holdout'):
            raise ValueError('ABSVR population_mode must be shared or holdout')
        self.requires_shared_population = self.population_mode == 'shared'
        self.requires_independent_population = self.population_mode == 'holdout'
        self.criterion = cfg.get('criterion', 'ci')
        if self.criterion not in ('ci', 'combined'):
            raise ValueError('ABSVR criterion must be ci or combined')
        self.epsilon1 = positive(cfg.get('epsilon1', .001), 'epsilon1')
        self.epsilon2 = positive(cfg.get('epsilon2', .05), 'epsilon2')
        self.ci_multiplier = positive(cfg.get('ci_multiplier', 1.96), 'ci_multiplier')
        self.budget_only = cfg.get('budget_only', False)

    def evaluate(self, model, acquisition, population, metrics, moments=None):
        if not len(population):
            raise ValueError('ABSVR requires a nonempty population')
        mean, variance = moments if moments is not None else model.predict_moments(population)
        delta = self.ci_multiplier*np.sqrt(variance)
        # Ordering reverses: larger g gives the lower failure probability.
        lower = float(np.mean(mean+delta <= 0))
        upper = float(np.mean(mean-delta <= 0))
        pf = metrics['pf_surrogate']
        width = (upper-lower)/pf if pf > 0 else None
        maximum = (float(np.max(acquisition.score_many(population)))
                   if self.criterion == 'combined' else None)
        converged = bool(width is not None and width < self.epsilon2 and
                         (self.criterion == 'ci' or maximum < self.epsilon1))
        converged = converged and not self.budget_only
        return {'population_mode': self.population_mode,
                'pf_lower': lower, 'pf_upper': upper, 'pf_relative_width': width,
                'population_max_erf': maximum, 'criterion': self.criterion,
                'learning_converged': converged, 'converged': converged,
                'stop': converged, 'expand_population': False,
                'stop_reason': 'converged_absvr_'+self.criterion if converged else 'continue'}

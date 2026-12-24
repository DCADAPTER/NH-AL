"""Candidate selection for the low-dimensional ABSVR-SSIS adaptation."""
import numpy as np
from scipy.special import ndtr

from metamodels import create_metamodel


def fneif(mean, sigma, threshold=0.):
    """Folded-normal expected improvement, Shi et al. (2020), Eq. reproduced in Wang et al. (2024)."""
    delta = np.asarray(mean)-threshold
    sigma = np.asarray(sigma)
    magnitude = np.abs(delta)
    z = magnitude/sigma
    folded_mean = sigma*np.sqrt(2/np.pi)*np.exp(-.5*z*z) + magnitude*(1-2*ndtr(-z))
    folded_sd = np.where(z > 8, sigma,
                         np.sqrt(np.maximum(magnitude*magnitude+sigma*sigma-folded_mean**2, 0)))
    width = 2*folded_sd
    hi = (width-delta)/sigma
    lo = (-width-delta)/sigma
    mid_hi = (folded_mean-delta)/sigma
    mid_lo = (-folded_mean-delta)/sigma
    plus = (folded_mean+delta)/sigma
    width_plus = (width+delta)/sigma
    phi = lambda x: np.exp(-.5*x*x)/np.sqrt(2*np.pi)
    common = (width*(ndtr(hi)-ndtr(lo))
              + sigma*(phi(plus)+phi(mid_hi))
              + delta*(ndtr(plus)-ndtr(mid_hi)))
    return np.where(width >= folded_mean,
                    common + folded_mean*(ndtr(mid_hi)-ndtr(mid_lo)
                                          -ndtr(hi)+ndtr(lo)-1),
                    width*(ndtr(hi)-ndtr(lo))-folded_mean
                    + sigma*(phi(hi)+phi(width_plus))
                    + delta*(ndtr(width_plus)-ndtr(hi)))


def entropy_h(mean, sigma, threshold=0.):
    """H: absolute Gaussian entropy integral over threshold +/- 2 sigma."""
    sigma = np.asarray(sigma)
    upper = (threshold+2*sigma-np.asarray(mean))/sigma
    lower = (threshold-2*sigma-np.asarray(mean))/sigma
    phi = lambda x: np.exp(-.5*x*x)/np.sqrt(2*np.pi)
    mass = ndtr(upper)-ndtr(lower)
    return np.abs((np.log(np.sqrt(2*np.pi)*sigma)+.5)*mass
                  -.5*(upper*phi(upper)-lower*phi(lower)))


class ErrorPortfolio:
    """Compare pseudo-refits using P33's maximum-error reward (Eqs. 25-28).

    P33 cites Shi et al. for FNEIF and Lv et al. for H, without printing them.
    """

    names = ('U', 'FNEIF', 'H')

    def __init__(self, cfg):
        self.alpha = float(cfg.get('reward_memory', .5))
        self.max_points = int(cfg.get('reward_sample_size', 2000))
        if not 0 < self.alpha < 1 or self.max_points < 1:
            raise ValueError('Invalid SSIS portfolio parameters')
        self.rewards = np.zeros(3)

    @staticmethod
    def error(mean, variance, threshold=0., confidence=.95):
        if not 0 < confidence < 1:
            raise ValueError('confidence must be in (0,1)')
        failure = mean <= threshold
        p = ndtr(-np.abs(mean-threshold)/np.sqrt(variance))
        bound = lambda values: values.sum()+np.sqrt((values*(1-values)).sum()/(1-confidence))
        false_failure, false_safe = bound(p[failure]), bound(p[~failure])
        n = int(failure.sum())
        return float(max(n/max(n-false_failure, 1e-12)-1,
                         1-n/(n+false_safe))) if n else float('inf')

    def select(self, model, X, Y, candidates, mean, variance, threshold, rng):
        sigma = np.sqrt(variance)
        scores = [-(np.abs(mean-threshold)/sigma),
                  fneif(mean, sigma, threshold), entropy_h(mean, sigma, threshold)]
        used = {tuple(row) for row in X}
        choices = []
        for score in scores:
            if len(score):
                best = int(np.argmax(score))
                if np.count_nonzero(score == score[best]) == 1 and tuple(candidates[best]) not in used:
                    choices.append(best)
                    continue
            # Preserve the original ordering when the best score ties or is already used.
            order = np.argsort(score)[::-1]
            choices.append(next((int(i) for i in order if tuple(candidates[i]) not in used), None))
        if all(i is None for i in choices):
            raise RuntimeError('No unused SSIS candidate')
        subset = rng.choice(len(candidates), min(len(candidates), self.max_points), replace=False)
        errors = []
        failed = []
        replay = model.training_log['replay_parameters']
        for i in choices:
            if i is None:
                errors.append(float('inf'))
                continue
            pseudo = create_metamodel(dict(model.cfg, **replay))
            try:
                pseudo.fit(np.vstack([X, candidates[i]]), np.r_[Y, mean[i]])
            except RuntimeError as exc:
                if str(exc) != 'Bayesian epsilon-SVR MAP failed KKT validation':
                    raise
                errors.append(None)
                failed.append(self.names[len(errors)-1])
                continue
            pm, pv = pseudo.predict_moments(candidates[subset])
            errors.append(self.error(pm, pv, threshold))
        valid = np.asarray([error is not None and choices[j] is not None
                            for j, error in enumerate(errors)])
        if valid.any():
            finite = np.asarray([error if error is not None else np.inf
                                 for error in errors])
            scale = (max(float(np.max(finite[np.isfinite(finite)])), 1e-12)
                     if np.isfinite(finite).any() else 1.)
            instant = -np.where(np.isfinite(finite), finite/scale, 1e6)
            self.rewards = self.alpha*self.rewards+instant
            chosen = int(np.argmax(np.where(valid, self.rewards, -np.inf)))
        else:
            # No pseudo-refit gives a trustworthy reward; use the boundary rule.
            chosen = 0 if choices[0] is not None else next(i for i, choice in enumerate(choices)
                                                           if choice is not None)
        return choices[chosen], {'learning_function': self.names[chosen],
                                 'pseudo_errors': [e if e is not None and np.isfinite(e) else None
                                                   for e in errors], 'pseudo_fit_failures': failed,
                                 'reward_fallback': not valid.any(),
                                 'rewards': self.rewards.tolist()}


class SSISLearningFunction:
    """Continuous score of the portfolio's chosen rule for optional NH refinement."""

    def __init__(self, model, name, threshold):
        self.model, self.name, self.threshold = model, name, threshold

    def _energies(self, points):
        mean, variance = self.model.predict_moments(points)
        sigma = np.sqrt(variance)
        if self.name == 'U':
            return np.abs(mean-self.threshold)/sigma
        elif self.name == 'FNEIF':
            return -fneif(mean, sigma, self.threshold)
        return -entropy_h(mean, sigma, self.threshold)

    def energy(self, x):
        return float(self._energies(np.asarray(x, dtype=float)[None, :])[0])

    def energy_gradient(self, x):
        x = np.asarray(x, dtype=float)
        step = 1e-4
        shifts = np.eye(len(x))*step
        if getattr(self.model, 'cfg', {}).get('kernel_device') == 'cuda':
            energies = self._energies(np.concatenate((x+shifts, x-shifts)))
            return ((energies[:len(x)]-energies[len(x):])/(2*step)).tolist()
        return [(self.energy(x+s)-self.energy(x-s))/(2*step) for s in shifts]

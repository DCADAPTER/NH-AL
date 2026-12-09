"""Subset exploration and independent KDE importance sampling in standard-normal space."""
import numpy as np
from scipy.special import logsumexp
from scipy.stats import gaussian_kde


class SSISSampler:
    def __init__(self, cfg):
        self.cfg = cfg

    def conditional(self, model, seeds, threshold, size, rng):
        return conditional_samples(model, seeds, threshold, size, rng,
                                   self.cfg.get('proposal_scale', .8))

    def importance(self, model, failures, rng):
        return importance_estimate(model, failures, int(self.cfg['is_size']), rng,
                                   int(self.cfg.get('kde_centers', 512)),
                                   float(self.cfg.get('normal_fraction', .05)))


def conditional_samples(model, seeds, threshold, size, rng, proposal_scale=.8):
    """Parallel random-walk Metropolis chains targeting N(0,I) restricted by ghat<=b."""
    states = np.asarray(seeds, dtype=float).copy()
    if not len(states):
        raise ValueError('Conditional sampling requires seeds')
    if np.any(model.predict_moments(states)[0] > threshold):
        raise ValueError('All MCMC seeds must meet the current threshold')
    output = np.empty((size, states.shape[1]))
    logf = -.5*np.sum(states*states, axis=1)
    for start in range(0, size, len(states)):
        proposals = states+rng.normal(scale=proposal_scale, size=states.shape)
        candidate_logf = -.5*np.sum(proposals*proposals, axis=1)
        accept = (np.log(rng.random(len(states))) < candidate_logf-logf)
        if accept.any():
            eligible = np.flatnonzero(accept)
            accept[eligible] = model.predict_moments(proposals[eligible])[0] <= threshold
        states[accept], logf[accept] = proposals[accept], candidate_logf[accept]
        output[start:start+len(states)] = states[:min(len(states), size-start)]
    return output


def importance_estimate(model, failures, size, rng, max_centers=512, normal_fraction=.05):
    """KDE with a normal defensive component to retain support everywhere."""
    if not 0 < normal_fraction < 1 or size < 1 or len(failures) < 3:
        raise ValueError('Invalid importance-sampling inputs')
    d = failures.shape[1]
    if len(failures) <= d:
        raise ValueError(f'Importance sampling KDE requires more samples than dimensions (got {len(failures)} <= {d})')
    centers = failures[rng.choice(len(failures), min(len(failures), max_centers), replace=False)]
    if len(centers) <= d:
        centers = failures
    kde = gaussian_kde(centers.T)
    is_normal = rng.random(size) < normal_fraction
    samples = kde.resample(size, seed=rng).T
    samples[is_normal] = rng.normal(size=(is_normal.sum(), failures.shape[1]))
    log_normal = -.5*np.sum(samples*samples, axis=1)-.5*failures.shape[1]*np.log(2*np.pi)
    log_kde = np.empty(size)
    for start in range(0, size, 2048):
        log_kde[start:start+2048] = kde.logpdf(samples[start:start+2048].T)
    log_proposal = logsumexp(np.vstack([np.log(normal_fraction)+log_normal,
                                        np.log1p(-normal_fraction)+log_kde]), axis=0)
    mean = model.predict_moments(samples)[0]
    weights = np.exp(log_normal-log_proposal)*(mean <= 0)
    return {'pf': float(weights.mean()), 'standard_error': float(weights.std(ddof=1)/np.sqrt(size))
            if size > 1 else 0., 'is_size': size, 'is_failures': int(np.count_nonzero(mean <= 0)),
            'effective_sample_size': float(weights.sum()**2/max(np.sum(weights*weights), 1e-300))}

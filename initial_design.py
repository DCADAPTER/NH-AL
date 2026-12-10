"""Reproducible initial designs and explicit saved-coordinate replay."""
import hashlib
import json
import random
from pathlib import Path
import numpy as np
from scipy.special import ndtr, ndtri
from scipy.spatial.distance import pdist
from scipy.stats import qmc
from metamodels.base import integer


def stratified_sample_indices(labels, sample_size, minimum_class_fraction, seed):
    """Sample two classes while preserving their population ratio within bounds."""
    values = np.asarray(labels)
    if values.ndim != 1 or len(values) < sample_size:
        raise ValueError('Population labels must match the candidate population')
    classes, counts = np.unique(values, return_counts=True)
    if len(classes) != 2:
        raise ValueError('Minimum class fraction requires exactly two labels')
    if not 0 < minimum_class_fraction <= 0.5:
        raise ValueError('minimum_class_fraction must be in (0, 0.5]')
    minimum_count = int(np.ceil(sample_size * minimum_class_fraction))
    if np.any(counts < minimum_count):
        raise ValueError(
            'Candidate population does not contain enough samples of each '
            f'class to satisfy minimum_class_fraction={minimum_class_fraction}'
        )

    majority = int(np.argmax(counts))
    minority = 1 - majority
    natural_majority = sample_size * counts[majority] / len(values)
    majority_count = int(np.floor(natural_majority + 0.5))
    majority_count = min(max(majority_count, minimum_count),
                         sample_size - minimum_count)
    rng = random.Random(seed)
    selected = rng.sample(
        np.flatnonzero(values == classes[majority]).tolist(), majority_count)
    selected.extend(rng.sample(
        np.flatnonzero(values == classes[minority]).tolist(),
        sample_size - majority_count))
    rng.shuffle(selected)
    return selected


def initial_design(cfg, problem, seed, population, population_labels=None):
    n = integer(cfg['size'], 'initial_design.size', 2)
    design_seed = integer(cfg.get('seed', seed+11), 'initial_design.seed', 0)
    minimum_class_fraction = cfg.get('minimum_class_fraction')
    if minimum_class_fraction is not None:
        minimum_class_fraction = float(minimum_class_fraction)
        if not 0 < minimum_class_fraction <= 0.5:
            raise ValueError('minimum_class_fraction must be in (0, 0.5]')
    if minimum_class_fraction is not None and cfg.get('method') != 'random_from_mc_population':
        raise ValueError(
            'minimum_class_fraction requires method=random_from_mc_population'
        )
    if cfg.get('input_file'):
        path = Path(cfg['input_file'])
        if path.suffix == '.npz':
            with np.load(path, allow_pickle=False) as archive:
                if str(design_seed) not in archive:
                    raise ValueError(f'No design for seed {design_seed} in {path}')
                raw = {'X': archive[str(design_seed)]}
        else:
            raw = json.loads(path.read_text(encoding='utf-8-sig'))
        points = np.asarray(raw['X'], dtype=float)
        metadata = {'method': 'saved_coordinates', 'input_file': str(cfg['input_file'])}
        if path.suffix == '.npz':
            metadata['seed'] = design_seed
        if minimum_class_fraction is not None:
            if 'Y' not in raw:
                raise ValueError(
                    'Saved initial design must include Y to verify minimum_class_fraction'
                )
            labels = np.where(np.asarray(raw['Y'], dtype=float) <= 0.0, -1, 1)
            if len(labels) != n or len(points) != n:
                raise ValueError(
                    'Saved initial design must contain configured size X and Y'
                )
            classes, counts = np.unique(labels, return_counts=True)
            minimum_count = int(np.ceil(n * float(minimum_class_fraction)))
            if len(classes) != 2 or np.any(counts < minimum_count):
                raise ValueError(
                    'Saved initial design does not satisfy minimum_class_fraction'
                )
            metadata.update(
                minimum_class_fraction=float(minimum_class_fraction),
                class_counts={
                    str(label): int(count)
                    for label, count in zip(classes, counts)
                },
            )
    else:
        method = cfg.get('method', 'normal_rejection_in_search_domain')
        metadata = {'method': method, 'seed': design_seed}
        if method == 'maximin_lhs':
            bound = float(getattr(problem, 'bound', float('inf')))
            if not np.isfinite(bound) or bound <= 0:
                raise ValueError('maximin_lhs requires a finite positive problem bound')
            restarts = integer(cfg.get('restarts', 8), 'initial_design.restarts')
            iterations = integer(cfg.get('iterations', 100), 'initial_design.iterations', 0)
            rng = np.random.default_rng(design_seed)
            best, best_distance = None, -1.0
            for restart in range(restarts):
                unit = qmc.LatinHypercube(
                    d=problem.d, scramble=True, seed=design_seed+restart
                ).random(n)
                distance = float(pdist(unit).min())
                for _ in range(iterations):
                    a, b = rng.choice(n, 2, replace=False)
                    axis = rng.integers(problem.d)
                    unit[a, axis], unit[b, axis] = unit[b, axis], unit[a, axis]
                    proposed = float(pdist(unit).min())
                    if proposed >= distance:
                        distance = proposed
                    else:
                        unit[a, axis], unit[b, axis] = unit[b, axis], unit[a, axis]
                if distance > best_distance:
                    best, best_distance = unit.copy(), distance
            points = -bound + 2.0 * bound * best
            metadata.update(
                criterion='maximin_euclidean_in_physical_domain',
                domain_bounds=[-bound, bound],
                optimizer='multistart_coordinate_exchange',
                restarts=restarts,
                iterations=iterations,
                min_distance=best_distance * 2.0 * bound,
            )
        elif method == 'optimal_lhd':
            if problem.input_distribution not in (
                    'standard_normal_independent',
                    'truncated_standard_normal_independent'):
                raise ValueError('optimal_lhd currently requires independent normal inputs')
            restarts = integer(cfg.get('restarts', 8), 'initial_design.restarts')
            iterations = integer(cfg.get('iterations', 2000), 'initial_design.iterations', 0)
            rng = np.random.default_rng(design_seed)
            best, best_distance = None, -1.
            # Centered LHD, coordinate-exchange maximin search in probability space.
            # A finite search gives a locally optimized design, not a global optimum certificate.
            for restart in range(restarts):
                u = qmc.LatinHypercube(d=problem.d, scramble=False, seed=design_seed+restart).random(n)
                distance = float(pdist(u).min())
                for _ in range(iterations):
                    a, b = rng.choice(n, 2, replace=False)
                    j = rng.integers(problem.d)
                    u[a,j], u[b,j] = u[b,j], u[a,j]
                    proposed = float(pdist(u).min())
                    if proposed >= distance:
                        distance = proposed
                    else:
                        u[a,j], u[b,j] = u[b,j], u[a,j]
                if distance > best_distance:
                    best, best_distance = u.copy(), distance
            truncation = getattr(problem, 'truncation_sigma', None)
            if truncation is None:
                probabilities = best
                transform = 'inverse_standard_normal_cdf'
            else:
                lower, upper = ndtr(-truncation), ndtr(truncation)
                probabilities = lower + best * (upper-lower)
                transform = 'inverse_truncated_standard_normal_cdf'
            points = ndtri(probabilities)
            metadata.update(criterion='maximin_in_unit_probability_space',
                            optimizer='multistart_coordinate_exchange', restarts=restarts,
                            iterations=iterations, min_distance=best_distance,
                            unit_points=best.tolist(), transform=transform)
        elif method == 'uniform_box_random':
            sigma_bound = float(cfg.get('sigma_bound', 3.0))
            if not np.isfinite(sigma_bound) or sigma_bound <= 0:
                raise ValueError('sigma_bound must be finite and positive')
            points = np.random.default_rng(design_seed).uniform(
                -sigma_bound, sigma_bound, size=(n, problem.d))
            metadata.update(sigma_bound=sigma_bound)
        elif method in ('three_sigma_lhs', 'uniform_box_lhd'):
            sigma_bound = float(cfg.get('sigma_bound', 3.5))
            u = qmc.LatinHypercube(d=problem.d, scramble=True, seed=design_seed).random(n)
            points = -sigma_bound + 2.0 * sigma_bound * u
            metadata.update(sigma_bound=sigma_bound, method=method)
        elif method == 'random_from_mc_population':
            if minimum_class_fraction is not None:
                if population_labels is None:
                    raise ValueError(
                        'population_labels are required when minimum_class_fraction is set'
                    )
                if len(population_labels) != len(population):
                    raise ValueError(
                        'population_labels must match the candidate population'
                    )
                indices = stratified_sample_indices(
                    population_labels, n, float(minimum_class_fraction), design_seed)
                selected_labels, selected_counts = np.unique(
                    np.asarray(population_labels)[indices], return_counts=True)
                metadata.update(
                    minimum_class_fraction=float(minimum_class_fraction),
                    class_counts={
                        str(label): int(count)
                        for label, count in zip(selected_labels, selected_counts)
                    },
                )
            else:
                indices = random.Random(design_seed).sample(range(len(population)), n)
            points = np.asarray(population)[indices]
        elif method == 'normal_rejection_in_search_domain':
            points = np.asarray(problem.sample(random.Random(design_seed), n, search=True))
        else:
            raise ValueError('Unsupported initial_design.method')
    if points.shape != (n, problem.d) or not np.isfinite(points).all():
        raise ValueError('Initial coordinates must be finite and match configured size and dimension')
    if len(np.unique(points, axis=0)) != n or not all(problem.admissible(x) for x in points):
        raise ValueError('Initial coordinates must be distinct and admissible')
    metadata['coordinates_sha256'] = hashlib.sha256(
        np.ascontiguousarray(points, dtype='<f8').tobytes()).hexdigest()
    return points.tolist(), metadata

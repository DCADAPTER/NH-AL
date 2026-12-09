"""Method-specific stopping plugins, loaded by evaluation.py."""


def unobserved_population(model, population, metrics, independent=False):
    """Keep cached predictions aligned with the population after exclusion."""
    observed = {tuple(x) for x in getattr(model, "X", ())}
    predictions = metrics.get("_population_predictions")
    if predictions is None:
        points = (population if independent else
                  [x for x in population if tuple(x) not in observed])
        return points, None
    if independent:
        return list(population), predictions
    indices = [i for i, x in enumerate(population) if tuple(x) not in observed]
    points = [population[i] for i in indices]
    predictions = {key: values[indices] for key, values in predictions.items()}
    return points, predictions

"""Problem and true-model module. All true evaluations are logged here."""
import json
import math
import random
import time
from pathlib import Path

class Problem:
    input_distribution = "standard_normal_independent"
    def __init__(self, cfg):
        self.kind = cfg["type"]
        self.d = int(cfg.get("dimension", 2))
        self.beta = float(cfg.get("beta", 2.5))
        self.k = float(cfg.get("k", 6.0))
        self.threshold = float(cfg.get("threshold", 10.0))
        self.stochastic_response = self.kind == "stochastic_linear_uniform"
        self.latent_half_width = float(cfg.get("latent_half_width", 0.5))
        self.response_rng = random.Random(int(cfg.get("response_seed", 0)))
        bound = cfg.get("search_bound", 5.0)
        self.search_bound = math.inf if bound is None else float(bound)
        truncation = cfg.get("truncation_sigma")
        self.truncation_sigma = None if truncation is None else float(truncation)
        if self.d < 1 or self.search_bound <= 0:
            raise ValueError("dimension and search_bound must be positive")
        if self.truncation_sigma is not None and (
                not math.isfinite(self.truncation_sigma) or self.truncation_sigma <= 0):
            raise ValueError("truncation_sigma must be finite and positive")
        self.bound = min(self.search_bound, self.truncation_sigma or math.inf)
        if self.truncation_sigma is not None:
            self.input_distribution = "truncated_standard_normal_independent"
        if self.kind not in ("linear_normal", "four_branch", "rastrigin",
                             "stochastic_linear_uniform", "rp63"):
            raise ValueError("Unknown problem: " + self.kind)
        if self.kind == "four_branch" and self.d != 2:
            raise ValueError(f"{self.kind} requires dimension=2")
        if self.kind == "rp63" and self.d < 2:
            raise ValueError(f"{self.kind} requires dimension>=2")
        if self.stochastic_response and (
                not math.isfinite(self.latent_half_width) or self.latent_half_width <= 0):
            raise ValueError("latent_half_width must be finite and positive")
        self.target = (
            f"P(g(X)<=0 | |X_i|<={self.truncation_sigma}), independent X_i~N(0,1)"
            if self.truncation_sigma is not None else
            "P(g(X)<=0), X~N(0,I); search bound does not truncate integration"
        )

    def sample(self, rng, n, search=False):
        result = []
        attempts = 0
        while len(result) < n:
            x = [rng.gauss(0, 1) for _ in range(self.d)]
            attempts += 1
            inside_truncation = (
                self.truncation_sigma is None
                or all(abs(v) <= self.truncation_sigma for v in x)
            )
            if inside_truncation and (not search or self.admissible(x)):
                result.append(x)
            if attempts > max(100000, 10000*n):
                raise RuntimeError("Search-domain rejection sampling exhausted")
        return result

    def admissible(self, x):
        return len(x) == self.d and all(math.isfinite(v) and abs(v) <= self.bound for v in x)

    def advance_response_state(self):
        if self.stochastic_response:
            self.response_rng.uniform(
                -self.latent_half_width, self.latent_half_width)

    def g(self, x):
        if self.kind == "linear_normal":
            return self.beta - sum(x) / math.sqrt(self.d)
        if self.kind == "stochastic_linear_uniform":
            latent = self.response_rng.uniform(
                -self.latent_half_width, self.latent_half_width)
            return self.beta - sum(x) / math.sqrt(self.d) + latent
        if self.kind == "rastrigin":
            return self.threshold - sum(v*v - 5*math.cos(2*math.pi*v) for v in x)
        if self.kind == "rp63":
            return 0.1 * sum(v * v for v in x[1:]) - x[0] - 4.5
        a, b = x
        return min(3 + .1*(a-b)**2 - (a+b)/math.sqrt(2),
                   3 + .1*(a-b)**2 + (a+b)/math.sqrt(2),
                   (a-b) + self.k/math.sqrt(2), (b-a) + self.k/math.sqrt(2))

    def exact_pf(self):
        if self.kind == "linear_normal":
            return .5*math.erfc(self.beta/math.sqrt(2))
        if self.kind == "stochastic_linear_uniform":
            half_width = self.latent_half_width
            lower, upper = -self.beta-half_width, -self.beta+half_width
            def normal_cdf(value):
                return .5 * math.erfc(-value / math.sqrt(2))
            def normal_pdf(value):
                return math.exp(-.5*value*value) / math.sqrt(2*math.pi)
            def antiderivative(value):
                return value*normal_cdf(value) + normal_pdf(value)
            return (antiderivative(upper)-antiderivative(lower))/(2*half_width)
        return None

class ArrayNormalProblem(Problem):
    """Generate large MC arrays in blocks, preserving Problem.sample's exact RNG stream."""

    def admissible_many(self, points):
        import numpy as np
        if points.ndim != 2 or points.shape[1] != self.d:
            return np.zeros(len(points), dtype=bool)
        if math.isinf(self.bound):
            return np.isfinite(points).all(axis=1)
        return ((points >= -self.bound) & (points <= self.bound)).all(axis=1)

    def sample(self, rng, n, search=False):
        import numpy as np
        points = np.empty((n, self.d))
        for start in range(0, n, 4096):
            block = points[start:start+4096]
            block[:] = super().sample(rng, len(block), search)
        return points


class NormalLHSProblem(Problem):
    """Same true g, with untruncated normal LHS populations (P32, Section 3.1.2)."""

    def __init__(self, cfg):
        super().__init__(cfg)
        if self.truncation_sigma is not None or math.isfinite(self.search_bound):
            raise ValueError('NormalLHSProblem requires untruncated inputs and search_bound=null')

    def sample(self, rng, n, search=False):
        from scipy.special import ndtri
        from scipy.stats import qmc
        return ndtri(qmc.LatinHypercube(d=self.d, seed=rng.randrange(2**32)).random(n)).tolist()


class Evaluator:
    def __init__(self, problem, output, replay=()):
        self.problem = problem
        self.output = Path(output)
        self.cache = {}
        self.n_calls = 0
        self.total_seconds = 0.0
        self.replay = replay

    def evaluate(self, x, iteration, role):
        key = tuple(x)
        if key in self.cache:
            return self.cache[key]
        if self.n_calls < len(self.replay):
            saved = self.replay[self.n_calls]
            if (saved['x'] != list(x) or saved['iteration'] != iteration or saved['role'] != role):
                raise ValueError('Resume replay diverged; keep the original code, config and environment')
            advance_response_state = getattr(
                self.problem, "advance_response_state", None)
            if callable(advance_response_state):
                advance_response_state()
            with self.output.open('a', encoding='utf-8') as f:
                f.write(json.dumps(saved, allow_nan=False)+'\n')
            self.n_calls += 1
            self.total_seconds += saved['seconds']
            self.cache[key] = saved['y']
            return saved['y']
        start = time.perf_counter()
        record = {"iteration": iteration, "role": role, "x": list(x)}
        try:
            y = float(self.problem.g(x))
            if not math.isfinite(y):
                raise ValueError("Non-finite true-model output")
            record.update(y=y, status="ok")
        except Exception as exc:
            record.update(y=None, status="failed", error=repr(exc))
            raise
        finally:
            elapsed = time.perf_counter()-start
            self.n_calls += 1
            self.total_seconds += elapsed
            record.update(seconds=elapsed, cumulative_calls=self.n_calls)
            with self.output.open("a", encoding="utf-8") as f:
                f.write(json.dumps(record, allow_nan=False)+"\n")
        self.cache[key] = y
        return y

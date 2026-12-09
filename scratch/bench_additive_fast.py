import time
import numpy as np
from g import Problem
from metamodels.bayesian_svr import BayesianSVR

prob = Problem({'type': 'rastrigin', 'dimension': 100, 'threshold': 150, 'search_bound': None})
rng = np.random.default_rng(2026)
X_train = rng.normal(size=(500, 100))
Y_train = np.array([prob.g(x) for x in X_train])
X_test = rng.normal(size=(2000, 100))
Y_test = np.array([prob.g(x) for x in X_test])
true_pf = (Y_test <= 0).mean()

# Benchmark in-place buffer additive kernel vs naive
def additive_naive(x, z, theta):
    n, d = x.shape
    out = np.zeros((n, len(z)), dtype=float)
    for j in range(d):
        diff = x[:, j:j+1] - z[:, j:j+1].T
        out += np.exp(-theta[j] * (diff * diff))
    out /= d
    return out

def additive_inplace(x, z, theta):
    n, d = x.shape
    m = len(z)
    out = np.zeros((n, m), dtype=float)
    buf = np.empty((n, m), dtype=float)
    for j in range(d):
        np.subtract(x[:, j:j+1], z[:, j:j+1].T, out=buf)
        np.square(buf, out=buf)
        buf *= -theta[j]
        np.exp(buf, out=buf)
        out += buf
    out /= d
    return out

# Check if smaller inner chunk (L2 cache friendly: 256 x 500 = 1MB!) is much faster!
def additive_cached(x, z, theta, block=256):
    n, d = x.shape
    m = len(z)
    out = np.zeros((n, m), dtype=float)
    for s in range(0, n, block):
        e = min(s + block, n)
        sub_out = out[s:e]
        buf = np.empty((e - s, m), dtype=float)
        xs = x[s:e]
        for j in range(d):
            np.subtract(xs[:, j:j+1], z[:, j:j+1].T, out=buf)
            np.square(buf, out=buf)
            buf *= -theta[j]
            np.exp(buf, out=buf)
            sub_out += buf
    out /= d
    return out

th = np.full(100, 15.0)
for fn_name, fn in [("naive(2000x500)", additive_naive), ("inplace(2000x500)", additive_inplace), ("cached256(2000x500)", additive_cached)]:
    t0 = time.perf_counter()
    K = fn(X_test, X_train, th)
    print(f"{fn_name}: {(time.perf_counter()-t0)*1000:.1f} ms")

# Verify exact match
assert np.allclose(additive_naive(X_test[:50], X_train[:50], th), additive_cached(X_test[:50], X_train[:50], th))

# Test BayesianSVR with monkey-patched additive kernel on 100D Rastrigin
print("\n=== BayesianSVR (epsilon_squared) with Additive RBF on 100D Rastrigin (N=500) ===")
orig_k = BayesianSVR._kernel
BayesianSVR._kernel = lambda self, x, z, theta: additive_cached(x, z, theta)
try:
    for th_val in [2.0, 5.0, 10.0, 15.0, 20.0]:
        for lam_val in [10.0, 100.0, 1000.0]:
            t0 = time.perf_counter()
            m = BayesianSVR({
                'loss': 'epsilon_squared', 'theta': th_val, 'lambda': lam_val, 'epsilon': 0.01,
                'optimize': False, 'jitter': 1e-10, 'batch_size': 2000,
            })
            m.fit(X_train, Y_train)
            ft = time.perf_counter() - t0
            mu, var = m.predict_moments(X_test)
            r2 = 1.0 - np.mean((Y_test - mu)**2) / np.var(Y_test)
            pf = (mu <= 0).mean()
            ev = m.training_log['negative_log_evidence']
            print(f"  th={th_val:4.1f} lam={lam_val:6.1f} | ev={ev:8.1f} | R2={r2:+.4f} | Pf={pf:.4f} (true {true_pf:.4f}) | SVs={m.training_log['support_vectors']:3d} | fit={ft*1000:5.1f}ms")
finally:
    BayesianSVR._kernel = orig_k

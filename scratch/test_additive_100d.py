import time
import numpy as np
from scipy.linalg import cho_factor, cho_solve, solve_triangular
from g import Problem

# Benchmark Additive RBF kernel on 100D Rastrigin (threshold=150)!
prob = Problem({'type': 'rastrigin', 'dimension': 100, 'threshold': 150, 'search_bound': None})
rng = np.random.default_rng(2026)

X_train = rng.normal(size=(500, 100))
Y_train = np.array([prob.g(x) for x in X_train])
X_test = rng.normal(size=(4096, 100))
Y_test = np.array([prob.g(x) for x in X_test])
true_pf = (Y_test <= 0).mean()
print(f"100D Rastrigin (N_train=500, N_test=4096): true test Pf = {true_pf:.4f}")

def additive_kernel(x, z, theta):
    n, d = x.shape
    m = z.shape[0]
    out = np.zeros((n, m), dtype=float)
    for j in range(d):
        diff = x[:, j:j+1] - z[:, j:j+1].T
        out += np.exp(-theta[j] * (diff * diff))
    out /= d
    return out

# Test prediction accuracy across isotropic theta values using Ordinary Kriging / KRR!
print("\n=== Additive RBF Kernel Accuracy on 100D Rastrigin (N_train=500) ===")
for th_val in [0.5, 1.0, 2.0, 5.0, 8.0, 10.0, 15.0, 20.0, 30.0]:
    t0 = time.perf_counter()
    th = np.full(100, th_val)
    # Standardize like OK
    xc = X_train.mean(axis=0); xs = X_train.std(axis=0, ddof=1)
    yc = Y_train.mean(); ys = Y_train.std(ddof=1)
    zt = (X_train - xc) / xs
    tt = (Y_train - yc) / ys
    K = additive_kernel(zt, zt, th)
    K.flat[::len(K)+1] += 1e-6
    fac = cho_factor(K, lower=True)
    ri1 = cho_solve(fac, np.ones(len(K)))
    denom = ri1.sum()
    beta = (ri1 @ tt) / denom
    res = tt - beta
    alpha = cho_solve(fac, res)
    s2 = float(res @ alpha / len(K))
    obj = len(K) * np.log(max(s2, 1e-300)) + 2 * np.log(np.diag(fac[0])).sum()
    fit_t = time.perf_counter() - t0

    t1 = time.perf_counter()
    ztest = (X_test - xc) / xs
    Kt = additive_kernel(ztest, zt, th)
    mu = yc + ys * (beta + Kt @ alpha)
    pred_t = time.perf_counter() - t1

    r2 = 1.0 - np.mean((Y_test - mu)**2) / np.var(Y_test)
    pred_pf = (mu <= 0).mean()
    mis = ((mu <= 0) != (Y_test <= 0)).mean()
    print(f"  theta={th_val:5.1f} | obj={obj:9.1f} | R2={r2:+.4f} | pred_Pf={pred_pf:.4f} (true {true_pf:.4f}) | mis={mis*100:5.2f}% | fit={fit_t*1000:5.1f}ms | pred(4096)={pred_t*1000:5.1f}ms")

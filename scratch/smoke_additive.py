import time
import numpy as np
from g import Problem
from metamodels.bayesian_svr import BayesianSVR
from metamodels.ordinary_kriging import OrdinaryKriging

prob = Problem({'type': 'rastrigin', 'dimension': 100, 'threshold': 150, 'search_bound': None})
rng = np.random.default_rng(2026)
X = rng.normal(size=(500, 100))
Y = np.array([prob.g(x) for x in X])
Xt = rng.normal(size=(2000, 100))
Yt = np.array([prob.g(x) for x in Xt])

t0 = time.perf_counter()
svr = BayesianSVR({
    'loss': 'epsilon_squared', 'kernel': 'additive', 'isotropic': True,
    'theta': 10.0, 'theta_bounds': [0.5, 100.0],
    'lambda': 100.0, 'lambda_bounds': [1.0, 100000.0],
    'epsilon': 0.01, 'epsilon_bounds': [1e-5, 0.5],
    'optimize': True, 'optimize_every': 10, 'optimizer_maxfev': 200,
    'restart_on_underfit': False, 'restart_every': 0, 'jitter': 1e-10, 'batch_size': 2048,
})
svr.fit(X, Y)
t_svr = time.perf_counter() - t0
mu, _ = svr.predict_moments(Xt)
r2 = 1 - np.mean((Yt - mu)**2) / np.var(Yt)
tl = svr.training_log
print(f"BayesianSVR (100D additive iso): fit={t_svr:.2f}s | ok={tl['optimizer_success']} | evals={tl['optimizer_evaluations']} | th={svr.theta[0]:.2f}, lam={svr.regularization:.1f}, eps={svr.epsilon:.5f} | R2={r2:.4f}, Pf={(mu<=0).mean():.4f} (true {(Yt<=0).mean():.4f})")

t0 = time.perf_counter()
ok = OrdinaryKriging({
    'kernel': 'additive', 'isotropic': True,
    'theta': 10.0, 'theta_bounds': [0.5, 100.0], 'nugget': 1e-6,
    'optimize': True, 'optimize_every': 10, 'optimizer_restarts': 1, 'batch_size': 2048,
})
ok.fit(X, Y)
t_ok = time.perf_counter() - t0
mu2, _ = ok.predict_moments(Xt)
r2_ok = 1 - np.mean((Yt - mu2)**2) / np.var(Yt)
tl2 = ok.training_log
print(f"OrdinaryKriging (100D additive iso): fit={t_ok:.2f}s | th={ok.theta[0]:.2f} | obj={tl2['objective']:.1f} | R2={r2_ok:.4f}, Pf={(mu2<=0).mean():.4f}")

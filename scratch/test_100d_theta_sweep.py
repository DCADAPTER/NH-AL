import json
from pathlib import Path
import numpy as np
from g import Problem
from metamodels.bayesian_svr import BayesianSVR
from metamodels.ordinary_kriging import OrdinaryKriging

prob = Problem({'type': 'rastrigin', 'dimension': 100, 'threshold': 150, 'search_bound': None})
rng = np.random.default_rng(0)
X_mc = rng.normal(size=(2000, 100))
G_mc = np.array([prob.g(x) for x in X_mc])

d = Path("runs/ABSVR-Epsilon-Rastrigin100/rep_001/reference")
grows = [json.loads(l) for l in (d / "g_calls.jsonl").read_text(encoding='utf-8').splitlines() if l.strip()]
xs = np.array([r['x'] for r in grows])
ys = np.array([r['y'] for r in grows])
cfg_m = json.loads((d / "effective_config.json").read_text(encoding='utf-8'))['metamodel']

print("=== Isotropic theta sweep on the 550 training pts (BayesianSVR, optimize=False) ===")
for th in [1e-5, 1e-4, 5e-4, 1e-3, 3e-3, 1e-2, 5e-2, 1e-1]:
    try:
        m = BayesianSVR(dict(cfg_m, theta=th, optimize=False))
        m.fit(xs, ys)
        mu, var = m.predict_moments(X_mc)
        k_mean = m._kernel(X_mc[:100], m.support_X, m.theta).mean()
        r2 = 1 - np.mean((G_mc - mu)**2) / np.var(G_mc)
        corr = np.corrcoef(G_mc, mu)[0, 1]
        print(f"  theta={th:8.1e} | k_mean={k_mean:.4f} | mu_std={mu.std():5.2f} | mu_min={mu.min():6.2f} | pred_Pf={(mu<=0).mean():.4f} (true 0.089) | R2={r2:+.4f} | corr={corr:+.4f} | ev={m.training_log['negative_log_evidence']:.1f}")
    except Exception as e:
        print(f"  theta={th:8.1e} | ERROR: {e}")

print("\n=== Check OrdinaryKriging isotropic theta sweep on same 550 pts ===")
for th in [1e-4, 5e-4, 1e-3, 5e-3, 1e-2]:
    try:
        ok = OrdinaryKriging({'theta': th, 'theta_bounds': [1e-6, 1000.0], 'nugget': 1e-6, 'optimize': False})
        ok.fit(xs, ys)
        mu, var = ok.predict_moments(X_mc)
        r2 = 1 - np.mean((G_mc - mu)**2) / np.var(G_mc)
        corr = np.corrcoef(G_mc, mu)[0, 1]
        print(f"  theta={th:8.1e} | mu_std={mu.std():5.2f} | mu_min={mu.min():6.2f} | pred_Pf={(mu<=0).mean():.4f} | R2={r2:+.4f} | corr={corr:+.4f}")
    except Exception as e:
        print(f"  theta={th:8.1e} | ERROR: {e}")

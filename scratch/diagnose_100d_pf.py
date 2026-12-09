import json
from pathlib import Path
import numpy as np
from g import Problem
from metamodels.bayesian_svr import BayesianSVR

# 1. Inspect true 100D Rastrigin (threshold=150) distribution & exact/MC Pf
prob = Problem({'type': 'rastrigin', 'dimension': 100, 'threshold': 150, 'search_bound': None})
rng = np.random.default_rng(0)
X_mc = rng.normal(size=(100000, 100))
# Vectorized check against Problem.g
g0 = prob.g(X_mc[0].tolist())
# Compute vectorized g using prob formula
# Check formula in g.py by testing a few
G_mc = np.array([prob.g(x) for x in X_mc[:2000]])
print(f"=== True 100D Rastrigin (threshold=150), N=2000 MC ===")
print(f"  mean(g)={G_mc.mean():.2f}, std(g)={G_mc.std():.2f}, min(g)={G_mc.min():.2f}, max(g)={G_mc.max():.2f}")
print(f"  quantiles [0.1%, 1%, 5%, 10%, 50%]: {np.percentile(G_mc, [0.1, 1, 5, 10, 50]).round(2)}")
print(f"  MC Pf (g<=0): {(G_mc <= 0).mean():.5f} ({(G_mc <= 0).sum()}/2000)")
# Also check quadratic vs cosine variance contribution!
r2 = np.sum(X_mc[:2000]**2, axis=1)
cos_sum = np.sum(np.cos(2 * np.pi * X_mc[:2000]), axis=1)
print(f"  Component stds: sum(x_i^2) std={r2.std():.2f} (mean={r2.mean():.1f}), 10*sum(cos) std={(10*cos_sum).std():.2f} (mean={(10*cos_sum).mean():.2f})")
print(f"  Corr(g, -sum(x^2)) = {np.corrcoef(G_mc, -r2)[0,1]:.4f}, Corr(g, cos_sum) = {np.corrcoef(G_mc, cos_sum)[0,1]:.4f}")

# 2. Inspect evaluation.jsonl and g_calls.jsonl of BOTH 100D runs
for name, sub in [
    ("ABSVR-Epsilon-Rastrigin100", "rep_001/reference"),
    ("ABSVR-SSIS-Epsilon-Rastrigin100", "rep_001/reference"),
    ("ABSVR-SSIS-Epsilon-Rastrigin100", "rep_001/nh"),
]:
    d = Path("runs") / name / sub
    ef = d / "evaluation.jsonl"
    gf = d / "g_calls.jsonl"
    if not ef.is_file():
        continue
    erows = [json.loads(l) for l in ef.read_text(encoding='utf-8').splitlines() if l.strip()]
    grows = [json.loads(l) for l in gf.read_text(encoding='utf-8').splitlines() if l.strip()]
    ys = np.array([r['y'] for r in grows])
    xs = np.array([r['x'] for r in grows])
    last = erows[-1]
    tlog = last.get('training_log', {})
    th = np.array(tlog.get('theta', []), dtype=float)
    print(f"\n=== {name} / {sub} (eval lines={len(erows)}, g_calls={len(grows)}) ===")
    print(f"  Observed true y<=0: {(ys <= 0).sum()}/{len(ys)} ({(ys <= 0).mean()*100:.1f}%), min(y)={ys.min():.2f}, mean(y)={ys.mean():.2f}")
    print(f"  Observed ||x||: mean={np.linalg.norm(xs, axis=1).mean():.2f}, max={np.linalg.norm(xs, axis=1).max():.2f}")
    print(f"  Last eval: phase={last.get('phase')}, n_true_calls={last.get('n_true_calls')}, pf_surrogate={last.get('pf_surrogate')}, failure_count={last.get('failure_count')}")
    if 'pf_lower' in last:
        print(f"  pf_lower={last.get('pf_lower')}, pf_upper={last.get('pf_upper')}")
    print(f"  Hyperparams: lam={tlog.get('regularization_lambda'):.2f}, eps={tlog.get('epsilon'):.6f}, scale={tlog.get('response_scale'):.3f}, SVs={tlog.get('support_vectors')}/{tlog.get('n_samples')}, opt_ok={tlog.get('optimizer_success')}")
    print(f"  Theta (d={len(th)}): min={th.min():.2e}, p10={np.percentile(th,10):.2e}, median={np.median(th):.2e}, p90={np.percentile(th,90):.2e}, max={th.max():.2e}")
    print(f"  Theta at lower bound (<=1.1e-6): {(th <= 1.1e-6).sum()}/100 | near 0.001 (5e-4..2e-3): {((th>=5e-4)&(th<=2e-3)).sum()}/100 | >=0.1: {(th>=0.1).sum()}/100 | at upper (>=900): {(th>=900).sum()}/100")

    # Refit the last snapshot (optimize=False) to inspect actual predictions mu, sigma, kernel values on test MC points!
    rp = dict(tlog['replay_parameters'])
    cfg_m = json.loads((d / "effective_config.json").read_text(encoding='utf-8'))['metamodel']
    m = BayesianSVR(dict(cfg_m, **rp))
    m.fit(xs, ys)
    mu_test, var_test = m.predict_moments(X_mc[:2000])
    sig_test = np.sqrt(var_test)
    # Check kernel matrix values k(x_test, X_train)
    K_test = m._kernel(X_mc[:200], m.support_X, m.theta)
    print(f"  Surrogate on 2000 MC test pts: bias*scale={m.bias*m.response_scale:.2f}")
    print(f"    pred mu: mean={mu_test.mean():.2f}, std={mu_test.std():.2f}, min={mu_test.min():.2f}, max={mu_test.max():.2f}, pred Pf={(mu_test<=0).mean():.5f}")
    print(f"    pred sigma: mean={sig_test.mean():.2f}, min={sig_test.min():.2f}, max={sig_test.max():.2f} (prior scale={m.response_scale:.2f})")
    print(f"    test-train kernel k(x, x_i): mean={K_test.mean():.4f}, max_per_pt_mean={K_test.max(axis=1).mean():.4f}, median={np.median(K_test):.4f}")
    print(f"    R^2 on test MC: {1 - np.mean((G_mc - mu_test)**2)/np.var(G_mc):.4f}, corr(true, pred)={np.corrcoef(G_mc, mu_test)[0,1]:.4f}")

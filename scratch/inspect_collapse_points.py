import json
import numpy as np

xs = []
ys = []
radii = []

with open('runs/AK-MCS-C2/rep_001/nh/g_calls.jsonl', 'r') as f:
    for line in f:
        rec = json.loads(line)
        call_idx = rec.get('cumulative_calls', 0)
        if 151 <= call_idx <= 177:
            x = rec['x']
            xs.append(x)
            r = np.sqrt(x[0]**2 + x[1]**2)
            radii.append(r)
            ys.append(rec['y'])

print(f"Sampled {len(xs)} points during collapse (calls 151-177):")
print(f"Radius mean: {np.mean(radii):.3f}, std: {np.std(radii):.3f}, min: {np.min(radii):.3f}, max: {np.max(radii):.3f}")
print("Expected macro circular radius sqrt(10) =", np.sqrt(10))
for i, (x, r, y) in enumerate(zip(xs[:10], radii[:10], ys[:10])):
    print(f"  Call {151+i}: x=({x[0]:.3f}, {x[1]:.3f}), r={r:.3f}, g(x)={y:.3f}")

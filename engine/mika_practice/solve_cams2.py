import json, numpy as np
from scipy.ndimage import gaussian_filter1d
J = json.load(open('joints.json')); M = json.load(open('/home/claude/hostlab/mika_motion.json'))
frames = M['frames']; N = M['n']; W, H = 660.0, 1235.0; FOV = 40.0
f = (H / 2) / np.tan(np.radians(FOV / 2)); cx, cy = W / 2, H / 2
ids = [0, 11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28]
C = [None] * N
for i, jt in enumerate(J):
    k = min(N - 1, i + 1); fr = frames[k]
    if 'l' not in fr: continue
    rows, rhs, wts = [], [], []
    for j in ids:
        u, v, vis = fr['l'][j]
        if vis < 0.5 or not (-0.02 < u < 1.02 and -0.02 < v < 1.02): continue
        X, Y, Z = jt[str(j)]; du, dv = u * W - cx, v * H - cy
        rows += [[f, 0, du], [0, -f, dv]]; rhs += [f * X + du * Z, -f * Y + dv * Z]; wts += [1, 1]
    if len(rows) < 8: continue
    A = np.array(rows); b = np.array(rhs); w = np.ones(len(b))
    for it in range(4):   # IRLS
        sol = np.linalg.lstsq(A * w[:, None], b * w, rcond=None)[0]; r = np.abs(A @ sol - b) / f
        w = 1 / np.maximum(1, r / 0.05)
    hip = np.mean([jt['23'], jt['24'], jt['0']], 0)
    if not (0.3 < sol[2] - hip[2] < 6): continue
    C[k] = sol
out = [None] * N
for a, b in M['shots']:
    rng = list(range(a * 3, min(N, b * 3))); idx = [k for k in rng if C[k] is not None]
    if not idx: continue
    P = np.array([C[k] for k in idx])
    if len(idx) > 3:
        med = np.median(P, 0); d = np.linalg.norm(P - med, axis=1); good = d < 3 * np.median(d) + 0.1
        idx = [k for k, g in zip(idx, good) if g]; P = P[good]
    Pi = np.stack([np.interp(rng, idx, P[:, c]) for c in range(3)], 1)
    Pi = gaussian_filter1d(Pi, 3.0, axis=0, mode='nearest')
    for r, p in zip(rng, Pi): out[r] = [round(float(x), 4) for x in p] + [0, 0, 0, 1, FOV]
# frames outside any shot / no pose: carry nearest
last = None
for k in range(N):
    if out[k] is None and last is not None: out[k] = last
    last = out[k]
print('direct', sum(c is not None for c in C), 'filled', sum(o is not None for o in out), N)
json.dump(out, open('cams.json', 'w'))

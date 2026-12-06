import json, numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.interpolate import PchipInterpolator
d = json.load(open('poses.json')); shots = json.load(open('shots.json'))
N10 = len(d['frames']); W, H, Y0, HC = 660, 1434, 75, 1235
WL = np.full((N10, 33, 3), np.nan); L2 = np.full((N10, 33, 3), np.nan)
for f in d['frames']:
    if 'w' in f:
        w = np.array(f['w']); ww = np.stack([w[:, 0], -w[:, 1], -w[:, 2]], 1)          # -> three.js axes (y up, z toward camera)
        upv = ww[[11, 12]].mean(0) - ww[[23, 24]].mean(0)
        if upv[1] / (np.linalg.norm(upv) + 1e-9) < 0.25: continue                     # tracker flipped her over: drop the frame
        WL[f['i']] = ww
        l = np.array(f['lm']); L2[f['i']] = np.stack([l[:, 0], (l[:, 1] * H - Y0) / HC, l[:, 3]], 1)
shot_of = np.full(N10, -1)
for k, (a, b) in enumerate(shots): shot_of[a:b] = k
FPS = 30; N = int(N10 * 3); out = []
wl30 = np.full((N, 33, 3), np.nan); l230 = np.full((N, 33, 3), np.nan); valid = np.zeros(N, bool); shot30 = np.full(N, -1)
for k, (a, b) in enumerate(shots):
    idx = np.arange(a, b); ok = ~np.isnan(WL[idx, 0, 0])
    t30 = np.arange(a * 3, b * 3); shot30[t30] = k
    if ok.sum() < 2: continue
    src_t = idx[ok].astype(float)
    for arr_in, arr_out, sm in ((WL, wl30, 0.9), (L2, l230, 0.6)):
        seq = arr_in[idx[ok]]
        seq = gaussian_filter1d(seq, sm, axis=0, mode='nearest') if len(seq) > 3 else seq
        tq = np.clip(t30 / 3.0, src_t[0], src_t[-1])
        arr_out[t30] = PchipInterpolator(src_t, seq, axis=0)(tq)        # smooth eased curves between samples, no overshoot
    # only trust frames between first and last detection (+-0.3 s)
    lo, hi = src_t.min() * 3 - 9, src_t.max() * 3 + 9
    valid[t30] = (t30 >= lo) & (t30 <= hi)
frames = []
for i in range(N):
    fr = {'s': int(shot30[i])}
    if valid[i] and not np.isnan(wl30[i, 0, 0]):
        fr['w'] = np.round(wl30[i], 4).tolist(); fr['l'] = np.round(l230[i], 4).tolist()
    frames.append(fr)
json.dump({'fps': FPS, 'n': N, 'shots': shots, 'frames': frames}, open('/home/claude/hostlab/mika_motion.json', 'w'))
print('frames', N, 'with pose', sum('w' in f for f in frames))

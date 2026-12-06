import json, numpy as np
M = json.load(open('/home/claude/hostlab/mika_motion.json')); C = json.load(open('cams.json')); J = json.load(open('joints.json'))
F = M['frames']; rows = []
for s, (a, b) in enumerate(M['shots']):
    r = range(a * 3, min(M['n'], b * 3)); dur = len(r) / 30
    pf = [k for k in r if 'l' in F[k]]
    if len(pf) < 0.3 * len(r): rows.append((s, dur, 'INSERT', '', '', '', '', '')); continue
    sw = np.array([abs(F[k]['l'][11][0] - F[k]['l'][12][0]) * 660 / 1235 for k in pf])   # shoulder width / frame height
    nu = np.array([F[k]['l'][0][0] for k in pf]); nv = np.array([F[k]['l'][0][1] for k in pf])
    size = np.median(sw)
    lab = 'ECU' if size > 0.45 else 'CU' if size > 0.28 else 'MCU' if size > 0.18 else 'MED' if size > 0.11 else 'WIDE'
    n3 = max(1, len(pf) // 4); zoom = np.median(sw[-n3:]) / np.median(sw[:n3])
    yaw = []
    for k in pf:
        w = np.array(F[k]['w']); v = w[23] - w[24]; yaw.append(np.degrees(np.arctan2(-v[2], v[0])))
    yaw = np.median(yaw)
    camh = [C[k][1] - J[k - 1]['0'][1] for k in pf if C[k] and k > 0]
    rows.append((s, dur, lab, round(size, 2), round(float(np.median(nu)), 2), round(float(np.median(nv)), 2), round(float(zoom), 2), round(float(yaw)), round(float(np.median(camh)), 2) if camh else ''))
for r in rows: print(r)
lab = [r[2] for r in rows]; d = [r[1] for r in rows]
print('avg shot', round(np.mean(d), 2), 'median', np.median(d))
for L in ['ECU', 'CU', 'MCU', 'MED', 'WIDE', 'INSERT']: print(L, lab.count(L), round(sum(x for x, l in zip(d, lab) if l == L), 1))

"""Split the narration into the 21 script lines by its pauses; write line times + a 30fps mouth envelope.
usage: python3 align.py narration.mp3 out.json"""
import sys, json, subprocess, numpy as np
src, out = sys.argv[1], sys.argv[2]
LINES = ["You're starving… and dinner is ice cold.", "So you light a fire… and wait.", "And wait…",
 "The outside burns, but the middle is still frozen!", "Fire only heats the surface. The heat has to crawl inside, slowly.",
 "But food is full of water, and water molecules act like tiny magnets.", "Flip them back and forth billions of times a second…",
 "…and they rub and jiggle and heat up, right inside the food!", "To flip them, you need a magnetron, the same tube that powers radar.",
 "In the 1940s, an engineer named Percy Spencer stood next to one…", "…and the candy bar in his pocket melted!",
 "So you put the magnetron in a metal box,", "so the waves bounce around and stay inside.", "The door has a metal mesh.",
 "The holes are way smaller than the waves, so they can't get out…", "…but you can still see in.",
 "But the waves make hot spots and cold spots…", "…so you add a spinning plate to carry your food through them.",
 "Ding! This is a microwave!", "Just… never put a fork in it.", "Solved!"]
SR = 16000
pcm = subprocess.run(['ffmpeg', '-v', 'error', '-i', src, '-ac', '1', '-ar', str(SR), '-f', 's16le', '-'], capture_output=True).stdout
x = np.frombuffer(pcm, np.int16).astype(np.float32) / 32768
hop = SR // 100; n = len(x) // hop
rms = np.sqrt(np.array([np.mean(x[i * hop:(i + 1) * hop] ** 2) for i in range(n)]) + 1e-12)
db = 20 * np.log10(rms); thr = np.percentile(db, 95) - 32
voiced = db > thr
# segments of speech separated by >=0.18 s of quiet
segs = []; i = 0
while i < n:
    if voiced[i]:
        j = i
        while j < n and (voiced[j] or (j + 18 < n and voiced[j:j + 18].any())): j += 1
        segs.append((i / 100, j / 100)); i = j
    else: i += 1
segs = [s for s in segs if s[1] - s[0] > 0.08]
print('segments', len(segs), 'audio', round(n / 100, 2))
w = np.array([max(1, len(l.split())) for l in LINES], float)
speech = sum(b - a for a, b in segs)
exp = w / w.sum() * speech
# DP: assign consecutive segment groups to lines
S, L = len(segs), len(LINES)
INF = 1e18; cost = np.full((L + 1, S + 1), INF); back = np.zeros((L + 1, S + 1), int); cost[0, 0] = 0
for li in range(1, L + 1):
    for sj in range(li, S + 1):
        best = INF; bk = 0
        for sk in range(li - 1, sj):
            if cost[li - 1, sk] >= INF: continue
            d = segs[sj - 1][1] - segs[sk][0]
            c = cost[li - 1, sk] + ((d - exp[li - 1]) / max(0.4, exp[li - 1])) ** 2
            if c < best: best, bk = c, sk
        cost[li, sj] = best; back[li, sj] = bk
if S < L: raise SystemExit('not enough pauses: %d segments for %d lines' % (S, L))
bounds = []; sj = S
for li in range(L, 0, -1):
    sk = back[li, sj]; bounds.append((segs[sk][0], segs[sj - 1][1])); sj = sk
bounds = bounds[::-1]
LEAD = 0.4                                   # video starts 0.4 s before the first word
times = []
for k, (a, b) in enumerate(bounds):
    start = a + LEAD
    end = (bounds[k + 1][0] + LEAD) if k + 1 < L else b + LEAD + 0.6
    times.append([round(start - 0.05, 3), round(max(0.6, end - start), 3)])
total = bounds[-1][1] + LEAD + 1.6
env30 = []
for f in range(int(total * 30) + 2):
    t = f / 30 - LEAD; k = int(t * 100)
    v = db[k] if 0 <= k < n else -90
    env30.append(round(float(np.clip((v - thr) / 22, 0, 1)), 3))
json.dump({'times': times, 'total': round(total, 2), 'env': env30, 'lead': LEAD}, open(out, 'w'))
for l, t in zip(LINES, times): print(t, l[:40])

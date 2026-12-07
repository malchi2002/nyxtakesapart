"""Fill word timings for lines the forced aligner couldn't lock, using the voice's own pauses (VAD) + syllable counts.
usage: fill_words.py voice.wav words2.json good_lines out.json"""
import sys, json, re, subprocess, numpy as np
WAV, WJ, GOOD, OUT = sys.argv[1], sys.argv[2], set(int(x) for x in sys.argv[3].split(',')), sys.argv[4]
W = json.load(open(WJ))['lines']
x = np.frombuffer(subprocess.run(['ffmpeg', '-v', 'error', '-i', WAV, '-ac', '1', '-ar', '16000', '-f', 's16le', '-'], capture_output=True).stdout, np.int16).astype(np.float32)
hop = 160; e = np.sqrt(np.convolve(x ** 2, np.ones(400) / 400, 'same')[::hop]); e /= np.percentile(e, 98)
sp = e > 0.06
# close tiny gaps (<0.12 s) and drop tiny blips (<0.06 s)
def runs(b):
    r = []; i = 0
    while i < len(b):
        j = i
        while j < len(b) and b[j] == b[i]: j += 1
        r.append([b[i], i, j]); i = j
    return r
for v, a, b in runs(sp):
    if not v and b - a < 12 and a > 0: sp[a:b] = True
for v, a, b in runs(sp):
    if v and b - a < 6: sp[a:b] = False
def syl(w):
    w = re.sub(r'[^a-z]', '', w.lower()) or 'x'
    if w == '1940s' or w == '': return 4
    n = len(re.findall(r'[aeiouy]+', w)); n -= 1 if w.endswith('e') and n > 1 and not w.endswith('le') else 0
    return max(1, n)
L = len(W); out = [None] * L
i = 0
while i < L:
    if i in GOOD: out[i] = W[i]; i += 1; continue
    j = i
    while j < L and j not in GOOD: j += 1
    t0 = W[i - 1][-1][2] if i > 0 else 0.0; t1 = W[j][0][1] if j < L else len(x) / 16000
    a0, a1 = int(t0 * 100), int(t1 * 100)
    seg = sp[a0:a1].copy(); idx = np.where(seg)[0]
    words = [(li, w[0]) for li in range(i, j) for w in W[li]]
    wts = np.array([syl(w) + (0.6 if re.search(r'[.,!?…]$', w) else 0) for _, w in words], np.float32)
    # map cumulative syllable weight -> speech frames (pauses are skipped)
    cum = np.concatenate([[0], np.cumsum(wts)]) / wts.sum() * len(idx)
    tim = lambda k: (a0 + idx[min(len(idx) - 1, int(k))]) / 100
    res = {}
    for n, (li, w) in enumerate(words):
        s = tim(cum[n]); en = tim(max(cum[n], cum[n + 1] - 1)) + 0.01
        res.setdefault(li, []).append([w, round(s, 3), round(en, 3)])
    for li in range(i, j): out[li] = res[li]; print(li, f'{out[li][0][1]:.2f}-{out[li][-1][2]:.2f}', ' '.join(f'{w}@{s:.2f}' for w, s, _ in out[li]))
    i = j
json.dump({'lines': out}, open(OUT, 'w'))

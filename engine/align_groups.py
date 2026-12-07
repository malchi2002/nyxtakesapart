"""Anchor-based forced alignment: reliable single-line alignments become anchors; the lines between anchors are aligned together
in the gap between them (the gap's start/end are known speech boundaries).  usage: align_groups.py voice.wav words.json out.json"""
import sys, re, json, subprocess, numpy as np
from pocketsphinx import Decoder
WAV, WJ, OUT = sys.argv[1:4]
W = json.load(open(WJ))['lines']; GOOD = set(int(x) for x in sys.argv[4].split(','))
html = open('/home/claude/hostlab/episode.html').read(); a = html.index('const MW = ['); b = html.index('];', a)
lines = re.findall(r'\{ w: "(.*?)"', html[a:b])
SPOKEN = {'1940s': 'nineteen forties'}
raw = np.frombuffer(subprocess.run(['ffmpeg', '-v', 'error', '-i', WAV, '-ac', '1', '-ar', '16000', '-f', 's16le', '-'], capture_output=True).stdout, np.int16)
d = Decoder(samprate=16000, lm=None)
if not d.lookup_word('magnetron'): d.add_word('magnetron', 'M AE G N AH T R AA N', True)
def words_of(li):
    cap, sp, own = [], [], []
    for w in lines[li].split():
        cw = w.replace('*', '').replace('…', ''); k = re.sub(r"[^a-z0-9']", '', cw.lower())
        if not k: continue
        cap.append(cw)
        for tk in SPOKEN.get(k, k).split(): sp.append(tk); own.append(len(cap) - 1)
    return cap, sp, own
out = {i: W[i] for i in GOOD}
gi = sorted(GOOD); i = 0
groups = []
cur = []
for li in range(len(lines)):
    if li in GOOD:
        if cur: groups.append(cur); cur = []
    else: cur.append(li)
if cur: groups.append(cur)
for g in groups:
    prev = max([x for x in GOOD if x < g[0]], default=None); nxt = min([x for x in GOOD if x > g[-1]], default=None)
    t0 = W[prev][-1][2] - 0.05 if prev is not None else 0.0
    t1 = W[nxt][0][1] + 0.05 if nxt is not None else len(raw) / 16000
    caps, sps, owns = [], [], []
    for li in g:
        c, s, o = words_of(li); base = len(caps); caps += [(li, x) for x in c]; sps += s; owns += [base + x for x in o]
    seg = raw[int(t0 * 16000): int(t1 * 16000)]
    d.set_align_text(' '.join(sps)); d.start_utt(); d.process_raw(seg.tobytes(), full_utt=True); d.end_utt()
    r = [(x.word, x.start_frame / 100 + t0, (x.end_frame + 1) / 100 + t0) for x in (d.seg() or []) if x.word not in ('<s>', '</s>', '<sil>', '(NULL)')]
    print('group', g, f'{t0:.2f}-{t1:.2f}', 'aligned', len(r), 'of', len(sps))
    if len(r) != len(sps): continue
    ws = [[None, None] for _ in caps]
    for (w, a0, a1), o in zip(r, owns):
        if ws[o][0] is None: ws[o][0] = a0
        ws[o][1] = a1
    for li in g: out[li] = [[c, round(x[0], 3), round(x[1], 3)] for (l2, c), x in zip(caps, ws) if l2 == li]
res = [out.get(i) or W[i] for i in range(len(lines))]
for i, l in enumerate(res): print(i, f'{l[0][1]:.2f}-{l[-1][2]:.2f}', ' '.join(f'{w}@{s:.2f}' for w, s, e in l))
json.dump({'lines': res}, open(OUT, 'w'))

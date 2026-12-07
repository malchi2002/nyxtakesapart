"""Word-level forced alignment of the narration, line by line (pocketsphinx, offline).
usage: align_words.py voice.wav align.json out.json"""
import sys, re, json, subprocess, numpy as np
from pocketsphinx import Decoder
WAV, AL, OUT = sys.argv[1:4]
html = open('/home/claude/hostlab/episode.html').read(); a = html.index('const MW = ['); b = html.index('];', a)
lines = re.findall(r'\{ w: "(.*?)"', html[a:b])
A = json.load(open(AL)); lead = A.get('lead', 0.4)
SPOKEN = {'1940s': 'nineteen forties'}
raw = np.frombuffer(subprocess.run(['ffmpeg', '-v', 'error', '-i', WAV, '-ac', '1', '-ar', '16000', '-f', 's16le', '-'], capture_output=True).stdout, np.int16)
d = Decoder(samprate=16000, lm=None)
for w, ph in {'magnetron': 'M AE G N AH T R AA N'}.items():
    if not d.lookup_word(w): d.add_word(w, ph, True)
out = []
for li, l in enumerate(lines):
    t, du = A['times'][li]; s0 = max(0, t - lead - 0.35); s1 = t - lead + du + 0.35
    cap = []; spoken = []; owner = []
    for w in l.split():
        cw = w.replace('*', '').replace('…', ''); k = re.sub(r"[^a-z0-9']", '', cw.lower())
        if not k: continue
        cap.append(cw)
        for tk in SPOKEN.get(k, k).split(): spoken.append(tk); owner.append(len(cap) - 1)
    def tryal(a0, a1):
        seg = raw[int(max(0, a0) * 16000): int(a1 * 16000)]
        try:
            d.set_align_text(' '.join(spoken)); d.start_utt(); d.process_raw(seg.tobytes(), full_utt=True); d.end_utt()
            r = [(x.word, x.start_frame / 100 + max(0, a0), (x.end_frame + 1) / 100 + max(0, a0)) for x in (d.seg() or []) if x.word not in ('<s>', '</s>', '<sil>', '(NULL)')]
            if len(r) == len(spoken): return r, d.hyp().score
        except Exception: pass
        return None, None
    res, sc = tryal(s0, s1)
    if res is None:
        best = None
        for da in (-0.2, -0.6, -1.0, 0.25):
            for db in (0.3, 0.8, 1.3, -0.25):
                r, scr = tryal(s0 + da, s1 + db)
                if r is not None and (best is None or scr / (s1 + db - s0 - da) > best[1]): best = (r, scr / (s1 + db - s0 - da))
        res = best[0] if best else None
    if not res or len(res) != len(spoken):
        print('LINE', li, 'failed', len(res or []), len(spoken)); n = len(cap)
        out.append([[c, t - lead + du * i / n, t - lead + du * (i + 1) / n] for i, c in enumerate(cap)]); continue
    ws = [[None, None] for _ in cap]
    for (w, a0, a1), o in zip(res, owner):
        if ws[o][0] is None: ws[o][0] = a0
        ws[o][1] = a1
    out.append([[c, round(x[0], 3), round(x[1], 3)] for c, x in zip(cap, ws)])
    print(li, f'line {t - lead:.2f}-{t - lead + du:.2f}  words {out[-1][0][1]:.2f}-{out[-1][-1][2]:.2f}')
json.dump({'lines': out, 'lead': lead}, open(OUT, 'w'))

"""Narration take (all lines separated by [long pause]) -> per-line clips, tight timeline with the cold-open hook,
word timings, mouth envelope.  usage: voice_build.py take.wav out_prefix [gap_s]"""
import sys, json, re, subprocess, numpy as np
from scipy.io import wavfile
WAV, OUTP = sys.argv[1], sys.argv[2]; GAP = float(sys.argv[3]) if len(sys.argv) > 3 else 0.28
html = open('/home/claude/hostlab/episode.html').read(); a = html.index('const MW = ['); b = html.index('];', a)
lines = re.findall(r'\{ w: "(.*?)"', html[a:b]); NL = len(lines)
sr = 44100
x = np.frombuffer(subprocess.run(['ffmpeg', '-v', 'error', '-i', WAV, '-ac', '1', '-ar', str(sr), '-f', 's16le', '-'], capture_output=True).stdout, np.int16).astype(np.float32)
hop = sr // 100; e = np.sqrt(np.convolve(x ** 2, np.ones(hop * 3) / (hop * 3), 'same')[::hop]); e /= np.percentile(e, 98)
sp = e > 0.035
def syl(w):
    w = re.sub(r'[^a-z0-9]', '', w.lower())
    if w == '1940s': return 5
    k = len(re.findall(r'[aeiouy]+', w)); return max(1, k - (1 if w.endswith('e') and k > 1 and not w.endswith('le') else 0))

# speech chunks separated by silences >= 0.18 s
ch = []; i = 0; n = len(sp)
while i < n:
    if sp[i]:
        j = i
        while j < n and sp[j]: j += 1
        ch.append([i, j]); i = j
    else: i += 1
mg = [ch[0]]
for c0 in ch[1:]:
    if c0[0] - mg[-1][1] < 18: mg[-1][1] = c0[1]
    else: mg.append(c0)
ch = [c0 for c0 in mg if c0[1] - c0[0] > 6]
M = len(ch); print('chunks', M)
sylv = np.array([sum(syl(w) for w in l.replace('*', '').split()) for l in lines], np.float32)
speech = sum(c0[1] - c0[0] for c0 in ch) / 100; rate = speech / sylv.sum()
from pocketsphinx import Decoder
raw16 = np.frombuffer(subprocess.run(['ffmpeg', '-v', 'error', '-i', WAV, '-ac', '1', '-ar', '16000', '-f', 's16le', '-'], capture_output=True).stdout, np.int16)
def spoken(k): return [re.sub(r"[^a-z0-9']", '', w.replace('*', '').lower()) for w in lines[k].split() if re.sub(r"[^a-z0-9']", '', w.lower())]
def align(k, s0, s1):
    toks, own = [], []
    for wi, w in enumerate(spoken(k)):
        for t in ('nineteen forties' if w == '1940s' else w).split(): toks.append(t); own.append(wi)
    d = Decoder(samprate=16000, lm=None)
    if not d.lookup_word('magnetron'): d.add_word('magnetron', 'M AE G N AH T R AA N', True)
    a0 = max(0, s0 - 0.25)
    try:
        d.set_align_text(' '.join(toks)); d.start_utt(); d.process_raw(raw16[int(a0 * 16000):int((s1 + 0.25) * 16000)].tobytes(), full_utt=True); d.end_utt()
        r = [x for x in (d.seg() or []) if x.word not in ('<s>', '</s>', '<sil>', '(NULL)')]
    except Exception: return None
    if len(r) != len(toks): return None
    st = {}
    for x, o in zip(r, own): st.setdefault(o, x.start_frame / 100 + a0)
    return [st[i] for i in range(len(spoken(k)))]
gapb = [0] + [(ch[k][0] - ch[k - 1][1]) / 100 for k in range(1, M)] + [1.0]
def run_dp(GW):
    INF = 1e18; D = np.full((NL + 1, M + 1), INF); P = np.zeros((NL + 1, M + 1), int); D[0, 0] = 0
    for li in range(1, NL + 1):
        for j in range(li, M + 1):
            for i0 in range(li - 1, j):
                if D[li - 1, i0] >= INF: continue
                d = (ch[j - 1][1] - ch[i0][0]) / 100
                cost = (np.log(max(d, 0.2) / (rate * sylv[li - 1] + 0.25))) ** 2 - GW * min(gapb[i0], 1.2) * (li > 1)
                if D[li - 1, i0] + cost < D[li, j]: D[li, j] = D[li - 1, i0] + cost; P[li, j] = i0
    out = []; j = M
    for li in range(NL, 0, -1):
        i0 = P[li, j]; out.append((ch[i0][0], ch[j - 1][1])); j = i0
    return out[::-1]
best = None
for GW in (1.2, 0.5, 2.0, 3.0, 0.0):
    sg = run_dp(GW); al = [align(k, a0 / 100, b0 / 100) for k, (a0, b0) in enumerate(sg)]; nok = sum(x is not None for x in al)
    print('gap weight', GW, 'aligned lines', nok)
    if best is None or nok > best[0]: best = (nok, sg, al)
_, segs, ALN = best
json.dump([[a0 / 100, b0 / 100] for a0, b0 in segs], open(OUTP + '_segs.json', 'w'))
exp = np.array([sum(syl(w) for w in l.replace('*', '').split()) for l in lines], np.float32); dur = np.array([(b - a) / 100 for a, b in segs])
print('corr(syllables, duration) =', round(float(np.corrcoef(exp, dur)[0, 1]), 3))
for k in range(NL): print(k, f'{segs[k][0] / 100:6.2f}-{segs[k][1] / 100:6.2f}  {dur[k]:.2f}s  {exp[k]:.0f} syl  {lines[k][:40]}')
clips = [x[max(0, int((a0 / 100 - 0.03) * sr)): int((b0 / 100 + 0.08) * sr)] for a0, b0 in segs]
# word times inside each clip: syllable-weighted over that clip's own speech frames
def words_in(k):
    a0, b0 = segs[k]
    if ALN[k] is not None: return [w - (a0 / 100 - 0.03) for w in ALN[k]]
    s_ = sp[a0:b0]; idx = np.where(s_)[0]
    ws = [w for w in lines[k].split() if re.sub(r'[^A-Za-z0-9]', '', w)]
    wt = np.array([syl(w) + (0.5 if re.search(r'[.,!?…]', w) else 0) for w in ws], np.float32)
    cum = np.concatenate([[0], np.cumsum(wt)]) / wt.sum() * len(idx)
    return [float(idx[min(len(idx) - 1, int(cum[i]))]) / 100 + 0.03 for i in range(len(ws))]
C0 = 0.08; FK = NL - 2                          # the cold open replays the fork line
out_t, times, wts = [], [], []
t = C0; hook = clips[FK]; out = [np.zeros(int(C0 * sr), np.float32), hook]; t += len(hook) / sr
wts.append([round(C0 + w, 3) for w in words_in(FK)]); times.append([C0, round(len(hook) / sr, 3)])
t += 0.55; out.append(np.zeros(int(0.55 * sr), np.float32))    # beat after the hook (the whoosh to the story)
for k in range(NL):
    times.append([round(t, 3), round(len(clips[k]) / sr + GAP, 3)]); wts.append([round(t + w, 3) for w in words_in(k)])
    out += [clips[k], np.zeros(int(GAP * sr), np.float32)]; t += len(clips[k]) / sr + GAP
y = np.concatenate(out + [np.zeros(sr, np.float32)])
wavfile.write(OUTP + '.wav', sr, np.clip(y, -32768, 32767).astype(np.int16))
fps = 30; h2 = sr // fps; env = np.array([np.sqrt(np.mean(y[i * h2:(i + 1) * h2] ** 2)) for i in range(len(y) // h2)])
env = np.clip(env / np.percentile(env[env > 1], 95), 0, 1)
json.dump({'times': times, 'wt': wts, 'total': round(t + 0.6, 3), 'env': [round(float(v), 3) for v in env], 'lead': 0}, open(OUTP + '.json', 'w'))
print('total', round(t, 2), 's ->', OUTP)

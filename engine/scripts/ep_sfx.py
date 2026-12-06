import json, numpy as np, scipy.io.wavfile as wf, scipy.signal as ss
import os
tr = json.load(open(os.environ.get('TRACK', '/home/claude/scripts/ep_track.json')))
FPS, t0, S, E = tr['fps'], tr['t0'], tr['states'], tr['events']
SR = 48000; N = int(len(S) / FPS * SR) + SR; out = np.zeros(N); mus = np.zeros(N)
rng = np.random.default_rng(3)
def env(n, a=0.005, r=0.2):
    t = np.arange(n) / SR; return np.minimum(1, t / a) * np.exp(-t / r)
def add(buf, t, sig, g=1.0):
    i = int((t - t0) * SR)
    if i < 0 or i >= N: return
    sig = sig[:N - i]; buf[i:i + len(sig)] += sig * g
def tone(f, d, wave='sine', a=0.005, r=0.2):
    n = int(d * SR); t = np.arange(n) / SR; f = np.broadcast_to(f, (n,)) if np.ndim(f) else np.full(n, f)
    ph = 2 * np.pi * np.cumsum(f) / SR
    s = {'sine': np.sin(ph), 'sq': np.sign(np.sin(ph)) * 0.6, 'tri': 2 / np.pi * np.arcsin(np.sin(ph))}[wave]
    return s * env(n, a, r)
def noise(d, lo, hi, a=0.005, r=0.2):
    n = int(d * SR); b, a2 = ss.butter(2, [lo / (SR / 2), min(hi, SR / 2 - 100) / (SR / 2)], 'band'); return ss.lfilter(b, a2, rng.standard_normal(n)) * env(n, a, r)
def sweep(f0, f1, d, wave='sine', r=0.3): return tone(np.geomspace(f0, f1, int(d * SR)), d, wave, r=r)

# ---------- music bed: cheerful major-key bounce (C - G - Am - F), 120 bpm ----------
bpm = 118; beat = 60 / bpm; L = len(S) / FPS
prog = [(48, [60, 64, 67]), (43, [59, 62, 67]), (45, [60, 64, 69]), (41, [60, 65, 69])]
mel = [72, 74, 76, 79, 76, 74, 72, 74, 71, 74, 79, 74, 72, 76, 81, 76, 77, 76, 74, 72, 69, 72, 74, 72]
m2f = lambda m: 440 * 2 ** ((m - 69) / 12)
b = 0; tt = t0 + 0.2
while tt < t0 + L - 0.5:
    bar = (b // 4) % 4; root, ch = prog[bar]
    add(mus, tt, tone(m2f(root), beat * 0.9, 'tri', r=0.25), 0.33)                         # bass on beats
    if b % 2 == 1:
        for m in ch: add(mus, tt, tone(m2f(m), beat * 0.5, 'sq', r=0.08), 0.045)            # off-beat chord stabs
    add(mus, tt + beat / 2, noise(0.05, 6000, 12000, r=0.015), 0.05)                        # hat
    if b % 4 in (1, 3): add(mus, tt, noise(0.12, 1500, 5000, r=0.04), 0.08)                 # snare-ish clap
    if b % 2 == 0: add(mus, tt, tone(np.geomspace(140, 50, int(0.15 * SR)), 0.15, r=0.06), 0.45)  # kick
    if (b // 16) % 2 == 1:                                                                   # melody every other phrase
        m = mel[b % len(mel)]; add(mus, tt, tone(m2f(m), beat * 0.8, 'tri', r=0.18), 0.09); add(mus, tt + beat / 2, tone(m2f(m + 7 if b % 3 else m), beat * 0.4, 'tri', r=0.1), 0.05)
    b += 1; tt += beat
fade = np.ones(N); fe = int((L - 0.8) * SR); fade[fe:] = np.linspace(1, 0, N - fe).clip(0); mus *= fade

# ---------- continuous beds from per-frame state ----------
def frame_env(key, f=lambda v: v):
    v = np.array([f(s.get(key, 0) or 0) for s in S], float); return np.interp(np.arange(N) / SR, np.arange(len(v)) / FPS, v)
fire = frame_env('fire');
cr = np.zeros(N); pos = 0
while pos < N: pos += int(rng.uniform(0.04, 0.25) * SR); add(cr, t0 + pos / SR, noise(0.03, 1500, 7000, r=0.006), rng.uniform(0.2, 0.7))
out += (cr + noise(N / SR, 100, 600, r=1e9)[:N] * 0.25) * fire * 0.35
run = frame_env('run'); spin = frame_env('spin')
t = np.arange(N) / SR; hum = (np.sin(2 * np.pi * 120 * t) * 0.5 + np.sin(2 * np.pi * 240 * t) * 0.25) * 0.08
out += hum * np.maximum(run, spin)
mol = frame_env('mol'); out += np.sin(2 * np.pi * np.cumsum(300 + mol * 45) / SR) * 0.03 * (mol > 0.5)
spk = frame_env('sparks'); sp = np.zeros(N); pos = 0
while pos < N: pos += int(rng.uniform(0.01, 0.06) * SR); add(sp, t0 + pos / SR, noise(0.02, 2500, 14000, r=0.004), rng.uniform(0.3, 1))
out += sp * spk * 0.5

# ---------- one-shots ----------
lastping = -9
for e in E:
    k, tt = e['type'], e['t']
    if k == 'whoosh': add(out, tt - 0.12, noise(0.35, 400, 4000, a=0.15, r=0.12), 0.35)
    elif k == 'shiver': [add(out, tt + 0.2 + i * 0.07, noise(0.05, 2000, 5000, r=0.02), 0.25) for i in range(10)]
    elif k == 'fireStart': add(out, tt + 0.1, noise(0.6, 200, 3000, a=0.05, r=0.3), 0.5); add(out, tt + 0.1, sweep(80, 200, 0.4, r=0.2), 0.3)
    elif k == 'tick': [add(out, tt + i * 0.5, tone(2200, 0.03, r=0.01), 0.25) for i in range(3)]
    elif k == 'sizzle': add(out, tt + 0.1, noise(2.0, 3000, 12000, a=0.1, r=1.0), 0.18)
    elif k == 'bloop': [add(out, tt + 0.15 + i * 0.12, sweep(300 + i * 80, 900 + i * 100, 0.12, r=0.06), 0.3) for i in range(3)]
    elif k == 'zap': add(out, tt + 0.1, sweep(200, 2400, 0.5, 'sq', r=0.3), 0.15)
    elif k == 'jiggle': [add(out, tt + 0.1 + i * 0.09, tone(500 + 120 * (i % 3), 0.06, 'tri', r=0.03), 0.22) for i in range(14)]
    elif k == 'hum': add(out, tt, tone(120, 1.5, a=0.2, r=1.2) + tone(240, 1.5, a=0.2, r=1.2) * 0.5, 0.15)
    elif k == 'melt': add(out, tt + 0.5, sweep(500, 140, 1.2, 'tri', r=0.8), 0.3); [add(out, tt + 0.9 + i * 0.45, sweep(900, 1500, 0.06, r=0.03), 0.3) for i in range(4)]
    elif k == 'clank': add(out, tt + 0.08, tone(330, 0.6, r=0.25) + tone(797, 0.6, r=0.18) * 0.6 + tone(1530, 0.6, r=0.1) * 0.4 + noise(0.6, 1000, 8000, r=0.01) * 2, 0.3)
    elif k == 'boing': add(out, tt + 0.1, tone(200 * (1 + 0.3 * np.sin(np.arange(int(0.5 * SR)) / SR * 2 * np.pi * 14)), 0.5, 'tri', r=0.25), 0.3)
    elif k == 'ping':
        if tt - lastping > 0.18: add(out, tt, tone(rng.choice([1800, 2100, 2400]), 0.12, r=0.04), 0.08); lastping = tt
    elif k == 'ding': add(out, tt + 0.05, tone(1568, 1.6, r=0.6) + tone(3136, 1.6, r=0.3) * 0.3, 0.45)
    elif k == 'sparks': add(out, tt, noise(0.3, 1000, 9000, r=0.1), 0.6)
    elif k == 'sparkle': [add(out, tt + 0.1 + i * 0.07, tone(m2f(84 + [0, 4, 7, 12, 16][i]), 0.4, r=0.2), 0.12) for i in range(5)]
    elif k == 'hop': add(out, tt, noise(0.15, 800, 5000, a=0.04, r=0.06), 0.12); add(out, tt + 0.42, tone(np.geomspace(160, 60, int(0.12 * SR)), 0.12, r=0.04) + noise(0.12, 100, 900, r=0.03), 0.35)
    elif k == 'emote': add(out, tt, sweep(600, 1400, 0.12, r=0.08), 0.18)

VO = os.environ.get('VOICE_AUDIO')
if VO:
    import subprocess
    pcm = subprocess.run(['ffmpeg', '-v', 'error', '-i', VO, '-ac', '1', '-ar', str(SR), '-f', 's16le', '-'], capture_output=True).stdout
    v = np.frombuffer(pcm, np.int16).astype(np.float32) / 32768; v = v / max(1e-6, np.abs(v).max()) * 0.9
    lead = float(os.environ.get('VOICE_LEAD', '0.4')); vb = np.zeros(N); i0 = int(lead * SR); vb[i0:i0 + len(v)] = v[:N - i0]
    envv = np.convolve(np.abs(vb), np.ones(SR // 5) / (SR // 5), 'same'); duck = 1 - 0.55 * np.clip(envv / 0.05, 0, 1)
    mix = out * 0.8 + mus * 0.5 * duck + vb * 1.0
else:
    mix = out + mus * 0.55
mix = np.tanh(mix * 1.4) / np.tanh(1.4); mix *= 0.89 / max(1e-6, np.abs(mix).max())
wf.write(os.environ.get('AUDIO_OUT', '/home/claude/scripts/ep_audio.wav'), SR, (mix * 32767).astype(np.int16))
print('ok', len(E), 'events', round(N / SR, 1), 's')

"""Natural sound-effects track for the Nyx washer Short, driven by the render's per-frame state + events.
usage: python3 sfx.py av_track.json out.wav
"""
import json, sys
import numpy as np
from scipy import signal
from scipy.io import wavfile

SR = 48000
data = json.load(open(sys.argv[1]))
fps, t0 = data['fps'], data['t0']
states = data['states']
dur = len(states) / fps + 1.2
N = int(dur * SR)
rng = np.random.default_rng(5)
t = np.arange(N) / SR
mix = np.zeros((N, 2), np.float32)

def env_from_states(key, fn=lambda x: x):
    xs = np.array([fn(s[key]) for s in states], np.float32)
    ft = np.arange(len(xs)) / fps
    return np.interp(t, ft, xs, right=xs[-1] if len(xs) else 0)

def bp(x, lo, hi, order=2):
    b, a = signal.butter(order, [lo / (SR / 2), min(hi / (SR / 2), 0.99)], 'band'); return signal.lfilter(b, a, x)
def lp(x, f, order=2):
    b, a = signal.butter(order, f / (SR / 2), 'low'); return signal.lfilter(b, a, x)
def hp(x, f, order=2):
    b, a = signal.butter(order, f / (SR / 2), 'high'); return signal.lfilter(b, a, x)
def place(snd, at, gain=1.0, pan=0.0):
    i = int(at * SR)
    if i >= N or i + len(snd) <= 0: return
    s = snd[: max(0, N - i)] * gain
    l, r = np.cos((pan + 1) * np.pi / 4), np.sin((pan + 1) * np.pi / 4)
    mix[i:i + len(s), 0] += s * l * 1.41; mix[i:i + len(s), 1] += s * r * 1.41
def add_bed(x, gain=1.0):
    mix[:, 0] += x * gain; mix[:, 1] += x * gain

white = rng.standard_normal(N).astype(np.float32)

# --- room tone (quiet, warm)
add_bed(lp(white, 900) * 0.006)

# --- drum: motor hum + spin whine follow the cutaway drum speed (rad/s): tumble ~1.3, spin ~12
w = env_from_states('w')
drum_room = env_from_states('drum')          # the washer in the room (same speed curve)
speed = np.maximum(w, drum_room)
phase_m = 2 * np.pi * np.cumsum(48 + speed * 6) / SR
hum = (np.sin(phase_m) + 0.5 * np.sin(2 * phase_m) + 0.25 * np.sin(3 * phase_m)) * (0.012 + 0.006 * np.clip(speed, 0, 12))
add_bed(hum * 0.6)
spin = np.clip((speed - 3) / 9, 0, 1)
f_whine = 140 + speed * 55
ph = 2 * np.pi * np.cumsum(f_whine) / SR
whine = (np.sin(ph) * 0.6 + np.sin(2.01 * ph) * 0.25 + np.sin(3.02 * ph) * 0.1) * spin ** 1.5 * 0.035
add_bed(whine)
air = bp(white, 400, 4000) * spin ** 2 * 0.03
add_bed(air)

# --- water sloshing while tumbling (low-passed noise, rhythmic with the drum turn)
water = env_from_states('water')
tumble = np.clip(speed / 1.3, 0, 1) * (1 - spin)
slosh_mod = 0.55 + 0.45 * np.sin(2 * np.pi * 0.7 * t) ** 2
slosh = bp(white, 120, 1400) * water * tumble * slosh_mod * 0.05
add_bed(slosh)

# --- spray hiss: water flung through the holes during spin
spray = hp(white, 2500) * spin * np.clip(water * 3, 0, 1) * 0.03
add_bed(spray)

# --- rattle: the washer shaking on the floor during spin
shake = env_from_states('shake')
rattle_mod = (np.abs(np.sin(2 * np.pi * 17 * t)) ** 8) * 0.8 + 0.2
rattle = bp(white, 180, 900) * shake * rattle_mod * 0.05
add_bed(rattle)

# --- one-shot sounds
def splash(v):
    L = int(0.45 * SR); n = rng.standard_normal(L)
    e = np.exp(-np.arange(L) / (0.09 * SR)) * (1 - np.exp(-np.arange(L) / (0.004 * SR)))
    body = bp(n, 250, 2600) * e
    drops = np.zeros(L)
    for _ in range(6):
        k = int(rng.uniform(0.04, 0.3) * SR); f = rng.uniform(900, 2200); l2 = int(0.05 * SR)
        drops[k:k + l2] += np.sin(2 * np.pi * np.linspace(f, f * 1.6, l2) * np.arange(l2) / SR) * np.exp(-np.arange(l2) / (0.012 * SR)) * 0.25
    return (body + drops) * (0.25 + 0.5 * v)
def whoosh():
    L = int(0.42 * SR); n = rng.standard_normal(L); out = np.zeros(L)
    seg = 64
    for i in range(0, L, seg):
        f = 300 + 3200 * (i / L) ** 1.5
        out[i:i + seg] = bp(n[max(0, i - 512):i + seg], f * 0.7, f * 1.3)[-seg:] if i > 0 else 0
    e = np.sin(np.pi * np.arange(L) / L) ** 2
    return out * e * 0.35
def hop_sound(v):
    L = int(0.14 * SR); k = np.arange(L) / SR
    boing = np.sin(2 * np.pi * np.cumsum(np.linspace(380, 820, L)) / SR) * np.exp(-k / 0.05) * 0.18
    L2 = int(0.22 * SR); k2 = np.arange(L2) / SR
    thud = (np.sin(2 * np.pi * 85 * k2) * np.exp(-k2 / 0.045) + lp(rng.standard_normal(L2), 400) * np.exp(-k2 / 0.03) * 0.5) * 0.35
    out = np.zeros(int(0.5 * SR)); out[:L] += boing * v; out[int(0.24 * SR):int(0.24 * SR) + L2] += thud * v
    return out
def thump(v):
    L = int(0.35 * SR); k = np.arange(L) / SR
    body = np.sin(2 * np.pi * (62 + 20 * v) * k) * np.exp(-k / 0.07)
    knock = lp(rng.standard_normal(L), 700) * np.exp(-k / 0.025) * 0.6
    panel = bp(rng.standard_normal(L), 900, 2400) * np.exp(-k / 0.04) * 0.08     # sheet-metal ring of the cabinet
    return (body + knock + panel) * (0.25 + 0.45 * v)
def chime():
    out = np.zeros(int(1.6 * SR))
    for i, f in enumerate([880, 1175, 1568]):
        L = int(0.9 * SR); k = np.arange(L) / SR
        tone = (np.sin(2 * np.pi * f * k) + 0.3 * np.sin(2 * np.pi * 2 * f * k)) * np.exp(-k / 0.35) * np.minimum(1, k / 0.005)
        s0 = int(i * 0.22 * SR); out[s0:s0 + L] += tone * 0.12
    return out
def door_tick():
    L = int(0.05 * SR); k = np.arange(L) / SR
    return hp(rng.standard_normal(L), 1500) * np.exp(-k / 0.006) * 0.3

for e in data['events']:
    et = e['t'] - t0
    if et < -0.05: continue
    if e['type'] == 'splash': place(splash(e.get('v', 0.6)), et, 0.9, rng.uniform(-0.4, 0.4))
    elif e['type'] == 'whoosh': place(whoosh(), max(0, et - 0.12), 0.9)
    elif e['type'] == 'thump': place(thump(e.get('v', 0.6)), et + 0.01, 0.8, rng.uniform(-0.2, 0.2))
    elif e['type'] == 'chime': place(chime(), et, 1.0)
place(door_tick(), 0.05, 0.6)

# --- master: gentle compression + limiter
peak = np.max(np.abs(mix)) + 1e-9
mix = np.tanh(mix / peak * 1.6) * 0.72
fade = int(0.6 * SR); mix[-fade:] *= np.linspace(1, 0, fade)[:, None]
wavfile.write(sys.argv[2], SR, (mix * 32767).astype(np.int16))
print('wrote', sys.argv[2], f'{dur:.1f}s', len(data['events']), 'events')

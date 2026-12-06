"""raw main render + PiP face-cam (rounded card, shown while she's off screen) + captions overlay + audio -> final mp4
usage: compose_pip.py BAKE_DIR main.mp4 pip.mp4 out.mp4"""
import sys, json, subprocess
from PIL import Image, ImageDraw
B, main, pip, out = sys.argv[1:5]
flags = [json.loads(l).get('pip', 0) for l in open(f'{B}/frames.jsonl')]
iv = []; s = None
for i, f in enumerate(flags + [0]):
    if f and s is None: s = i
    if not f and s is not None: iv.append((s, i - 1)); s = None
W, H, R, BW = 400, 533, 34, 8
m = Image.new('L', (W, H), 0); ImageDraw.Draw(m).rounded_rectangle((0, 0, W - 1, H - 1), R, fill=255); m.save(f'{B}/pip_mask.png')
fr = Image.new('RGBA', (W + 2 * BW, H + 2 * BW), (0, 0, 0, 0)); d = ImageDraw.Draw(fr)
d.rounded_rectangle((4, 8, W + 2 * BW - 1, H + 2 * BW - 1 + 4), R + BW, fill=(0, 0, 0, 90)); d.rounded_rectangle((0, 0, W + 2 * BW - 1, H + 2 * BW - 1), R + BW, fill=(255, 255, 255, 255)); fr.save(f'{B}/pip_frame.png')
en = '+'.join(f'between(t,{a / 30 - 0.001:.3f},{(b + 1) / 30 - 0.001:.3f})' for a, b in iv) or '0'
X, Y = 1080 - W - 2 * BW - 36, 120
fc = (f"[1:v]scale={W}:{H},format=rgba,setpts=PTS-STARTPTS[pv];[pv][3:v]alphamerge[pm];"
      f"[4:v]format=rgba[fr];[fr][pm]overlay={BW}:{BW}:shortest=1[card];"
      f"[0:v]setpts=PTS-STARTPTS[mv];[mv][card]overlay={X}:{Y}:enable='{en}':eof_action=pass[b2];"
      f"[2:v]scale=1080:1920:flags=lanczos[o];[b2][o]overlay=0:0:format=auto[v]")
cmd = ['ffmpeg', '-y', '-v', 'error', '-i', main, '-i', pip, '-i', f'{B}/overlay.mov', '-loop', '1', '-i', f'{B}/pip_mask.png', '-loop', '1', '-i', f'{B}/pip_frame.png',
       '-i', f'{B}/audio_mix.wav', '-filter_complex', fc, '-map', '[v]', '-map', '5:a', '-c:v', 'libx264', '-preset', 'veryfast', '-crf', '18', '-pix_fmt', 'yuv420p',
       '-c:a', 'aac', '-b:a', '192k', '-shortest', out]
r = subprocess.run(cmd, capture_output=True, text=True); print(r.stderr[-800:], 'intervals', iv)

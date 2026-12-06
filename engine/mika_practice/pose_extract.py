import mediapipe as mp, cv2, json, glob, numpy as np
fs = sorted(glob.glob('f_*.jpg'))
p = mp.solutions.pose.Pose(static_image_mode=False, model_complexity=1, smooth_landmarks=True, min_detection_confidence=0.4, min_tracking_confidence=0.4)
out = []; prev = None; cuts = []
for i, f in enumerate(fs):
    im = cv2.imread(f); g = cv2.cvtColor(cv2.resize(im, (66, 143)), cv2.COLOR_BGR2GRAY).astype(np.float32)
    if prev is not None and np.abs(g - prev).mean() > 28: cuts.append(i)
    prev = g
    r = p.process(cv2.cvtColor(im, cv2.COLOR_BGR2RGB))
    if r.pose_landmarks:
        out.append({'i': i, 'lm': [[l.x, l.y, l.z, l.visibility] for l in r.pose_landmarks.landmark], 'w': [[l.x, l.y, l.z] for l in r.pose_world_landmarks.landmark]})
    else: out.append({'i': i})
json.dump({'fps': 10, 'w': im.shape[1], 'h': im.shape[0], 'frames': out, 'cuts': cuts}, open('poses.json', 'w'))
print('detected', sum(1 for o in out if 'lm' in o), 'of', len(out), 'cuts', cuts)

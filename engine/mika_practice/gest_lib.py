import json, numpy as np
M=json.load(open('/home/claude/hostlab/mika_motion.json')); L=json.load(open('locals.json')); F=M['frames']
ok=np.zeros(M['n'],bool)
for k,f in enumerate(F):
    if 'w' not in f: continue
    w=np.array(f['w']); l=np.array(f['l'])
    up=(w[11]+w[12])/2-(w[23]+w[24])/2; up/=np.linalg.norm(up)
    if up[1]<0.88: continue
    if min(l[[11,12,13,14],2])<0.5: continue
    yaw=np.degrees(np.arctan2(-(w[23]-w[24])[2],(w[23]-w[24])[0]))
    if abs(yaw)>35: continue
    ok[k]=True
segs=[];k=0
while k<M['n']:
    if ok[k]:
        j=k
        while j<M['n'] and ok[j] and F[j]['s']==F[k]['s']: j+=1
        if j-k>=24: segs.append((k+4,j-4))
        k=j
    else: k+=1
print(len(segs), sum(b-a for a,b in segs)/30, segs)
BONES=['spine','chest','upperChest','neck','head','leftShoulder','rightShoulder','leftUpperArm','rightUpperArm','leftLowerArm','rightLowerArm','leftHand','rightHand']
lib=[{'src':[a,b],'q':[{bn:L[k-1][bn] for bn in BONES if bn in L[k-1]} for k in range(a,b)]} for a,b in segs]
json.dump({'bones':BONES,'clips':lib},open('/home/claude/hostlab/gesture_lib.json','w'))

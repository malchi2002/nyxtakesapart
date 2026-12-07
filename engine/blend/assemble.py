"""Build the Blender (Eevee) version of the episode from the three.js bake.
usage: python3 assemble.py BAKE_DIR VRM OUT_BLEND [render_test_frames...]"""
import os
import sys, json, math, os, time
sys.path.insert(0, '/home/claude/blend')
from common import setup
import bpy, numpy as np
from mathutils import Matrix, Vector, Quaternion
from bpy_extras import anim_utils

BAKE, VRM, OUT = sys.argv[1], sys.argv[2], sys.argv[3]
TESTS = [int(x) for x in sys.argv[4:]]
STYLE = os.environ.get('STYLE', 'mika')
t0 = time.time()
rest = json.load(open(f'{BAKE}/rest.json')); meta = json.load(open(f'{BAKE}/meta.json'))
frames = [json.loads(l) for l in open(f'{BAKE}/frames.jsonl')]
N = len(frames); FPS = meta['fps']
print('frames', N)

setup()
sc = bpy.context.scene
bpy.ops.import_scene.vrm(filepath=VRM)
arm = [o for o in bpy.data.objects if o.type == 'ARMATURE'][0]
vrm_objs = [o for o in bpy.data.objects]
bpy.ops.import_scene.gltf(filepath=f'{BAKE}/sets.glb')
set_objs = [o for o in bpy.data.objects if o not in vrm_objs]
print('imported', len(vrm_objs), len(set_objs), round(time.time() - t0, 1))

C = Matrix(((1, 0, 0, 0), (0, 0, -1, 0), (0, 1, 0, 0), (0, 0, 0, 1)))
Ci = C.inverted()
def M3(e): return Matrix(((e[0], e[4], e[8], e[12]), (e[1], e[5], e[9], e[13]), (e[2], e[6], e[10], e[14]), (e[3], e[7], e[11], e[15])))

def fcurves(idb):
    ad = idb.animation_data or idb.animation_data_create()
    if ad.action is None: ad.action = bpy.data.actions.new(idb.name + '_bake')
    if not hasattr(anim_utils, 'action_ensure_channelbag_for_slot'):
        return ad.action.fcurves                      # Blender 4.x
    if ad.action_slot is None:
        ad.action_slot = ad.action.slots.new(id_type=idb.id_type, name=idb.name)
    return anim_utils.action_ensure_channelbag_for_slot(ad.action, ad.action_slot).fcurves
def put(fcs, path, idx, frames_, values):
    fc = fcs.find(path, index=idx) or fcs.new(path, index=idx)
    k = len(frames_); fc.keyframe_points.add(k)
    co = np.empty(k * 2, np.float32); co[0::2] = frames_; co[1::2] = values
    fc.keyframe_points.foreach_set('co', co); fc.keyframe_points.foreach_set('interpolation', np.zeros(k, np.int32)); fc.update()

# ---------------- character bones ----------------
names = rest['rest'][0::2]; RW = [M3(e) for e in rest['rest'][1::2]]
pb = arm.pose.bones; bones = arm.data.bones; AW = arm.matrix_world.copy(); AWi = AW.inverted()
idx = {n: i for i, n in enumerate(names) if n in bones}
# calibrate: is Blender's rest = C*glTF rest, or turned 180 degrees about Z?
probe = [n for n in idx if 'Hand' in n or 'Head' in n][:4]
best = None
for A in (Matrix.Identity(4), Matrix.Rotation(math.pi, 4, 'Z')):
    err = sum(((A @ C @ RW[idx[n]]).translation - (AW @ bones[n].matrix_local).translation).length for n in probe)
    if best is None or err < best[0]: best = (err, A)
A = best[1]; print('calibration err', round(best[0], 4), 'rotated' if A != Matrix.Identity(4) else 'identity')
K = {n: (A @ C @ RW[i]).inverted() @ (AW @ bones[n].matrix_local) for n, i in idx.items()}
def depth(b):
    d = 0
    while b.parent: d += 1; b = b.parent
    return d
order = [b.name for b in sorted(bones, key=depth) if b.name in idx]
cache_pose = {}
# skip bones not in the bake (keep rest)
BW = np.array([f['bones'] for f in frames], np.float64).reshape(N, len(names), 16)
fcs = fcurves(arm)
fr_axis = np.arange(1, N + 1, dtype=np.float32)
for n in order:
    pbn = pb[n]; pbn.rotation_mode = 'QUATERNION'
    b = bones[n]; par = b.parent
    L = np.zeros((N, 3)); Q = np.zeros((N, 4)); S = np.zeros((N, 3))
    poses = {}
    prevq = None
    for f in range(N):
        W = M3(BW[f, idx[n]]); P = AWi @ (C @ W @ K[n])
        if par is not None and par.name in idx:
            PP = cache_pose[par.name][f]
            basis = (PP @ par.matrix_local.inverted() @ b.matrix_local).inverted() @ P
        else:
            basis = b.matrix_local.inverted() @ P
        l, q, s = basis.decompose()
        if prevq is not None and q.dot(prevq) < 0: q.negate()
        prevq = q; L[f] = l; Q[f] = q; S[f] = s; poses[f] = P
    cache_pose[n] = poses
    bp = f'pose.bones["{n}"]'
    for i in range(3): put(fcs, bp + '.location', i, fr_axis, L[:, i])
    for i in range(4): put(fcs, bp + '.rotation_quaternion', i, fr_axis, Q[:, i])
    for i in range(3): put(fcs, bp + '.scale', i, fr_axis, S[:, i])
print('bones keyed', len(order), round(time.time() - t0, 1))

# ---------------- face morphs ----------------
for mi, info in enumerate(rest['morph']):
    want = info['dict']
    for ob in vrm_objs:
        if ob.type != 'MESH' or not ob.data.shape_keys: continue
        kb = ob.data.shape_keys.key_blocks
        hits = [k for k in want if k in kb]
        if len(hits) < max(1, len(want) // 2): continue
        kfc = fcurves(ob.data.shape_keys)
        for kname, ki in want.items():
            if kname not in kb: continue
            vals = np.array([fr['morph'][mi][ki] if mi < len(fr['morph']) else 0 for fr in frames], np.float32)
            if vals.max() < 1e-3: continue
            put(kfc, f'key_blocks["{kname}"].value', 0, fr_axis, vals)
        print('morph', ob.name, len(hits))

# host visibility
host = np.array([fr['host'] for fr in frames], np.float32)
for ob in vrm_objs:
    if ob.type in ('MESH', 'ARMATURE'):
        f2 = fcurves(ob); put(f2, 'hide_render', 0, fr_axis, 1 - host); put(f2, 'hide_viewport', 0, fr_axis, 1 - host)

# ---------------- set objects: flatten, then key the ones that move/blink ----------------
byname = {o.name: o for o in set_objs}
for o in set_objs:
    mw = o.matrix_world.copy(); o.parent = None; o.matrix_world = mw
tracks = {}
for f, fr in enumerate(frames):
    for nm, rec in fr['ob'].items(): tracks.setdefault(nm, []).append((f, rec))
moving = 0
for nm, seq in tracks.items():
    o = byname.get(nm)
    if o is None: continue
    first = seq[0][1]
    mats = [C @ M3(r[:16]) @ Ci for _, r in seq]
    o.rotation_mode = 'QUATERNION'
    o.matrix_world = mats[0]
    vis = [r[16] for _, r in seq]
    fs = np.array([f + 1 for f, _ in seq], np.float32)
    f2 = fcurves(o)
    if len(seq) > 1:
        moving += 1
        L = np.array([m.decompose()[0] for m in mats]); Qs = []; pq = None
        for m in mats:
            q = m.decompose()[1]
            if pq is not None and q.dot(pq) < 0: q.negate()
            pq = q; Qs.append(q)
        Qs = np.array(Qs); S = np.array([m.decompose()[2] for m in mats])
        for i in range(3): put(f2, 'location', i, fs, L[:, i])
        for i in range(4): put(f2, 'rotation_quaternion', i, fs, Qs[:, i])
        for i in range(3): put(f2, 'scale', i, fs, S[:, i])
    hv = 1 - np.array(vis, np.float32)
    if hv.any() or len(seq) > 1:
        put(f2, 'hide_render', 0, fs, hv); put(f2, 'hide_viewport', 0, fs, hv)
    if o.type == 'LIGHT':
        put(fcurves(o.data), 'energy', 0, fs, np.array([r[17] for _, r in seq], np.float32) * 25)
print('objects keyed', moving, round(time.time() - t0, 1))

# ---------------- dynamic materials ----------------
mtracks = {}
for f, fr in enumerate(frames):
    for nm, rec in fr['mt'].items(): mtracks.setdefault(nm, []).append((f, rec))
for nm, seq in mtracks.items():
    if len(seq) < 2: continue
    mat = bpy.data.materials.get(nm)
    if not mat or not mat.node_tree: continue
    fs = np.array([f + 1 for f, _ in seq], np.float32); mfc = fcurves(mat.node_tree)
    for node in mat.node_tree.nodes:
        for inp in node.inputs:
            if inp.is_linked: continue
            if inp.name in ('Base Color', 'Color', 'Emission Color') and hasattr(inp, 'default_value') and len(inp.default_value) == 4:
                src = 3 if inp.name == 'Emission Color' and node.type == 'BSDF_PRINCIPLED' else 0
                for c in range(3):
                    v = np.array([r[src + c] for _, r in seq], np.float32)
                    v = np.where(v <= 0.04045, v / 12.92, ((v + 0.055) / 1.055) ** 2.4) if False else v   # three colors are already linear
                    put(mfc, f'nodes["{node.name}"].inputs[{inp.identifier!r}].default_value'.replace("'", '"') if False else f'nodes["{node.name}"].inputs[{list(node.inputs).index(inp)}].default_value', c, fs, v)
            if inp.name == 'Alpha':
                put(mfc, f'nodes["{node.name}"].inputs[{list(node.inputs).index(inp)}].default_value', 0, fs, np.array([r[6] for _, r in seq], np.float32))
print('materials keyed', round(time.time() - t0, 1))

# ---------------- pixel textures: upscale x16 (nearest) and filter linearly -> crisp blocks, no shimmering when the camera moves ----------------
done = set()
for m in bpy.data.materials:
    if not m.node_tree or m.name.startswith('MToon') or m in []: continue
    for nd in m.node_tree.nodes:
        if nd.type == 'TEX_IMAGE' and nd.image and nd.interpolation == 'Closest' and max(nd.image.size) <= 64:
            im = nd.image
            if im.name not in done:
                w, h = im.size; px = np.array(im.pixels[:], np.float32).reshape(h, w, 4)
                big = np.repeat(np.repeat(px, 16, 0), 16, 1)
                nb = bpy.data.images.new(im.name + '_x16', w * 16, h * 16, alpha=True); nb.pixels.foreach_set(big.ravel()); nb.pack()
                try: nb.colorspace_settings.name = im.colorspace_settings.name
                except Exception: pass
                done.add(im.name); im['x16'] = nb.name
            nd.image = bpy.data.images[im['x16']] if 'x16' in im else nd.image
            nd.interpolation = 'Linear'
print('upscaled pixel textures', len(done))
# ---------------- wood: smooth hand-painted planks / bark / log ends instead of blocky 16px game textures ----------------
from scipy.ndimage import gaussian_filter
def _noise(shape, sig, rs):
    n = rs.standard_normal(shape); n = gaussian_filter(n, sig, mode='wrap'); return n / (n.std() + 1e-6)
def paint_wood(kind, base, S=512, seed=1):
    rs = np.random.default_rng(seed); y, x = np.mgrid[0:S, 0:S] / S; base = np.array(base, np.float32)
    if kind == 'planks':
        NP = 4; band = (y * NP) % 1.0; idx = np.floor(y * NP).astype(int)
        tone = 1 + 0.07 * rs.standard_normal(NP + 1)[idx]
        warp = _noise((S, S), (6, 40), rs) * 0.02
        grain = 0.5 + 0.5 * np.sin((y * NP * 7 + warp * 30 + _noise((S, S), (2, 60), rs) * 0.4) * 2 * np.pi)
        v = tone * (0.9 + 0.12 * grain) * (1 + 0.05 * _noise((S, S), 3, rs))
        gap = np.exp(-((np.minimum(band, 1 - band)) / 0.022) ** 2); v *= 1 - 0.45 * gap
        v *= 1 + 0.06 * np.clip((band - 0.08) / 0.2, 0, 1) * (1 - band)                   # soft rounded top of each board
        seam_x = (np.array([0.3, 0.75, 0.1, 0.55, 0.9])[idx] - x) % 1.0
        v *= 1 - 0.35 * np.exp(-(np.minimum(seam_x, 1 - seam_x) / 0.008) ** 2)
    elif kind == 'bark':
        warp = _noise((S, S), (40, 4), rs)
        v = 0.88 + 0.16 * np.sin((x * 9 + warp * 0.25) * 2 * np.pi) * (0.6 + 0.4 * _noise((S, S), (30, 3), rs))
        v *= 1 - 0.25 * np.clip(_noise((S, S), (25, 2), rs) - 1.2, 0, 1)
    else:   # log end: rings
        r = np.hypot(x - 0.5, y - 0.5) + _noise((S, S), 20, rs) * 0.01
        v = 0.92 + 0.1 * np.sin(r * 2 * np.pi * 9); v *= np.where(r > 0.44, 0.75, 1.0)
    col = np.clip(base[None, None, :] * v[..., None], 0, 1)
    return np.concatenate([col, np.ones((S, S, 1), np.float32)], -1)
def wood_kind(px):
    g = px[..., :3].mean(-1); hsv_m = px[..., :3].reshape(-1, 3).mean(0)
    import colorsys; hh, ss, vv = colorsys.rgb_to_hsv(*hsv_m)
    if not (0.04 < hh < 0.13 and ss > 0.4): return None
    rows, cols = g.mean(1), g.mean(0)
    if rows.std() > 2.2 * cols.std() and rows.std() > 0.03: return 'planks'
    if cols.std() > 2.2 * rows.std() and cols.std() > 0.03: return 'bark'
    c = g[g.shape[0] // 4: 3 * g.shape[0] // 4, g.shape[1] // 4: 3 * g.shape[1] // 4].mean(); e = np.concatenate([g[0], g[-1], g[:, 0], g[:, -1]]).mean()
    if abs(c - e) > 0.06 and min(rows.std(), cols.std()) > 0.02: return 'ring'
    return None
WOOD = os.environ.get('WOOD', 'painted'); wood_done = {}
if WOOD == 'painted':
    for m in bpy.data.materials:
        if not m.node_tree or m.name.startswith('MToon'): continue
        for nd in m.node_tree.nodes:
            if nd.type != 'TEX_IMAGE' or not nd.image or not nd.image.name.endswith('_x16'): continue
            src = bpy.data.images.get(nd.image.name[:-4])
            if src is None: continue
            if src.name not in wood_done:
                w, h = src.size; px = np.array(src.pixels[:], np.float32).reshape(h, w, 4)[::-1]
                kd = wood_kind(px); wood_done[src.name] = None
                if kd:
                    base = px[..., :3].reshape(-1, 3).mean(0) * 1.04
                    arr = paint_wood(kd, base, seed=len(wood_done))[::-1]
                    ni = bpy.data.images.new(src.name + '_wood', 512, 512, alpha=True); ni.pixels.foreach_set(arr.astype(np.float32).ravel()); ni.pack()
                    try: ni.colorspace_settings.name = src.colorspace_settings.name
                    except Exception: pass
                    wood_done[src.name] = ni; print('wood', src.name, kd)
            if wood_done.get(src.name): nd.image = wood_done[src.name]; nd.interpolation = 'Linear'


# ---------------- soft contact: skin/clothes give way where her hands and forearms press ----------------
def presser_points(side):
    me = bpy.data.meshes.new(f'Presser_{side}'); pts = []
    for bname, n in ((f'J_Bip_{side}_LowerArm', 6), (f'J_Bip_{side}_Hand', 3)):
        b = arm.data.bones.get(bname)
        if not b: continue
        h, t = b.head_local, b.tail_local
        for i in range(n): pts.append(((bname, (i + 0.5) / n), h + (t - h) * ((i + 0.5) / n)))
    me.from_pydata([AW @ p for _, p in pts], [], []); me.update()
    ob = bpy.data.objects.new(f'Presser_{side}', me); sc.collection.objects.link(ob); ob.parent = arm
    mod = ob.modifiers.new('Armature', 'ARMATURE'); mod.object = arm
    for vi, ((bname, _), _) in enumerate(pts): ob.vertex_groups.get(bname) or ob.vertex_groups.new(name=bname); ob.vertex_groups[bname].add([vi], 1.0, 'REPLACE')
    ob.hide_render = True; ob.display_type = 'WIRE'
    return ob
def dent_group(body_ob, side):
    vg = body_ob.vertex_groups.new(name=f'DentMask_{side}')
    own = [g.index for g in body_ob.vertex_groups if g.name.startswith(f'J_Bip_{side}_') and any(k in g.name for k in ('Shoulder', 'Arm', 'Hand', 'Thumb', 'Index', 'Middle', 'Ring', 'Little'))]
    for v in body_ob.data.vertices:
        w_own = sum(g.weight for g in v.groups if g.group in own)
        vg.add([v.index], max(0.0, 1.0 - w_own * 1.5), 'REPLACE')
def dent_tree(name, presser, mask, radius=0.045, depth=0.7):
    ng = bpy.data.node_groups.new(name, 'GeometryNodeTree')
    ng.interface.new_socket('Geometry', in_out='INPUT', socket_type='NodeSocketGeometry'); ng.interface.new_socket('Geometry', in_out='OUTPUT', socket_type='NodeSocketGeometry')
    N = ng.nodes; L = ng.links
    gi = N.new('NodeGroupInput'); go = N.new('NodeGroupOutput')
    oi = N.new('GeometryNodeObjectInfo'); oi.inputs['Object'].default_value = presser; oi.transform_space = 'RELATIVE'
    prox = N.new('GeometryNodeProximity'); prox.target_element = 'POINTS'
    pos = N.new('GeometryNodeInputPosition'); nat = N.new('GeometryNodeInputNamedAttribute'); nat.data_type = 'FLOAT'; nat.inputs['Name'].default_value = mask
    sub = N.new('ShaderNodeVectorMath'); sub.operation = 'SUBTRACT'
    nrm = N.new('ShaderNodeVectorMath'); nrm.operation = 'NORMALIZE'
    amt = N.new('ShaderNodeMath'); amt.operation = 'SUBTRACT'; amt.inputs[0].default_value = radius
    clamp = N.new('ShaderNodeMath'); clamp.operation = 'MAXIMUM'; clamp.inputs[1].default_value = 0.0
    k = N.new('ShaderNodeMath'); k.operation = 'MULTIPLY'; k.inputs[1].default_value = depth
    km = N.new('ShaderNodeMath'); km.operation = 'MULTIPLY'
    sc_ = N.new('ShaderNodeVectorMath'); sc_.operation = 'SCALE'
    sp = N.new('GeometryNodeSetPosition')
    L.new(oi.outputs['Geometry'], prox.inputs[0])
    L.new(pos.outputs[0], sub.inputs[0]); L.new(prox.outputs['Position'], sub.inputs[1]); L.new(sub.outputs[0], nrm.inputs[0])
    L.new(prox.outputs['Distance'], amt.inputs[1]); L.new(amt.outputs[0], clamp.inputs[0]); L.new(clamp.outputs[0], k.inputs[0])
    L.new(k.outputs[0], km.inputs[0]); L.new(nat.outputs[0] if 'Attribute' not in nat.outputs else nat.outputs['Attribute'], km.inputs[1])
    L.new(nrm.outputs[0], sc_.inputs[0]); L.new(km.outputs[0], sc_.inputs['Scale'])
    L.new(gi.outputs[0], sp.inputs['Geometry']); L.new(sc_.outputs[0], sp.inputs['Offset']); L.new(sp.outputs[0], go.inputs[0])
    return ng
body_ob = next((o for o in vrm_objs if o.type == 'MESH' and o.name.startswith('Body')), None)
if body_ob:
    for side in ('L', 'R'):
        pr = presser_points(side); dent_group(body_ob, side)
        md = body_ob.modifiers.new(f'SoftContact_{side}', 'NODES'); md.node_group = dent_tree(f'SoftContact_{side}', pr, f'DentMask_{side}')
        arm_i = [i for i, m in enumerate(body_ob.modifiers) if m.type == 'ARMATURE'][0]
        with bpy.context.temp_override(object=body_ob, active_object=body_ob):
            bpy.ops.object.modifier_move_to_index(modifier=md.name, index=arm_i + 1)
    print('soft contact on', body_ob.name, [m.name for m in body_ob.modifiers])

# ---------------- camera ----------------
cam_data = bpy.data.cameras.new('Cam'); cam = bpy.data.objects.new('Cam', cam_data); sc.collection.objects.link(cam); sc.camera = cam
cam_data.sensor_fit = 'VERTICAL'; cam_data.clip_start = 0.02; cam_data.clip_end = 200
cfc = fcurves(cam); dfc = fcurves(cam_data); cam.rotation_mode = 'QUATERNION'
CL, CQ, FV = [], [], []; pq = None
for fr in frames:
    m = C @ M3(fr['cam']); l, q, _ = m.decompose()
    if pq is not None and q.dot(pq) < 0: q.negate()
    pq = q; CL.append(l); CQ.append(q); FV.append(math.radians(fr['fov']))
CL = np.array(CL); CQ = np.array(CQ)
for i in range(3): put(cfc, 'location', i, fr_axis, CL[:, i])
for i in range(4): put(cfc, 'rotation_quaternion', i, fr_axis, CQ[:, i])
cam_data.sensor_height = 24.0
put(dfc, 'lens', 0, fr_axis, np.array([12.0 / math.tan(v / 2) for v in FV], np.float32))

# ---------------- PiP face-cam: second camera on her in the workshop corner + its own (linked) scene ----------------
pip_d = bpy.data.cameras.new('PipCam'); pip = bpy.data.objects.new('PipCam', pip_d); sc.collection.objects.link(pip)
pip_d.sensor_fit = 'VERTICAL'; pip_d.sensor_height = 24.0; pip_d.lens = 12.0 / math.tan(math.radians(30) / 2); pip_d.clip_start = 0.02
pp = C @ Vector((220 + 0.06, 1.39, 0.62)); pt = C @ Vector((220 + 0.0, 1.31, -0.35))
pip.location = pp; pip.rotation_mode = 'QUATERNION'; pip.rotation_quaternion = (pt - pp).to_track_quat('-Z', 'Y')
PIPF = np.array([fr.get('pip', 0) for fr in frames], np.float32)
# ---------------- light: sun follows each set + sky world ----------------
sun_d = bpy.data.lights.new('Sun', 'SUN'); sun_d.energy = 1.9; sun_d.angle = math.radians(3.5); sun_d.color = (1.0, 0.95, 0.88)
sun = bpy.data.objects.new('Sun', sun_d); sc.collection.objects.link(sun); sun.rotation_mode = 'QUATERNION'
SQ = []; pq = None
for fr in frames:
    k = fr['key']; p = C @ Vector(k[:3]); tgt = C @ Vector(k[3:]); d = (tgt - p).normalized()
    q = d.to_track_quat('-Z', 'Y')
    if pq is not None and q.dot(pq) < 0: q.negate()
    pq = q; SQ.append(q)
SQ = np.array(SQ); sfc = fcurves(sun)
for i in range(4): put(sfc, 'rotation_quaternion', i, fr_axis, SQ[:, i])
world = bpy.data.worlds.new('World'); sc.world = world; world.use_nodes = True
bgn = world.node_tree.nodes['Background']; bgn.inputs[1].default_value = 0.5
wfc = fcurves(world.node_tree)
bg = np.array([fr['bg'] or [0.6, 0.75, 0.9] for fr in frames], np.float32)
for c in range(3): put(wfc, 'nodes["Background"].inputs[0].default_value', c, fr_axis, bg[:, c])

# delete shirt faces whose texture is fully cut away (sleeves/neck): Eevee's alpha dither leaves lace there
import bmesh
for o in vrm_objs:
    if o.type != 'MESH': continue
    idxs = [i for i, m in enumerate(o.data.materials) if m and 'Onepiece_00_CLOTH_01' in m.name and not m.name.startswith('MToon')]
    if not idxs: continue
    img = None
    for m in [o.data.materials[i] for i in idxs]:
        img = m.vrm_addon_extension.mtoon1.pbr_metallic_roughness.base_color_texture.index.source or img
    if img is None: continue
    W, H = img.size; px = np.array(img.pixels[:], np.float32).reshape(H, W, 4)
    bm = bmesh.new(); bm.from_mesh(o.data); uvl = bm.loops.layers.uv.active; kill = []
    for f in bm.faces:
        if f.material_index not in idxs: continue
        al = [px[min(H - 1, int((l[uvl].uv.y % 1) * H)), min(W - 1, int((l[uvl].uv.x % 1) * W)), 3] for l in f.loops]
        if max(al) < 0.5: kill.append(f)
    bmesh.ops.delete(bm, geom=kill, context='FACES'); bm.to_mesh(o.data); bm.free(); print('cut faces', o.name, len(kill))
# body skin is solid everywhere (its texture has holes under the clothes; three.js used a flat tone too)
for m in bpy.data.materials:
    if 'Body_00_SKIN' in m.name and not m.name.startswith('MToon Outline'):
        try:
            mt = m.vrm_addon_extension.mtoon1; mt.alpha_mode = 'OPAQUE'
            fimg = None
            for fm in bpy.data.materials:
                if 'Face_00_SKIN' in fm.name and not fm.name.startswith('MToon'): fimg = fm.vrm_addon_extension.mtoon1.pbr_metallic_roughness.base_color_texture.index.source
            fa = np.array(fimg.pixels[:], np.float32).reshape(-1, 4)
            sel = (fa[:, 3] > 0.98) & (fa[:, 0] > 0.78) & (fa[:, 0] >= fa[:, 1]) & (fa[:, 1] >= fa[:, 2]) & (fa[:, 0] - fa[:, 2] < 0.28)
            sk = np.median(fa[sel][:, :3], 0) * (np.array([1.0, 0.95, 0.92]) if STYLE in ('mika', 'seidon') else 1.0)   # warmer, peachier skin          # Blender image pixels are linear-ish for sRGB images? convert below
            lin = [((c + 0.055) / 1.055) ** 2.4 if c > 0.04045 else c / 12.92 for c in sk]
            mt.pbr_metallic_roughness.base_color_texture.index.source = None
            mt.pbr_metallic_roughness.base_color_factor = (*lin, 1.0)
            ext = mt.extensions.vrmc_materials_mtoon; ext.shade_multiply_texture.index.source = None
            ext.shade_color_factor = (lin[0] * 0.93, lin[1] * 0.74, lin[2] * 0.72) if STYLE in ('mika', 'seidon') else tuple(c * 0.86 for c in lin)
            print('skin tone', sk)
        except Exception as ex: print('skin', ex)
# no outline shell on the cut-away shirt / flap (it renders as black flaps where the alpha cut is)
for m in bpy.data.materials:
    if any(k in m.name for k in ('Onepiece', 'BibFlap')) and not m.name.startswith('MToon Outline'):
        if 'Onepiece' in m.name:
            try: m.vrm_addon_extension.mtoon1.double_sided = False
            except Exception as ex: print('ds', ex)
            m.use_backface_culling = True
        try: m.vrm_addon_extension.mtoon1.extensions.vrmc_materials_mtoon.outline_width_mode = 'none'
        except Exception as ex: print('outline', m.name, ex)
for o in vrm_objs:
    for md in list(getattr(o, 'modifiers', [])):
        if md.type == 'NODES' and md.node_group and 'Outline' in md.node_group.name:
            mats_here = [m.name for m in o.data.materials if m]
            pass
# ---------------- reference-reel look: pixel-art textures on the body + clothes, flat bright toon shading, no outlines ----------------
STYLE = os.environ.get('STYLE', 'mika')
if STYLE in ('mika', 'seidon'):
    PIX = int(os.environ.get('PIX', '16')); pdone = {}
    for m in bpy.data.materials:
        if m.name.startswith('MToon Outline'): continue
        try: mt = m.vrm_addon_extension.mtoon1
        except Exception: continue
        if not mt.enabled if hasattr(mt, 'enabled') else False: continue
        ext = mt.extensions.vrmc_materials_mtoon
        try:
            if STYLE == 'seidon':          # thin dark ink line around every shape, like hand-drawn pixel art
                ext.outline_width_mode = 'worldCoordinates'; ext.outline_width_factor = 0.0045; ext.outline_color_factor = (0.07, 0.05, 0.05); ext.outline_lighting_mix_factor = 0.0
            else: ext.outline_width_mode = 'none'
        except Exception as ex: print('outline', ex)
        if m.name.startswith('Nyx2_'): continue  # already hand-made pixel art
        if 'SKIN' in m.name: continue          # skin keeps the tuned flat tone (toon edits made it render pure white)
        if any(k in m.name for k in ('FACE', 'Face', 'EYE', 'Eye', 'Brow', 'MOUTH', 'Mouth')):   # face keeps its own painted shading, just warmer
            try: mt.pbr_metallic_roughness.base_color_factor = (1.0, 0.94, 0.9, 1.0)
            except Exception: pass
            continue
        face_like = False
        if any(k in m.name for k in ('HAIR', 'Hair')):
            try: ext.matcap_factor = (0.0, 0.0, 0.0); ext.matcap_texture.index.source = None
            except Exception: pass
        # flat toon: hard light/shadow edge, shadows only a touch darker and warmer than the lit colour, no rim glow
        try:
            ext.shading_toony_factor = 0.95; ext.shading_shift_factor = -0.25
            bc = mt.pbr_metallic_roughness.base_color_factor
            ext.shade_color_factor = (bc[0] * 0.86, bc[1] * 0.8, bc[2] * 0.82)
            ext.rim_lighting_mix_factor = 0.0; ext.parametric_rim_color_factor = (0, 0, 0)
            ext.gi_equalization_factor = 0.95
        except Exception as ex: print('toon', m.name, ex)
        if 'Body_00_SKIN' in m.name:           # keep skin from blowing out to white under the brighter look
            bc = mt.pbr_metallic_roughness.base_color_factor; mt.pbr_metallic_roughness.base_color_factor = (bc[0] * 0.74, bc[1] * 0.6, bc[2] * 0.54, 1.0)
            ext.shade_color_factor = (bc[0] * 0.74 * 0.86, bc[1] * 0.6 * 0.74, bc[2] * 0.54 * 0.74)
        if face_like: continue
        im = mt.pbr_metallic_roughness.base_color_texture.index.source
        if im is not None and max(im.size) < 256:          # small textures (collar, pocket, buttons): shadow side uses the same texture
            try: ext.shade_multiply_texture.index.source = im
            except Exception as ex: print('shade small', ex)
        if im is None or max(im.size) < 256: continue
        if im.name not in pdone:
            w, h = im.size; px = np.array(im.pixels[:], np.float32).reshape(h, w, 4)
            sw, sh = w // PIX, h // PIX
            small = px[:sh * PIX, :sw * PIX].reshape(sh, PIX, sw, PIX, 4)
            a = small[..., 3:4]; col = (small[..., :3] * a).sum((1, 3)) / np.maximum(a.sum((1, 3)), 1e-6); al = a.mean((1, 3))
            al = np.where(al > 0.5, 1.0, 0.0)                                  # crisp cut-out edges, like pixel art
            lum = col.mean(-1, keepdims=True); col = np.clip(lum + (col - lum) * float(os.environ.get('SAT', '1.2')), 0, 1)   # bolder, more saturated colours
            col = np.clip((col - 0.5) * 1.08 + 0.5 + 0.02, 0, 1)
            if any(k in m.name for k in ('HAIR', 'Hair')):       # hair: flat painted bands instead of a smooth glossy gradient
                lv = col.max(-1, keepdims=True); q = np.round(lv * 5) / 5; col = np.clip(col * (q / np.maximum(lv, 1e-4)), 0, 1)
            pix = np.concatenate([col, al], -1)
            big = np.repeat(np.repeat(pix, PIX, 0), PIX, 1)
            nb_ = bpy.data.images.new(im.name + '_pix', sw * PIX, sh * PIX, alpha=True); nb_.pixels.foreach_set(big.astype(np.float32).ravel()); nb_.pack()
            try: nb_.colorspace_settings.name = im.colorspace_settings.name
            except Exception: pass
            pdone[im.name] = nb_
        mt.pbr_metallic_roughness.base_color_texture.index.source = pdone[im.name]
        try: ext.shade_multiply_texture.index.source = pdone[im.name]      # shadow side = same pixel texture, a touch darker
        except Exception as ex: print('shade tex', ex)
    print('pixelated', len(pdone))
# ---------------- render settings: Eevee with ray tracing ----------------
sc.render.engine = 'BLENDER_EEVEE' if 'BLENDER_EEVEE' in [e.identifier for e in bpy.types.RenderSettings.bl_rna.properties['engine'].enum_items] else 'BLENDER_EEVEE_NEXT'
ee = sc.eevee
for k, v in dict(use_raytracing=True, ray_tracing_method='SCREEN', use_shadows=True, shadow_ray_count=3, shadow_step_count=8, use_fast_gi=True,
                 fast_gi_method='GLOBAL_ILLUMINATION', taa_render_samples=32, shadow_resolution_scale=1.0, use_shadow_jitter_viewport=True).items():
    try: setattr(ee, k, v)
    except Exception as ex: print('eevee', k, ex)
try: ee.ray_tracing_options.resolution_scale = '1'
except Exception: pass
sc.view_settings.view_transform = 'Standard'; sc.view_settings.look = 'None'; sc.view_settings.exposure = -0.2
if STYLE == 'seidon':           # low-res, aliased render that gets pixel-upscaled + palette-reduced afterwards
    sc.view_settings.exposure = 0.1; sun_d.energy = 1.9; sun_d.angle = math.radians(4); bgn.inputs[1].default_value = 0.95; sun_d.color = (1.0, 0.92, 0.8)
    try: sc.view_settings.look = 'Medium Contrast'
    except Exception as ex: print('look', ex)
    sc.eevee.taa_render_samples = 16
    try: sc.render.filter_size = 0.0
    except Exception: pass
if STYLE == 'mika':
    sc.view_settings.exposure = 0.0
    try: sc.view_settings.look = 'Medium High Contrast'
    except Exception as ex: print('look', ex)
    sun_d.energy = 1.7; sun_d.angle = math.radians(12); bgn.inputs[1].default_value = 1.05
    for fc_ in (wfc.values() if isinstance(wfc, dict) else []): pass
sc.render.resolution_x, sc.render.resolution_y = (360, 640) if STYLE == 'seidon' else (1080, 1920); sc.render.resolution_percentage = 100
sc.render.fps = FPS; sc.frame_start = 1; sc.frame_end = N
sc.render.film_transparent = False
for o in set_objs + vrm_objs:
    if o.type == 'MESH':
        for m in o.data.materials:
            if m and hasattr(m, 'surface_render_method'): pass
# output: H.264 MP4 next to the .blend
if hasattr(sc.render.image_settings, 'media_type'): sc.render.image_settings.media_type = 'VIDEO'
try:
    sc.render.image_settings.file_format = 'FFMPEG'; sc.render.ffmpeg.format = 'MPEG4'; sc.render.ffmpeg.codec = 'H264'
    sc.render.ffmpeg.constant_rate_factor = 'HIGH'; sc.render.ffmpeg.ffmpeg_preset = 'GOOD'
except Exception as ex: print('ffmpeg', ex)
sc.render.filepath = os.environ.get('RNAME', '//Nyx_microwave_seidon_' if STYLE == 'seidon' else '//Nyx_microwave_blender_')
# Blender 4.4: make sure every animated ID points at its action's slot
for coll in (bpy.data.objects, bpy.data.cameras, bpy.data.lights, bpy.data.worlds, bpy.data.shape_keys, bpy.data.materials, bpy.data.node_groups):
    for idb in coll:
        trees = [idb] + ([idb.node_tree] if hasattr(idb, 'node_tree') and idb.node_tree else [])
        for x in trees:
            ad = x.animation_data
            if ad and ad.action and hasattr(ad, 'action_slot') and ad.action_slot is None and len(ad.action.slots):
                ad.action_slot = ad.action.slots[0]
# linked scene for the PiP pass (same objects/animation, its own camera + size + output)
pipsc = sc.copy(); pipsc.name = 'PiP'
pipsc.camera = pip; pipsc.render.resolution_x, pipsc.render.resolution_y = (180, 240) if STYLE == 'seidon' else (540, 720)
pipsc.render.filepath = os.environ.get('RNAME', '//Nyx_microwave_seidon_' if STYLE == 'seidon' else '//Nyx_microwave_') + 'pip_'
bpy.ops.file.pack_all()
bpy.ops.wm.save_as_mainfile(filepath=OUT, compress=True)
print('saved', OUT, round(time.time() - t0, 1))

if TESTS:
    if hasattr(sc.render.image_settings, 'media_type'): sc.render.image_settings.media_type = 'IMAGE'
    sc.render.image_settings.file_format = 'PNG'; sc.render.resolution_percentage = 100 if STYLE == 'seidon' else 30
    for f in TESTS:
        sc.frame_set(f); sc.render.filepath = f'/home/claude/blend/test_{f:04d}.png'
        t1 = time.time(); bpy.ops.render.render(write_still=True); print('test frame', f, round(time.time() - t1, 1))

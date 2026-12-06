"""Build nyx_v2.vrm: clean shoulders/neckline in geometry, one skin tone, cartoon cel shading, bigger eyes,
realistic hair springs, folded bib corner + torn strap as real boned meshes with spring physics."""
import math, numpy as np
from common import *
from mathutils import Vector
from PIL import Image as PILImage

OUT = '/home/claude/blend/nyx_v6.vrm'
arm = load()
ext = arm.data.vrm_addon_extension
body = bpy.data.objects['Body']; face = bpy.data.objects['Face']; hair = bpy.data.objects['Hair']

def img_np(img):
    a = np.array(img.pixels[:], dtype=np.float32).reshape(img.size[1], img.size[0], 4)
    return a[::-1]  # top-down rows
def np_img(img, a):
    img.pixels.foreach_set(np.ascontiguousarray(a[::-1]).ravel()); img.update(); img.pack()
def mat_img(m): return m.vrm_addon_extension.mtoon1.pbr_metallic_roughness.base_color_texture.index.source

mats = {m.name.split(' (')[0]: m for m in bpy.data.materials}
top_mat = mats['N00_010_01_Onepiece_00_CLOTH_01']; top_img = mat_img(top_mat); TOP = img_np(top_img)

# ---------- 1) geometry: remove the flaring cap sleeves + cut a rounded scoop neckline ----------
import bmesh
bpy.context.view_layer.objects.active = body
bm = bmesh.new(); bm.from_mesh(body.data); uvl = bm.loops.layers.uv.active
cloth_idx = {i for i, m in enumerate(body.data.materials) if m and 'Onepiece' in m.name}
kill = []
for f in bm.faces:
    if f.material_index not in cloth_idx: continue
    us = [l[uvl].uv for l in f.loops]; u = sum(x.x for x in us) / len(us); v = sum(x.y for x in us) / len(us)
    px, py = (u % 1) * 2048, (1 - (v % 1)) * 2048
    sleeve = py < 215 and (px < 470 or px > 1580)
    e = ((px - 1027) / 118) ** 2 + ((py - 232) / 170) ** 2
    scoop = False
    if e < 1 and 905 < px < 1150:
        c = TOP[int(min(2047, py)), int(min(2047, px))]
        scoop = c[0] > 0.66 and (c[0] - c[2]) < 0.16      # light shirt texel, not denim strap
    pass
bmesh.ops.delete(bm, geom=kill, context='FACES'); bm.to_mesh(body.data); bm.free()
print('deleted cloth faces', len(kill))

# sleeves + scoop neckline cut in the texture alpha (smooth edge) instead of deleting faces (jagged teeth)
TOP[:215, :470, 3] = 0; TOP[:215, 1580:, 3] = 0
_yy, _xx = np.mgrid[0:420, 905:1150]
_e = ((_xx - 1027) / 118) ** 2 + ((_yy - 232) / 170) ** 2
_reg = TOP[0:420, 905:1150]; _light = (_reg[..., 0] > 0.66) & ((_reg[..., 0] - _reg[..., 2]) < 0.16)
_reg[..., 3] = np.where((_e < 1) & _light, 0, _reg[..., 3]); TOP[0:420, 905:1150] = _reg
_mt = top_mat.vrm_addon_extension.mtoon1; _mt.alpha_mode = 'MASK'; _mt.alpha_cutoff = 0.5
try: _mt.extensions.vrmc_materials_mtoon.outline_width_mode = 'none'
except Exception as ex: print('outline', ex)
# (step 2 moved below: rolled bib fold + shirt print, painted after the geometry is mapped)

# ---------- 3) one skin tone: body skin texture matched to the face skin ----------
def skin_median(a):
    m = (a[..., 3] > 0.98) & (a[..., 0] > 0.78) & (a[..., 0] >= a[..., 1]) & (a[..., 1] >= a[..., 2]) & ((a[..., 0] - a[..., 2]) < 0.28)
    return np.median(a[m][:, :3], 0)
fimg = mat_img(mats['N00_000_00_Face_00_SKIN']); bimg = mat_img(mats['N00_000_00_Body_00_SKIN'])
F = img_np(fimg); B = img_np(bimg)
fs, bs = skin_median(F), skin_median(B)
B[..., :3] = np.clip(B[..., :3] * (fs / bs), 0, 1); np_img(bimg, B)
print('skin face', fs.round(3), 'body', bs.round(3))

# ---------- 4) cartoon cel shading (flatter, crisper shadow edge, clean outlines) ----------
for name, m in mats.items():
    mt = m.vrm_addon_extension.mtoon1
    if not mt.enabled: continue
    t = mt.extensions.vrmc_materials_mtoon
    if any(k in name for k in ('Eye', 'Brow', 'Mouth', 'Eyeline')): continue
    skin = 'SKIN' in name; hairm = 'HAIR' in name
    base = mt.pbr_metallic_roughness.base_color_factor
    shade = (0.93, 0.78, 0.74) if skin else (0.70, 0.68, 0.78)
    t.shade_color_factor = (base[0] * shade[0], base[1] * shade[1], base[2] * shade[2])
    t.shading_toony_factor = 0.95
    t.shading_shift_factor = -0.15 if skin else 0.0
    t.gi_equalization_factor = 0.6
    t.parametric_rim_color_factor = (0.0, 0.0, 0.0)
    if not hairm:
        t.outline_width_mode = 'worldCoordinates'; t.outline_width_factor = 0.0011
        t.outline_color_factor = (0.25, 0.17, 0.2) if skin else (0.12, 0.13, 0.2)

# ---------- 5) slightly bigger, more expressive eyes (all shape keys scaled together) ----------
eye_idx = {i for i, m in enumerate(face.data.materials) if m and any(k in m.name for k in ('EyeIris', 'EyeWhite', 'EyeHighlight', 'FaceEyeline'))}
vs = set()
for p in face.data.polygons:
    if p.material_index in eye_idx: vs.update(p.vertices)
co = np.array([face.data.vertices[i].co[:] for i in vs])
ids = np.array(sorted(vs))
co = np.array([face.data.vertices[i].co[:] for i in ids])
centers = {s: co[(co[:, 0] > 0) == (s > 0)].mean(0) for s in (1, -1)}
S = 1.08
def scale_vec(c):
    side = 1 if c[0] > 0 else -1; ctr = centers[side]
    return ctr + (np.array(c) - ctr) * S
if face.data.shape_keys:
    for kb in face.data.shape_keys.key_blocks:
        for i in ids: kb.data[i].co = scale_vec(kb.data[i].co[:])
for i in ids: face.data.vertices[i].co = scale_vec(face.data.vertices[i].co[:])
print('eye verts scaled', len(ids))

# ---------- 6) realistic hair springs (roots firm, tips loose, real weight + drag) ----------
for sp in ext.spring_bone1.springs:
    if 'Bust' in sp.vrm_name: continue
    for j in sp.joints:
        b = arm.data.bones.get(j.node.bone_name); depth = 0
        while b is not None and 'Hair' in b.name: depth += 1; b = b.parent
        tip = min(1.0, max(0, depth - 1) / 3)
        j.stiffness = 1.1 + (0.45 - 1.1) * tip
        j.drag_force = 0.55 + (0.46 - 0.55) * tip
        j.gravity_power = 0.25 + (0.45 - 0.25) * tip

bpy.ops.object.select_all(action='DESELECT')

# ---------- 7) folded bib corner + torn strap: real meshes, own bones, spring physics ----------
bones = arm.data.bones
def head_w(name): return arm.matrix_world @ bones[name].head_local
uc = head_w('J_Bip_C_UpperChest'); hips = head_w('J_Bip_C_Hips')
def g2b(x, y, z): return Vector((x, -z, y))           # glTF/three offset -> Blender
exec(open('/home/claude/blend/fold_v5.py').read())
strap_top = corner_tip + Vector((0, -0.004, 0.004))
STRAP_L, STRAP_W, NB = 0.075, 0.034, 3
back_top = hips + g2b(0.075, 0.13, -0.105); BACK_L = 0.08

# textures
def save_tex(name, arr):
    if 'brass' not in name: arr = (np.clip(orangeify(arr.astype(np.float32) / 255), 0, 1) * 255).astype(np.uint8)
    path = f'/home/claude/blend/{name}.png'; PILImage.fromarray(arr).save(path)
    im = bpy.data.images.load(path); im.pack(); return im
rng = np.random.default_rng(3)
def denim_strip(w, h, base=(58, 90, 140)):
    a = np.zeros((h, w, 4), np.uint8); a[..., :3] = base; a[..., 3] = 255
    for y in range(0, h, 2): a[y, :, :3] = np.clip(a[y, :, :3].astype(int) + rng.integers(-14, 14), 0, 255)
    a[:, :4, :3] = (15, 25, 45); a[:, -4:, :3] = (15, 25, 45)
    for y in range(4, int(h * 0.78), 14): a[y:y + 8, 8:11, :3] = (214, 146, 58); a[y:y + 8, w - 11:w - 8, :3] = (214, 146, 58)
    return a
strap = denim_strip(64, 256)
tear = int(256 * 0.8)
for x in range(64):
    t = tear + int(rng.integers(-10, 16)); strap[t:, x, 3] = 0
    if x % 5 == 2:
        L = int(rng.integers(6, 30)); col = (225, 232, 240) if rng.random() < .5 else (120, 150, 195)
        for k in range(L):
            yy = min(255, t - 4 + k); xx = min(63, max(0, x + int(math.sin(k / 6) * 2))); strap[yy, xx, :3] = col; strap[yy, xx, 3] = 255
strap[tear - 8:tear, :, :3] = np.clip(strap[tear - 8:tear, :, :3].astype(int) + 60, 0, 255)
strap_img, flap_img = save_tex('strap_tex', strap), save_tex('flap_tex', FLAP_TEX)

def clone_mat(src, name, img, mask):
    m = src.copy(); m.name = name
    mt = m.vrm_addon_extension.mtoon1
    mt.pbr_metallic_roughness.base_color_texture.index.source = img
    t = mt.extensions.vrmc_materials_mtoon
    if mask: mt.alpha_mode = 'MASK'; mt.alpha_cutoff = 0.5
    mt.double_sided = True
    return m
src = mats['N00_001_02_Bottoms_01_CLOTH']
strap_mat = clone_mat(src, 'Nyx_TornStrap', strap_img, True)
flap_mat = clone_mat(src, 'Nyx_BibFlap', flap_img, True)

# bones
bpy.context.view_layer.objects.active = arm; arm.select_set(True)
bpy.ops.object.mode_set(mode='EDIT')
eb = arm.data.edit_bones; inv = arm.matrix_world.inverted()
def add_bone(name, a, b, parent):
    bn = eb.new(name); bn.head = inv @ a; bn.tail = inv @ b; bn.parent = eb[parent]; bn.use_connect = False; return name
add_bone('J_Sec_L_BibFlap', hinge, flap_mid, 'J_Bip_C_UpperChest')
add_bone('J_Sec_L_BibFlap2', flap_mid, flap_tip, 'J_Sec_L_BibFlap'); eb['J_Sec_L_BibFlap2'].use_connect = True
POCKET_P, POCKET_N, POCKET_PAR = build_extras(None)
add_bone('J_Sec_Pocket', POCKET_P, POCKET_P + POCKET_N * 0.03, POCKET_PAR)
CLIP_P, CLIP_N, CLIP_PAR = surf(927., 490., want_tri=True); CLIP_PAR = dominant_bone(CLIP_PAR)
add_bone('J_Sec_Clip', CLIP_P, CLIP_P + CLIP_N * 0.03, CLIP_PAR)
strap_names = []
for i in range(NB):
    a = strap_top + Vector((0, 0, -STRAP_L * i / NB)); b = strap_top + Vector((0, 0, -STRAP_L * (i + 1) / NB))
    strap_names.append(add_bone(f'J_Sec_L_TornStrap{i + 1}', a, b, 'J_Sec_L_BibFlap2' if i == 0 else f'J_Sec_L_TornStrap{i}'))
    if i > 0: eb[strap_names[-1]].use_connect = True
back_names = []
for i in range(2):
    a = back_top + Vector((0, 0, -BACK_L * i / 2)); b = back_top + Vector((0, 0, -BACK_L * (i + 1) / 2))
    back_names.append(add_bone(f'J_Sec_L_StrapStub{i + 1}', a, b, 'J_Bip_C_Hips' if i == 0 else 'J_Sec_L_StrapStub1'))
bpy.ops.object.mode_set(mode='OBJECT')

# meshes
def ribbon(name, top, length, width, segs, mat, bone_names, forward_off=0.0):
    verts, faces, uvs = [], [], []
    for i in range(segs + 1):
        z = -length * i / segs
        verts += [top + Vector((-width / 2, forward_off, z)), top + Vector((width / 2, forward_off, z))]
    for i in range(segs): faces.append((i * 2, i * 2 + 1, i * 2 + 3, i * 2 + 2))
    me = bpy.data.meshes.new(name); me.from_pydata([inv @ v for v in verts], [], faces); me.update()
    uv = me.uv_layers.new()
    for poly in me.polygons:
        for li in poly.loop_indices:
            vi = me.loops[li].vertex_index; row = vi // 2
            uv.data[li].uv = (vi % 2, 1 - row / segs)
    me.materials.append(mat)
    ob = bpy.data.objects.new(name, me); bpy.context.scene.collection.objects.link(ob); ob.parent = arm
    mod = ob.modifiers.new('Armature', 'ARMATURE'); mod.object = arm
    n = len(bone_names)
    groups = [ob.vertex_groups.new(name=b) for b in bone_names]
    for vi, v in enumerate(verts):
        f = (vi // 2) / segs * n; k = min(n - 1, int(f)); frac = f - k
        groups[k].add([vi], 1 - frac if k + 1 < n else 1.0, 'REPLACE')
        if k + 1 < n and frac > 0: groups[k + 1].add([vi], frac, 'REPLACE')
    return ob
ribbon('Nyx_TornStrap', strap_top, STRAP_L, STRAP_W, 8, strap_mat, strap_names, -0.003)
ribbon('Nyx_StrapStub', back_top, BACK_L, STRAP_W, 4, strap_mat, back_names, 0.003)
build_flap_mesh(flap_mat)
# ---- 3D pocket, clip + buttons ----
def rigid(name, verts, faces, uvs, mat, bone):
    me = bpy.data.meshes.new(name); me.from_pydata([inv @ v for v in verts], [], faces); me.update()
    for pl in me.polygons: pl.use_smooth = True
    if uvs:
        uvl = me.uv_layers.new()
        for pl in me.polygons:
            for li in pl.loop_indices: uvl.data[li].uv = uvs[me.loops[li].vertex_index]
    me.materials.append(mat); ob = bpy.data.objects.new(name, me); bpy.context.scene.collection.objects.link(ob); ob.parent = arm
    mod = ob.modifiers.new('Armature', 'ARMATURE'); mod.object = arm
    ob.vertex_groups.new(name=bone).add(list(range(len(verts))), 1.0, 'REPLACE'); return ob
pk_img = save_tex('pocket_tex', pocket_tex()); pk_mat = clone_mat(src, 'Nyx_Pocket', pk_img, False)
PW = 0.06 / M_PER_PX; PH = 0.062 / M_PER_PX; NG = 8
panel, wall_in, uvs = [], [], []
for j in range(NG + 1):
    for i in range(NG + 1):
        u, v = i / NG, j / NG; Q = POCKET_C + np.array([(u - 0.5) * PW, (v - 0.5) * PH])
        p, n = surf(*Q); bul = 0.0045 + 0.005 * math.sin(math.pi * u) * (0.4 + 0.6 * v)   # bulges out, more at the bottom
        panel.append(p + n * bul); wall_in.append(p + n * 0.0012); uvs.append((u, 1 - v))
faces = [(j * (NG + 1) + i, j * (NG + 1) + i + 1, (j + 1) * (NG + 1) + i + 1, (j + 1) * (NG + 1) + i) for j in range(NG) for i in range(NG)]
verts = panel[:]; uv_all = uvs[:]
ring = [(0, j) for j in range(NG + 1)] + [(i, NG) for i in range(1, NG + 1)] + [(NG, j) for j in range(NG - 1, -1, -1)]   # left, bottom, right (top open)
base = len(verts)
for k, (i, j) in enumerate(ring):
    idx = j * (NG + 1) + i; verts += [panel[idx], wall_in[idx]]; uv_all += [(0.02, 0.02), (0.03, 0.03)]
for k in range(len(ring) - 1):
    a = base + 2 * k; faces.append((a, a + 2, a + 3, a + 1))
c = sum(panel, Vector()) / len(panel); f0 = faces[NG * NG // 2]
if (verts[f0[1]] - verts[f0[0]]).cross(verts[f0[2]] - verts[f0[0]]).dot(POCKET_N) < 0: faces = [tuple(reversed(f)) for f in faces]
rigid('Nyx_Pocket', verts, faces, uv_all, pk_mat, 'J_Sec_Pocket')
brass = clone_mat(src, 'Nyx_Brass', save_tex('brass_tex', np.tile(np.array([[[214, 168, 72, 255]]], np.uint8), (8, 8, 1))), False)
def disc(name, P, N, r, h, bone):
    t1 = N.orthogonal().normalized(); t2 = N.cross(t1); vs = []; fs = []; K = 14
    for k in range(K): a = 2 * math.pi * k / K; d = t1 * math.cos(a) * r + t2 * math.sin(a) * r; vs += [P + d, P + d * 0.85 + N * h]
    vs += [P + N * h * 1.25]
    for k in range(K): a, b = 2 * k, 2 * ((k + 1) % K); fs += [(a, b, b + 1, a + 1), (a + 1, b + 1, len(vs) - 1)]
    return rigid(name, vs, fs, None, brass, bone)
def button_tex(face, rim, holes=4, dimple=False):
    S = 64; a = np.zeros((S, S, 4), np.uint8); yy, xx = np.mgrid[0:S, 0:S]; r = np.hypot(xx - 31.5, yy - 31.5)
    a[..., :3] = face; a[..., 3] = 255
    a[(r > 22) & (r < 31), :3] = rim; a[(r > 20) & (r < 23), :3] = (np.array(face) * 0.7).astype(np.uint8)   # raised rim + groove
    hl = (np.hypot(xx - 22, yy - 20) < 6); a[hl, :3] = np.clip(np.array(face) * 1.25, 0, 255).astype(np.uint8)  # shine
    if holes:
        for hx, hy in ((24, 24), (39, 24), (24, 39), (39, 39)): a[np.hypot(xx - hx, yy - hy) < 3.6, :3] = (40, 34, 30)
        a[(np.abs(xx - 31.5) < 1.2) & (yy > 23) & (yy < 40), :3] = (120, 100, 70)   # thread
    if dimple: a[r < 8, :3] = (np.array(face) * 0.72).astype(np.uint8)
    return a
def button(name, P, N, r, h, bone, img_arr, tex_name):
    t1 = N.orthogonal().normalized(); t2 = N.cross(t1); K = 20; vs = []; uv = []; fs = []
    for k in range(K):                      # side wall: base ring + top ring (slightly domed top)
        a = 2 * math.pi * k / K; d = t1 * math.cos(a) + t2 * math.sin(a)
        vs += [P + d * r, P + d * r * 0.97 + N * h]; uv += [(0.5 + 0.49 * math.cos(a), 0.5 + 0.49 * math.sin(a))] * 2
    c = len(vs); vs.append(P + N * h * 1.35); uv.append((0.5, 0.5))
    for k in range(K):
        a, b = 2 * k, 2 * ((k + 1) % K); fs += [(a, b, b + 1, a + 1), (a + 1, b + 1, c)]
    m = clone_mat(src, 'Nyx_' + tex_name, save_tex('brass_' + tex_name, img_arr), False)
    return rigid(name, vs, fs, uv, m, bone)
for k, (dx, dy) in enumerate([(-0.5, -0.5), (0.5, -0.5)]):       # rivets on the pocket's top corners
    Q = POCKET_C + np.array([dx * PW * 0.92, dy * PH * 0.92]); p, n = surf(*Q); disc(f'Nyx_Rivet{k}', p + n * 0.006, n, 0.0035, 0.003, 'J_Sec_Pocket')
# overall clip on the strapped side: a chunky buckle plate + button
cp, cn = CLIP_P, CLIP_N
t1 = Vector((1, 0, 0)); t1 = (t1 - cn * t1.dot(cn)).normalized(); t2 = cn.cross(t1)
bw, bh, bd = 0.024, 0.02, 0.004; cv = []
for sx in (-1, 1):
    for sy in (-1, 1):
        for sz in (0, 1): cv.append(cp + t1 * sx * bw + t2 * sy * bh + cn * (0.003 + sz * bd))
cf = [(0, 1, 3, 2), (4, 6, 7, 5), (0, 2, 6, 4), (1, 5, 7, 3), (0, 4, 5, 1), (2, 3, 7, 6)]
rigid('Nyx_Clip', cv, cf, None, brass, 'J_Sec_Clip')
button('Nyx_ClipButton', cp + cn * 0.0072, cn, 0.0095, 0.0045, 'J_Sec_Clip', button_tex((214, 168, 72), (236, 196, 104), holes=0, dimple=True), 'clipbtn')
# ---- button-up details: folded collar along the open V + a shirt button ----
pl = plaid(*np.mgrid[0:128, 0:128][::-1].astype(np.float32) * 1.0)
_pl = plaid(*np.mgrid[0:208, 0:208][::-1].astype(np.float32))          # 4 plaid periods: tiles seamlessly
_blk = _pl.reshape(13, 16, 13, 16, 3).mean((1, 3))                       # 16-px pixel-art blocks (matches the shirt in the render)
_big = np.repeat(np.repeat(_blk, 32, 0), 32, 1)                          # 416 px -> stays crisp with linear filtering
col_img = save_tex('brass_tex_collar', (np.dstack([_big, np.ones(_big.shape[:2] + (1,))]) * 255).astype(np.uint8))
COL_TILE_M = 208 * M_PER_PX                                              # metres covered by one texture tile
col_mat = clone_mat(mats['N00_010_01_Onepiece_00_CLOTH_01'], 'Nyx_Collar', col_img, False)
col_bone = dominant_bone(surf(1027., 330., want_tri=True)[2])

# ---- one continuous, solid shirt collar: stand + folded-over fall, all the way round the neck and down both sides of the V ----
from mathutils.bvhtree import BVHTree
dg = bpy.context.evaluated_depsgraph_get(); BVH = BVHTree.FromObject(body, dg)
bmw = body.matrix_world
def clear(p, gap):
    """push a point out of the body so it sits at least `gap` above the skin/shirt"""
    lp = bmw.inverted() @ p; hit = BVH.find_nearest(lp)
    if hit[0] is None: return p
    q = bmw @ hit[0]; n = (bmw.to_3x3() @ hit[1]).normalized(); d = (p - q).dot(n)
    return p + n * (gap - d) if d < gap else p
neckb = arm.data.bones['J_Bip_C_Neck']; NC = arm.matrix_world @ neckb.head_local
topL, topR, botV = np.array([926., 205.]), np.array([1128., 205.]), np.array([1027., 409.])
pL = surf(*(topL + [-3, 0]))[0]; pR = surf(*(topR + [3, 0]))[0]
zc = (pL.z + pR.z) / 2 - 0.002; cen = Vector((NC.x, NC.y, zc))
def ang(p): return math.atan2(p.y - cen.y, p.x - cen.x)
aL, aR = ang(pL), ang(pR)
if aR < aL: aR += 2 * math.pi
if math.sin((aL + aR) / 2) < 0: aL, aR = aR, aL + 2 * math.pi     # long way round, through the back (+Y)
rays = []
def neck_r(a):
    d = Vector((math.cos(a), math.sin(a), 0)); best = None
    for dz in (0.0, 0.006, -0.006):
        o = bmw.inverted() @ (cen + Vector((0, 0, dz)) + d * 0.2)
        hit = BVH.ray_cast(o, (bmw.inverted().to_3x3() @ -d).normalized(), 0.2)
        if hit[0] is not None:
            r = (Vector(((bmw @ hit[0]).x - cen.x, (bmw @ hit[0]).y - cen.y))).length
            best = r if best is None else max(best, r)
    return best if best else 0.055
HS, WF, T = 0.026, 0.036, 0.0032          # stand height, fall width, cloth thickness
prof = []                                  # list of (A, B, C, D, outward-normal) centre-line points per path sample
def lapel(side, t):                        # t: 0 at the neck, 1 at the bottom of the V
    top = topL if side < 0 else topR; P = top + (botV - top) * t
    p, n = surf(*(P + np.array([side * 3.0, 0])))
    po, no = surf(*(P + np.array([side * (105.0 * (1 - t) ** 0.65 + 4), -24 * (1 - t)])))
    hs = HS * 0.55 * (1 - t) ** 1.3
    A = p - n * 0.003; B = p + n * (0.004 + hs * 0.6) + Vector((0, 0, hs * 0.4)); C = p.lerp(po, 0.35) + n * 0.0055 + Vector((0, 0, hs * 0.2)); D = po + no * 0.0045
    return A, B, C, D
def ring(a, w):                            # w: 0 at the front ends, 1 at the back
    d = Vector((math.cos(a), math.sin(a), 0)); up = Vector((0, 0, 1)); r = neck_r(a) + 0.0035
    hs = HS * (0.55 + 0.45 * w); wf = WF * (0.85 + 0.15 * w)
    A = cen + d * (r - 0.002) + up * -0.018; B = cen + d * (r + 0.002) + up * hs; C = cen + d * (r + 0.009) + up * (hs + 0.0015)
    D = cen + d * (r + 0.012 + wf * 0.6) + up * (hs - wf * 0.8)
    return A, B, C, D
NL, NRG = 12, 26
for k in range(NL, 0, -1): prof.append(lapel(-1, k / NL))                    # left lapel, bottom -> top
for k in range(NRG + 1):                                                       # round the back of the neck
    t = k / NRG; prof.append(ring(aL + (aR - aL) * t, math.sin(math.pi * t)))
for k in range(1, NL + 1): prof.append(lapel(1, k / NL))                       # right lapel, top -> bottom
# smooth the joins between the lapel and ring sections, keep the two V tips fixed
P = np.array([[list(v) for v in pr] for pr in prof])
from scipy.ndimage import gaussian_filter1d as _g1
Ps = _g1(P, 1.6, axis=0, mode='nearest'); Ps[:2] = P[:2]; Ps[-2:] = P[-2:]
prof = [[Vector(q) if j == 0 else clear(Vector(q), 0.003) for j, q in enumerate(row)] for row in Ps]
# solid cross-section: centre line A-B-C-D offset +/- T/2 -> closed 8-gon, swept along the path
loops, cv, cuv, cf = [], [], [], []
NPATH = len(prof)
for i, (A, B, C, D) in enumerate(prof):
    tan = (Vector(prof[min(NPATH - 1, i + 1)][1]) - Vector(prof[max(0, i - 1)][1])).normalized()
    pts = [A, B, C, D]; offs = []
    for j in range(4):
        seg = (pts[min(3, j + 1)] - pts[max(0, j - 1)]).normalized(); nrm = tan.cross(seg).normalized()
        if nrm.dot((C - cen).normalized()) < 0 and nrm.dot(D - C) < 0: pass
        offs.append(nrm)
    # make the offset side consistent (outer face = away from the body)
    if offs[3].dot(D - (cen + Vector((0, 0, -0.08)))) < 0: offs = [-o for o in offs]
    base = len(cv)
    ring8 = [pts[j] + offs[j] * T / 2 for j in range(4)] + [pts[j] - offs[j] * T / 2 for j in (3, 2, 1, 0)]
    cv += ring8
    if i == 0: _arc = 0.0
    else: _arc += (Vector(prof[i][1]) - Vector(prof[i - 1][1])).length
    u = _arc / COL_TILE_M; segs = [0.0, (B - A).length, (C - B).length, (D - C).length]; cum = np.cumsum(segs) / COL_TILE_M
    vv = [cum[0], cum[1], cum[2], cum[3]]; cuv += [(u, x) for x in vv + vv[::-1]]
for i in range(NPATH - 1):
    a, b = 8 * i, 8 * (i + 1)
    for j in range(8): cf.append((a + j, a + (j + 1) % 8, b + (j + 1) % 8, b + j))
cf.append(tuple(range(7, -1, -1))); cf.append(tuple(8 * (NPATH - 1) + j for j in range(8)))
ob = rigid('Nyx_Collar', cv, cf, cuv, col_mat, 'J_Bip_C_UpperChest')
bpy.context.view_layer.objects.active = ob; ob.select_set(True)
bpy.ops.object.mode_set(mode='EDIT'); bpy.ops.mesh.select_all(action='SELECT'); bpy.ops.mesh.normals_make_consistent(inside=False); bpy.ops.object.mode_set(mode='OBJECT'); ob.select_set(False)
print('collar verts', len(cv), 'path', NPATH)

bp_, bn_ = surf(1027., 455.)
bp2, bn2 = surf(1027., 417.)
button('Nyx_ShirtButton2', bp2 + bn2 * 0.0025, bn2, 0.0065, 0.0022, col_bone, button_tex((244, 238, 224), (250, 246, 236)), 'shirtbtn2')
button('Nyx_ShirtButton', bp_ + bn_ * 0.0025, bn_, 0.0065, 0.0022, col_bone, button_tex((244, 238, 224), (250, 246, 236)), 'shirtbtn')
for k, yb in enumerate((395., 345.)):   # the undone buttons on the open placket edge (one each side of the V looks like a real button-up)
    pass

# spring bones for the new pieces (collide with every body collider group)
sb = ext.spring_bone1
def add_spring(name, names, stiff, drag, grav, radius):
    sp = sb.springs.add(); sp.vrm_name = name
    for n in names:
        j = sp.joints.add(); j.node.bone_name = n; j.stiffness = stiff; j.drag_force = drag; j.gravity_power = grav; j.hit_radius = radius
    for cg in sb.collider_groups:
        r = sp.collider_groups.add(); r.collider_group_uuid = cg.uuid
add_spring('BibFlap', ['J_Sec_L_BibFlap', 'J_Sec_L_BibFlap2'], 0.9, 0.38, 0.55, 0.01)
add_spring('TornStrap', strap_names, 0.25, 0.25, 0.9, 0.012)
add_spring('StrapStub', back_names, 0.3, 0.3, 0.9, 0.012)

# ---------- export ----------
bpy.ops.object.select_all(action='DESELECT')
r = bpy.ops.export_scene.vrm(filepath=OUT)
print('export', r)

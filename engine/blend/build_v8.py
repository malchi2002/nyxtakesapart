"""Build nyx_v2.vrm: clean shoulders/neckline in geometry, one skin tone, cartoon cel shading, bigger eyes,
realistic hair springs, folded bib corner + torn strap as real boned meshes with spring physics."""
import math, numpy as np
from common import *
from mathutils import Vector
from PIL import Image as PILImage

OUT = '/home/claude/blend/nyx_v8.vrm'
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

# v7: no collar (open neckline, like a plain open button-up)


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

# ---------- v8: short overalls + flip-flops ----------
import bmesh
from mathutils import Matrix
AWm = arm.matrix_world
knee_z = (AWm @ arm.data.bones['J_Bip_L_LowerLeg'].head_local).z; hip_z = (AWm @ arm.data.bones['J_Bip_L_UpperLeg'].head_local).z
cut_z = knee_z + (hip_z - knee_z) * 0.42
mw = body.matrix_world
print('knee', knee_z, 'hip', hip_z, 'cut', cut_z)
bm = bmesh.new(); bm.from_mesh(body.data)
mi = {i: (m.name if m else '') for i, m in enumerate(body.data.materials)}
kill = []
for f in bm.faces:
    nm = mi.get(f.material_index, '')
    if 'Bottoms' in nm and max((mw @ v.co).z for v in f.verts) < cut_z: kill.append(f)
    elif 'Shoes' in nm: kill.append(f)
bmesh.ops.delete(bm, geom=kill, context='FACES'); bm.to_mesh(body.data); bm.free(); print('cut faces', len(kill))
ank = (AWm @ arm.data.bones['J_Bip_L_Foot'].head_local).z
feet = sum(1 for v in body.data.vertices if (mw @ v.co).z < ank - 0.02)
print('body verts below ankle', feet)
# flip-flops: foam sole + Y strap, riding on each foot
sole_img = save_tex('brass_sole', (np.dstack([np.tile(np.array([[0.2, 0.62, 0.66]], np.float32), (8, 8, 1)), np.ones((8, 8, 1))]) * 255).astype(np.uint8))
strap_img2 = save_tex('brass_ffstrap', (np.dstack([np.tile(np.array([[0.98, 0.84, 0.3]], np.float32), (8, 8, 1)), np.ones((8, 8, 1))]) * 255).astype(np.uint8))
sole_mat = clone_mat(src, 'Nyx_Sole', sole_img, False); ffs_mat = clone_mat(src, 'Nyx_FFStrap', strap_img2, False)
for side in ('L', 'R'):
    fb = arm.data.bones[f'J_Bip_{side}_Foot']; tb = arm.data.bones.get(f'J_Bip_{side}_ToeBase')
    heel = AWm @ fb.head_local; toe = AWm @ (tb.tail_local if tb else fb.tail_local)
    fvs = [mw @ v.co for v in body.data.vertices if (mw @ v.co).z < heel.z + 0.03 and (((mw @ v.co).x > 0) == (side == 'L'))]
    zmin = min(v.z for v in fvs) if fvs else 0.0
    ymin = min(v.y for v in fvs) if fvs else toe.y - 0.03; ymax = max(v.y for v in fvs) if fvs else heel.y + 0.04
    cx = sum(v.x for v in fvs) / len(fvs) if fvs else heel.x
    L = (ymax - ymin) + 0.02; W = 0.085; H = 0.018; y0 = ymin - 0.012
    vs, fs = [], []
    N = 14
    for k in range(N + 1):      # outline of a flip-flop sole (wider at the toes)
        t = k / N; y = y0 + L * t; w = W * (0.5 + 0.18 * math.sin(math.pi * min(1, t * 1.6)) + 0.08 * (1 - t)) * 0.5
        for sx in (-1, 1):
            for z in (zmin - H, zmin - 0.002): vs.append(Vector((cx + sx * w, y, z)))
    for k in range(N):
        a = 4 * k; b = a + 4
        fs += [(a, b, b + 2, a + 2), (a + 1, a + 3, b + 3, b + 1), (a, a + 1, b + 1, b), (a + 2, b + 2, b + 3, a + 3)]
    fs += [(0, 2, 3, 1), (4 * N, 4 * N + 1, 4 * N + 3, 4 * N + 2)]
    rigid(f'Nyx_Sole{side}', vs, fs, None, sole_mat, f'J_Bip_{side}_Foot')
    # Y strap: from between the first toes back to each side of the arch, arching over the foot
    toe_pt = Vector((cx + (0.006 if side == 'L' else -0.006), ymin + 0.035, zmin))
    def band(p0, p1, lift):
        vs2, fs2 = [], []; M = 8
        for k in range(M + 1):
            t = k / M; p = p0.lerp(p1, t) + Vector((0, 0, lift * math.sin(math.pi * t) + 0.004))
            vs2 += [p + Vector((0, 0, 0.006)), p + Vector((0, 0, -0.002))]
        for k in range(M): fs2.append((2 * k, 2 * k + 2, 2 * k + 3, 2 * k + 1))
        return vs2, fs2
    for sx in (-1, 1):
        p1 = Vector((cx + sx * W * 0.42, ymin + L * 0.42, zmin)); v2, f2 = band(toe_pt, p1, 0.035)
        rigid(f'Nyx_Strap{side}{sx}', v2, f2, None, ffs_mat, f'J_Bip_{side}_Foot')
# ---------- export ----------
bpy.ops.object.select_all(action='DESELECT')
r = bpy.ops.export_scene.vrm(filepath=OUT)
print('export', r)

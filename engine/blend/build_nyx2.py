"""Nyx 2: new look in the low-poly / hand-painted pixel style. Keeps Nyx's skeleton (height, proportions), chest + hair spring bones,
face rig. New: hourglass body, crop tube top, low-rise orange shorts, flip-flops, faceted low-poly meshes, pixel-art textures."""
import sys, os, math
sys.path.insert(0, '/home/claude/blend')
from common import *
import numpy as np, bmesh
from mathutils import Vector
from PIL import Image as PILImage
OUT = '/home/claude/blend/nyx2.vrm'; TEX = '/home/claude/blend/nyx2/'
arm = load('/tmp/nyx_v8.vrm'); AW = arm.matrix_world; Bn = arm.data.bones
body = bpy.data.objects['Body']; mw = body.matrix_world
def BZ(n): return (AW @ Bn[n].head_local).z
z_knee, z_leg, z_hip, z_chest, z_uchest, z_bust = BZ('J_Bip_L_LowerLeg'), BZ('J_Bip_L_UpperLeg'), BZ('J_Bip_C_Hips'), BZ('J_Bip_C_Chest'), BZ('J_Bip_C_UpperChest'), BZ('J_Sec_L_Bust1')
z_waist = z_hip + (z_chest - z_hip) * 0.6
P = {k: float(os.environ.get(k, d)) for k, d in (('WAIST', '0.8'), ('HIPS', '1.13'), ('THIGH', '1.08'), ('RB', '0.4'), ('RG', '0.55'), ('RH', '0.25'), ('PIXUP', '8'))}

# ---------- 1. strip the old outfit: keep skin only, drop old clothing parts (keep flip-flops) ----------
for o in list(bpy.data.objects):
    if o.type == 'MESH' and o.name.startswith('Nyx_') and not o.name.startswith(('Nyx_Sole', 'Nyx_Strap')) or o.name in ('Nyx_StrapStub',):
        bpy.data.objects.remove(o, do_unlink=True)
for o in list(bpy.data.objects):
    if o.type == 'MESH' and o.name in ('Nyx_StrapStub',): bpy.data.objects.remove(o, do_unlink=True)
mats = {i: (m.name if m else '') for i, m in enumerate(body.data.materials)}
bm = bmesh.new(); bm.from_mesh(body.data)
bmesh.ops.delete(bm, geom=[f for f in bm.faces if 'SKIN' not in mats[f.material_index]], context='FACES')
bm.to_mesh(body.data); bm.free()
ski = [i for i, n in mats.items() if 'SKIN' in n][0]

# ---------- 2. hourglass ----------
def bump(z, c, w): return math.exp(-((z - c) / w) ** 2)
mi = mw.inverted()
for v in body.data.vertices:
    p = mw @ v.co; z = p.z
    if z < z_knee or z > z_chest + 0.06: continue
    if z > z_leg - 0.02:
        s = (1 + (P['WAIST'] - 1) * bump(z, z_waist, 0.075)) * (1 + (P['HIPS'] - 1) * bump(z, (z_hip + z_leg) / 2, 0.085))
        q = Vector((p.x * s, p.y + p.y * (s - 1) * 0.55, z))
    else:
        st = 1 + (P['THIGH'] - 1) * bump(z, z_leg - 0.12, 0.12) + (P['HIPS'] - 1) * bump(z, z_leg - 0.02, 0.05)
        cx = 0.085 if p.x > 0 else -0.085
        q = Vector((cx + (p.x - cx) * st + p.x * (st - 1) * 0.35, p.y + p.y * (st - 1) * 0.5, z))
    v.co = mi @ q
body.data.update()

# ---------- 3. garments: shells grown off the skin (so they bend and bounce exactly like the body underneath) ----------
gnames = {g.index: g.name for g in body.vertex_groups}
def dominant(v):
    best = max(v.groups, key=lambda g: g.weight, default=None); return gnames.get(best.group, '') if best else ''
def shell(name, z0, z1, off, keep):
    ob = body.copy(); ob.data = body.data.copy(); ob.name = name; bpy.context.scene.collection.objects.link(ob)
    me = ob.data; bm = bmesh.new(); bm.from_mesh(me); bm.verts.ensure_lookup_table()
    dom = [dominant(v) for v in me.vertices]
    kill = []
    for f in bm.faces:
        ok = all(z0 <= (mw @ v.co).z <= z1 and keep(dom[v.index], mw @ v.co) for v in f.verts)
        if not ok: kill.append(f)
    bmesh.ops.delete(bm, geom=kill, context='FACES')
    bm.normal_update()
    for v in bm.verts: v.co += v.normal * off
    bm.to_mesh(me); bm.free()
    for p in me.polygons: p.material_index = 0
    return ob
no_arm = lambda b, p: not any(k in b for k in ('Arm', 'Hand', 'Shoulder')) and abs(p.x) < 0.16
top_ob = shell('Nyx2_Top', z_bust - 0.085, z_bust + 0.045, 0.0045, no_arm)
shorts_ob = shell('Nyx2_Shorts', z_leg - 0.17, z_hip + 0.035, 0.005, lambda b, p: True)

# ---------- 4. pixel-art textures ----------
def save(name, arr, up=None):
    up = up or int(P['PIXUP']); big = np.repeat(np.repeat(arr, up, 0), up, 1)
    path = TEX + name + '.png'; PILImage.fromarray(big.astype(np.uint8)).save(path)
    im = bpy.data.images.load(path); im.pack(); return im
rng = np.random.default_rng(7)
FONT = {'n': ['110', '101', '101', '101', '101'], 'y': ['101', '101', '011', '001', '110'], 'x': ['101', '101', '010', '101', '101']}
def top_tex():
    H, W = 18, 96; a = np.zeros((H, W, 3)); a[:] = (240, 234, 222)
    for x in range(0, W, 8): a[:, x, :] = (196, 222, 220)                       # faint teal plaid
    for y in range(4, H, 7): a[y, :, :] = (196, 222, 220)
    for edge in (0, H - 1):                                                     # frayed grey hems
        for x in range(W):
            d = rng.integers(1, 3); rows = range(0, d) if edge == 0 else range(H - d, H)
            for y in rows: a[y, x] = (150, 146, 140) if (x + y) % 3 else (120, 116, 112)
    # gear crest + "nyx" on the front (u = 0.5 is front centre)
    cx, cy = W // 2, 8
    for yy in range(-3, 4):
        for xx in range(-3, 4):
            r = math.hypot(xx, yy); ang = math.atan2(yy, xx)
            if (1.4 <= r <= 2.6) or (2.6 < r <= 3.5 and math.cos(ang * 6) > 0.3): a[cy + yy, cx + xx] = (70, 72, 78)
    tx = cx - 5
    for ch in ('nyx' if os.environ.get('TOPTEXT') else ''):
        for r, row in enumerate(FONT[ch]):
            for c, bit in enumerate(row):
                if bit == '1': a[cy + 5 + r, tx + c] = (70, 72, 78)
        tx += 4
    return a
def shorts_tex():
    H, W = 28, 96; a = np.zeros((H, W, 3)); a[:] = (220, 112, 42)
    n = rng.integers(-10, 10, (H, W, 1)); a = np.clip(a + n * np.array([1, 0.6, 0.3]), 0, 255)
    for x in range(0, W, 3):                                                    # twill diagonals
        for y in range(H): 
            if (x + y) % 6 == 0: a[y, x] = a[y, x] * 0.93
    for k in range(10):                                                         # painted fold shadows
        x0 = rng.integers(0, W); y0 = rng.integers(H // 3, H); L = rng.integers(4, 9)
        for t in range(L): 
            yy, xx = y0 - t, (x0 + t // 2) % W
            if 0 <= yy < H: a[yy, xx] = a[yy, xx] * 0.72
    a[H - 3:H - 2, :] = (240, 190, 120)                                         # hem stitch line
    a[H - 2:, :] = (250, 226, 190) * np.ones((2, W, 1))                          # frayed cuff threads
    for x in range(0, W, 2): a[H - 1, x] = (220, 112, 42)
    a[0:3, :] = (176, 84, 30)                                                   # waistband
    for x in range(4, W, 12): a[0:4, x:x + 2] = (150, 70, 26)                    # belt loops
    a[1:4, W // 2 - 1:W // 2 + 2] = (232, 196, 90); a[2, W // 2] = (160, 120, 40)  # brass button (front)
    for s in (-1, 1):                                                           # front pockets
        for t in range(7): a[4 + t, W // 2 + s * (9 + t // 2)] = (150, 70, 26)
    a[4:H - 4, W // 2:W // 2 + 1] = (176, 84, 30)                               # fly seam
    return a
top_img = save('top', top_tex()); shorts_img = save('shorts', shorts_tex())
skin_src = [m for m in body.data.materials if m and 'SKIN' in m.name][0]
def new_mat(name, img):
    m = skin_src.copy(); m.name = name; mt = m.vrm_addon_extension.mtoon1
    mt.pbr_metallic_roughness.base_color_texture.index.source = img; mt.pbr_metallic_roughness.base_color_factor = (1, 1, 1, 1)
    mt.extensions.vrmc_materials_mtoon.shade_multiply_texture.index.source = img; mt.alpha_mode = 'OPAQUE'; mt.double_sided = True
    return m
def cyl_uv(ob, z0, z1):
    me = ob.data; me.materials.clear(); uv = me.uv_layers.active or me.uv_layers.new()
    for poly in me.polygons:
        us = []
        for li in poly.loop_indices:
            p = mw @ me.vertices[me.loops[li].vertex_index].co
            us.append([0.5 - math.atan2(p.x, -p.y) / (2 * math.pi), (p.z - z0) / (z1 - z0)])
        c = np.mean([u[0] for u in us])
        for u in us:                                    # keep each face on one side of the back seam
            if u[0] - c > 0.5: u[0] -= 1
            if c - u[0] > 0.5: u[0] += 1
        for li, u in zip(poly.loop_indices, us): uv.data[li].uv = u
top_m = new_mat('Nyx2_Top', top_img); shorts_m = new_mat('Nyx2_Shorts', shorts_img)
cyl_uv(top_ob, z_bust - 0.085, z_bust + 0.045); top_ob.data.materials.append(top_m)
cyl_uv(shorts_ob, z_leg - 0.17, z_hip + 0.035); shorts_ob.data.materials.append(shorts_m)
for p in shorts_ob.data.polygons: p.material_index = 0
for p in top_ob.data.polygons: p.material_index = 0
# skin: warm flat painted tone
sk = np.zeros((8, 8, 3)); sk[:] = (252, 226, 206)
skin_img = save('skin', sk, up=4); mt = skin_src.vrm_addon_extension.mtoon1
mt.pbr_metallic_roughness.base_color_texture.index.source = skin_img; mt.pbr_metallic_roughness.base_color_factor = (1, 1, 1, 1)
mt.extensions.vrmc_materials_mtoon.shade_multiply_texture.index.source = skin_img; mt.alpha_mode = 'OPAQUE'

# ---------- 4b. face: bold inked lashes; hair: flat painted bands ----------
from scipy.ndimage import maximum_filter
def img_arr(im):
    w, h = im.size; return np.array(im.pixels[:], np.float32).reshape(h, w, 4)
def put(im, arr, name):
    h, w = arr.shape[:2]; ni = bpy.data.images.new(name, w, h, alpha=True); ni.pixels.foreach_set(arr.astype(np.float32).ravel()); ni.pack()
    try: ni.colorspace_settings.name = im.colorspace_settings.name
    except Exception: pass
    return ni
face = bpy.data.objects['Face']; done = {}
for m in face.data.materials:
    if not m: continue
    mt = m.vrm_addon_extension.mtoon1; im = mt.pbr_metallic_roughness.base_color_texture.index.source
    if im is None: continue
    if 'Eyeline' in m.name or 'FaceEyelash' in m.name:
        if im.name not in done:
            a = img_arr(im); al = a[..., 3]
            al2 = maximum_filter(al, size=int(os.environ.get('LASH', '5')))
            a[..., 3] = np.maximum(al, al2 * 0.95); a[..., :3] = np.where(al2[..., None] > 0.1, a[..., :3] * 0.25, a[..., :3])
            done[im.name] = put(im, a, im.name + '_ink')
        mt.pbr_metallic_roughness.base_color_texture.index.source = done[im.name]
hair = bpy.data.objects['Hair']
for m in hair.data.materials:
    if not m: continue
    mt = m.vrm_addon_extension.mtoon1; im = mt.pbr_metallic_roughness.base_color_texture.index.source
    if im is None: continue
    if im.name not in done:
        a = img_arr(im); col = a[..., :3]; lv = col.max(-1, keepdims=True)
        q = np.round(lv * 4) / 4; col = np.clip(col * (q / np.maximum(lv, 1e-4)), 0, 1)
        h, w = col.shape[:2]; k = 8; sw, sh = w // k, h // k
        blk = col[:sh * k, :sw * k].reshape(sh, k, sw, k, 3).mean((1, 3)); col = np.repeat(np.repeat(blk, k, 0), k, 1)
        al = a[:sh * k, :sw * k, 3]; out = np.concatenate([col, al[..., None]], -1)
        done[im.name] = put(im, out, im.name + '_paint')
    mt.pbr_metallic_roughness.base_color_texture.index.source = done[im.name]
    try: mt.extensions.vrmc_materials_mtoon.shade_multiply_texture.index.source = done[im.name]; mt.extensions.vrmc_materials_mtoon.matcap_factor = (0, 0, 0)
    except Exception as ex: print('hair', ex)
print('face/hair textures', list(done))

# ---------- 5. low-poly facets ----------
def decimate(ob, r):
    bpy.context.view_layer.objects.active = ob
    for s in bpy.context.selected_objects: s.select_set(False)
    ob.select_set(True)
    md = ob.modifiers.new('LP', 'DECIMATE'); md.decimate_type = 'COLLAPSE'; md.ratio = r; md.use_symmetry = True; md.symmetry_axis = 'X'
    bpy.ops.object.modifier_move_to_index(modifier='LP', index=0); bpy.ops.object.modifier_apply(modifier='LP')
for ob, r in ((body, P['RB']), (top_ob, P['RG']), (shorts_ob, P['RG']), (bpy.data.objects['Hair'], P['RH'])):
    n0 = len(ob.data.polygons); decimate(ob, r); print('decimate', ob.name, n0, '->', len(ob.data.polygons))
for o in bpy.data.objects:
    if o.type == 'MESH' and o.name != 'Face':
        for p in o.data.polygons: p.use_smooth = False

# ---------- 6. drop springs that belonged to the removed overalls ----------
sb = arm.data.vrm_addon_extension.spring_bone1
for i in reversed(range(len(sb.springs))):
    if sb.springs[i].vrm_name in ('BibFlap', 'TornStrap', 'StrapStub'): sb.springs.remove(i)
for b in sb.springs:
    if b.vrm_name == 'Bust':
        for j in b.joints: j.stiffness = 0.35; j.drag_force = 0.12; j.gravity_power = 0.05
bpy.ops.object.select_all(action='DESELECT')
print('export', bpy.ops.export_scene.vrm(filepath=OUT))

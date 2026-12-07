"""Nyx 'LP' look: same skeleton, proportions, chest/hair spring bones as nyx_v8, but faceted low-poly body, clothes and hair
(flat-shaded planes like hand-made pixel-art 3D)."""
import sys, os
sys.path.insert(0, '/home/claude/blend')
from common import *
OUT = '/home/claude/blend/nyx_lp9.vrm'
arm = load('/tmp/nyx_v8.vrm')
# ---- hourglass: narrow the waist, round out hips and thighs (skin and clothes move together: same mesh) ----
import numpy as np
from mathutils import Vector
AW = arm.matrix_world; Bn = arm.data.bones
z_hip = (AW @ Bn['J_Bip_C_Hips'].head_local).z; z_leg = (AW @ Bn['J_Bip_L_UpperLeg'].head_local).z
z_chest = (AW @ Bn['J_Bip_C_Chest'].head_local).z; z_knee = (AW @ Bn['J_Bip_L_LowerLeg'].head_local).z
z_waist = z_hip + (z_chest - z_hip) * 0.55
print('z', z_knee, z_leg, z_hip, z_waist, z_chest)
WAIST = float(os.environ.get('WAIST', '0.86')); HIPS = float(os.environ.get('HIPS', '1.10')); THIGH = float(os.environ.get('THIGH', '1.07'))
def bump(z, c, w): return np.exp(-((z - c) / w) ** 2)
for name in ('Body',):
    o = bpy.data.objects[name]; mw = o.matrix_world; mi = mw.inverted()
    for v in o.data.vertices:
        p = mw @ v.co; z = p.z
        if z < z_knee or z > z_chest + 0.05: continue
        # waist pinch (around the body's centre line), hips/thighs flare (around each leg's own centre below the crotch)
        sw = 1 + (WAIST - 1) * bump(z, z_waist, 0.07)
        sh = 1 + (HIPS - 1) * bump(z, (z_hip + z_leg) / 2, 0.08)
        if z > z_leg - 0.02: s = sw * sh; c = Vector((0, 0.0, z)); q = Vector((p.x * s, p.y + (p.y - 0.0) * (s - 1) * 0.6, z))
        else:
            st = 1 + (THIGH - 1) * bump(z, z_leg - 0.12, 0.12) + (HIPS - 1) * bump(z, z_leg - 0.02, 0.05)
            cx = 0.085 if p.x > 0 else -0.085
            q = Vector((cx + (p.x - cx) * st + (p.x * (st - 1) * 0.35), p.y + p.y * (st - 1) * 0.5, z))
        v.co = mi @ q
R = {'Body': float(os.environ.get('RB', '0.3')), 'Hair': float(os.environ.get('RH', '0.22'))}
for o in list(bpy.data.objects):
    if o.type != 'MESH': continue
    if o.name in R:
        n0 = len(o.data.polygons)
        bpy.context.view_layer.objects.active = o
        for s in bpy.context.selected_objects: s.select_set(False)
        o.select_set(True)
        md = o.modifiers.new('LP', 'DECIMATE'); md.decimate_type = 'COLLAPSE'; md.ratio = R[o.name]; md.use_collapse_triangulate = False
        md.use_symmetry = True; md.symmetry_axis = 'X'
        # keep the armature modifier last
        bpy.ops.object.modifier_move_to_index(modifier='LP', index=0)
        bpy.ops.object.modifier_apply(modifier='LP')
        print('decimated', o.name, n0, '->', len(o.data.polygons))
    if o.name not in ('Face',):
        for p in o.data.polygons: p.use_smooth = False          # faceted
bpy.ops.object.select_all(action='DESELECT')
print('export', bpy.ops.export_scene.vrm(filepath=OUT))

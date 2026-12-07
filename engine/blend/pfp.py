import sys, math, os
sys.path.insert(0, '/home/claude/blend')
from common import *
from mathutils import Vector, Euler, Matrix
import numpy as np
for o in list(bpy.data.objects): bpy.data.objects.remove(o)
load(os.environ.get('VRM', '/tmp/nyx_v7.vrm'))
arm = [o for o in bpy.data.objects if o.type == 'ARMATURE'][0]
P = arm.pose.bones
def rot(name, x=0, y=0, z=0):
    b = P.get(name)
    if b is None: print('nobone', name); return
    b.rotation_mode = 'XYZ'; b.rotation_euler = Euler((math.radians(x), math.radians(y), math.radians(z)))
A = {k: float(v) for k, v in (a.split('=') for a in os.environ.get('POSE', '').split(',') if a)}
g = lambda k, d: A.get(k, d)
# right arm: up, elbow bent so the wrench sits beside her cheek
rot('J_Bip_R_UpperArm', g('rux', 0), g('ruy', 0), g('ruz', 60))
rot('J_Bip_R_LowerArm', g('rlx', 0), g('rly', -120), g('rlz', 0))
rot('J_Bip_R_Hand', g('rhx', 0), g('rhy', 0), g('rhz', 0))
for f in ('Index', 'Middle', 'Ring', 'Little'):
    for k in (1, 2, 3): rot(f'J_Bip_R_{f}{k}', 0, 0, g('fing', -70))
rot('J_Bip_R_Thumb2', 0, g('th', 30), 0); rot('J_Bip_R_Thumb3', 0, g('th', 30), 0)
# left arm relaxed down, hand on hip-ish
rot('J_Bip_L_UpperArm', g('lux', 0), g('luy', 0), g('luz', -70))
rot('J_Bip_L_LowerArm', 0, g('lly', 40), 0)
# head tilt + a little lean
rot('J_Bip_C_Head', g('hx', 0), g('hy', 0), g('hz', 14)); rot('J_Bip_C_Neck', 0, 0, g('nz', 6)); rot('J_Bip_C_Spine', 0, 0, g('sz', -4))
bpy.context.view_layer.update()
# expression: big smile
for o in bpy.data.objects:
    if o.type == 'MESH' and o.data.shape_keys:
        for kb in o.data.shape_keys.key_blocks:
            if kb.name in ('Fcl_ALL_Joy',): kb.value = g('joy', 1.0)
            if kb.name in ('Fcl_MTH_A',): kb.value = g('mth', 0.25)
# wrench, parented to the right hand
hb = arm.data.bones['J_Bip_R_Hand']; M = arm.matrix_world @ P['J_Bip_R_Hand'].matrix
me = bpy.data.meshes.new('wrench'); import bmesh; bm = bmesh.new()
def box(c, s):
    r = bmesh.ops.create_cube(bm, size=1.0); vs = r['verts']
    for v in vs: v.co = Vector((v.co.x * s[0] + c[0], v.co.y * s[1] + c[1], v.co.z * s[2] + c[2]))
L = 0.17
box((0, 0, 0), (0.022, L, 0.009))                           # handle
box((0, L / 2 + 0.018, 0), (0.05, 0.02, 0.011))             # head
box((-0.016, L / 2 + 0.04, 0), (0.016, 0.03, 0.011)); box((0.016, L / 2 + 0.04, 0), (0.016, 0.03, 0.011))   # open jaw
box((0, -L / 2 - 0.012, 0), (0.034, 0.03, 0.011))           # ring end
bm.to_mesh(me); bm.free()
w = bpy.data.objects.new('Wrench', me); bpy.context.scene.collection.objects.link(w)
mat = bpy.data.materials.new('steel'); mat.use_nodes = True; bsdf = mat.node_tree.nodes['Principled BSDF']; bsdf.inputs['Base Color'].default_value = (0.62, 0.66, 0.72, 1); bsdf.inputs['Metallic'].default_value = 0.6; bsdf.inputs['Roughness'].default_value = 0.35
me.materials.append(mat)
w.parent = arm; w.parent_type = 'BONE'; w.parent_bone = 'J_Bip_R_Hand'
w.matrix_parent_inverse = Matrix.Identity(4)
w.location = Vector((g('wx', 0.0), g('wy', 0.03), g('wz', 0.0))); w.rotation_euler = Euler((math.radians(g('wrx', 0)), math.radians(g('wry', 0)), math.radians(g('wrz', 90))))
# camera on the face
head = arm.matrix_world @ P['J_Bip_C_Head'].head
sc = bpy.context.scene
cd = bpy.data.cameras.new('c'); cd.lens = g('lens', 50); co = bpy.data.objects.new('c', cd); sc.collection.objects.link(co); sc.camera = co
tgt = head + Vector((g('tx', -0.02), 0, g('tz', 0.0)))
co.location = tgt + Vector((g('cx', 0.12), g('cy', -0.95), g('cz', 0.05)))
co.rotation_euler = (tgt - co.location).to_track_quat('-Z', 'Y').to_euler()
ld = bpy.data.lights.new('sun', 'SUN'); ld.energy = 2.2; ld.color = (1, 0.93, 0.82); lo = bpy.data.objects.new('sun', ld); sc.collection.objects.link(lo); lo.rotation_euler = (math.radians(50), 0, math.radians(-30))
wd = bpy.data.worlds.new('w'); sc.world = wd; wd.use_nodes = True; wd.node_tree.nodes['Background'].inputs[1].default_value = 0.9
sc.render.film_transparent = True
mode = os.environ.get('MODE', 'preview')
if mode == 'preview':
    sc.render.engine = 'BLENDER_WORKBENCH'; sc.display.shading.color_type = 'TEXTURE'; sc.render.resolution_x = sc.render.resolution_y = 360
else:
    exec(open('/home/claude/blend/pfp_style.py').read())
sc.render.image_settings.file_format = 'PNG'; sc.render.image_settings.color_mode = 'RGBA'
sc.render.filepath = os.environ.get('OUTP', '/tmp/pfp_prev.png'); bpy.ops.render.render(write_still=True)

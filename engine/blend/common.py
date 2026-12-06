import sys, os
sys.path.insert(0, '/tmp/bscripts/addons')
import bpy, addon_utils
def setup():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    os.makedirs('/tmp/bscripts/addons', exist_ok=True)
    if not os.path.exists('/tmp/bscripts/addons/io_scene_vrm'): os.symlink('/tmp/vrmaddon/src/io_scene_vrm', '/tmp/bscripts/addons/io_scene_vrm')
    addon_utils.enable('io_scene_vrm', default_set=True)
def load(path='/mnt/user-data/uploads/vroid stuff/nyx.vrm'):
    setup(); bpy.ops.import_scene.vrm(filepath=path)
    arm = [o for o in bpy.data.objects if o.type == 'ARMATURE'][0]
    return arm

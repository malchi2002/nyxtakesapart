import bpy, sys
bpy.ops.wm.open_mainfile(filepath=sys.argv[1])
sc = bpy.context.scene
sc.render.image_settings.media_type = 'IMAGE'; sc.render.image_settings.file_format = 'PNG'; sc.render.resolution_percentage = 30
for f in sys.argv[2:]:
    sc.frame_set(int(f)); sc.render.filepath = f'/home/claude/blend/test_{int(f):04d}.png'; bpy.ops.render.render(write_still=True)

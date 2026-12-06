import bpy, sys
bpy.ops.wm.open_mainfile(filepath=sys.argv[1])
sc = bpy.context.scene
sc.render.image_settings.media_type = 'IMAGE'; sc.render.image_settings.file_format = 'PNG'; sc.render.resolution_percentage = int(sys.argv[3])
sc.frame_set(int(sys.argv[2])); sc.render.filepath = sys.argv[4]; bpy.ops.render.render(write_still=True)

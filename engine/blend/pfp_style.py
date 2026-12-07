sc.render.engine = 'BLENDER_EEVEE' if 'BLENDER_EEVEE' in [e.identifier for e in bpy.types.RenderSettings.bl_rna.properties['engine'].enum_items] else 'BLENDER_EEVEE_NEXT'
sc.render.resolution_x = sc.render.resolution_y = int(os.environ.get('RES', '300'))
sc.eevee.taa_render_samples = 16
sc.view_settings.view_transform = 'Standard'; sc.view_settings.exposure = 0.1
try: sc.view_settings.look = 'Medium Contrast'
except Exception: pass
for m in bpy.data.materials:
    if m.name.startswith('MToon Outline'): continue
    try: mt = m.vrm_addon_extension.mtoon1; ext = mt.extensions.vrmc_materials_mtoon
    except Exception: continue
    try:
        if not any(k in m.name for k in ('Onepiece', 'BibFlap', 'EYE', 'Eye', 'Brow', 'MOUTH', 'FaceMouth')):
            ext.outline_width_mode = 'worldCoordinates'; ext.outline_width_factor = 0.0016; ext.outline_color_factor = (0.07, 0.05, 0.05); ext.outline_lighting_mix_factor = 0.0
        if 'HAIR' in m.name or 'Hair' in m.name: ext.matcap_factor = (0, 0, 0)
    except Exception as ex: print('st', ex)
    if 'SKIN' in m.name and 'Face' not in m.name:
        mt.pbr_metallic_roughness.base_color_factor = (1.0, 0.82, 0.72, 1.0)

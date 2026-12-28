"""Render one camera of a saved model, optionally as a quick draft.

  python tools/render_view.py out/basel_stadt.blend Cam_Marktplatz view.png [--draft]
"""
import os
import sys

import bpy

args = [a for a in sys.argv[1:] if a != "--draft"]
blend, camera, out = args[-3:]
bpy.ops.wm.open_mainfile(filepath=os.path.abspath(blend))
sc = bpy.context.scene
if camera not in bpy.data.objects:
    sys.exit("no such camera; available: " + ", ".join(o.name for o in bpy.data.objects if o.type == "CAMERA"))
sc.camera = bpy.data.objects[camera]
if "--draft" in sys.argv:
    sc.render.resolution_percentage, sc.cycles.samples = 50, 16
sc.render.filepath = os.path.abspath(out)
bpy.ops.render.render(write_still=True)

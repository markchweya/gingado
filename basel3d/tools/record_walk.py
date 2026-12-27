"""Record a walk driven by the real controller with scripted arrow-key presses.

  python tools/record_walk.py out/basel_stadt.blend out/walk
  python tools/add_key_overlay.py out/walk basel_walk.mp4
"""
import json
import os
import sys

import bpy

bpy.ops.wm.open_mainfile(filepath=os.path.abspath(sys.argv[-2]))
OUTDIR = os.path.abspath(sys.argv[-1])
os.makedirs(OUTDIR, exist_ok=True)
ns = {"__name__": "walk_controller"}
exec(compile(bpy.data.texts["walk_controller.py"].as_string(), "walk_controller.py", "exec"), ns)
ns["build_bvh"]()
sc = bpy.context.scene
root, cam = bpy.data.objects["Walker"], bpy.data.objects["Cam_Follow"]
st = ns["WalkState"](root, cam)
sc.camera = cam
sc.render.resolution_x, sc.render.resolution_y = 960, 540
sc.render.resolution_percentage = 100
sc.cycles.samples = 6
sc.cycles.use_adaptive_sampling = True
sc.cycles.max_bounces = 3
atm = bpy.data.objects.get("Atmosphere")
if atm: atm.hide_render = True
sc.cycles.use_denoising = True
FPS = 24
# (start s, end s, keys): stand, walk to the station, turn left along the facade, run, stop
SCRIPT = [(0.0, 0.6, set()), (0.6, 3.6, {"FORWARD"}), (3.6, 5.0, {"FORWARD", "LEFT"}),
          (5.0, 7.2, {"FORWARD", "RUN"}), (7.2, 8.0, set())]
total = int(SCRIPT[-1][1] * FPS)
keylog = []
for i in range(total):
    t = i / FPS
    keys = next(k for a, b, k in SCRIPT if a <= t < b)
    st.step(1 / FPS, keys)
    keylog.append(sorted(keys))
    sc.render.filepath = os.path.join(OUTDIR, f"f{i:04d}.png")
    bpy.ops.render.render(write_still=True)
    print("frame", i, "of", total, "keys", sorted(keys), flush=True)
json.dump(keylog, open(os.path.join(OUTDIR, "keys.json"), "w"))

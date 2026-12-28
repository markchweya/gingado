"""Check the walk controller: walls stop the man, he runs at speed, and he stays out of the Rhine.

  python tools/test_walk.py out/basel_stadt.blend data
"""
import math
import os
import sys
import time

import bpy
import numpy as np
from mathutils import Vector

DATA = sys.argv[-1]
bpy.ops.wm.open_mainfile(filepath=os.path.abspath(sys.argv[-2]))
txt = bpy.data.texts["walk_controller.py"]
ns = {"__name__": "walk_controller"}
exec(compile(txt.as_string(), "walk_controller.py", "exec"), ns)
print("operator registered:", hasattr(bpy.types, "BASEL_OT_walk"))
ns["build_bvh"]()
root = bpy.data.objects["Walker"]; cam = bpy.data.objects["Cam_Follow"]
st = ns["WalkState"](root, cam)
heading0 = st.heading


def facing():
    """Direction the body points in, degrees clockwise from north, from the posed head."""
    bpy.context.view_layer.update()
    f = bpy.data.objects["WalkerHead"].matrix_world.to_3x3() @ Vector((0, -1, 0))
    return math.degrees(math.atan2(f.x, f.y))


for deg in (0, 90, 180, 270):
    st.heading = math.radians(deg)
    st.apply(0)
    off = (facing() - deg + 180) % 360 - 180
    assert abs(off) < 25, f"heading {deg} but his head points {off:.0f} degrees away from it"
print("faces the way he walks")
st = ns["WalkState"](root, cam)
st.heading = heading0
start = st.pos.copy(); print("start", tuple(round(c, 2) for c in start), "heading", round(math.degrees(st.heading)))
t0 = time.perf_counter()
for i in range(60 * 40):            # 40 s walking straight at the station
    st.step(1 / 60, {"FORWARD"})
print("ticks/s", round(2400 / (time.perf_counter() - t0)))
print("after 40s forward: moved", round((st.pos - start).length, 1), "m (should stop at the facade ~30 m)")
assert 5 < (st.pos - start).length < 45, "the station wall did not stop him"
p = st.pos.copy()
for i in range(60):
    st.step(1 / 60, {"LEFT"})
print("turned to", round(math.degrees(st.heading) % 360))
zs = []
for i in range(60 * 10):
    st.step(1 / 60, {"FORWARD", "RUN"}); zs.append(st.pos.z)
print("ran 10s: moved", round((st.pos - p).length, 1), "m, z range", round(min(zs), 2), round(max(zs), 2))
print("phase", round(st.phase, 1), "cam dist", round((cam.location - st.pos).length, 2))
# water test: teleport next to the Rhine bank at Mittlere Bruecke side, walk into river
gz = ns["ground_height"]
dem = np.load(os.path.join(DATA, "dem.npy"))
X0, Y1, OX, OY, OZ = 2610300, 1268900, 2611700.0, 1267425.0, 244.6
# a land cell 12 m from the water, near Mittlere Bruecke, and the direction to the water
best = None
for iy in range(0, dem.shape[0], 3):
    for ix in range(0, dem.shape[1], 3):
        x, y = X0 + ix * 2 + 1, Y1 - iy * 2 - 1
        if dem[iy, ix] > 250 and abs(x - 2611300) < 300 and abs(y - 1267550) < 300:
            for ang in range(0, 360, 30):
                a = math.radians(ang)
                jx, jy = int(ix + math.sin(a) * 6), int(iy - math.cos(a) * 6)
                if 0 <= jx < dem.shape[1] and 0 <= jy < dem.shape[0] and dem[jy, jx] < 245.2:
                    best = (x, y, ang); break
        if best: break
    if best: break
print("bank start", best)
x, y, ang = best
st.pos = Vector((x - OX, y - OY, 0)); st.pos.z = ns["ground_height"](st.pos, 100)[0]
st.heading = math.radians(ang)
p = st.pos.copy()
for i in range(60 * 20):
    st.step(1 / 60, {"FORWARD"})
print("walked 20s toward the Rhine: moved", round((st.pos - p).length, 1), "m, z", round(st.pos.z, 2), "(water surface is 0)")
assert st.pos.z > -0.2, "he walked into the river"
print("OK")

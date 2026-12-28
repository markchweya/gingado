"""Check the lead's walk:  python tools/test_people.py data

Cadence and speed must be natural, the soles must reach the ground, and the planted foot must not slide.
"""
import math
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import bpy  # noqa: E402
import numpy as np  # noqa: E402
import people  # noqa: E402

rb = os.path.join(os.path.abspath(sys.argv[1]), "rb")
bpy.ops.wm.read_factory_settings(use_empty=True)
sc = bpy.context.scene
sc.render.fps = 24
root, arm = people.add_person(os.path.join(rb, "av", "Male_Adult_07"),
                              os.path.join(rb, "anim", "m_walk_neutral_02.max.fbx"), (0, 0, 0), math.pi / 2)
lift = people.settle(root, arm, range(1, 27))
print(f"{root['steps_per_min']:.0f} steps/min, {root['speed']:.2f} m/s, sole {lift * 100:.1f} cm off the ground")
assert 100 <= root["steps_per_min"] <= 120 and 1.2 <= root["speed"] <= 1.5 and abs(lift) < 0.02
toes = []
for f in range(1, 97):
    sc.frame_set(f)
    toes.append([(arm.matrix_world @ people.bone(arm, n).head)[:] for n in ("L Toe0", "R Toe0")])
toes = np.array(toes)
for i, side in enumerate(("left", "right")):
    p = toes[:, i]
    down = p[1:, 2] < p[:, 2].min() + 0.01
    slide = np.linalg.norm(np.diff(p[:, :2], axis=0), axis=1)[down] * 24
    print(f"{side} foot: planted {down.mean():.0%} of the time, slides {np.median(slide) * 100:.0f} cm/s (median)")
    assert down.mean() > 0.3 and np.median(slide) < 0.1
heading = toes[-1].mean(0) - toes[0].mean(0)
assert heading[0] > 4 and abs(heading[1]) < 0.2, "he does not walk where he is pointed"
print("OK")

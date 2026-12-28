"""Walk a man through the Basel model with the keyboard.

Embedded in basel_stadt.blend as a text block that registers itself when the file opens
(allow "Auto Run Python Scripts", or open the Text Editor and press Run Script once).

    View3D > Sidebar (N) > Basel > "Walk with arrow keys"

    Up / W      walk forward          Shift   run
    Down / S    walk backward         Esc     stop walking
    Left / A    turn left             (mouse still orbits nothing: the camera follows him)
    Right / D   turn right

The man follows the terrain, steps up kerbs and stairs below 0.6 m, stops at walls, keeps
out of the Rhine and walks across the bridges. A third-person camera follows him and is
pulled in when a wall would block the view.
"""
import math
import time

import bpy
from mathutils import Vector
from mathutils.bvhtree import BVHTree

WALK_SPEED = 1.4          # m/s
RUN_SPEED = 3.6
TURN_RATE = math.radians(120)
STEP_UP = 0.6             # highest step he climbs
BODY_RADIUS = 0.35
CAM_DISTANCE = 5.5
CAM_HEIGHT = 2.3
SOLID = ("Terrain", "Buildings", "Bridges", "Roads", "Footways", "Pavements", "Cobbles", "Squares")
WATER = "Rhine"

_bvh = {}


def build_bvh(report=print):
    """BVH trees of the static city, built once per session (a few seconds)."""
    if _bvh:
        return _bvh
    t0 = time.time()
    dg = bpy.context.evaluated_depsgraph_get()
    for name in SOLID + (WATER,):
        obj = bpy.data.objects.get(name)
        if obj is not None:
            _bvh[name] = (BVHTree.FromObject(obj, dg), obj.matrix_world.copy())
    report(f"Basel walk: collision ready in {time.time() - t0:.1f} s")
    return _bvh


def _cast(names, origin, direction, distance):
    best = None
    for name in names:
        entry = _bvh.get(name)
        if not entry:
            continue
        tree, mw = entry
        inv = mw.inverted()
        o = inv @ origin
        d = (inv.to_3x3() @ direction).normalized()
        loc, nor, _i, dist = tree.ray_cast(o, d, distance)
        if loc is not None and (best is None or dist < best[1]):
            best = (mw @ loc, dist)
    return best


def ground_height(pos, current_z):
    """Height of the walkable surface under pos, and whether it is water."""
    top = Vector((pos.x, pos.y, current_z + STEP_UP + 0.3))
    down = Vector((0, 0, -1))
    solid = _cast(SOLID, top, down, 200.0)
    water = _cast((WATER,), top, down, 200.0)
    if solid is None:
        return None, False
    in_water = water is not None and water[0].z > solid[0].z + 0.05
    return solid[0].z, in_water


class WalkState:
    def __init__(self, root, cam):
        self.root = root
        self.cam = cam
        self.pos = root.location.copy()
        self.heading = math.pi - root.rotation_euler.z      # radians clockwise from north
        self.phase = float(root.get("idle_frame", 1.0))
        self.keys = set()
        self.cam_pos = None

    def forward(self):
        return Vector((math.sin(self.heading), math.cos(self.heading), 0.0))

    def step(self, dt, keys=None):
        keys = self.keys if keys is None else keys
        turn = (("LEFT" in keys) - ("RIGHT" in keys))
        move = (("FORWARD" in keys) - ("BACK" in keys))
        self.heading -= turn * TURN_RATE * dt
        speed = (RUN_SPEED if "RUN" in keys else WALK_SPEED) * move
        if move < 0:
            speed *= 0.6                          # walking backwards is slower
        moved = 0.0
        if speed:
            fwd = self.forward() * (1 if speed > 0 else -1)
            dist = abs(speed) * dt
            blocked = any(_cast(SOLID, self.pos + Vector((0, 0, h)), fwd, dist + BODY_RADIUS)
                          for h in (0.7, 1.5))
            if not blocked:
                new = self.pos + fwd * dist
                gz, in_water = ground_height(new, self.pos.z)
                if gz is not None and not in_water and gz - self.pos.z < STEP_UP:
                    new.z = gz
                    self.pos = new
                    moved = dist * (1 if speed > 0 else -1)
        cycle0, cycle1 = self.root.get("cycle", (1.0, 48.0))
        length = cycle1 - cycle0
        if moved:
            self.phase += moved * self.root.get("frames_per_m", 23.0)
        else:
            # settle into the standing pose
            idle = self.root.get("idle_frame", cycle0)
            delta = (idle - self.phase + length / 2) % length - length / 2
            self.phase += delta * min(1.0, dt * 8)
        self.phase = cycle0 + (self.phase - cycle0) % length
        self.apply(dt)
        return moved

    def apply(self, dt):
        self.root.location = self.pos
        self.root.rotation_euler = (0.0, 0.0, math.pi - self.heading)
        f = self.phase
        bpy.context.scene.frame_set(int(f), subframe=f - int(f))
        if self.cam is None:
            return
        target = self.pos + Vector((0, 0, 1.55))
        want = self.pos - self.forward() * CAM_DISTANCE + Vector((0, 0, CAM_HEIGHT))
        ray = want - target
        hit = _cast(SOLID, target, ray.normalized(), ray.length)
        if hit is not None:
            want = target + ray.normalized() * max(0.8, hit[1] - 0.3)
        if self.cam_pos is None:
            self.cam_pos = want
        else:
            self.cam_pos = self.cam_pos.lerp(want, 1.0 - math.exp(-6.0 * dt))
        self.cam.location = self.cam_pos
        self.cam.rotation_euler = (target - self.cam_pos).to_track_quat("-Z", "Y").to_euler()


KEYMAP = {
    "UP_ARROW": "FORWARD", "W": "FORWARD",
    "DOWN_ARROW": "BACK", "S": "BACK",
    "LEFT_ARROW": "LEFT", "A": "LEFT",
    "RIGHT_ARROW": "RIGHT", "D": "RIGHT",
    "LEFT_SHIFT": "RUN", "RIGHT_SHIFT": "RUN",
}


class BASEL_OT_walk(bpy.types.Operator):
    """Walk the man through Basel with the arrow keys (Shift runs, Esc stops)"""
    bl_idname = "basel.walk"
    bl_label = "Walk with arrow keys"

    _timer = None

    def invoke(self, context, event):
        root = bpy.data.objects.get("Walker")
        if root is None:
            self.report({"ERROR"}, "No object named 'Walker' in this file")
            return {"CANCELLED"}
        if context.area is None or context.area.type != "VIEW_3D":
            self.report({"ERROR"}, "Start walking from a 3D Viewport")
            return {"CANCELLED"}
        build_bvh(lambda m: self.report({"INFO"}, m))
        cam = bpy.data.objects.get("Cam_Follow")
        self.state = WalkState(root, cam)
        scene = context.scene
        self.prev_camera = scene.camera
        if cam is not None:
            scene.camera = cam
        space = context.space_data
        self.prev_view = space.region_3d.view_perspective
        space.region_3d.view_perspective = "CAMERA"
        if space.shading.type in ("SOLID", "WIREFRAME"):
            space.shading.type = "MATERIAL"
        context.area.header_text_set("Walking: arrows or WASD move and turn, Shift runs, Esc stops")
        self.last = time.perf_counter()
        self._timer = context.window_manager.event_timer_add(1 / 60, window=context.window)
        context.window_manager.modal_handler_add(self)
        self.state.apply(0.0)
        return {"RUNNING_MODAL"}

    def modal(self, context, event):
        if event.type == "ESC" and event.value == "PRESS":
            return self.finish(context)
        action = KEYMAP.get(event.type)
        if action:
            if event.value == "PRESS":
                self.state.keys.add(action)
            elif event.value == "RELEASE":
                self.state.keys.discard(action)
            return {"RUNNING_MODAL"}
        if event.type == "TIMER":
            now = time.perf_counter()
            dt = min(0.1, now - self.last)
            self.last = now
            self.state.step(dt)
            context.area.tag_redraw()
            return {"RUNNING_MODAL"}
        return {"PASS_THROUGH"}

    def finish(self, context):
        context.window_manager.event_timer_remove(self._timer)
        context.area.header_text_set(None)
        if self.prev_camera is not None:
            context.scene.camera = self.prev_camera
        context.space_data.region_3d.view_perspective = self.prev_view
        return {"FINISHED"}


class BASEL_PT_walk(bpy.types.Panel):
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "Basel"
    bl_label = "Walk through Basel"

    def draw(self, context):
        col = self.layout.column()
        col.operator(BASEL_OT_walk.bl_idname, icon="ARMATURE_DATA")
        col.label(text="Arrows / WASD: move and turn")
        col.label(text="Shift: run    Esc: stop")


CLASSES = (BASEL_OT_walk, BASEL_PT_walk)


def register():
    for cls in CLASSES:
        old = getattr(bpy.types, cls.__name__, None)
        if old is not None:
            bpy.utils.unregister_class(old)
        bpy.utils.register_class(cls)


def unregister():
    for cls in reversed(CLASSES):
        if getattr(bpy.types, cls.__name__, None) is not None:
            bpy.utils.unregister_class(cls)


register()

"""Realistic walking people: Microsoft Rocketbox avatars (MIT) driven by the library's motion capture.

add_person(folder, clip, pos, heading, ...) imports one avatar, puts it on the ground and loops the clip with its
recorded root motion, so forward speed always equals stride length and the planted foot stays put.
"""
import glob
import math
import os

import bpy
from mathutils import Matrix, Vector


def _fcurves(act):
    return [fc for la in act.layers for st in la.strips for bag in st.channelbags for fc in bag.fcurves]


def _image(folder, suffix, data=False):
    f = sorted(glob.glob(os.path.join(folder, "*" + suffix + ".tga")))
    if not f:
        return None
    im = bpy.data.images.load(f[0], check_existing=True)
    if data:
        im.colorspace_settings.name = "Non-Color"
    return im


def _material(m, folder, part):
    """Skin/cloth or hair-card material from the avatar's own textures."""
    m.node_tree.nodes.clear()
    n, l = m.node_tree.nodes, m.node_tree.links
    out, b = n.new("ShaderNodeOutputMaterial"), n.new("ShaderNodeBsdfPrincipled")
    l.new(b.outputs[0], out.inputs[0])

    def tex(suffix, data=False):
        im = _image(folder, suffix, data)
        if im:
            t = n.new("ShaderNodeTexImage")
            t.image = im
            return t
    c = tex(part + "_color")
    if c:
        l.new(c.outputs[0], b.inputs["Base Color"])
    if part == "opacity":
        l.new(c.outputs["Alpha"], b.inputs["Alpha"])
        b.inputs["Roughness"].default_value = 0.6
        return
    nm = tex(part + "_normal", True)
    if nm:
        k = n.new("ShaderNodeNormalMap")
        k.inputs["Strength"].default_value = 1.0
        l.new(nm.outputs[0], k.inputs["Color"])
        l.new(k.outputs[0], b.inputs["Normal"])
    b.inputs["Roughness"].default_value = 0.55 if part == "head" else 0.8
    b.inputs["Specular IOR Level"].default_value = 0.35 if part == "head" else 0.2
    if part == "head":
        b.inputs["Subsurface Weight"].default_value = 0.08
        b.inputs["Subsurface Radius"].default_value = (0.01, 0.004, 0.002)


_clips = {}


def _rel_rest(arm):
    """Rest rotation of every bone relative to its parent."""
    return {b.name: ((b.parent.matrix_local.inverted() if b.parent else Matrix()) @ b.matrix_local).to_quaternion()
            for b in arm.data.bones}


def _leg(arm):
    b = {x.name: x.head_local for x in arm.data.bones}
    hip, knee, foot = (next(v for k, v in b.items() if k.endswith(n)) for n in ("L Thigh", "L Calf", "L Foot"))
    return (hip - knee).length + (knee - foot).length


def _keep_rate(fn, **kw):
    """Run an FBX import without letting it change the scene's frame rate; returns (new objects, file fps)."""
    r = bpy.context.scene.render
    fps, old = r.fps, set(bpy.data.objects)
    fn(**kw)
    src = r.fps / r.fps_base
    r.fps, r.fps_base = fps, 1.0
    return [o for o in bpy.data.objects if o not in old], src


def _clip(path):
    """Import a motion clip once: per source frame, the root's place and turn and each bone's parent-relative turn."""
    if path not in _clips:
        sc = bpy.context.scene
        new, src = _keep_rate(bpy.ops.import_scene.fbx, filepath=path)
        arm = next(o for o in new if o.type == "ARMATURE")
        rest = _rel_rest(arm)
        f0, f1 = (round(x) for x in arm.animation_data.action.frame_range)
        frames = []
        for f in range(f0, f1 + 1):
            sc.frame_set(f)
            loc, rot, _s = arm.matrix_basis.decompose()
            frames.append((loc, rot, {b.name: rest[b.name] @ b.matrix_basis.to_quaternion() for b in arm.pose.bones}))
        leg = _leg(arm) * arm.scale.x
        for o in new:
            bpy.data.objects.remove(o)
        _clips[path] = frames, src, leg
    return _clips[path]


def _import_avatar(folder):
    new, _src = _keep_rate(bpy.ops.import_scene.fbx, use_anim=False,
                           filepath=os.path.join(folder, os.path.basename(folder) + ".fbx"))
    arm = next(o for o in new if o.type == "ARMATURE")
    meshes = [o for o in new if o.type == "MESH"]
    keep = [o for o in meshes if "hipoly" in o.name.lower()] or meshes[:1]
    for o in new:
        if o is not arm and o not in keep:
            bpy.data.objects.remove(o)
    for me in keep:
        for sl in me.material_slots:
            low = sl.material.name.lower()
            _material(sl.material, folder, "opacity" if "opac" in low else "head" if "head" in low else "body")
        for p in me.data.polygons:
            p.use_smooth = True
    return arm


def add_person(folder, clip, pos, heading, phase=0.0, name=None, tweak=None):
    """Put one avatar at pos, walking along heading (radians clockwise from north).

    phase: seconds into the clip at frame 1. tweak(bone name, scene frame) may return an extra rotation; giving one
    bakes the scene's whole frame range instead of looping a single cycle. Returns (root, armature).
    """
    sc = bpy.context.scene
    frames, src, leg = _clip(clip)
    arm = _import_avatar(folder)
    rest = {k: q.inverted() for k, q in _rel_rest(arm).items()}
    size = _leg(arm) * arm.scale.x / leg
    n, r = len(frames) - 1, sc.render.fps / src            # the last frame repeats the first
    step = frames[-1][0] - frames[0][0]
    step.z = 0
    act = bpy.data.actions.new((name or os.path.basename(folder)) + " walk")
    arm.animation_data_create().action = act
    arm.rotation_mode = "QUATERNION"
    first = frames[0][0].copy()
    if tweak:
        times = [(f, (f - 1 + phase * sc.render.fps) / r) for f in range(sc.frame_start - 1, sc.frame_end + 2)]
    else:
        times = [(1 + i * r - phase * sc.render.fps, i) for i in range(n + 1)]
    last = {}

    def put(ob, path, value, f, tag):
        if path == "rotation_quaternion":
            if tag in last:
                value.make_compatible(last[tag])
            last[tag] = value.copy()
        setattr(ob, path, value)
        ob.keyframe_insert(path, frame=f)
    for f, t in times:
        c, u = divmod(t, n) if tweak else (0, t)
        i = min(int(u), n - 1)
        w = u - i
        (l0, r0, b0), (l1, r1, b1) = frames[i], frames[i + 1]
        loc = l0.lerp(l1, w) + step * c
        put(arm, "location", Vector(((loc.x - first.x) * size, (loc.y - first.y) * size, loc.z * size)), f, "")
        put(arm, "rotation_quaternion", r0.slerp(r1, w), f, "")
        for pb in arm.pose.bones:
            if pb.name in b0 and not pb.name.endswith("Nub"):
                pb.rotation_mode = "QUATERNION"
                q = rest[pb.name] @ b0[pb.name].slerp(b1[pb.name], w)
                extra = tweak and tweak(pb.name, f)
                put(pb, "rotation_quaternion", q @ extra if extra else q, f, pb.name)
    for fc in _fcurves(act):
        for k in fc.keyframe_points:
            k.interpolation = "LINEAR"
        if not tweak:
            md = fc.modifiers.new("CYCLES")
            if fc.data_path == "location" and fc.array_index < 2:
                md.mode_before = md.mode_after = "REPEAT_OFFSET"
    root = bpy.data.objects.new(name or os.path.basename(folder), None)
    sc.collection.objects.link(root)
    arm.parent = root
    arm.matrix_parent_inverse = Matrix()
    root.location = pos
    root.rotation_euler = (0, 0, math.pi - heading)
    root["speed"] = step.length * size / (n / src)
    root["steps_per_min"] = 2 * 60 / (n / src)
    return root, arm


def bone(arm, end):
    return next(b for b in arm.pose.bones if b.name.endswith(end))


def settle(root, arm, frames):
    """Lift or lower the figure so the lowest sole over one cycle touches the root's own ground height."""
    sc, dg = bpy.context.scene, bpy.context.evaluated_depsgraph_get()
    me = next(o for o in arm.children if o.type == "MESH")
    low = []
    for f in frames:
        sc.frame_set(f)
        ev = me.evaluated_get(bpy.context.evaluated_depsgraph_get())
        m = ev.to_mesh()
        low.append(min((ev.matrix_world @ v.co).z for v in m.vertices))
        ev.to_mesh_clear()
    low.sort()
    dz = root.location.z - low[len(low) // 2]
    root.location.z += dz
    return dz

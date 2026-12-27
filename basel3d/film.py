"""Turn basel_stadt.blend into a short film: the man walks through Basel.

  python film.py out/basel_stadt.blend out/film            build basel_film.blend and render all frames
  python film.py ... --only 30,200 --scale 50              test frames
Finished frames are skipped, so an interrupted render resumes. Encode with grade_film.py.
"""
import argparse
import math
import os
import random
import sys

import bpy
import bmesh
import numpy as np
from mathutils import Quaternion, Vector

ap = argparse.ArgumentParser()
ap.add_argument("blend")
ap.add_argument("out")
ap.add_argument("--only", default="")
ap.add_argument("--scale", type=int, default=100)
ap.add_argument("--samples", type=int, default=8)
argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else sys.argv[1:]
A = ap.parse_args(argv)
A.blend, A.out = os.path.abspath(A.blend), os.path.abspath(A.out)
os.makedirs(A.out, exist_ok=True)

OX, OY, OZ = 2611700, 1267425, 244.6
FPS = 24
SUN_EL, SUN_AZ = math.radians(17), math.radians(243)      # low, warm evening sun
SUN_DIR = Vector((math.sin(SUN_AZ) * math.cos(SUN_EL), math.cos(SUN_AZ) * math.cos(SUN_EL), math.sin(SUN_EL)))

bpy.ops.wm.open_mainfile(filepath=A.blend)
sc = bpy.context.scene
sc.render.fps = FPS
D = bpy.data


def P(x, y, z=0.0):
    return Vector((x - OX, y - OY, z))


# ---------------------------------------------------------------- look
def low_sun():
    so = D.objects["Sun"]
    so.rotation_euler = SUN_DIR.to_track_quat("Z", "Y").to_euler()
    so.data.color = (1.0, 0.80, 0.58)
    so.data.energy = 5.5
    nt = sc.world.node_tree
    for n in list(nt.nodes):
        if n.type == "TEX_SKY":
            n.sun_elevation = SUN_EL
            lk = n.outputs[0].links[0]
            bg = lk.to_node                                # cloud-filled sky: softer, less blue shadows
            hs = nt.nodes.new("ShaderNodeHueSaturation")
            hs.inputs["Saturation"].default_value = 0.35
            nt.links.new(n.outputs[0], hs.inputs["Color"])
            nt.links.new(hs.outputs[0], bg.inputs[0])
            bg.inputs["Strength"].default_value *= 1.35


def haze():
    """Aerial perspective in every material: distance fades to sky haze, warmer towards the sun."""
    D.objects["Atmosphere"].hide_render = True            # replaces the slow volume box
    g = D.node_groups.new("Aerial haze", "ShaderNodeTree")
    g.interface.new_socket("Shader", in_out="INPUT", socket_type="NodeSocketShader")
    g.interface.new_socket("Shader", in_out="OUTPUT", socket_type="NodeSocketShader")
    n, l = g.nodes, g.links
    gi, go = n.new("NodeGroupInput"), n.new("NodeGroupOutput")
    cd, lp, geo = n.new("ShaderNodeCameraData"), n.new("ShaderNodeLightPath"), n.new("ShaderNodeNewGeometry")

    def math_(op, a, b):
        m = n.new("ShaderNodeMath")
        m.operation = op
        for i, v in enumerate((a, b)):
            if isinstance(v, (int, float)):
                m.inputs[i].default_value = v
            elif v is not None:
                l.new(v, m.inputs[i])
        return m.outputs[0]
    fac = math_("SUBTRACT", 1.0, math_("EXPONENT", math_("DIVIDE", cd.outputs["View Distance"], -2600.0), None))
    fac = math_("MULTIPLY", math_("MULTIPLY", fac, 0.9), lp.outputs["Is Camera Ray"])
    dot = n.new("ShaderNodeVectorMath")
    dot.operation = "DOT_PRODUCT"
    l.new(geo.outputs["Incoming"], dot.inputs[0])
    dot.inputs[1].default_value = -SUN_DIR
    glow = math_("POWER", math_("MAXIMUM", dot.outputs["Value"], 0.0), 4.0)
    mix = n.new("ShaderNodeMix")
    mix.data_type = "RGBA"
    l.new(glow, mix.inputs[0])
    mix.inputs[6].default_value = (0.42, 0.52, 0.68, 1)
    mix.inputs[7].default_value = (1.05, 0.72, 0.45, 1)
    em, ms = n.new("ShaderNodeEmission"), n.new("ShaderNodeMixShader")
    l.new(mix.outputs[2], em.inputs[0])
    l.new(fac, ms.inputs[0])
    l.new(gi.outputs[0], ms.inputs[1])
    l.new(em.outputs[0], ms.inputs[2])
    l.new(ms.outputs[0], go.inputs[0])
    for m in D.materials:
        if m.name == "Haze" or not m.node_tree:
            continue
        for o in [x for x in m.node_tree.nodes if x.type == "OUTPUT_MATERIAL"]:
            if o.inputs[0].is_linked:
                src = o.inputs[0].links[0].from_socket
                gn = m.node_tree.nodes.new("ShaderNodeGroup")
                gn.node_tree = g
                m.node_tree.links.new(src, gn.inputs[0])
                m.node_tree.links.new(gn.outputs[0], o.inputs[0])
        m.cycles.emission_sampling = "NONE"


def waves(total):
    """River surface: long swells, chop and fine ripples, drifting and evolving over time."""
    m = D.materials["Rhine"]
    n, l = m.node_tree.nodes, m.node_tree.links
    b = next(x for x in n if x.type == "BSDF_PRINCIPLED")
    tc = n.new("ShaderNodeTexCoord")
    prev = None
    for scale, dist, speed, seed in ((0.10, 0.55, 0.25, 0), (0.45, 0.22, 0.5, 7), (2.2, 0.05, 1.1, 19)):
        mp = n.new("ShaderNodeMapping")
        mp.inputs["Rotation"].default_value = (0, 0, math.radians(35))
        mp.inputs["Scale"].default_value = (scale, scale * 0.45, 1)
        l.new(tc.outputs["Object"], mp.inputs[0])
        t = n.new("ShaderNodeTexNoise")
        t.noise_dimensions = "4D"
        t.inputs["Scale"].default_value = 1.0
        t.inputs["Detail"].default_value = 3
        w = t.inputs["W"]
        for f in (1, total):
            w.default_value = seed + speed * f / FPS
            w.keyframe_insert("default_value", frame=f)
        l.new(mp.outputs[0], t.inputs["Vector"])
        bp = n.new("ShaderNodeBump")
        bp.inputs["Strength"].default_value = 0.8
        bp.inputs["Distance"].default_value = dist
        l.new(t.outputs[0], bp.inputs["Height"])
        if prev:
            l.new(prev.outputs[0], bp.inputs["Normal"])
        prev = bp
    l.new(prev.outputs[0], b.inputs["Normal"])
    b.inputs["Base Color"].default_value = (0.012, 0.042, 0.036, 1)
    b.inputs["Roughness"].default_value = 0.05
    for a in D.actions:                                    # constant drift
        for fc in getattr(a, "fcurves", []):
            for k in fc.keyframe_points:
                k.interpolation = "LINEAR"


def photo_material(name, tex, size, tint=(1, 1, 1)):
    m = D.materials.new(name)
    m.use_nodes = True
    n, l = m.node_tree.nodes, m.node_tree.links
    b = next(x for x in n if x.type == "BSDF_PRINCIPLED")
    img = next((i for i in D.images if f"{tex}_diff" in i.filepath or f"{tex}_diff" in i.name), None)
    if img:
        tc, mp, t, mx = (n.new(x) for x in ("ShaderNodeTexCoord", "ShaderNodeMapping", "ShaderNodeTexImage",
                                            "ShaderNodeMix"))
        t.image, t.projection, t.projection_blend = img, "BOX", 0.2
        mp.inputs["Scale"].default_value = (1 / size,) * 3
        mx.data_type, mx.blend_type = "RGBA", "MULTIPLY"
        mx.inputs[0].default_value = 1
        mx.inputs[7].default_value = (*tint, 1)
        l.new(tc.outputs["Object"], mp.inputs[0])
        l.new(mp.outputs[0], t.inputs[0])
        l.new(t.outputs[0], mx.inputs[6])
        l.new(mx.outputs[2], b.inputs["Base Color"])
    b.inputs["Roughness"].default_value = 0.85
    return m


BR_A, BR_B = P(2611299, 1267672), P(2611451, 1267785)     # Grossbasel and Kleinbasel ends


def mittlere_bruecke():
    """Rebuild the Mittlere Brücke: stone arches, parapets, raised pavements, tram rails, lamps."""
    a, b = BR_A, BR_B
    d = b - a
    ln = d.length
    d.normalize()
    s = Vector((d.y, -d.x, 0))                             # upstream side
    za, zb = 8.84, 8.62                                    # road deck of the source model
    # the source model hangs the footpaths at river-bank level, metres below the road
    old = D.objects["Bridges"].data
    bm = bmesh.new()
    bm.from_mesh(old)
    low = [v for v in bm.verts if -12 < (v.co - a).dot(d) < ln + 12 and abs((v.co - a).dot(s)) < 11 and v.co.z < 7.0]
    bmesh.ops.delete(bm, geom=list({f for v in low for f in v.link_faces if all(w.co.z < 7.0 for w in f.verts)}),
                     context="FACES")
    bm.to_mesh(old)
    half, arches, water = 8.8, 6, 0.0
    v, f, mi = [], [], []

    def quad(m, *pts):
        f.append(tuple(range(len(v), len(v) + 4)))
        v.extend(pts)
        mi.append(m)

    def under(t):
        span = ln / arches
        x = (t % span) - span / 2
        clear = span / 2 - 1.6
        top = za + (zb - za) * t / ln - 0.9
        return water - 2 if abs(x) > clear else water + 1.2 + (top - water - 1.2) * math.sqrt(1 - (x / clear) ** 2)

    def q(p, off, z):
        return Vector((p.x, p.y, 0)) + s * off + Vector((0, 0, z))
    steps = 240
    for i in range(steps):
        t0, t1 = ln * i / steps, ln * (i + 1) / steps
        z0, z1 = za + (zb - za) * t0 / ln, za + (zb - za) * t1 / ln
        u0, u1 = under(t0 + 1e-4), under(t1 - 1e-4)
        p0, p1 = a + d * t0, a + d * t1

        def strip(m, o0, h0, o1, h1):
            quad(m, q(p0, o0, z0 + h0), q(p1, o0, z1 + h0), q(p1, o1, z1 + h1), q(p0, o1, z0 + h1))
        for g in (-1, 1):
            quad(0, q(p0, g * half, u0), q(p1, g * half, u1), q(p1, g * half, z1 + 1.0), q(p0, g * half, z0 + 1.0))
            strip(0, g * (half + .08), 1.0, g * (half - .48), 1.0)      # coping
            strip(0, g * (half + .08), 1.0, g * (half + .08), .84)
            strip(0, g * (half - .48), 1.0, g * (half - .48), .84)
            strip(0, g * (half - .4), .0, g * (half - .4), 1.0)
            strip(2, g * (half - .4), .15, g * 5.2, .15)               # pavement
            strip(0, g * 5.2, .15, g * 5.0, .15)                       # kerb
            strip(0, g * 5.0, .15, g * 5.0, .0)
            for r_ in (0.95, 2.38):
                strip(3, g * (r_ - .035), .035, g * (r_ + .035), .035)
        strip(1, -5.0, .025, 5.0, .025)
        quad(0, q(p0, -half, u0), q(p1, -half, u1), q(p1, half, u1), q(p0, half, u0))
    for k in range(7):                                     # lamp posts
        for g in (-1, 1):
            c = a + d * (ln * (k + .5) / 7) + s * g * (half - .75)
            z = za + .15
            for r_, h0, h1, m in ((.11, 0, .9, 4), (.05, .9, 4.6, 4), (.2, 4.6, 5.05, 5), (.24, 5.05, 5.12, 4)):
                ring = [Vector((math.cos(j * math.pi / 4) * r_, math.sin(j * math.pi / 4) * r_, 0)) for j in range(9)]
                for j in range(8):
                    e0, e1 = Vector((c.x, c.y, z + h0)), Vector((c.x, c.y, z + h1))
                    quad(m, e0 + ring[j], e0 + ring[j + 1], e1 + ring[j + 1], e1 + ring[j])
    me = D.meshes.new("Mittlere Bruecke")
    me.from_pydata(v, [], f)
    for m in (photo_material("Bridge stone", "sandstone", 3.0, (0.62, 0.72, 0.86)), photo_material("Bridge road", "asphalt", 4.0),
              photo_material("Bridge pavement", "pavement", 3.0), D.materials["RailSteel"], D.materials["Mast"],
              D.materials["ClockFace"]):
        me.materials.append(m)
    me.polygons.foreach_set("material_index", mi)
    sc.collection.objects.link(D.objects.new("Mittlere Bruecke", me))
    D.objects["Bridges"].data.materials[0] = photo_material("Bridge deck", "asphalt", 4.0)


def leafy_trees():
    """Replace the smooth crowns with leaf cards on a branching trunk (one mesh, shared by all trees)."""
    rng = random.Random(4)
    me = D.objects["TreeTemplate"].data
    v, f, mi = [], [], []

    def limb(p, q, r0, r1):
        ax = (q - p).normalized()
        u = ax.orthogonal().normalized()
        w = ax.cross(u)
        n0 = len(v)
        for c, r in ((p, r0), (q, r1)):
            v.extend(c + (u * math.cos(k * math.pi / 4) + w * math.sin(k * math.pi / 4)) * r for k in range(8))
        for k in range(8):
            f.append((n0 + k, n0 + (k + 1) % 8, n0 + 8 + (k + 1) % 8, n0 + 8 + k))
            mi.append(0)
    fork = Vector((0, 0, 2.3))
    limb(Vector((0, 0, 0)), fork, .17, .12)
    clumps = []
    for _ in range(46):
        th, ph = rng.uniform(0, 2 * math.pi), math.acos(rng.uniform(-.75, 1))
        rr = rng.uniform(.55, 1.0)
        c = Vector((math.sin(ph) * math.cos(th) * 1.9 * rr, math.sin(ph) * math.sin(th) * 1.9 * rr,
                    4.55 + math.cos(ph) * 1.95 * rr))
        clumps.append((c, rng.uniform(.5, .85)))
    for c, _r in clumps[:14]:
        mid = fork.lerp(c, .5) + Vector((0, 0, .25))
        limb(fork, mid, .07, .045)
        limb(mid, c, .045, .015)
    for c, r in clumps:
        for _ in range(230):
            o = Vector([rng.gauss(0, 1) for _ in range(3)]).normalized() * r * rng.random() ** .4
            nrm = (o.normalized() + Vector([rng.gauss(0, .6) for _ in range(3)])).normalized()
            u = nrm.orthogonal().normalized()
            u.rotate(Quaternion(nrm, rng.uniform(0, 6.28)))
            w = nrm.cross(u)
            z = rng.uniform(.05, .085)
            n0 = len(v)
            v.extend((c + o - u * z * 1.5, c + o + w * z * .8, c + o + u * z * 1.5, c + o - w * z * .8))
            f.append((n0, n0 + 1, n0 + 2, n0 + 3))
            mi.append(1)
    me.clear_geometry()
    me.from_pydata(v, [], f)
    me.materials.clear()
    leaves = D.materials["Leaves"]
    n, l = leaves.node_tree.nodes, leaves.node_tree.links
    b = next(x for x in n if x.type == "BSDF_PRINCIPLED")
    for lk in list(b.inputs["Normal"].links):
        l.remove(lk)
    b.inputs["Roughness"].default_value = .55
    ramp = next(x for x in n if x.type == "VALTORGB").color_ramp
    ramp.elements[0].color, ramp.elements[1].color = (.10, .20, .035, 1), (.26, .30, .07, 1)
    tr, ms = n.new("ShaderNodeBsdfTranslucent"), n.new("ShaderNodeMixShader")
    l.new(b.inputs["Base Color"].links[0].from_socket, tr.inputs[0])
    out = next(x for x in n if x.type == "OUTPUT_MATERIAL")
    ms.inputs[0].default_value = .35
    l.new(b.outputs[0], ms.inputs[1])
    l.new(tr.outputs[0], ms.inputs[2])
    l.new(ms.outputs[0], out.inputs[0])
    me.materials.append(D.materials["Bark"])
    me.materials.append(leaves)
    me.polygons.foreach_set("material_index", mi)


def dry_ground():
    """No wet sheen on streets, and lift the near-black shadows baked into the aerial photo."""
    for name in ("Ground", "Asphalt", "Cobbles", "Pavement"):
        m = D.materials[name]
        b = next(x for x in m.node_tree.nodes if x.type == "BSDF_PRINCIPLED")
        for lk in list(b.inputs["Specular IOR Level"].links):
            m.node_tree.links.remove(lk)
        b.inputs["Specular IOR Level"].default_value = .12
        if name == "Ground":
            mx = m.node_tree.nodes.new("ShaderNodeMix")
            mx.data_type, mx.blend_type = "RGBA", "LIGHTEN"
            mx.inputs[0].default_value = .85
            mx.inputs[7].default_value = (.085, .08, .072, 1)
            m.node_tree.links.new(b.inputs["Base Color"].links[0].from_socket, mx.inputs[6])
            m.node_tree.links.new(mx.outputs[2], b.inputs["Base Color"])


# ---------------------------------------------------------------- walk
ns = {"__name__": "walk_controller"}
exec(compile(D.texts["walk_controller.py"].as_string(), "walk_controller.py", "exec"), ns)
ns["SOLID"] = (*ns["SOLID"], "Mittlere Bruecke")
man = D.objects["Walker"]
arm = next(o for o in [man, *man.children_recursive] if o.type == "ARMATURE")


def cast_down(p, h=80):
    hit = ns["_cast"](ns["SOLID"], Vector((p.x, p.y, h)), Vector((0, 0, -1)), 400)
    return hit[0]


# kind, seconds, data. Walk cameras: metres behind, to the right of and above the man, lens, look-ahead.
SHOTS = [
    ("fly", 4.5, dict(a=(2611640, 1268080, 120), b=(2611500, 1267910, 62),
                      ta=(2611430, 1267560, 10), tb=(2611390, 1267600, 12), lens=30)),
    ("walk", 5.0, dict(path=[(2611236, 1267472), (2611216, 1267511)], back=5.8, side=-1.4, up=1.7, lens=24,
                       ahead=8, look=2.2, look_side=2.2)),
    ("walk", 6.0, dict(path="bridge", back=5.2, side=1.2, up=1.9, lens=24,
                       ahead=8, look=1.5, look_side=-2.2)),
    ("walk", 5.0, dict(path=[(2611497, 1267348), (2611519, 1267312)], back=6.2, side=1.6, up=1.6, lens=21,
                       ahead=8, look=3.3, look_side=-1.5)),
    ("walk", 5.5, dict(path=None, back=6.5, side=1.8, up=1.6, lens=26, ahead=8, look=3.4, look_side=0.6)),
    ("fly", 4.0, dict(a=(2611425, 1266420, 58), b=(2611520, 1266620, 150),
                      ta=(2611384, 1266335, 42), tb=(2611390, 1266420, 25), lens=28)),
]


def key(ob, frame):
    ob.keyframe_insert("location", frame=frame)
    ob.keyframe_insert("rotation_euler", frame=frame)


def aim(cam, loc, tgt):
    cam.location = loc
    e = (tgt - loc).to_track_quat("-Z", "Y").to_euler("XYZ", cam.rotation_euler)
    cam.rotation_euler = e


def build_shots():
    start_loc, start_rot = man.location.copy(), man.rotation_euler.z
    fpm, (c0, c1) = man["frames_per_m"], man["cycle"]
    log, frame = [], 1                                    # log: (film frame, location, heading, cycle phase)
    for si, (kind, secs, s) in enumerate(SHOTS):
        n = round(secs * FPS)
        cd = D.cameras.new(f"Film_{si + 1}")
        cd.lens, cd.clip_end, cd.clip_start = s["lens"], 20000, 0.05
        cam = D.objects.new(cd.name, cd)
        sc.collection.objects.link(cam)
        sc.timeline_markers.new(cd.name, frame=frame).camera = cam
        if kind == "fly":
            for i in range(n):
                t = i / (n - 1)
                e = 0.6 * t + 0.4 * t * t * (3 - 2 * t)
                aim(cam, P(*s["a"]).lerp(P(*s["b"]), e), P(*s["ta"]).lerp(P(*s["tb"]), e))
                key(cam, frame + i)
        else:
            if s["path"] == "bridge":                      # upstream pavement, towards the old town
                d_ = (BR_B - BR_A).normalized()
                off = Vector((d_.y, -d_.x, 0)) * 6.9
                fwd, pos = -d_, cast_down(BR_A + d_ * 128 + off)
            elif s["path"]:
                p, q = (P(*c) for c in s["path"])
                fwd = (q - p).normalized()
                pos = cast_down(p)
            else:
                h = math.pi - start_rot
                fwd, pos = Vector((math.sin(h), math.cos(h), 0)), start_loc.copy()
                pos = cast_down(pos - fwd * 20)
            right = Vector((fwd.y, -fwd.x, 0))
            cz = None
            for i in range(n):
                d = ns["WALK_SPEED"] * i / FPS
                q = pos + fwd * d
                z = cast_down(q, log[-1][1].z + 1.5 if i else pos.z + 1.5).z
                loc = Vector((q.x, q.y, z))
                log.append((frame + i, loc, math.atan2(fwd.x, fwd.y), c0 + (d * fpm) % (c1 - c0)))
                cz = z if cz is None else cz + (z - cz) * 0.08        # steady-cam height
                bob = 0.018 * math.sin(i / FPS * 5.1) + 0.012 * math.sin(i / FPS * 2.3)
                sway = 0.03 * math.sin(i / FPS * 1.7)
                base = Vector((q.x, q.y, cz))
                aim(cam, base - fwd * s["back"] + right * (s["side"] + sway) + Vector((0, 0, s["up"] + bob)),
                    base + fwd * s["ahead"] + right * s["look_side"] + Vector((0, 0, s["look"])))
                key(cam, frame + i)
        frame += n
    total = frame - 1
    # sample the walk cycle at each film frame, then key it on the film's own timeline
    poses = []
    for _f, _l, _h, ph in log:
        sc.frame_set(int(ph), subframe=ph - int(ph))
        poses.append([pb.matrix_basis.copy() for pb in arm.pose.bones])
    arm.animation_data_clear()
    man.animation_data_clear()
    for pb in arm.pose.bones:
        pb.rotation_mode = "QUATERNION"
    last = {}
    for (f, loc, h, _ph), pose in zip(log, poses):
        man.location, man.rotation_euler = loc, (0, 0, math.pi - h)
        key(man, f)
        for pb, mb in zip(arm.pose.bones, pose):
            pb.location, q, pb.scale = mb.decompose()
            if pb.name in last:
                q.make_compatible(last[pb.name])
            last[pb.name] = q
            pb.rotation_quaternion = q
            for ch in ("location", "rotation_quaternion", "scale"):
                pb.keyframe_insert(ch, frame=f)
    # hold across cuts so motion blur never smears a jump
    cuts, f = [], 1
    for _k, secs, _s in SHOTS:
        f += round(secs * FPS)
        cuts.append(f - 1)
    for ob in (man, arm):
        act = ob.animation_data.action
        for layer in act.layers:
            for strip in layer.strips:
                for bag in strip.channelbags:
                    for fc in bag.fcurves:
                        for k in fc.keyframe_points:
                            k.interpolation = "CONSTANT" if round(k.co.x) in cuts else "LINEAR"
    sc.frame_start, sc.frame_end = 1, total
    return total


def muenster_windows():
    """Arched windows and stone trim on the cathedral instead of the generic high-rise style."""
    me = D.objects["Buildings"].data
    ca = me.color_attributes["bcol"]
    n = len(me.loops)
    co = np.empty(len(me.vertices) * 3, np.float32)
    me.vertices.foreach_get("co", co)
    vi = np.empty(n, np.int32)
    me.loops.foreach_get("vertex_index", vi)
    xy = co.reshape(-1, 3)[:, :2]
    per_loop = ca.domain == "CORNER"
    pos = xy[vi] if per_loop else xy
    col = np.empty(len(pos) * 4, np.float32)
    ca.data.foreach_get("color", col)
    col = col.reshape(-1, 4)
    near = np.hypot(pos[:, 0] - (2611562 - OX), pos[:, 1] - (1267300 - OY)) < 38
    red = near & (col[:, 0] > col[:, 1] * 1.4)             # the sandstone church, not its neighbours
    col[red, 3] = 1.0
    ca.data.foreach_set("color", col.ravel())
    print("muenster corners", int(red.sum()), "of", int(near.sum()))


low_sun()
muenster_windows()
dry_ground()
leafy_trees()
mittlere_bruecke()
ns["build_bvh"]()
total = build_shots()
waves(total)
haze()

r = sc.render
r.resolution_x, r.resolution_y, r.resolution_percentage = 1280, 720, A.scale
r.use_motion_blur, r.motion_blur_shutter = True, 0.5
r.motion_blur_position = "START"
r.use_persistent_data = True
sc.cycles.samples, sc.cycles.use_adaptive_sampling, sc.cycles.max_bounces = A.samples, True, 3
sc.cycles.use_denoising = True
sc.cycles.sample_clamp_indirect = 3
sc.view_settings.view_transform = "AgX"
r.image_settings.file_format = "PNG"
if not A.only and not os.path.exists(os.path.join(A.out, "basel_film.blend")):
    sc.frame_set(1)
    bpy.ops.wm.save_as_mainfile(filepath=os.path.join(A.out, "basel_film.blend"), compress=True, copy=True)
print("film frames", total, flush=True)
for f in [int(x) for x in A.only.split(",")] if A.only else range(1, total + 1):
    p = os.path.join(A.out, f"f{f:04d}.png")
    if os.path.exists(p) and not A.only:
        continue
    sc.frame_set(f)
    sc.camera = [m.camera for m in sorted(sc.timeline_markers, key=lambda m: m.frame) if m.frame <= f][-1]
    r.filepath = p + ".tmp.png"
    bpy.ops.render.render(write_still=True)
    os.replace(p + ".tmp.png", p)
    print("frame", f, flush=True)

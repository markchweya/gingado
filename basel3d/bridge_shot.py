"""The bridge scene, finished to film standard: two shots on the Mittlere Brücke in early morning light.

  python bridge_shot.py out/film/basel_film.blend data out/bridge              render every frame
  python bridge_shot.py ... --only 30,110 --scale 50 --samples 32              test frames

Starts from the film's blend (film.py) and replaces what looked fake: the figure, the photo-draped roofs and
river bank, the light and haze. Adds a tram, catenary, chapel and passers-by. Finished frames are skipped.
"""
import argparse
import math
import os
import random
import sys

import bpy
import numpy as np
from mathutils import Quaternion, Vector

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import people  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("blend")
ap.add_argument("data")
ap.add_argument("out")
ap.add_argument("--only", default="")
ap.add_argument("--scale", type=int, default=100)
ap.add_argument("--samples", type=int, default=40)
A = ap.parse_args(sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else sys.argv[1:])
A.blend, A.data, A.out = (os.path.abspath(p) for p in (A.blend, A.data, A.out))
os.makedirs(A.out, exist_ok=True)

OX, OY = 2611700, 1267425
FPS, CUT, TOTAL = 24, 73, 144                              # shot A is frames 1-72, shot B 73-144
SUN_EL, SUN_AZ = math.radians(12), math.radians(154)       # early morning, side light on the bridge
HDRI_AZ_U = 0.600                                          # where the sun sits across the sky photo
SUN = Vector((math.sin(SUN_AZ) * math.cos(SUN_EL), math.cos(SUN_AZ) * math.cos(SUN_EL), math.sin(SUN_EL)))

bpy.ops.wm.open_mainfile(filepath=A.blend)
sc, D = bpy.context.scene, bpy.data
sc.render.fps, sc.frame_start, sc.frame_end = FPS, 1, TOTAL

BR_A, BR_B = (Vector((x - OX, y - OY, 0)) for x, y in ((2611299, 1267672), (2611451, 1267785)))
AX = (BR_B - BR_A).normalized()                            # along the bridge, towards Kleinbasel
SE = Vector((AX.y, -AX.x, 0))                              # across, upstream
LEN = (BR_B - BR_A).length
ZA, ZB = 8.84, 8.62


def on_bridge(t, off, h=0.0):
    """Point t metres along the bridge and off metres upstream of its axis, h above the road."""
    p = BR_A + AX * t + SE * off
    return Vector((p.x, p.y, ZA + (ZB - ZA) * t / LEN + h))


# ---------------------------------------------------------------- materials
def principled(m):
    return next(x for x in m.node_tree.nodes if x.type == "BSDF_PRINCIPLED")


def plain(name, color, rough=0.6, metal=0.0, emit=0.0):
    m = D.materials.new(name)
    m.use_nodes = True
    b = principled(m)
    b.inputs["Base Color"].default_value = (*color, 1)
    b.inputs["Roughness"].default_value = rough
    b.inputs["Metallic"].default_value = metal
    if emit:
        b.inputs["Emission Color"].default_value = (*color, 1)
        b.inputs["Emission Strength"].default_value = emit
        m.cycles.emission_sampling = "NONE"
    return m


def tex_file(name, kind):
    for p in (os.path.join(A.data, "tex2", f"{name}_{kind}.jpg"), os.path.join(A.data, "tex", f"{name}_{kind}.jpg")):
        if os.path.exists(p):
            return p


def pbr(m, name, uv, size, tint=(1, 1, 1), sat=1.0, bump=1.0, rough=None, vary=0.35, box=False):
    """Photographed surface on a metre-scaled UV map, with large-scale stains so it never looks tiled."""
    n, l = m.node_tree.nodes, m.node_tree.links
    b = principled(m)
    for k in ("Base Color", "Roughness", "Normal", "Specular IOR Level"):
        for lk in list(b.inputs[k].links):
            l.remove(lk)
    if box:
        src = n.new("ShaderNodeTexCoord").outputs["Object"]
    else:
        u = n.new("ShaderNodeUVMap")
        u.uv_map = uv
        src = u.outputs[0]
    mp = n.new("ShaderNodeMapping")
    mp.inputs["Scale"].default_value = (1 / size,) * 3
    l.new(src, mp.inputs[0])

    def img(kind, data):
        t = n.new("ShaderNodeTexImage")
        t.image = D.images.load(tex_file(name, kind), check_existing=True)
        if data:
            t.image.colorspace_settings.name = "Non-Color"
        if box:
            t.projection, t.projection_blend = "BOX", 0.2
        l.new(mp.outputs[0], t.inputs[0])
        return t.outputs[0]
    hs = n.new("ShaderNodeHueSaturation")
    hs.inputs["Saturation"].default_value = sat
    l.new(img("diff", False), hs.inputs["Color"])
    stain = n.new("ShaderNodeTexNoise")
    stain.inputs["Scale"].default_value = 0.35
    stain.inputs["Detail"].default_value = 6
    l.new(src, stain.inputs["Vector"])
    rng = n.new("ShaderNodeMapRange")
    rng.inputs[1].default_value, rng.inputs[2].default_value = 0.35, 0.7
    rng.inputs[3].default_value, rng.inputs[4].default_value = 1 - vary, 1.0
    l.new(stain.outputs[0], rng.inputs[0])
    vm = n.new("ShaderNodeVectorMath")
    vm.operation = "MULTIPLY"
    l.new(hs.outputs[0], vm.inputs[0])
    vm.inputs[1].default_value = tint
    vs = n.new("ShaderNodeVectorMath")
    vs.operation = "SCALE"
    l.new(vm.outputs[0], vs.inputs[0])
    l.new(rng.outputs[0], vs.inputs["Scale"])
    l.new(vs.outputs[0], b.inputs["Base Color"])
    if rough is None:
        l.new(img("rough", True), b.inputs["Roughness"])
    else:
        b.inputs["Roughness"].default_value = rough
    if not box:
        nm = n.new("ShaderNodeNormalMap")
        nm.uv_map = uv
        nm.inputs["Strength"].default_value = bump
        l.new(img("nor", True), nm.inputs["Color"])
        l.new(nm.outputs[0], b.inputs["Normal"])
    b.inputs["Specular IOR Level"].default_value = 0.35
    return b, vs.outputs[0]


# ---------------------------------------------------------------- mesh helper
class Mesh:
    def __init__(self, name, mats):
        self.name, self.mats, self.v, self.f, self.mi = name, mats, [], [], []

    def face(self, m, *pts):
        n = len(self.v)
        self.v.extend(Vector(p) for p in pts)
        self.f.append(tuple(range(n, n + len(pts))))
        self.mi.append(m)

    def box(self, m, c, half, ax=None, ay=None):
        ax, ay = ax or Vector((1, 0, 0)), ay or Vector((0, 1, 0))
        c, az = Vector(c), Vector((0, 0, 1))
        for u, v, w, a, b_, h in ((ax, ay, az, half[0], half[1], half[2]), (ay, az, ax, half[1], half[2], half[0]),
                                  (az, ax, ay, half[2], half[0], half[1])):
            for g in (-1, 1):
                p = [c + w * h * g + u * a * i + v * b_ * j for i, j in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
                self.face(m, *(p if g > 0 else p[::-1]))

    def tube(self, m, p, q, r0, r1=None, k=8):
        p, q, r1 = Vector(p), Vector(q), r0 if r1 is None else r1
        w = (q - p).normalized()
        u = w.orthogonal().normalized()
        v = w.cross(u)
        ring = [u * math.cos(2 * math.pi * i / k) + v * math.sin(2 * math.pi * i / k) for i in range(k)]
        for i in range(k):
            a, b_ = ring[i], ring[(i + 1) % k]
            self.face(m, p + a * r0, p + b_ * r0, q + b_ * r1, q + a * r1)
        self.face(m, *(q + a * r1 for a in ring))
        self.face(m, *(p + a * r0 for a in ring[::-1]))

    def build(self, uv=None, smooth=False):
        me = D.meshes.new(self.name)
        me.from_pydata(self.v, [], self.f)
        for m in self.mats:
            me.materials.append(m)
        me.polygons.foreach_set("material_index", self.mi)
        if smooth:
            import bmesh
            bm = bmesh.new()
            bm.from_mesh(me)
            bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=0.001)
            bm.to_mesh(me)
            bm.free()
            me.shade_smooth()
            me.set_sharp_from_angle(angle=math.radians(35))
        ob = D.objects.new(self.name, me)
        sc.collection.objects.link(ob)
        if uv:
            facing_uv(me, uv)
        return ob


def loop_arrays(me):
    n = len(me.polygons)
    ls, lt = np.empty(n, np.int32), np.empty(n, np.int32)
    me.polygons.foreach_get("loop_start", ls)
    me.polygons.foreach_get("loop_total", lt)
    nr = np.empty(n * 3, np.float32)
    me.polygons.foreach_get("normal", nr)
    vi = np.empty(len(me.loops), np.int32)
    me.loops.foreach_get("vertex_index", vi)
    co = np.empty(len(me.vertices) * 3, np.float32)
    me.vertices.foreach_get("co", co)
    return np.repeat(np.arange(n), lt), nr.reshape(-1, 3), co.reshape(-1, 3)[vi]


def facing_uv(me, name):
    """UV in metres on every face: u runs horizontally, v up the slope (or along the bridge on flat faces)."""
    poly, nr, p = loop_arrays(me)
    n = nr[poly]
    t = np.stack([-n[:, 1], n[:, 0], np.zeros(len(n))], 1)
    ln = np.linalg.norm(t, axis=1)
    flat = ln < 0.08
    t[flat] = np.array(SE)
    t /= np.linalg.norm(t, axis=1)[:, None]
    s = np.cross(n, t)
    uv = np.stack([(p * t).sum(1), (p * s).sum(1)], 1).astype(np.float32)
    lay = me.uv_layers.get(name) or me.uv_layers.new(name=name)
    lay.data.foreach_set("uv", uv.ravel())


# ---------------------------------------------------------------- light and air
def morning():
    so = D.objects["Sun"]
    so.rotation_euler = SUN.to_track_quat("Z", "Y").to_euler()
    so.data.color, so.data.energy, so.data.angle = (1.0, 0.76, 0.53), 7.5, math.radians(0.6)
    nt = sc.world.node_tree
    nt.nodes.clear()
    n, l = nt.nodes, nt.links
    env, mp, tc, bg, out = (n.new(x) for x in ("ShaderNodeTexEnvironment", "ShaderNodeMapping", "ShaderNodeTexCoord",
                                              "ShaderNodeBackground", "ShaderNodeOutputWorld"))
    env.image = D.images.load(os.path.join(A.data, "tex2", "sky_morning.hdr"))
    mp.inputs["Rotation"].default_value = (0, 0, (0.5 - HDRI_AZ_U) * 2 * math.pi - (math.pi / 2 - SUN_AZ))
    clip = n.new("ShaderNodeVectorMath")                    # the lamp is the sun; keep only the glow around it
    clip.operation = "MINIMUM"
    clip.inputs[1].default_value = (9, 9, 9)
    l.new(tc.outputs["Generated"], mp.inputs[0])
    l.new(mp.outputs[0], env.inputs[0])
    l.new(env.outputs[0], clip.inputs[0])
    l.new(clip.outputs[0], bg.inputs[0])
    l.new(bg.outputs[0], out.inputs[0])
    bg.inputs["Strength"].default_value = 1.0
    if "Atmosphere" in D.objects:
        D.objects["Atmosphere"].hide_render = True


def thin_mist():
    """Clear air with a thin layer of mist lying on the river, instead of the old overall milky haze."""
    g = D.node_groups["Aerial haze"]
    n, l = g.nodes, g.links
    n.clear()
    gi, go = n.new("NodeGroupInput"), n.new("NodeGroupOutput")
    cd, lp, geo = n.new("ShaderNodeCameraData"), n.new("ShaderNodeLightPath"), n.new("ShaderNodeNewGeometry")

    def m(op, a, b=None):
        x = n.new("ShaderNodeMath")
        x.operation = op
        for i, v in enumerate((a, b)):
            if isinstance(v, (int, float)):
                x.inputs[i].default_value = v
            elif v is not None:
                l.new(v, x.inputs[i])
        return x.outputs[0]
    dist = cd.outputs["View Distance"]
    sep = n.new("ShaderNodeSeparateXYZ")
    l.new(geo.outputs["Position"], sep.inputs[0])
    air = m("SUBTRACT", 1.0, m("EXPONENT", m("DIVIDE", dist, -5200.0)))
    low = m("EXPONENT", m("DIVIDE", m("MAXIMUM", sep.outputs[2], 0.0), -4.5))
    mist = m("MULTIPLY", m("MULTIPLY", low, 0.42), m("SUBTRACT", 1.0, m("EXPONENT", m("DIVIDE", dist, -420.0))))
    fac = m("MULTIPLY", m("SUBTRACT", 1.0, m("MULTIPLY", m("SUBTRACT", 1.0, air), m("SUBTRACT", 1.0, mist))),
            lp.outputs["Is Camera Ray"])
    dot = n.new("ShaderNodeVectorMath")
    dot.operation = "DOT_PRODUCT"
    l.new(geo.outputs["Incoming"], dot.inputs[0])
    dot.inputs[1].default_value = -SUN
    glow = m("POWER", m("MAXIMUM", dot.outputs["Value"], 0.0), 5.0)
    mix = n.new("ShaderNodeMix")
    mix.data_type = "RGBA"
    l.new(glow, mix.inputs[0])
    mix.inputs[6].default_value = (0.42, 0.50, 0.60, 1)
    mix.inputs[7].default_value = (1.5, 1.02, 0.62, 1)
    em, ms = n.new("ShaderNodeEmission"), n.new("ShaderNodeMixShader")
    l.new(mix.outputs[2], em.inputs[0])
    l.new(fac, ms.inputs[0])
    l.new(gi.outputs[0], ms.inputs[1])
    l.new(em.outputs[0], ms.inputs[2])
    l.new(ms.outputs[0], go.inputs[0])


# ---------------------------------------------------------------- city surfaces
def real_roofs():
    """Clay tiles, slate or gravel on every roof, laid along the slope; the aerial photo is gone from them."""
    ob = D.objects["Buildings"]
    me = ob.data
    facing_uv(me, "tile")
    m = next(x for x in me.materials if x.name.startswith("Roof"))
    n, l = m.node_tree.nodes, m.node_tree.links
    b, clay = pbr(m, "clay_roof_tiles_03", "tile", 2.4, (0.42, 0.36, 0.34), sat=0.72, vary=0.5)
    u = n.new("ShaderNodeUVMap")
    u.uv_map = "tile"
    mp = n.new("ShaderNodeMapping")
    mp.inputs["Scale"].default_value = (1 / 3,) * 3
    l.new(u.outputs[0], mp.inputs[0])
    slate = n.new("ShaderNodeTexImage")
    slate.image = D.images.load(tex_file("grey_roof_tiles_02", "diff"), check_existing=True)
    l.new(mp.outputs[0], slate.inputs[0])
    vc = n.new("ShaderNodeVertexColor")
    vc.layer_name = "bcol"
    wn = n.new("ShaderNodeTexWhiteNoise")
    l.new(vc.outputs[0], wn.inputs["Vector"])

    def mix(f, a, c, mode="MIX"):
        x = n.new("ShaderNodeMix")
        x.data_type, x.blend_type = "RGBA", mode
        for i, v in ((0, f), (6, a), (7, c)):
            if hasattr(v, "node"):
                l.new(v, x.inputs[i])
            else:
                x.inputs[i].default_value = v
        return x.outputs[2]

    def gt(a, v):
        x = n.new("ShaderNodeMath")
        x.operation = "GREATER_THAN"
        l.new(a, x.inputs[0])
        x.inputs[1].default_value = v
        return x.outputs[0]
    ramp = n.new("ShaderNodeMapRange")                     # each building's tiles have weathered differently
    ramp.inputs[3].default_value, ramp.inputs[4].default_value = 0.65, 1.35
    sep = n.new("ShaderNodeSeparateColor")
    l.new(wn.outputs["Color"], sep.inputs[0])
    l.new(sep.outputs[1], ramp.inputs[0])
    col = mix(gt(sep.outputs[0], 0.78), clay, mix(1.0, slate.outputs[0], (0.55, 0.55, 0.58, 1), "MULTIPLY"))
    sc_ = n.new("ShaderNodeVectorMath")
    sc_.operation = "SCALE"
    l.new(col, sc_.inputs[0])
    l.new(ramp.outputs[0], sc_.inputs["Scale"])
    geo = n.new("ShaderNodeNewGeometry")
    sz = n.new("ShaderNodeSeparateXYZ")
    l.new(geo.outputs["True Normal"], sz.inputs[0])
    l.new(mix(gt(sz.outputs[2], 0.985), sc_.outputs[0], (0.17, 0.165, 0.155, 1)), b.inputs["Base Color"])


def plain_corners(at, towards):
    """The tower behind shot A is too narrow for corner stones: give that one building plain walls."""
    ob = D.objects["Buildings"]
    ev = ob.evaluated_get(bpy.context.evaluated_depsgraph_get())
    hit, _p, _n, i = ev.ray_cast(at, (towards - at).normalized())
    if not hit:
        raise SystemExit("plain_corners: no building in that direction")
    ca = ob.data.color_attributes["bcol"]
    c = np.empty(len(ca.data) * 4, np.float32)
    ca.data.foreach_get("color", c)
    c = c.reshape(-1, 4)
    ref = c[ob.data.polygons[i].loop_start].copy()
    same = np.abs(c[:, :3] - ref[:3]).max(1) < 1e-4
    c[same, 3] = .1
    ca.data.foreach_set("color", c.ravel())
    print("plain corners", [round(x) for x in _p], int(same.sum()))


def chimneys():
    """Two thousand chimneys on the tiled roofs near the river."""
    me = D.objects["Buildings"].data
    poly, nr, p = loop_arrays(me)
    mi = np.empty(len(me.polygons), np.int32)
    me.polygons.foreach_get("material_index", mi)
    ar = np.empty(len(me.polygons), np.float32)
    me.polygons.foreach_get("area", ar)
    cen = np.empty(len(me.polygons) * 3, np.float32)
    me.polygons.foreach_get("center", cen)
    cen = cen.reshape(-1, 3)
    mid = (BR_A + BR_B) / 2
    roof = me.materials.find(next(x.name for x in me.materials if x.name.startswith("Roof")))
    ok = np.where((mi == roof) & (nr[:, 2] > .45) & (nr[:, 2] < .95) & (ar > 14)
                  & (np.hypot(cen[:, 0] - mid.x, cen[:, 1] - mid.y) < 750))[0]
    rng = random.Random(3)
    mesh = Mesh("Chimneys", [plain("Chimney", (0.36, 0.25, 0.20), 0.9), plain("Chimney cap", (0.12, 0.11, 0.10), 0.8)])
    for i in rng.sample(list(ok), min(2000, len(ok))):
        c = Vector(cen[i])
        a = Vector((-nr[i][1], nr[i][0], 0)).normalized()
        s = Vector((-a.y, a.x, 0))
        w, d, h = rng.uniform(.25, .5), rng.uniform(.22, .35), rng.uniform(1.0, 1.7)
        mesh.box(0, c + Vector((0, 0, h / 2)), (w, d, h / 2 + .5), a, s)
        mesh.box(1, c + Vector((0, 0, h + .55)), (w + .06, d + .06, .05), a, s)
    mesh.build()


def river_bank():
    """Steep ground becomes stone retaining wall with ivy; the photo stays on level ground only."""
    m = D.materials["Ground"]
    n, l = m.node_tree.nodes, m.node_tree.links
    b = principled(m)
    photo = b.inputs["Base Color"].links[0].from_socket
    t, mp, tc = n.new("ShaderNodeTexImage"), n.new("ShaderNodeMapping"), n.new("ShaderNodeTexCoord")
    t.image = D.images.load(tex_file("old_stone_wall", "diff"), check_existing=True)
    t.projection, t.projection_blend = "BOX", 0.3
    mp.inputs["Scale"].default_value = (1 / 4,) * 3
    l.new(tc.outputs["Object"], mp.inputs[0])
    l.new(mp.outputs[0], t.inputs[0])
    ns = n.new("ShaderNodeTexNoise")
    ns.inputs["Scale"].default_value, ns.inputs["Detail"].default_value = 0.12, 8
    l.new(tc.outputs["Object"], ns.inputs["Vector"])
    leaf = n.new("ShaderNodeTexNoise")
    leaf.inputs["Scale"].default_value, leaf.inputs["Detail"].default_value = 3.0, 4
    l.new(tc.outputs["Object"], leaf.inputs["Vector"])

    def mrange(s, lo, hi):
        x = n.new("ShaderNodeMapRange")
        x.inputs[1].default_value, x.inputs[2].default_value = lo, hi
        l.new(s, x.inputs[0])
        return x.outputs[0]

    def mix(f, a, c, mode="MIX"):
        x = n.new("ShaderNodeMix")
        x.data_type, x.blend_type = "RGBA", mode
        for i, v in ((0, f), (6, a), (7, c)):
            if hasattr(v, "node"):
                l.new(v, x.inputs[i])
            else:
                x.inputs[i].default_value = v
        return x.outputs[2]
    stone = mix(1.0, t.outputs[0], (0.62, 0.6, 0.58, 1), "MULTIPLY")
    ivy = mix(leaf.outputs[0], (0.012, 0.035, 0.008, 1), (0.09, 0.14, 0.03, 1))
    wall = mix(mrange(ns.outputs[0], .40, .47), stone, ivy)
    geo, sz = n.new("ShaderNodeNewGeometry"), n.new("ShaderNodeSeparateXYZ")
    l.new(geo.outputs["Normal"], sz.inputs[0])
    l.new(mix(mrange(sz.outputs[2], .9, .8), photo, wall), b.inputs["Base Color"])


def bank_trees():
    """Shrubs and trees on the steep old-town bank, using the film's leafy tree."""
    me, tr = D.objects["Terrain"].data, D.objects["TreeTemplate"].data
    _poly, nr, p = loop_arrays(me)
    _u, first = np.unique(_poly, return_index=True)
    c = p[first]
    near = (np.hypot(c[:, 0] - BR_A.x, c[:, 1] - BR_A.y) < 420) & (c[:, 2] > 2) & (c[:, 2] < 19) & (nr[:, 2] < .88)
    up = (c[:, :2] - np.array(BR_A.xy)) @ np.array(SE.xy) > 12
    rng = random.Random(12)
    ids = np.where(near & up)[0]
    for i in rng.sample(list(ids), min(260, len(ids))):
        o = D.objects.new("BankTree", tr)
        k = rng.uniform(.28, .95)
        o.location, o.scale = Vector(c[i]) - Vector((0, 0, .9 * k + .5)), (k * 1.15, k * 1.15, k)
        o.rotation_euler.z = rng.uniform(0, 6.28)
        sc.collection.objects.link(o)


# ---------------------------------------------------------------- the bridge
def bridge_surfaces():
    me = D.objects["Mittlere Bruecke"].data
    facing_uv(me, "br")
    b, _c = pbr(D.materials["Bridge stone"], "stone_brick_wall_001", "br", 2.6, (2.5, 2.35, 2.2), sat=0.35, bump=1.2)
    b.inputs["Specular IOR Level"].default_value = 0.25
    b, _c = pbr(D.materials["Bridge road"], "asphalt", "br", 3.0, (0.75, 0.75, 0.78), sat=0.4, vary=0.3)
    b, _c = pbr(D.materials["Bridge pavement"], "pavement", "br", 2.4, (0.72, 0.72, 0.74), sat=0.5, vary=0.35)
    import bmesh
    bm = bmesh.new()                                         # the chapel stands where one lamp post would be
    bm.from_mesh(me)
    c = on_bridge(LEN / 2, 8.05)
    post = [f for f in bm.faces if all((v.co.xy - c.xy).length < .4 and v.co.z > c.z + .1 for v in f.verts)]
    bmesh.ops.delete(bm, geom=post, context="FACES")
    bm.to_mesh(me)
    bm.free()
    # a smooth granite coping with joints and a granite kerb, laid over the block walls
    cop = Mesh("Coping", [plain("Granite", (0.46, 0.44, 0.41), 0.65)])
    pbr(cop.mats[0], "sandstone", "gr", 1.7, (0.92, 0.86, 0.78), sat=0.3, vary=0.4, bump=0.3)
    principled(cop.mats[0]).inputs["Specular IOR Level"].default_value = 0.15
    ln = 1.6
    for g in (-1, 1):
        for i in range(int(LEN / ln)):
            c = on_bridge((i + .5) * ln, g * 8.6)
            if g > 0 and abs((i + .5) * ln - LEN / 2) < 2.2:
                continue
            cop.box(0, c + Vector((0, 0, 1.03)), (ln / 2 - .006, .34, .08), AX, SE)
            cop.box(0, on_bridge((i + .5) * ln, g * 5.1) + Vector((0, 0, .08)), (ln / 2 - .006, .13, .085), AX, SE)
    ob = cop.build("gr")
    bev = ob.modifiers.new("Bevel", "BEVEL")
    bev.width, bev.segments = 0.018, 2
    ob.data.shade_smooth()
    # grooves beside the rails
    gr = Mesh("Grooves", [plain("Groove", (0.015, 0.014, 0.013), 0.7)])
    for g in (-1, 1):
        for r in (0.95, 2.38):
            for i in range(24):
                p, q = LEN * i / 24, LEN * (i + 1) / 24
                o = g * r + (.055 if r < 1.5 else -.055)
                gr.face(0, on_bridge(p, o - .02, .036), on_bridge(q, o - .02, .036),
                        on_bridge(q, o + .02, .036), on_bridge(p, o + .02, .036))
    gr.build()


def catenary():
    """Contact wires over both tracks, hung from span wires between masts."""
    ms = Mesh("Catenary", [plain("Wire", (0.02, 0.02, 0.022), 0.5, 0.8), plain("Mast green", (0.022, 0.026, 0.025), 0.5, 0.3)])
    for k in range(7):                                       # the masts continue the lamp posts
        t = LEN * (k + .5) / 7
        for g in (-1, 1):
            h0, o = (5.1, 8.05) if k != 3 or g < 0 else (4.2, 8.3)
            if k != 3 or g < 0:                              # cast-iron foot, bedded in the pavement
                ms.tube(1, on_bridge(t, g * o, .1), on_bridge(t, g * o, .42), .19, .13, 12)
            ms.tube(1, on_bridge(t, g * o, h0), on_bridge(t, g * o, 7.2), .05, .04, 12)
        ms.tube(0, on_bridge(t, -8, 6.9), on_bridge(t, 0, 6.35), .012, k=5)
        ms.tube(0, on_bridge(t, 0, 6.35), on_bridge(t, 8, 6.9), .012, k=5)
    for g in (-1, 1):
        for i in range(-3, 45):
            p, q = i * 5, (i + 1) * 5
            ms.tube(0, on_bridge(p, g * 1.67, 5.75), on_bridge(q, g * 1.67, 5.75), .009, k=4)
    ms.build(smooth=True)


def chapel():
    """The Käppelijoch: a small sandstone chapel with a pointed door and steep coloured-tile roof, middle pier."""
    red = plain("Chapel stone", (0.4, 0.2, 0.15), 0.85)
    pbr(red, "stone_brick_wall_001", "ch", 2.2, (4.6, 2.7, 2.05), sat=0.3)
    tiles = plain("Chapel tiles", (0.2, 0.1, 0.05), 0.35)
    n, l = tiles.node_tree.nodes, tiles.node_tree.links
    uv, ck = n.new("ShaderNodeUVMap"), n.new("ShaderNodeTexChecker")
    uv.uv_map = "ch"
    mp = n.new("ShaderNodeMapping")
    mp.inputs["Rotation"].default_value = (0, 0, math.radians(45))
    l.new(uv.outputs[0], mp.inputs[0])
    l.new(mp.outputs[0], ck.inputs[0])
    ck.inputs["Scale"].default_value = 3.2
    ck.inputs[1].default_value, ck.inputs[2].default_value = (0.05, 0.13, 0.05, 1), (0.42, 0.24, 0.05, 1)
    l.new(ck.outputs[0], principled(tiles).inputs["Base Color"])
    m = Mesh("Kaeppelijoch", [red, tiles, plain("Chapel inside", (0.02, 0.016, 0.014), 0.9),
                              plain("Iron", (0.03, 0.03, 0.032), 0.5, 0.7), plain("Gold", (0.8, 0.5, 0.12), 0.3, 1.0)])
    c, w = on_bridge(LEN / 2, 9.7, 0), 1.6

    def P(x, y, z):
        return c + AX * x - SE * y + Vector((0, 0, z))
    m.box(0, P(0, 0, -4), (1.95, 1.95, 4.3), AX, SE)
    for sx, sy in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
        m.box(0, P(sx * (w - .25), sy * (w - .25), 1.9), (.28, .28, 1.9), AX, SE)          # corner piers
    arch = [(-.95, 0), (-.95, 1.7)] + [(-.95 + .95 * (k / 6), 1.7 + 1.25 * math.sin(k / 6 * math.pi / 2)) for k in range(1, 7)]
    arch += [(-x, z) for x, z in arch[-2::-1]]
    for ax_, dep in (((1, 0), (0, 1)), ((0, 1), (1, 0))):   # four pointed openings with deep reveals
        for g in (-1, 1):
            def Q(u, z, d_):
                x, y = (u, g * (w - .1 - d_)) if ax_ == (1, 0) else (g * (w - .1 - d_), u)
                return P(x, y, z + .3)
            for (u0, z0), (u1, z1) in zip(arch, arch[1:]):
                m.face(0, Q(u0, z0, 0), Q(u1, z1, 0), Q(u1, z1, .45), Q(u0, z0, .45))
                if z0 >= 1.7 or z1 > 1.7:
                    m.face(0, Q(u0, z0, 0), Q(u1, z1, 0), Q(u1, 3.4, 0), Q(u0, 3.4, 0))
            for s_ in (-1, 1):
                m.face(0, Q(s_ * .95, 0, 0), Q(s_ * 1.35, 0, 0), Q(s_ * 1.35, 3.4, 0), Q(s_ * .95, 3.4, 0))
            for k in range(-4, 5):
                m.tube(3, Q(k * .2, 0, .25), Q(k * .2, 2.4 - abs(k) * .16, .25), .012, k=6)
            m.tube(3, Q(-.95, 1.1, .25), Q(.95, 1.1, .25), .018, k=6)
    m.box(2, P(0, 0, 1.9), (.75, .75, 1.7), AX, SE)
    m.box(0, P(0, 0, 3.85), (w + .12, w + .12, .13), AX, SE)
    e, top = w + .3, P(0, 0, 8.6)
    r = [P(-e, -e, 3.95), P(e, -e, 3.95), P(e, e, 3.95), P(-e, e, 3.95)]
    for i in range(4):
        m.face(1, r[i], r[(i + 1) % 4], top)
    m.tube(3, top - Vector((0, 0, .1)), top + Vector((0, 0, 1.0)), .025)
    m.box(4, top + Vector((0, 0, .35)), (.09, .09, .09), AX, SE)
    m.build("ch")


# ---------------------------------------------------------------- tram
def tram(front_t, side, toward_a, speed):
    """A green low-floor articulated tram. Its nose is at front_t metres on frame 1."""
    paint = plain("Tram green", (0.012, 0.21, 0.075), 0.22)
    principled(paint).inputs["Coat Weight"].default_value = 0.6
    glass = plain("Tram glass", (0.012, 0.016, 0.018), 0.05)
    principled(glass).inputs["Specular IOR Level"].default_value = 0.8
    mats = [paint, glass, plain("Tram dark", (0.02, 0.021, 0.022), 0.55), plain("Tram roof", (0.23, 0.24, 0.25), 0.5),
            plain("Headlight", (1.0, 0.9, 0.72), 0.3, 0, 14.0), plain("Tram sign", (1.0, 0.42, 0.04), 0.3, 0, 3.0),
            plain("Tram inside", (1.0, 0.86, 0.66), 0.5, 0, 0.7)]
    m = Mesh("Tram", mats)
    Z = [.28, .62, 1.05, 2.45, 2.95, 3.22, 3.42]
    H = [1.10, 1.15, 1.15, 1.13, 1.05, .82, .0]
    R = [.18, .05, .0, .62, .85, 1.2, 1.7]                  # rake of the nose at each height
    L, S = 43.0, 1.7
    cols = [i / 10 for i in range(-10, 11)]

    def nose(end):
        def X(i, y):
            x = R[i] + (S - R[i]) * abs(y) ** 3.2
            return Vector((x if end > 0 else L - x, y * H[i], Z[i]))
        for i in range(6):
            for y0, y1 in zip(cols, cols[1:]):
                ym = abs(y0 + y1) / 2
                mt = 2 if i == 0 else 0 if i == 1 else 1 if i == 2 else 1 if i == 3 else 3
                q = [X(i, y0), X(i, y1), X(i + 1, y1), X(i + 1, y0)]
                m.face(mt, *(q if end < 0 else q[::-1]))
        for g in (-1, 1):                                    # headlights
            for a_, b_ in ((.52, .60), (.64, .72)):
                p = [X(1, g * a_), X(1, g * b_), X(2, g * b_), X(2, g * a_)]
                o = Vector((-.012 if end > 0 else .012, 0, 0))
                lo, hi = (lambda u, v: u.lerp(v, .45)), (lambda u, v: u.lerp(v, .8))
                m.face(4 if end > 0 else 2, lo(p[0], p[3]) + o, lo(p[1], p[2]) + o, hi(p[1], p[2]) + o, hi(p[0], p[3]) + o)
    nose(1)
    nose(-1)
    # sides: windows, pillars, doors and bellows
    joints = [S + (L - 2 * S) * k / 6 for k in range(1, 6)]
    xs = sorted({S, L - S, *(j + d for j in joints for d in (-.3, .3)),
                 *(S + .75 * k for k in range(1, int((L - 2 * S) / .75) + 1))})
    for x0, x1 in zip(xs, xs[1:]):
        if x1 - x0 < .02:
            continue
        xm = (x0 + x1) / 2
        bell = any(abs(xm - j) < .3 for j in joints)
        door = any(abs(xm - (S + (L - 2 * S) * (k + .5) / 6)) < .75 for k in range(6))
        for g in (-1, 1):
            for i in range(6):
                mt = 2 if bell or i == 0 else 3 if i >= 4 else 1 if (i == 2 or i == 3 or (door and i == 1)) else 0
                d = .05 if bell else 0
                q = [Vector((x, g * max(H[k] - d, 0), Z[k])) for x, k in ((x0, i), (x1, i), (x1, i + 1), (x0, i + 1))]
                m.face(mt, *(q if g < 0 else q[::-1]))
            if door and not bell:
                m.box(2, (x0, g * 1.155, 1.5), (.02, .008, 1.0))
    for x in (4, 13, 21.5, 30, 38):
        for s_ in (-1.2, 1.2):
            m.box(3, (x + s_, 0, 3.52), (.95, .75, .13))
    m.box(2, (L / 2, 0, .2), (L / 2 - 2.5, .95, .13))
    a_, b_, c_ = Vector((15, 0, 3.5)), Vector((16.4, 0, 4.55)), Vector((15.2, 0, 5.68))
    for y in (-.35, .35):
        o = Vector((0, y, 0))
        m.tube(2, a_ + o, b_ + o * .5, .03)
        m.tube(2, b_ + o * .5, c_ + o, .022)
    m.box(2, c_, (.12, .75, .03))
    ob = m.build(smooth=True)
    cu = D.curves.new("Tram sign", "FONT")
    cu.body, cu.size, cu.align_x, cu.align_y = "8  Kleinhüningen" if not toward_a else "8  Neuweilerstrasse", .2, "CENTER", "CENTER"
    cu.materials.append(mats[5])
    tx = D.objects.new("Tram sign", cu)
    sc.collection.objects.link(tx)
    tx.parent = ob
    tx.location, tx.rotation_euler = (.70, 0, 2.7), (math.radians(90), 0, math.radians(-90))
    fwd = -AX if toward_a else AX
    ob.rotation_euler = (0, 0, math.atan2(-fwd.y, -fwd.x))  # the nose is at local x = 0 and faces -x
    for f in (1, TOTAL):
        dt = speed * (f - 1) / FPS * (-1 if toward_a else 1)
        ob.location = on_bridge(front_t + dt, side, .0)
        ob.keyframe_insert("location", frame=f)
    people_linear(ob)
    return ob


def people_linear(ob):
    for fc in people._fcurves(ob.animation_data.action):
        for k in fc.keyframe_points:
            k.interpolation = "LINEAR"


# ---------------------------------------------------------------- people
RB = os.path.join(A.data, "rb")
PAVE = .155
TO_A, TO_B = math.atan2(-AX.x, -AX.y), math.atan2(AX.x, AX.y)      # headings towards the old town / Kleinbasel


def avatar(n):
    return os.path.join(RB, "av", n)


def clip(n):
    return os.path.join(RB, "anim", n + ".max.fbx")


def smooth(x):
    x = min(max(x, 0), 1)
    return x * x * (3 - 2 * x)


def glance(name, f):
    """The lead looks out over the river: a small look in shot A, a long one in shot B."""
    a = 14 * smooth((f - 30) / 14) * (1 - smooth((f - 56) / 12)) if f < CUT else 48 * smooth((f - 86) / 16)
    share = {"Bip01 Head": .5, "Bip01 Neck": .3, "Bip01 Spine2": .2}.get(name)
    return Quaternion((1, 0, 0), math.radians(a * share)) if share and a > .01 else None


def cast():
    lead, larm = people.add_person(avatar("Male_Adult_07"), clip("m_walk_neutral_02"), on_bridge(66, 6.9, PAVE), TO_A,
                                   phase=.3, name="Lead", tweak=glance)
    print("lead", dict(lead), "sole", round(people.settle(lead, larm, range(5, 30, 2)), 3))
    extras = [  # avatar, clip, metres along, metres across, towards the old town?, phase
        ("Female_Adult_05", "f_walk_neutral_01", 75.5, 6.05, True, .2), ("Male_Adult_12", "m_walk_neutral", 76.4, 6.85, True, .9),
        ("Male_Adult_03", "m_walk_slow_01", 93, 7.3, True, .5), ("Female_Adult_09", "f_walk_neutral_02", 88, 5.9, False, 0),
        ("Business_Male_02", "m_walk_fast_01", 101, 6.3, True, .4), ("Female_Adult_14", "f_walk_stroll_01", 112, 7.2, False, .7),
        ("Male_Adult_13", "m_walk_cool_02", 82, -6.4, False, .1), ("Female_Adult_07", "f_walk_neutral_03", 90, -7.1, True, .3),
        ("Male_Adult_02", "m_walk_stroll_01", 96, -6.2, True, .8), ("Female_Adult_15", "f_walk_fast_01", 108, -6.9, False, .5),
        ("Male_Adult_20", "m_walk_neutral_01", 121, 6.6, True, .6),
        ("Female_Adult_05", "f_walk_slow_01", 48, 7.0, True, .3), ("Male_Adult_02", "m_walk_neutral_03", 41, 6.1, False, .2),
    ]
    for av, cl, t, off, to_a, ph in extras:
        if not os.path.exists(clip(cl)):
            raise SystemExit(f"missing clip {cl}")
        r, arm = people.add_person(avatar(av), clip(cl), on_bridge(t, off, PAVE), TO_A if to_a else TO_B, phase=ph)
        people.settle(r, arm, (3, 9, 15, 21))
    for im in D.images:                                      # small in frame: half-size textures save memory
        if im.filepath.lower().endswith(".tga") and "m013_" not in im.filepath and im.size[0] > 1024:
            im.scale(im.size[0] // 2, im.size[1] // 2)
    return lead, larm


# ---------------------------------------------------------------- cameras
def cameras(lead, larm):
    rng = random.Random(8)
    ph = [rng.uniform(0, 6.28) for _ in range(12)]

    def shake(f, k, amp):
        s = f / FPS
        return amp * sum(math.sin(s * w + ph[k * 3 + i]) * a for i, (w, a) in enumerate(((1.9, .6), (4.3, .28), (8.7, .1))))
    out = []
    for name, f0, f1, lens, fstop in (("Bridge_A", 1, CUT - 1, 85, 2.8), ("Bridge_B", CUT, TOTAL, 50, 2.8)):
        cd = D.cameras.new(name)
        cd.lens, cd.clip_start, cd.clip_end = lens, .05, 20000
        cd.dof.use_dof, cd.dof.aperture_fstop, cd.dof.aperture_blades = True, fstop, 9
        cam = D.objects.new(name, cd)
        sc.collection.objects.link(cam)
        sc.timeline_markers.new(name, frame=f0).camera = cam
        v = lead["speed"] / FPS
        for f in range(f0 - 1, f1 + 2):
            sc.frame_set(f)
            head = larm.matrix_world @ people.bone(larm, "Head").head
            # follow a steady walker, not the bobbing head
            t = 66 - v * (f - 1)
            if name == "Bridge_A":                           # he walks towards a slowly retreating camera
                gap = 9.3 - .9 * (f - f0) / (f1 - f0)
                loc = on_bridge(t - gap, 5.9, 1.4)
                tgt = on_bridge(t, 6.42, 1.0)
            else:                                            # over his shoulder, river and cathedral beyond
                look = Vector((math.sin(math.radians(163)), math.cos(math.radians(163)), 0))
                base = on_bridge(t, 6.9, 0)
                side = Vector((look.y, -look.x, 0))
                loc = base - look * (2.7 - .3 * (f - f0) / (f1 - f0)) - side * (.5 - .2 * (f - f0) / (f1 - f0)) + Vector((0, 0, 1.72))
                tgt = loc + look * 20 + Vector((0, 0, -.35))
            loc += Vector((shake(f, 0, .012), shake(f, 1, .012), shake(f, 2, .010)))
            tgt += Vector((shake(f, 3, .012), 0, shake(f, 1, .012)))
            cam.location = loc
            cam.rotation_euler = (tgt - loc).to_track_quat("-Z", "Y").to_euler("XYZ", cam.rotation_euler)
            cam.keyframe_insert("location", frame=f)
            cam.keyframe_insert("rotation_euler", frame=f)
            fwd = (tgt - loc).normalized()
            cd.dof.focus_distance = (head - loc).dot(fwd)
            cd.dof.keyframe_insert("focus_distance", frame=f)
        out.append(cam)
    return out


# ---------------------------------------------------------------- build and render
for o in list(D.objects):
    if o.name.startswith("Walker") or (o.parent and o.parent.name.startswith("Walker")) or o.type == "CAMERA":
        D.objects.remove(o)
sc.timeline_markers.clear()
morning()
thin_mist()
real_roofs()
chimneys()
plain_corners(on_bridge(56.5, 5.9, 1.4), on_bridge(56.5 + 9.3, 7.86, 1.75))
river_bank()
bank_trees()
bridge_surfaces()
catenary()
chapel()
tram(104, -1.67, True, 7.0)
tram(20, 1.67, False, 6.0)
lead, larm = cast()
cameras(lead, larm)

r = sc.render
r.resolution_x, r.resolution_y, r.resolution_percentage = 1280, 720, A.scale
r.use_motion_blur, r.motion_blur_shutter = True, 0.5
r.use_persistent_data = True
cy = sc.cycles
cy.samples, cy.use_adaptive_sampling, cy.adaptive_threshold = A.samples, True, 0.02
cy.max_bounces, cy.diffuse_bounces, cy.glossy_bounces, cy.transparent_max_bounces = 5, 3, 3, 12
cy.use_denoising, cy.sample_clamp_indirect = True, 6
sc.view_settings.view_transform = "AgX"
sc.view_settings.look = "AgX - Medium High Contrast"
sc.view_settings.exposure = 0.5
r.image_settings.file_format = "PNG"
if not A.only:
    sc.frame_set(1)
    bpy.ops.wm.save_as_mainfile(filepath=os.path.join(A.out, "basel_bridge.blend"), compress=True, copy=True)
print("ready", flush=True)
for f in [int(x) for x in A.only.split(",")] if A.only else range(1, TOTAL + 1):
    p = os.path.join(A.out, f"f{f:04d}.png")
    if os.path.exists(p) and not A.only:
        continue
    sc.frame_set(f)
    sc.camera = D.objects["Bridge_A" if f < CUT else "Bridge_B"]
    r.filepath = p + ".tmp.png"
    bpy.ops.render.render(write_still=True)
    os.replace(p + ".tmp.png", p)
    print("frame", f, flush=True)

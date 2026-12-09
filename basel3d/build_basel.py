"""Build a 3D model of central Basel (Basel-Stadt) in Blender from public open data.

Sources (all public, open data):
  * swisstopo swissBUILDINGS3D 3.0 (LOD2 CityGML) - real building and roof geometry
  * swisstopo swissALTI3D (2 m DTM)                - terrain
  * swisstopo SWISSIMAGE (0.5 m WMTS)              - aerial photo for ground and roofs
  * OpenStreetMap (Overpass)                       - trees, bridges, station location
  * Wikimedia Commons                              - SBB CFF FFS logo (trademark of SBB AG)

Run with the `bpy` module (pip install bpy) or with Blender itself:
    python3 build_basel.py <data_dir> <out_dir>
    blender -b -P build_basel.py -- <data_dir> <out_dir>
The data directory is produced by fetch_data.py. Set NO_RENDER=1 to only write the .blend.
"""
import json
import math
import os
import pickle
import random
import sys

import bpy
import numpy as np

DATA = sys.argv[-2]
OUT = sys.argv[-1]
os.makedirs(OUT, exist_ok=True)

# Model extent in LV95 (EPSG:2056). Includes Basel SBB and Badischer Bahnhof.
X0, X1, Y0, Y1 = 2610300, 2613100, 1265950, 1268900
OX, OY, OZ = 2611700.0, 1267425.0, 244.6   # local origin: city centre, Rhine water level
WATER_Z = 245.2                             # DTM cells below this are the Rhine
DEM_RES = 2.0

# Basel SBB: station building (OSM way 100712891) and the midpoint of its two main entrances
# on Centralbahnplatz (OSM entrance=main nodes), converted to LV95.
SBB_BBOX = (2611235, 2611529, 1266245, 1266412)
SBB_ENTRANCE = (2611382, 1266344)

random.seed(7)


class _LV95:
    """WGS84 -> LV95 (EPSG:2056) using swisstopo's approximate formulas (about 1 m accuracy)."""

    @staticmethod
    def transform(lon, lat):
        p = (lat * 3600 - 169028.66) / 10000
        l_ = (lon * 3600 - 26782.5) / 10000
        e = (2600072.37 + 211455.93 * l_ - 10938.51 * l_ * p - 0.36 * l_ * p * p - 44.54 * l_ ** 3)
        n = (1200147.07 + 308807.95 * p + 3745.25 * l_ * l_ + 76.63 * p * p
             - 194.56 * l_ * l_ * p + 119.79 * p ** 3)
        return e, n


to_lv95 = _LV95()

dem = np.load(os.path.join(DATA, "dem.npy"))


def dem_z(x, y):
    """Bilinear DTM lookup at LV95 x, y."""
    fx = (x - X0) / DEM_RES
    fy = (Y1 - y) / DEM_RES
    ix = int(np.clip(math.floor(fx), 0, dem.shape[1] - 2))
    iy = int(np.clip(math.floor(fy), 0, dem.shape[0] - 2))
    tx, ty = fx - ix, fy - iy
    a, b = dem[iy, ix], dem[iy, ix + 1]
    c, d = dem[iy + 1, ix], dem[iy + 1, ix + 1]
    return float((a * (1 - tx) + b * tx) * (1 - ty) + (c * (1 - tx) + d * tx) * ty)


def ortho_uv(x, y):
    return ((x - X0) / (X1 - X0), (y - Y0) / (Y1 - Y0))


def L(x, y, z):
    return (x - OX, y - OY, z - OZ)


def reset_scene():
    bpy.ops.wm.read_factory_settings(use_empty=True)


def build_mesh(name, verts, face_vert_idx, face_sizes, uvs=None, mat_idx=None, colors=None):
    me = bpy.data.meshes.new(name)
    verts = np.asarray(verts, np.float32)
    face_sizes = np.asarray(face_sizes, np.int32)
    face_vert_idx = np.asarray(face_vert_idx, np.int32)
    me.vertices.add(len(verts))
    me.vertices.foreach_set("co", verts.ravel())
    me.loops.add(len(face_vert_idx))
    me.loops.foreach_set("vertex_index", face_vert_idx)
    me.polygons.add(len(face_sizes))
    starts = np.concatenate([[0], np.cumsum(face_sizes)[:-1]]).astype(np.int32)
    me.polygons.foreach_set("loop_start", starts)
    me.update(calc_edges=True)
    for uv_name, uv in (uvs or {}).items():
        layer = me.uv_layers.new(name=uv_name)
        layer.data.foreach_set("uv", np.asarray(uv, np.float32).ravel())
    if mat_idx is not None:
        me.polygons.foreach_set("material_index", np.asarray(mat_idx, np.int32))
    if colors is not None:
        attr = me.color_attributes.new("bcol", "FLOAT_COLOR", "CORNER")
        attr.data.foreach_set("color", np.asarray(colors, np.float32).ravel())
    me.validate(clean_customdata=False)
    return me


def link(obj):
    bpy.context.scene.collection.objects.link(obj)
    return obj


# ---------------------------------------------------------------- materials
def new_mat(name):
    m = bpy.data.materials.new(name)
    if hasattr(m, "use_nodes"):
        try:
            m.use_nodes = True
        except Exception:
            pass
    return m, m.node_tree.nodes, m.node_tree.links


def bsdf_of(nodes):
    for n in nodes:
        if n.type == "BSDF_PRINCIPLED":
            return n
    n = nodes.new("ShaderNodeBsdfPrincipled")
    out = nodes.get("Material Output") or nodes.new("ShaderNodeOutputMaterial")
    n.id_data.links.new(n.outputs[0], out.inputs[0])
    return n


def ortho_material(name, img, rough=0.8, tint=(1, 1, 1)):
    m, nodes, links = new_mat(name)
    b = bsdf_of(nodes)
    uv = nodes.new("ShaderNodeUVMap")
    uv.uv_map = "ortho"
    tex = nodes.new("ShaderNodeTexImage")
    tex.image = img
    tex.interpolation = "Cubic"
    links.new(uv.outputs[0], tex.inputs[0])
    # Gentle grading: aerial photos are slightly hazy and flat.
    hsv = nodes.new("ShaderNodeHueSaturation")
    hsv.inputs["Saturation"].default_value = 1.12
    hsv.inputs["Value"].default_value = 0.92
    links.new(tex.outputs[0], hsv.inputs["Color"])
    bc = nodes.new("ShaderNodeBrightContrast")
    bc.inputs["Contrast"].default_value = 0.12
    links.new(hsv.outputs[0], bc.inputs["Color"])
    links.new(bc.outputs[0], b.inputs["Base Color"])
    b.inputs["Roughness"].default_value = rough
    return m


class NodeMath:
    """Tiny DSL over shader math nodes: values are sockets or floats."""

    def __init__(self, nodes, links):
        self.nodes, self.links = nodes, links

    def op(self, operation, a, b=None, c=None, clamp=False):
        n = self.nodes.new("ShaderNodeMath")
        n.operation = operation
        n.use_clamp = clamp
        for i, v in enumerate((a, b, c)):
            if v is None:
                continue
            if isinstance(v, (int, float)):
                n.inputs[i].default_value = v
            else:
                self.links.new(v, n.inputs[i])
        return n.outputs[0]

    def add(self, a, b): return self.op("ADD", a, b)
    def sub(self, a, b): return self.op("SUBTRACT", a, b)
    def mul(self, a, b): return self.op("MULTIPLY", a, b)
    def div(self, a, b): return self.op("DIVIDE", a, b)
    def gt(self, a, b): return self.op("GREATER_THAN", a, b)
    def lt(self, a, b): return self.op("LESS_THAN", a, b)
    def floor(self, a): return self.op("FLOOR", a)
    def abs(self, a): return self.op("ABSOLUTE", a)
    def max(self, a, b): return self.op("MAXIMUM", a, b)
    def min(self, a, b): return self.op("MINIMUM", a, b)
    def sat(self, a): return self.op("ADD", a, 0.0, clamp=True)
    def inv(self, a): return self.op("SUBTRACT", 1.0, a, clamp=True)

    def band(self, x, lo, hi):
        """1 where lo < x < hi."""
        return self.mul(self.gt(x, lo), self.lt(x, hi))

    def smooth(self, x, lo, hi):
        n = self.nodes.new("ShaderNodeMapRange")
        n.interpolation_type = "SMOOTHSTEP"
        for i, v in ((0, x), (1, lo), (2, hi)):
            if isinstance(v, (int, float)):
                n.inputs[i].default_value = v
            else:
                self.links.new(v, n.inputs[i])
        return n.outputs[0]

    def mix(self, fac, a, b):
        n = self.nodes.new("ShaderNodeMix")
        n.data_type = "RGBA"
        self.links.new(fac, n.inputs[0]) if not isinstance(fac, (int, float)) else None
        if isinstance(fac, (int, float)):
            n.inputs[0].default_value = fac
        for i, v in ((6, a), (7, b)):
            if isinstance(v, tuple):
                n.inputs[i].default_value = v if len(v) == 4 else (*v, 1)
            else:
                self.links.new(v, n.inputs[i])
        return n.outputs[2]

    def mixf(self, fac, a, b):
        return self.add(a, self.mul(fac, self.sub(b, a)))


BAY, STOREY = 3.1, 3.3


def facade_material():
    """Procedural facades in three styles, chosen per building through the colour alpha:

    * 1.0  baroque/historicist: arched windows with stone surrounds, keystones, sills, string
           courses, corner quoins and an arcaded ground floor
    * 0.5  classic Basel town house: rectangular windows with green louvred shutters
    * 0.0  modern: wide plain windows, no ornament

    Windows only appear in bays and storeys that fit completely inside the wall, so walls
    never cut through a window. Each pane varies in glass tint, reflection and curtains."""
    m, nodes, links = new_mat("Facade")
    b = bsdf_of(nodes)
    g = NodeMath(nodes, links)

    def uvmap(name):
        n = nodes.new("ShaderNodeUVMap")
        n.uv_map = name
        s = nodes.new("ShaderNodeSeparateXYZ")
        links.new(n.outputs[0], s.inputs[0])
        return n.outputs[0], s.outputs[0], s.outputs[1]

    uvvec, u, v = uvmap("facade")
    _, wtop, wbot = uvmap("wall")
    _, umin, umax = uvmap("wallu")
    _, qmin, qmax = uvmap("quoin")
    attr = nodes.new("ShaderNodeVertexColor")
    attr.layer_name = "bcol"
    base, style = attr.outputs["Color"], attr.outputs["Alpha"]
    arched = g.gt(style, 0.75)
    shutt = g.band(style, 0.25, 0.75)
    modern = g.lt(style, 0.25)
    classic = g.inv(modern)

    # ---- cell coordinates
    ci = g.floor(g.div(u, BAY))
    lu = g.sub(u, g.mul(ci, BAY))
    si = g.floor(g.div(v, STOREY))
    lv = g.sub(v, g.mul(si, STOREY))
    du = g.abs(g.sub(lu, BAY / 2))
    fits_u = g.mul(g.gt(g.mul(ci, BAY), g.sub(umin, 0.01)), g.lt(g.mul(g.add(ci, 1), BAY), g.add(umax, 0.01)))
    fits_v = g.mul(g.lt(g.mul(g.add(si, 1), STOREY), g.add(wtop, 0.15)), g.gt(g.mul(si, STOREY), g.sub(wbot, 0.15)))
    upper = g.mul(g.mul(fits_u, fits_v), g.gt(v, 3.4))

    # ---- window shapes (metres inside the cell)
    hw = g.mixf(modern, 0.66, 0.95)         # half width
    sill = g.mixf(modern, 0.95, 0.8)
    head = g.mixf(modern, 2.72, 2.75)
    spring = g.sub(head, hw)                 # arch springing line
    rect = g.mul(g.lt(du, hw), g.band(lv, sill, head))
    dist_arch = g.op("SQRT", g.add(g.mul(du, du), g.mul(g.sub(lv, spring), g.sub(lv, spring))))
    arch_shape = g.max(g.mul(g.lt(du, hw), g.band(lv, sill, spring)),
                       g.mul(g.lt(dist_arch, hw), g.gt(lv, spring)))
    win = g.mixf(arched, rect, arch_shape)
    # stone surround, 14 cm wide
    sw = 0.14
    rect_o = g.mul(g.lt(du, g.add(hw, sw)), g.band(lv, g.sub(sill, 0.02), g.add(head, sw)))
    arch_o = g.max(g.mul(g.lt(du, g.add(hw, sw)), g.band(lv, g.sub(sill, 0.02), spring)),
                   g.mul(g.lt(dist_arch, g.add(hw, sw)), g.gt(lv, spring)))
    surround = g.mul(g.sat(g.sub(g.mixf(arched, rect_o, arch_o), win)), classic)
    keystone = g.mul(arched, g.mul(g.lt(du, 0.14), g.band(lv, g.add(head, -0.05), g.add(head, 0.3))))
    ledge = g.mul(g.lt(du, g.add(hw, 0.22)), g.band(lv, g.sub(sill, 0.16), sill))
    # glazing bars: one mullion, one transom
    transom_v = g.add(sill, g.mul(g.sub(spring, sill), 0.72))
    bars = g.mul(win, g.max(g.lt(du, 0.035), g.lt(g.abs(g.sub(lv, transom_v)), 0.035)))
    # shutters
    sd = g.sub(du, hw)
    shutter = g.mul(shutt, g.mul(g.band(sd, 0.03, 0.62), g.band(lv, sill, head)))
    louvre = g.op("FRACT", g.mul(lv, 11.0))

    # ---- ground floor: arcades (arched), shopfronts (others)
    gi = g.floor(g.div(u, BAY * 2))
    glu = g.abs(g.sub(g.sub(u, g.mul(gi, BAY * 2)), BAY))
    gfits = g.mul(g.mul(g.gt(g.mul(gi, BAY * 2), g.sub(umin, 0.01)), g.lt(g.mul(g.add(gi, 1), BAY * 2), g.add(umax, 0.01))),
                  g.lt(wbot, 0.5))
    g_spring, g_hw = 2.0, 1.35
    g_arch = g.max(g.mul(g.lt(glu, g_hw), g.band(v, 0.45, g_spring)),
                   g.mul(g.lt(g.op("SQRT", g.add(g.mul(glu, glu), g.mul(g.sub(v, g_spring), g.sub(v, g_spring)))), g_hw),
                         g.gt(v, g_spring)))
    g_rect = g.mul(g.lt(glu, 2.6), g.band(v, 0.5, 2.9))
    shop = g.mul(gfits, g.mixf(arched, g_rect, g_arch))
    shop_frame = g.mul(g.mul(gfits, classic),
                       g.sat(g.sub(g.mixf(arched,
                                          g.mul(g.lt(glu, 2.75), g.band(v, 0.45, 3.05)),
                                          g.max(g.mul(g.lt(glu, g_hw + 0.18), g.band(v, 0.4, g_spring)),
                                                g.mul(g.lt(g.op("SQRT", g.add(g.mul(glu, glu), g.mul(g.sub(v, g_spring), g.sub(v, g_spring)))), g_hw + 0.18),
                                                      g.gt(v, g_spring)))), shop)))
    glass = g.max(g.mul(win, upper), shop)
    glass = g.mul(glass, g.inv(g.mul(bars, upper)))

    # ---- horizontal ornament and corners
    course = g.mul(classic, g.mul(g.lt(lv, 0.2), g.gt(v, 3.2)))
    cornice = g.mul(classic, g.band(v, g.sub(wtop, 0.7), g.add(wtop, 0.01)))
    plinth = g.lt(v, 0.65)
    to_edge = g.min(g.sub(u, qmin), g.sub(qmax, u))
    quoin_w = g.mixf(g.lt(g.op("FRACT", g.div(v, 0.9)), 0.5), 0.38, 0.6)
    quoin = g.mul(g.mul(arched, g.lt(to_edge, quoin_w)), g.lt(g.op("FRACT", g.div(v, 0.45)), 0.92))
    stone = g.max(g.max(g.mul(g.max(surround, g.max(keystone, ledge)), upper), shop_frame),
                  g.max(g.max(course, cornice), quoin))

    # ---- per-pane variation
    cell = nodes.new("ShaderNodeCombineXYZ")
    links.new(ci, cell.inputs[0])
    links.new(si, cell.inputs[1])
    hashn = nodes.new("ShaderNodeTexWhiteNoise")
    hashn.noise_dimensions = "4D"
    links.new(cell.outputs[0], hashn.inputs["Vector"])
    sepb = nodes.new("ShaderNodeSeparateColor")
    links.new(base, sepb.inputs[0])
    links.new(g.mul(sepb.outputs[0], 97.0), hashn.inputs["W"])
    rnd = hashn.outputs["Value"]
    rnd2 = g.op("FRACT", g.mul(rnd, 13.7))
    curtain = g.gt(rnd, 0.72)
    lit = g.gt(rnd2, 0.93)
    glass_col = g.mix(curtain, g.mix(rnd2, (0.018, 0.024, 0.03), (0.04, 0.05, 0.06)), (0.42, 0.38, 0.32))
    glass_col = g.mix(g.mul(lit, g.inv(curtain)), glass_col, (0.25, 0.2, 0.14))
    # lintel shadow at the top of each opening
    shadow = g.smooth(g.sub(head, lv), 0.0, 0.35)

    # ---- wall: plaster with dirt streaks below windows and grime near the ground
    tc = nodes.new("ShaderNodeTexCoord")
    fine = nodes.new("ShaderNodeTexNoise")
    fine.inputs["Scale"].default_value = 3.5
    fine.inputs["Detail"].default_value = 10
    links.new(uvvec, fine.inputs["Vector"])
    streak_vec = nodes.new("ShaderNodeCombineXYZ")
    links.new(g.mul(u, 2.2), streak_vec.inputs[0])
    links.new(g.mul(v, 0.12), streak_vec.inputs[1])
    links.new(sepb.outputs[1], streak_vec.inputs[2])
    streak = nodes.new("ShaderNodeTexNoise")
    streak.inputs["Scale"].default_value = 1.0
    streak.inputs["Detail"].default_value = 4
    links.new(streak_vec.outputs[0], streak.inputs["Vector"])
    under_win = g.mul(g.mul(g.lt(du, hw), g.lt(lv, sill)), upper)
    dirt = g.add(g.mul(g.smooth(streak.outputs["Fac"], 0.45, 0.75), 0.18), g.mul(under_win, 0.08))
    grime = g.mul(g.inv(g.div(v, 7.0)), 0.22)
    wall = g.mix(g.add(dirt, grime), base, (0.16, 0.15, 0.13))
    grain = nodes.new("ShaderNodeMix")
    grain.data_type = "RGBA"
    grain.blend_type = "MULTIPLY"
    grain.inputs[0].default_value = 1.0
    links.new(wall, grain.inputs[6])
    links.new(g.mix(fine.outputs["Fac"], (0.84, 0.83, 0.82), (1.0, 1.0, 1.0)), grain.inputs[7])
    wall = grain.outputs[2]
    # Basel trim: red sandstone on light plaster, light limestone on darker walls
    bw = nodes.new("ShaderNodeRGBToBW")
    links.new(base, bw.inputs[0])
    stone_col = g.mix(g.gt(bw.outputs[0], 0.33), (0.66, 0.6, 0.5), (0.36, 0.15, 0.11))
    stone_col = g.mix(0.12, stone_col, base)
    shutter_col = g.mix(g.smooth(louvre, 0.4, 0.6), (0.05, 0.13, 0.07), (0.08, 0.2, 0.1))
    frame_col = (0.82, 0.8, 0.76)

    col = g.mix(stone, wall, stone_col)
    col = g.mix(shutter, col, shutter_col)
    col = g.mix(g.mul(plinth, g.inv(shop)), col, (0.22, 0.21, 0.2))
    col = g.mix(g.mul(bars, upper), col, frame_col)
    col = g.mix(glass, col, g.mix(g.mul(shadow, 0.6), glass_col, (0.005, 0.005, 0.006)))
    links.new(col, b.inputs["Base Color"])
    rough = g.mixf(glass, g.mixf(stone, 0.88, 0.75), g.mixf(curtain, 0.05, 0.6))
    links.new(rough, b.inputs["Roughness"])
    spec = b.inputs.get("Specular IOR Level")
    if spec:
        links.new(g.mixf(glass, 0.3, 0.9), spec)
    # relief: glass recessed, stone proud, louvres ridged, fine plaster grain
    height = g.add(g.add(g.mul(stone, 0.6), g.mul(g.inv(glass), 0.4)),
                   g.add(g.mul(shutter, g.mul(louvre, 0.15)), g.mul(fine.outputs["Fac"], 0.03)))
    bump = nodes.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = 0.85
    bump.inputs["Distance"].default_value = 0.12
    links.new(height, bump.inputs["Height"])
    links.new(bump.outputs[0], b.inputs["Normal"])
    return m


def roof_material(img):
    """Roofs take their colour from the aerial photo, mixed with a roof-tile pattern."""
    m = ortho_material("Roof", img, rough=0.65)
    nodes, links = m.node_tree.nodes, m.node_tree.links
    b = bsdf_of(nodes)
    wave = nodes.new("ShaderNodeTexWave")
    wave.inputs["Scale"].default_value = 1.0
    tc = nodes.new("ShaderNodeTexCoord")
    mp = nodes.new("ShaderNodeMapping")
    mp.inputs["Scale"].default_value = (2.5, 2.5, 2.5)
    links.new(tc.outputs["Object"], mp.inputs[0])
    links.new(mp.outputs[0], wave.inputs[0])
    bump = nodes.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = 0.15
    links.new(wave.outputs["Fac"], bump.inputs["Height"])
    links.new(bump.outputs[0], b.inputs["Normal"])
    return m


def water_material():
    m, nodes, links = new_mat("Rhine")
    b = bsdf_of(nodes)
    b.inputs["Base Color"].default_value = (0.010, 0.045, 0.032, 1)
    b.inputs["Roughness"].default_value = 0.07
    b.inputs["IOR"].default_value = 1.33
    tc = nodes.new("ShaderNodeTexCoord")
    mp = nodes.new("ShaderNodeMapping")
    mp.inputs["Scale"].default_value = (0.25, 0.6, 1)   # stretched along the flow
    links.new(tc.outputs["Object"], mp.inputs[0])
    n1 = nodes.new("ShaderNodeTexNoise")
    n1.inputs["Scale"].default_value = 2.0
    n1.inputs["Detail"].default_value = 8
    links.new(mp.outputs[0], n1.inputs[0])
    bump = nodes.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = 0.25
    bump.inputs["Distance"].default_value = 0.4
    links.new(n1.outputs["Fac"], bump.inputs["Height"])
    links.new(bump.outputs[0], b.inputs["Normal"])
    return m


def simple_mat(name, color, rough=0.5, metal=0.0, emission=None, strength=0.0):
    m, nodes, links = new_mat(name)
    b = bsdf_of(nodes)
    b.inputs["Base Color"].default_value = (*color, 1)
    b.inputs["Roughness"].default_value = rough
    b.inputs["Metallic"].default_value = metal
    if emission:
        b.inputs["Emission Color"].default_value = (*emission, 1)
        b.inputs["Emission Strength"].default_value = strength
    return m


# ---------------------------------------------------------------- terrain
def build_terrain(img):
    h, w = dem.shape
    xs = X0 + (np.arange(w) + 0.5) * DEM_RES
    ys = Y1 - (np.arange(h) + 0.5) * DEM_RES
    gx, gy = np.meshgrid(xs, ys)
    z = dem.copy()
    water = z < WATER_Z
    z[water] = OZ - 0.8          # river bed sits under the water plane
    verts = np.stack([gx - OX, gy - OY, z - OZ], -1).reshape(-1, 3)
    idx = np.arange(h * w).reshape(h, w)
    a = idx[:-1, :-1].ravel()
    b_ = idx[:-1, 1:].ravel()
    c = idx[1:, 1:].ravel()
    d = idx[1:, :-1].ravel()
    faces = np.stack([a, d, c, b_], -1)       # counter-clockwise seen from above
    fv = faces.ravel()
    uv = np.stack([(gx.ravel() - X0) / (X1 - X0), (gy.ravel() - Y0) / (Y1 - Y0)], -1)[fv]
    me = build_mesh("Terrain", verts, fv, np.full(len(faces), 4), uvs={"ortho": uv})
    ground = ortho_material("Ground", img, rough=0.85)
    gn, gl = ground.node_tree.nodes, ground.node_tree.links
    gb = bsdf_of(gn)
    tc = gn.new("ShaderNodeTexCoord")
    grain = gn.new("ShaderNodeTexNoise")
    grain.inputs["Scale"].default_value = 9.0
    grain.inputs["Detail"].default_value = 12
    gl.new(tc.outputs["Object"], grain.inputs["Vector"])
    vor = gn.new("ShaderNodeTexVoronoi")
    vor.inputs["Scale"].default_value = 40.0
    gl.new(tc.outputs["Object"], vor.inputs["Vector"])
    mulc = gn.new("ShaderNodeMix")
    mulc.data_type = "RGBA"
    mulc.blend_type = "MULTIPLY"
    mulc.inputs[0].default_value = 0.35
    base_link = gb.inputs["Base Color"].links[0]
    gl.new(base_link.from_socket, mulc.inputs[6])
    gl.new(grain.outputs["Color"], mulc.inputs[7])
    gl.new(mulc.outputs[2], gb.inputs["Base Color"])
    gbump = gn.new("ShaderNodeBump")
    gbump.inputs["Strength"].default_value = 0.25
    gbump.inputs["Distance"].default_value = 0.01
    hsum = gn.new("ShaderNodeMath")
    hsum.operation = "ADD"
    gl.new(grain.outputs["Fac"], hsum.inputs[0])
    gl.new(vor.outputs["Distance"], hsum.inputs[1])
    gl.new(hsum.outputs[0], gbump.inputs["Height"])
    gl.new(gbump.outputs[0], gb.inputs["Normal"])
    me.materials.append(ground)
    obj = link(bpy.data.objects.new("Terrain", me))

    # Rhine water surface: one quad per water cell, merged into a flat plane.
    wcell = water[:-1, :-1] | water[1:, 1:] | water[:-1, 1:] | water[1:, :-1]
    wf = faces[wcell.ravel()]
    used = np.unique(wf)
    remap = np.full(h * w, -1, np.int64)
    remap[used] = np.arange(len(used))
    wverts = verts[used].copy()
    wverts[:, 2] = 0.0
    wme = build_mesh("Rhine", wverts, remap[wf].ravel(), np.full(len(wf), 4))
    wme.materials.append(water_material())
    link(bpy.data.objects.new("Rhine", wme))
    return obj


WIDE_X0, WIDE_Y1, WIDE_W, WIDE_H = 2603040, 1275760, 17920, 16640   # wide.jpg extent (5 m SWISSIMAGE)


def build_surroundings():
    """Photo-textured landscape around the detailed core, out to the horizon (16 km)."""
    img = bpy.data.images.load(os.path.join(DATA, "wide.jpg"))
    step = 50.0
    nx0 = int((X0 - WIDE_X0) // step)
    xs = X0 - np.arange(nx0, -1, -1) * step
    xs = np.concatenate([xs, np.arange(X0 + step, WIDE_X0 + WIDE_W + 1, step)])
    ny0 = int((Y0 - (WIDE_Y1 - WIDE_H)) // step)
    ys = Y0 - np.arange(ny0, -1, -1) * step
    ys = np.concatenate([ys, np.arange(Y0 + step, WIDE_Y1 + 1, step)])
    gx, gy = np.meshgrid(xs, ys)
    cx, cy = np.clip(gx, X0 + 1, X1 - 1), np.clip(gy, Y0 + 1, Y1 - 1)
    ze = np.vectorize(dem_z)(cx, cy)
    ze = np.where(ze < WATER_Z, OZ + 1.0, ze)
    dist = np.hypot(gx - cx, gy - cy)
    w = np.exp(-dist / 1200.0)
    z = w * ze + (1 - w) * 262.0 - 0.4
    verts = np.stack([gx - OX, gy - OY, z - OZ], -1).reshape(-1, 3)
    h, wd = gx.shape
    idx = np.arange(h * wd).reshape(h, wd)
    a, b_, c, d = idx[:-1, :-1], idx[:-1, 1:], idx[1:, 1:], idx[1:, :-1]
    mx = (gx[:-1, :-1] + gx[:-1, 1:]) / 2
    my = (gy[:-1, :-1] + gy[1:, :-1]) / 2
    keep = ~((mx > X0) & (mx < X1) & (my > Y0) & (my < Y1))
    faces = np.stack([a[keep], b_[keep], c[keep], d[keep]], -1)
    fv = faces.ravel()
    uv = np.stack([(gx.ravel() - WIDE_X0) / WIDE_W, (gy.ravel() - (WIDE_Y1 - WIDE_H)) / WIDE_H], -1)[fv]
    me = build_mesh("Surroundings", verts, fv, np.full(len(faces), 4), uvs={"ortho": uv})
    me.materials.append(ortho_material("SurroundGround", img, rough=0.9))
    link(bpy.data.objects.new("Surroundings", me))


# ---------------------------------------------------------------- buildings
PALETTE = [  # typical Basel plaster/stone tones (linear RGB)
    (0.62, 0.58, 0.50), (0.70, 0.66, 0.58), (0.55, 0.42, 0.33), (0.66, 0.52, 0.38),
    (0.48, 0.24, 0.18), (0.74, 0.72, 0.68), (0.58, 0.56, 0.54), (0.69, 0.60, 0.45),
    (0.52, 0.47, 0.42), (0.80, 0.78, 0.73), (0.60, 0.33, 0.25), (0.64, 0.62, 0.60),
]


def load_buildings():
    blds = []
    for f in sorted(os.listdir(DATA)):
        if f.startswith("bld_") and f.endswith(".pkl"):
            blds += pickle.load(open(os.path.join(DATA, f), "rb"))
    seen, out = set(), []
    for b in blds:
        if b[0] not in seen:
            seen.add(b[0])
            out.append(b)
    return out


def build_buildings(blds, img):
    verts, fidx, fsize, mat, uv_o, uv_f, uv_w, uv_u, uv_q, cols = [], [], [], [], [], [], [], [], [], []
    n = 0
    for bi, (_id, attrs, faces) in enumerate(blds):
        zmin = min(p[2] for _, f in faces for p in f)
        rng = random.Random(_id)
        c = PALETTE[rng.randrange(len(PALETTE))]
        height = max(p[2] for _, f in faces for p in f) - zmin
        # facade style in alpha: 1 arched/historicist, 0.5 shuttered town house, 0 modern
        if attrs.get("OBJEKTART") == "Hochhaus" or height > 30:
            style = 0.0
        else:
            style = rng.choices((1.0, 0.5, 0.0), weights=(0.4, 0.4, 0.2))[0]
        c = tuple(min(1, max(0, ch * 0.72 * rng.uniform(0.88, 1.08))) for ch in c) + (style,)
        uoff = 0.0
        cx = sum(p[0] for _, f in faces for p in f) / sum(len(f) for _, f in faces)
        cy = sum(p[1] for _, f in faces for p in f) / sum(len(f) for _, f in faces)
        if math.dist((cx, cy), SBB_ENTRANCE) < 90 and attrs.get("OBJEKTART") != "Hochhaus":
            c = (0.50, 0.37, 0.25, 1.0)   # Basel SBB: warm sandstone, arched windows
        # wall directions by end point, to tell real building corners from polygon splits
        ends = {}
        for kind, pts in faces:
            if kind != "W":
                continue
            ex, ey = max(((pts[(i + 1) % len(pts)][0] - pts[i][0], pts[(i + 1) % len(pts)][1] - pts[i][1])
                          for i in range(len(pts))), key=lambda e: e[0] ** 2 + e[1] ** 2)
            ang = math.atan2(ey, ex) % math.pi
            for p in pts:
                ends.setdefault((round(p[0], 1), round(p[1], 1)), []).append(ang)

        def is_corner(p, ang):
            for a in ends.get((round(p[0], 1), round(p[1], 1)), ()):
                d = abs(a - ang) % math.pi
                if min(d, math.pi - d) > math.radians(25):
                    return True
            return False

        for kind, pts in faces:
            if kind == "G":
                continue
            k = len(pts)
            # horizontal direction of a wall for facade UVs
            dx = dy = 0.0
            for i in range(k):
                ex = pts[(i + 1) % k][0] - pts[i][0]
                ey = pts[(i + 1) % k][1] - pts[i][1]
                if ex * ex + ey * ey > dx * dx + dy * dy:
                    dx, dy = ex, ey
            ln = math.hypot(dx, dy) or 1.0
            dx, dy = dx / ln, dy / ln
            p0 = pts[0]
            us = [(p[0] - p0[0]) * dx + (p[1] - p0[1]) * dy for p in pts]
            umin_, umax_ = min(us), max(us)
            ang = math.atan2(dy, dx) % math.pi
            pmin, pmax = pts[us.index(umin_)], pts[us.index(umax_)]
            q_lo = umin_ if is_corner(pmin, ang) else umin_ - 1000.0
            q_hi = umax_ if is_corner(pmax, ang) else umax_ + 1000.0
            # start the window grid so the bays are centred on the wall
            span = umax_ - umin_
            uoff = -umin_ - (span - math.floor(span / BAY) * BAY) / 2
            zs_sorted = sorted((p[2] for p in pts), reverse=True)
            wtop = zs_sorted[1] - zmin          # eave height: a gable's single peak gets no windows
            wbot = min(p[2] for p in pts) - zmin
            for p in pts:
                uv_w.append((wtop, wbot))
                uv_u.append((umin_ + uoff, umax_ + uoff))
                uv_q.append((q_lo + uoff, q_hi + uoff))
                verts.append(L(*p))
                uv_o.append(ortho_uv(p[0], p[1]))
                uv_f.append(((p[0] - p0[0]) * dx + (p[1] - p0[1]) * dy + uoff, p[2] - zmin))
                cols.append(c)
            fidx.extend(range(n, n + k))
            n += k
            fsize.append(k)
            mat.append(0 if kind == "R" else 1)
    me = build_mesh("Buildings", verts, fidx, fsize,
                    uvs={"ortho": uv_o, "facade": uv_f, "wall": uv_w, "wallu": uv_u, "quoin": uv_q}, mat_idx=mat, colors=cols)
    me.materials.append(roof_material(img))
    me.materials.append(facade_material())
    obj = link(bpy.data.objects.new("Buildings", me))
    return obj


# ---------------------------------------------------------------- OSM: bridges and trees
def build_bridges():
    els = json.load(open(os.path.join(DATA, "osm.json")))["elements"]
    widths = {"motorway": 20, "trunk": 18, "primary": 18, "secondary": 15, "tertiary": 12,
              "residential": 9, "service": 6, "unclassified": 8, "footway": 4, "cycleway": 4,
              "path": 3, "pedestrian": 6, "steps": 3}
    verts, fidx, fsize = [], [], []
    n = 0

    def land_z(x, y):
        z = dem_z(x, y)
        return 255.0 if z < WATER_Z + 2 else z

    for e in els:
        t = e.get("tags", {})
        if e["type"] != "way" or "bridge" not in t or "geometry" not in e:
            continue
        if t.get("railway") and t.get("railway") not in ("rail", "tram"):
            continue
        w = widths.get(t.get("highway"), 8 if t.get("railway") else 6)
        pts = [to_lv95.transform(g["lon"], g["lat"]) for g in e["geometry"]]
        if len(pts) < 2:
            continue
        za, zb = land_z(*pts[0]), land_z(*pts[-1])
        seg = [0.0]
        for i in range(1, len(pts)):
            seg.append(seg[-1] + math.dist(pts[i - 1], pts[i]))
        total = seg[-1] or 1.0
        for i in range(len(pts) - 1):
            (x1, y1), (x2, y2) = pts[i], pts[i + 1]
            dx, dy = x2 - x1, y2 - y1
            ln = math.hypot(dx, dy) or 1.0
            nx, ny = -dy / ln * w / 2, dx / ln * w / 2
            z1 = za + (zb - za) * seg[i] / total + 0.25
            z2 = za + (zb - za) * seg[i + 1] / total + 0.25
            top = [(x1 + nx, y1 + ny, z1), (x1 - nx, y1 - ny, z1), (x2 - nx, y2 - ny, z2), (x2 + nx, y2 + ny, z2)]
            bot = [(x, y, z - 1.4) for x, y, z in top]
            box = top + bot
            for p in box:
                verts.append(L(*p))
            for f in ((0, 3, 2, 1), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)):
                fidx.extend(n + i_ for i_ in f)
                fsize.append(4)
            n += 8
    me = build_mesh("Bridges", verts, fidx, fsize)
    me.materials.append(simple_mat("Bridge", (0.42, 0.40, 0.37), 0.8))
    link(bpy.data.objects.new("Bridges", me))


def tree_template():
    """A low-poly deciduous tree; crowns are displaced icospheres."""
    bpy.ops.mesh.primitive_cylinder_add(vertices=8, radius=0.22, depth=3.2, location=(0, 0, 1.6))
    trunk = bpy.context.active_object
    trunk.data.materials.append(simple_mat("Bark", (0.12, 0.09, 0.07), 0.9))
    bpy.ops.mesh.primitive_ico_sphere_add(subdivisions=3, radius=2.6, location=(0, 0, 4.8))
    crown = bpy.context.active_object
    crown.scale = (1, 1, 0.9)
    tex = bpy.data.textures.new("crown_noise", "CLOUDS")
    tex.noise_scale = 0.9
    d = crown.modifiers.new("disp", "DISPLACE")
    d.texture = tex
    d.strength = 0.9
    bpy.ops.object.modifier_apply(modifier="disp")
    m, nodes, links = new_mat("Leaves")
    b = bsdf_of(nodes)
    info = nodes.new("ShaderNodeObjectInfo")
    ramp = nodes.new("ShaderNodeValToRGB")
    ramp.color_ramp.elements[0].color = (0.03, 0.09, 0.02, 1)
    ramp.color_ramp.elements[1].color = (0.11, 0.17, 0.04, 1)
    links.new(info.outputs["Random"], ramp.inputs[0])
    nz = nodes.new("ShaderNodeTexNoise")
    nz.inputs["Scale"].default_value = 6
    mix = nodes.new("ShaderNodeMix")
    mix.data_type = "RGBA"
    mix.blend_type = "MULTIPLY"
    mix.inputs[0].default_value = 0.5
    links.new(ramp.outputs[0], mix.inputs[6])
    links.new(nz.outputs["Color"], mix.inputs[7])
    links.new(mix.outputs[2], b.inputs["Base Color"])
    b.inputs["Roughness"].default_value = 0.75
    bump = nodes.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = 0.8
    vor = nodes.new("ShaderNodeTexVoronoi")
    vor.inputs["Scale"].default_value = 9
    links.new(vor.outputs["Distance"], bump.inputs["Height"])
    links.new(bump.outputs[0], b.inputs["Normal"])
    crown.data.materials.append(m)
    bpy.ops.object.select_all(action="DESELECT")
    trunk.select_set(True)
    crown.select_set(True)
    bpy.context.view_layer.objects.active = trunk
    bpy.ops.object.join()
    tree = bpy.context.active_object
    tree.name = "TreeTemplate"
    tree.data.polygons.foreach_set("use_smooth", [True] * len(tree.data.polygons))
    return tree


def build_trees():
    els = json.load(open(os.path.join(DATA, "osm.json")))["elements"]
    tmpl = tree_template()
    col = bpy.data.collections.new("Trees")
    bpy.context.scene.collection.children.link(col)
    bpy.context.scene.collection.objects.unlink(tmpl)
    col.objects.link(tmpl)
    tmpl.hide_render = True
    tmpl.hide_viewport = True
    count = 0
    for e in els:
        if e["type"] != "node" or e.get("tags", {}).get("natural") != "tree":
            continue
        x, y = to_lv95.transform(e["lon"], e["lat"])
        if not (X0 < x < X1 and Y0 < y < Y1):
            continue
        z = dem_z(x, y)
        if z < WATER_Z:
            continue
        o = bpy.data.objects.new("Tree", tmpl.data)
        o.location = L(x, y, z - 0.2)
        s = random.uniform(1.0, 2.1)
        o.scale = (s * random.uniform(0.85, 1.15), s * random.uniform(0.85, 1.15), s)
        o.rotation_euler = (0, 0, random.uniform(0, 6.283))
        col.objects.link(o)
        count += 1
    return count


# ---------------------------------------------------------------- station: SBB signage and clock
def station_facade(blds):
    """Candidate walls for Basel SBB's street front on Centralbahnplatz, tallest first.

    Only large north-facing walls near the OSM main entrances are considered; build_station
    keeps the first one with open space in front of it."""
    walls = []
    for _id, attrs, faces in blds:
        if attrs.get("OBJEKTART") == "Hochhaus":
            continue
        for kind, f in faces:
            if kind != "W":
                continue
            cx = sum(p[0] for p in f) / len(f)
            cy = sum(p[1] for p in f) / len(f)
            if math.dist((cx, cy), SBB_ENTRANCE) > 30:
                continue
            nx = ny = nz = 0.0
            for i in range(len(f)):
                a, b = f[i], f[(i + 1) % len(f)]
                nx += (a[1] - b[1]) * (a[2] + b[2])
                ny += (a[2] - b[2]) * (a[0] + b[0])
                nz += (a[0] - b[0]) * (a[1] + b[1])
            area = math.sqrt(nx * nx + ny * ny + nz * nz) / 2
            ln = math.hypot(nx, ny) or 1
            nx, ny = nx / ln, ny / ln
            zs = [p[2] for p in f]
            if ny < 0.8 or area < 50 or max(zs) - min(zs) < 12:
                continue
            walls.append((max(zs), area, (cx, cy), (nx, ny), f))
    walls.sort(key=lambda w: (-w[0], -w[1]))
    return [(area, (cx, cy, dem_z(cx + n[0] * 4, cy + n[1] * 4)), n, ztop, f)
            for ztop, area, (cx, cy), n, f in walls]


def add_obj(name, verts, faces, mat):
    me = bpy.data.meshes.new(name)
    me.from_pydata(verts, [], faces)
    me.update()
    me.materials.append(mat)
    return link(bpy.data.objects.new(name, me))


def box_on_face(cx, cz, angle, r0, r1, width, depth, y0):
    """A bar on a clock face lying in the XZ plane (normal +Y), radial from r0 to r1 at angle (clockwise from 12)."""
    # Viewer looks along -Y, so their right is -X.
    ux, uz = -math.sin(angle), math.cos(angle)     # radial direction
    px, pz = -uz, ux                               # perpendicular
    hw = width / 2
    q = []
    for r, s in ((r0, -hw), (r1, -hw), (r1, hw), (r0, hw)):
        q.append((cx + ux * r + px * s, cz + uz * r + pz * s))
    v = [(x, y0, z) for x, z in q] + [(x, y0 + depth, z) for x, z in q]
    f = [(0, 1, 2, 3), (4, 7, 6, 5), (0, 4, 5, 1), (1, 5, 6, 2), (2, 6, 7, 3), (3, 7, 4, 0)]
    return v, f


def build_clock(name, radius, hh=16, mm=37, ss=12, double_sided=False):
    """Swiss railway-style station clock: white dial, black bar indices, red seconds hand with disc."""
    white = simple_mat("ClockFace", (0.92, 0.92, 0.9), 0.35, emission=(1, 1, 1), strength=0.15)
    black = simple_mat("ClockBlack", (0.01, 0.01, 0.01), 0.4)
    red = simple_mat("ClockRed", (0.75, 0.01, 0.01), 0.35)
    steel = simple_mat("ClockCase", (0.55, 0.56, 0.58), 0.25, metal=1.0)
    parent = bpy.data.objects.new(name, None)
    link(parent)
    R = radius
    sides = (1, -1) if double_sided else (1,)
    for side in sides:
        sv, sf, bv, bf, rv, rf = [], [], [], [], [], []
        y0 = 0.06 * side

        def add(dst_v, dst_f, v, f):
            base = len(dst_v)
            if side < 0:  # mirror for the back face
                v = [(-x, -y, z) for x, y, z in v]
            dst_v.extend(v)
            dst_f.extend(tuple(base + i for i in face) for face in f)

        # indices
        for i in range(60):
            a = i / 60 * 2 * math.pi
            if i % 5 == 0:
                v, f = box_on_face(0, 0, a, R * 0.70, R * 0.92, R * 0.075, 0.01, 0.06)
            else:
                v, f = box_on_face(0, 0, a, R * 0.85, R * 0.92, R * 0.025, 0.01, 0.06)
            add(bv, bf, v, f)
        ah = ((hh % 12) + mm / 60) / 12 * 2 * math.pi
        am = (mm + ss / 60) / 60 * 2 * math.pi
        asx = ss / 60 * 2 * math.pi
        v, f = box_on_face(0, 0, ah, -R * 0.20, R * 0.60, R * 0.10, 0.02, 0.08)
        add(bv, bf, v, f)
        v, f = box_on_face(0, 0, am, -R * 0.22, R * 0.88, R * 0.075, 0.02, 0.10)
        add(bv, bf, v, f)
        v, f = box_on_face(0, 0, asx, -R * 0.30, R * 0.60, R * 0.018, 0.015, 0.125)
        add(rv, rf, v, f)
        # red disc at the tip of the seconds hand
        dcx, dcz = -math.sin(asx) * R * 0.60, math.cos(asx) * R * 0.60
        disc_v = []
        for k in range(24):
            t = k / 24 * 2 * math.pi
            disc_v.append((dcx + math.cos(t) * R * 0.105, 0.125, dcz + math.sin(t) * R * 0.105))
        for k in range(24):
            t = k / 24 * 2 * math.pi
            disc_v.append((dcx + math.cos(t) * R * 0.105, 0.14, dcz + math.sin(t) * R * 0.105))
        add(rv, rf, disc_v, [tuple(range(24))[::-1], tuple(range(24, 48))] +
            [(k, (k + 1) % 24, 24 + (k + 1) % 24, 24 + k) for k in range(24)])
        for nm, vv, ff, mt in (("marks", bv, bf, black), ("seconds", rv, rf, red)):
            o = add_obj(f"{name}_{nm}_{side}", vv, ff, mt)
            o.parent = parent
    # dial and case
    bpy.ops.mesh.primitive_cylinder_add(vertices=96, radius=R, depth=0.12 if double_sided else 0.06,
                                        location=(0, 0, 0), rotation=(math.pi / 2, 0, 0))
    dial = bpy.context.active_object
    dial.name = f"{name}_dial"
    if not double_sided:
        dial.location.y = 0.03
    dial.data.materials.append(white)
    dial.parent = parent
    bpy.ops.mesh.primitive_torus_add(major_radius=R * 1.02, minor_radius=R * 0.045, major_segments=96,
                                     minor_segments=12, location=(0, 0, 0), rotation=(math.pi / 2, 0, 0))
    ring = bpy.context.active_object
    ring.name = f"{name}_case"
    ring.data.materials.append(steel)
    ring.parent = parent
    return parent


def build_logo_panel(name, width):
    img = bpy.data.images.load(os.path.join(DATA, "logo", "sbb.png"))
    h = width * img.size[1] / img.size[0]
    pad = h * 0.35
    m, nodes, links = new_mat("SBBLogo")
    b = bsdf_of(nodes)
    tex = nodes.new("ShaderNodeTexImage")
    tex.image = img
    tex.interpolation = "Cubic"
    mix = nodes.new("ShaderNodeMix")
    mix.data_type = "RGBA"
    mix.inputs[6].default_value = (0.95, 0.95, 0.95, 1)
    links.new(tex.outputs["Alpha"], mix.inputs[0])
    links.new(tex.outputs["Color"], mix.inputs[7])
    links.new(mix.outputs[2], b.inputs["Base Color"])
    links.new(mix.outputs[2], b.inputs["Emission Color"])
    b.inputs["Emission Strength"].default_value = 0.35   # backlit sign
    b.inputs["Roughness"].default_value = 0.3
    # plane in XZ, facing +Y; UVs map the logo inside the padded panel
    W, H = width / 2 + pad, h / 2 + pad
    verts = [(W, 0.09, -H), (-W, 0.09, -H), (-W, 0.09, H), (W, 0.09, H)]
    me = bpy.data.meshes.new(name)
    me.from_pydata(verts, [], [(0, 1, 2, 3)])
    uvl = me.uv_layers.new(name="UVMap")
    # viewer's right is -X: u grows towards -X
    for li, (x, _, z) in enumerate(verts):
        uvl.data[li].uv = (0.5 + (-x) / width, 0.5 + z / h)
    me.materials.append(m)
    tex.extension = "CLIP"
    panel = link(bpy.data.objects.new(name, me))
    # dark backing box
    bpy.ops.mesh.primitive_cube_add(size=1, location=(0, -0.05, 0))
    back = bpy.context.active_object
    back.scale = (2 * W + 0.3, 0.2, 2 * H + 0.3)
    back.data.materials.append(simple_mat("SignFrame", (0.08, 0.08, 0.09), 0.4, metal=0.6))
    back.parent = panel
    return panel


def build_station(blds):
    import mathutils
    bpy.context.view_layer.update()
    dg = bpy.context.evaluated_depsgraph_get()
    best = None
    for cand in station_facade(blds):
        _, (fx, fy, fz), (nx, ny), ztop, poly = cand
        # the street front has open space in front of it: cast rays outwards at several heights
        clear = True
        wz0 = min(p[2] for p in poly)
        for z in ((wz0 + ztop) / 2, ztop - 2.0):
            o = mathutils.Vector(L(fx + nx * 0.6, fy + ny * 0.6, z))
            hit = bpy.context.scene.ray_cast(dg, o, mathutils.Vector((nx, ny, 0)), distance=30)
            if hit[0]:
                print("  facade candidate", round(fx), round(fy), round(ztop - fz), "blocked at z", round(z),
                      round((hit[1] - o).length, 1))
                clear = False
                break
        if clear and ztop - fz > 18:
            best = cand
            break
    if not best:
        print("station facade not found")
        return None
    _, (fx, fy, fz), (nx, ny), ztop, poly = best
    rot = math.atan2(-nx, ny)

    def surface(z):
        """Front-most surface point of the station at height z, found by casting back from the plaza."""
        o = mathutils.Vector(L(fx + nx * 40, fy + ny * 40, z))
        hit, pos, *_ = bpy.context.scene.ray_cast(dg, o, mathutils.Vector((-nx, -ny, 0)), distance=60)
        return (pos.x + OX, pos.y + OY) if hit else (fx, fy)

    print("SBB facade", fx, fy, fz, ztop, nx, ny)
    # logo above the main entrance
    logo = build_logo_panel("SBB_Logo", 16.0)
    lx, ly = surface(fz + 8.0)
    logo.location = L(lx + nx * 0.3, ly + ny * 0.3, fz + 8.0)
    logo.rotation_euler = (0, 0, rot)
    # big facade clock above the logo
    clock = build_clock("SBB_FacadeClock", 2.0)
    cz = min(ztop - 4.0, fz + 19.0)
    kx, ky = surface(cz)
    clock.location = L(kx + nx * 0.25, ky + ny * 0.25, cz)
    clock.rotation_euler = (0, 0, rot)
    # free-standing double-sided station clock on a mast on Centralbahnplatz
    px, py = fx + nx * 24 + ny * 14, fy + ny * 24 - nx * 14
    gz = dem_z(px, py)
    bpy.ops.mesh.primitive_cylinder_add(vertices=16, radius=0.12, depth=5.2, location=L(px, py, gz + 2.6))
    mast = bpy.context.active_object
    mast.name = "ClockMast"
    mast.data.materials.append(simple_mat("Mast", (0.2, 0.21, 0.22), 0.4, metal=0.8))
    c2 = build_clock("SBB_PlazaClock", 0.62, double_sided=True)
    c2.location = L(px, py, gz + 5.9)
    c2.rotation_euler = (0, 0, rot)
    return (fx, fy, fz, nx, ny, ztop)


# ---------------------------------------------------------------- walking man
MAN_HEIGHT = 1.78
CLOTHES = {               # linear RGB, alpha 1 marks skin (subsurface)
    "jacket": (0.022, 0.028, 0.040, 0.0),
    "jeans": (0.030, 0.045, 0.085, 0.0),
    "shoes": (0.018, 0.012, 0.010, 0.0),
    "skin": (0.52, 0.32, 0.23, 1.0),
    "hair": (0.030, 0.018, 0.010, 0.0),
}


def _foot_track(mesh_obj, group, frames):
    gi = mesh_obj.vertex_groups[group].index
    ids = [v.index for v in mesh_obj.data.vertices
           if v.groups and max(v.groups, key=lambda g: g.weight).group == gi]
    out = []
    for f in frames:
        bpy.context.scene.frame_set(f)
        ev = mesh_obj.evaluated_get(bpy.context.evaluated_depsgraph_get())
        m = ev.to_mesh()
        mw = mesh_obj.matrix_world
        pts = [mw @ m.vertices[i].co for i in ids]
        out.append((sum(p.y for p in pts) / len(pts), min(p.z for p in pts)))
        ev.to_mesh_clear()
    return out


def build_walker(pos_xy, heading_deg):
    """Import the CesiumMan rig (CC BY 4.0, Cesium/Khronos), dress him, and set up walking."""
    before = set(bpy.data.objects)
    bpy.ops.import_scene.gltf(filepath=os.path.join(DATA, "man", "CesiumMan.glb"))
    new = [o for o in bpy.data.objects if o not in before]
    for o in new:
        if o.type == "MESH" and o.parent is None:      # stray icosphere in the sample file
            bpy.data.objects.remove(o)
    root = next(o for o in bpy.data.objects if o.name.startswith("Z_UP"))
    root.name = "Walker"
    arm = next(o for o in root.children if o.type == "ARMATURE")
    body = next(o for o in arm.children if o.type == "MESH")
    body.name = "WalkerBody"
    action = arm.animation_data.action
    c0, c1 = (float(x) for x in action.frame_range)

    # gait: speed of the planted foot gives frames per metre (no foot sliding), the frame
    # where both feet are closest together is the standing pose
    frames = list(range(int(c0), int(c1)))
    rt = _foot_track(body, "leg_joint_R_5", frames)
    lt = _foot_track(body, "leg_joint_L_5", frames)
    zmin = min(z for _, z in rt)
    stance = [(f, y) for f, (y, z) in zip(frames, rt) if z < zmin + 0.02]
    slopes = [(y2 - y1) / (f2 - f1) for (f1, y1), (f2, y2) in zip(stance, stance[1:]) if f2 - f1 == 1]
    units_per_frame = abs(sum(slopes) / len(slopes))
    idle = min(frames, key=lambda f: abs(rt[f - frames[0]][0] - lt[f - frames[0]][0]))
    bpy.context.scene.frame_set(idle)
    ev = body.evaluated_get(bpy.context.evaluated_depsgraph_get())
    m = ev.to_mesh()
    zs = [(body.matrix_world @ v.co).z for v in m.vertices]
    h0, z0 = max(zs) - min(zs), min(zs)
    ev.to_mesh_clear()
    s = MAN_HEIGHT / h0
    root.scale = (s, s, s)
    root["frames_per_m"] = 1.0 / (units_per_frame * s)
    root["cycle"] = (c0, c1)
    root["idle_frame"] = float(idle)
    print(f"walker: scale {s:.3f}, {root['frames_per_m']:.1f} frames/m, idle frame {idle}")

    # clothes by skinning weights (rest pose): hands and head are skin, feet are shoes
    me = body.data
    names = {g.index: g.name for g in body.vertex_groups}
    arm_groups = [n for n in names.values() if "arm_joint" in n]

    bpy.context.view_layer.update()
    mw = body.matrix_world
    rest = [mw @ v.co for v in me.vertices]          # rest pose in world metres, forward is -Y

    def centroid_z(gname):
        gi = body.vertex_groups[gname].index
        zz = [rest[v.index].z for v in me.vertices
              if v.groups and max(v.groups, key=lambda g: g.weight).group == gi]
        return sum(zz) / max(1, len(zz))
    hands = {min((n for n in arm_groups if ("_L_" in n) == side), key=centroid_z) for side in (True, False)}
    top = max(p.z for p in rest)
    head_y = sum(p.y for p in rest if p.z > top - 0.25) / max(1, sum(1 for p in rest if p.z > top - 0.25))
    colors = []
    for poly in me.polygons:
        for li in poly.loop_indices:
            v = me.vertices[me.loops[li].vertex_index]
            gname = names[max(v.groups, key=lambda g: g.weight).group] if v.groups else ""
            if gname in hands or gname == "Skeleton_neck_joint_1":
                c = CLOTHES["skin"]
            elif gname == "Skeleton_neck_joint_2":
                p = rest[v.index]
                back = p.y > head_y + 0.02          # forward is -Y
                c = CLOTHES["hair"] if (p.z > top - 0.06 or (back and p.z > top - 0.22)) else CLOTHES["skin"]
            elif "leg_joint" in gname:
                c = CLOTHES["shoes"] if gname.endswith("_5") else CLOTHES["jeans"]
            else:
                c = CLOTHES["jacket"]
            colors.append(c)
    attr = me.color_attributes.new("clothes", "FLOAT_COLOR", "CORNER")
    attr.data.foreach_set("color", np.asarray(colors, np.float32).ravel())
    mat, nodes, links = new_mat("WalkerClothes")
    b = bsdf_of(nodes)
    ca = nodes.new("ShaderNodeVertexColor")
    ca.layer_name = "clothes"
    links.new(ca.outputs["Color"], b.inputs["Base Color"])
    rough = nodes.new("ShaderNodeMapRange")
    links.new(ca.outputs["Alpha"], rough.inputs[0])
    rough.inputs[3].default_value = 0.85
    rough.inputs[4].default_value = 0.5
    links.new(rough.outputs[0], b.inputs["Roughness"])
    if "Subsurface Weight" in b.inputs:
        links.new(ca.outputs["Alpha"], b.inputs["Subsurface Weight"])
        b.inputs["Subsurface Radius"].default_value = (0.012, 0.005, 0.003)
    if "Sheen Weight" in b.inputs:
        b.inputs["Sheen Weight"].default_value = 0.4
    weave = nodes.new("ShaderNodeTexNoise")
    weave.inputs["Scale"].default_value = 400
    bump = nodes.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = 0.08
    links.new(weave.outputs["Fac"], bump.inputs["Height"])
    links.new(bump.outputs[0], b.inputs["Normal"])
    me.materials.clear()
    me.materials.append(mat)
    me.polygons.foreach_set("use_smooth", [True] * len(me.polygons))
    sub = body.modifiers.new("Smooth", "SUBSURF")
    sub.levels, sub.render_levels = 1, 2
    bpy.context.view_layer.update()
    center, hh = strip_head(body)
    bpy.context.view_layer.update()
    ev = body.evaluated_get(bpy.context.evaluated_depsgraph_get())
    m_ = ev.to_mesh()
    shoulders = max((body.matrix_world @ v.co).z for v in m_.vertices)
    ev.to_mesh_clear()
    head_h = 0.235
    center.z = shoulders + 0.035 + head_h / 2       # chin above the collar, neck reaches into it
    build_head(arm, body, center, head_h)

    gz = dem_z(*pos_xy)
    root.location = L(pos_xy[0], pos_xy[1], gz)
    root.rotation_euler = (0, 0, math.pi - math.radians(heading_deg))
    bpy.context.scene.frame_set(idle)

    # follow camera, placed the way the controller places it
    h = math.radians(heading_deg)
    fwd = mathutils_vec((math.sin(h), math.cos(h), 0))
    cam_data = bpy.data.cameras.new("Cam_Follow")
    cam_data.lens = 30
    cam_data.clip_start = 0.1
    cam_data.clip_end = 20000
    cam = link(bpy.data.objects.new("Cam_Follow", cam_data))
    target = root.location + mathutils_vec((0, 0, 1.55))
    cam.location = root.location - fwd * 5.5 + mathutils_vec((0, 0, 2.3))
    cam.rotation_euler = (target - cam.location).to_track_quat("-Z", "Y").to_euler()

    # embed the keyboard controller; it registers itself when the file is opened
    txt = bpy.data.texts.load(os.path.join(os.path.dirname(os.path.abspath(__file__)), "walk_controller.py"))
    txt.use_module = True
    txt.use_fake_user = True
    return root, cam


def build_head(arm, body, center, height):
    """A modelled head (skull, jaw, nose, ears, eyes, hair) bone-parented to the neck.

    Built in the figure's rest frame, where he faces -Y."""
    import bmesh
    import mathutils
    s = height / 0.23
    bm = bmesh.new()
    skin_i, hair_i, eye_i = 0, 1, 2

    def blob(loc, scale, mat, segs=24, rings=14, keep=None):
        m = mathutils.Matrix.LocRotScale(mathutils.Vector(loc) * s, None, mathutils.Vector(scale) * s)
        res = bmesh.ops.create_uvsphere(bm, u_segments=segs, v_segments=rings, radius=1.0, matrix=m)
        verts = res["verts"]
        if keep is not None:
            kill = [v for v in verts if not keep((v.co / s))]
            bmesh.ops.delete(bm, geom=kill, context="VERTS")
            verts = [v for v in verts if v.is_valid]
        faces = {f for v in verts for f in v.link_faces}
        for f in faces:
            f.material_index = mat
            f.smooth = True

    blob((0, 0, 0.01), (0.076, 0.094, 0.112), skin_i, 32, 18)              # skull
    blob((0, -0.022, -0.055), (0.062, 0.068, 0.062), skin_i)               # jaw and cheeks
    blob((0, -0.098, -0.008), (0.012, 0.018, 0.026), skin_i, 12, 8)        # nose
    blob((0, 0.012, -0.13), (0.046, 0.05, 0.085), skin_i, 16, 10)          # neck
    for x in (-0.077, 0.077):
        blob((x, 0.004, -0.004), (0.012, 0.024, 0.032), skin_i, 12, 8)     # ears
        blob((x * 0.42, -0.082, 0.022), (0.011, 0.006, 0.008), eye_i, 10, 6)  # eyes
    # hair cap: a slightly larger shell kept only on top and at the back
    blob((0, 0.004, 0.018), (0.081, 0.1, 0.116), hair_i, 32, 18,
         keep=lambda c: c.z > 0.03 + 0.25 * max(0.0, -c.y) or (c.y > 0.02 and c.z > -0.05))
    me = bpy.data.meshes.new("WalkerHead")
    bm.to_mesh(me)
    bm.free()
    skin = simple_mat("WalkerSkin", (0.52, 0.32, 0.23), 0.5)
    sb = bsdf_of(skin.node_tree.nodes)
    if "Subsurface Weight" in sb.inputs:
        sb.inputs["Subsurface Weight"].default_value = 1.0
        sb.inputs["Subsurface Radius"].default_value = (0.012, 0.005, 0.003)
    hair = simple_mat("WalkerHair", (0.025, 0.015, 0.009), 0.55)
    hn, hl = hair.node_tree.nodes, hair.node_tree.links
    wave = hn.new("ShaderNodeTexWave")
    wave.inputs["Scale"].default_value = 60
    wave.inputs["Distortion"].default_value = 6
    hb = hn.new("ShaderNodeBump")
    hb.inputs["Strength"].default_value = 0.4
    hl.new(wave.outputs["Fac"], hb.inputs["Height"])
    hl.new(hb.outputs[0], bsdf_of(hn).inputs["Normal"])
    eye = simple_mat("WalkerEyes", (0.02, 0.015, 0.01), 0.1)
    for m_ in (skin, hair, eye):
        me.materials.append(m_)
    head = link(bpy.data.objects.new("WalkerHead", me))
    head.location = center
    bpy.context.view_layer.update()
    mw = head.matrix_world.copy()
    head.parent = arm
    head.parent_type = "BONE"
    head.parent_bone = "Skeleton_neck_joint_2"
    bpy.context.view_layer.update()
    head.matrix_world = mw
    return head


def strip_head(body):
    """Remove the original disc-shaped head; returns its posed centre and height."""
    import bmesh
    gi = body.vertex_groups["Skeleton_neck_joint_2"].index
    dg = bpy.context.evaluated_depsgraph_get()
    ev = body.evaluated_get(dg)
    m = ev.to_mesh()
    ids = [v.index for v in body.data.vertices
           if v.groups and max(v.groups, key=lambda g: g.weight).group == gi]
    pts = [body.matrix_world @ m.vertices[i].co for i in ids]
    ev.to_mesh_clear()
    zs = [p.z for p in pts]
    center = sum(pts, pts[0] * 0) / len(pts)
    bm = bmesh.new()
    bm.from_mesh(body.data)
    bm.verts.ensure_lookup_table()
    bmesh.ops.delete(bm, geom=[bm.verts[i] for i in ids], context="VERTS")
    bm.to_mesh(body.data)
    bm.free()
    return center, max(zs) - min(zs)


def mathutils_vec(t):
    import mathutils
    return mathutils.Vector(t)


# ---------------------------------------------------------------- world, cameras, render
def setup_world(sun_elev_deg=32.0, sun_azim_deg=235.0):
    sc = bpy.context.scene
    world = bpy.data.worlds.new("Sky")
    sc.world = world
    try:
        world.use_nodes = True
    except Exception:
        pass
    nodes, links = world.node_tree.nodes, world.node_tree.links
    sky = nodes.new("ShaderNodeTexSky")
    for t in ("MULTIPLE_SCATTERING", "SINGLE_SCATTERING", "NISHITA", "HOSEK_WILKIE"):
        try:
            sky.sky_type = t
            break
        except Exception:
            continue
    el, az = math.radians(sun_elev_deg), math.radians(sun_azim_deg)
    for attr, val in (("sun_elevation", el), ("sun_rotation", math.radians(90) - az + math.pi),
                      ("altitude", 300.0), ("air_density", 1.0), ("aerosol_density", 1.6),
                      ("dust_density", 1.6), ("ozone_density", 1.0), ("sun_disc", False)):
        if hasattr(sky, attr):
            try:
                setattr(sky, attr, val)
            except Exception:
                pass
    bg = nodes.get("Background") or nodes.new("ShaderNodeBackground")
    bg.inputs["Strength"].default_value = 0.35
    links.new(sky.outputs[0], bg.inputs[0])
    out = nodes.get("World Output") or nodes.new("ShaderNodeOutputWorld")
    links.new(bg.outputs[0], out.inputs[0])
    # aerial perspective: a thin scattering atmosphere box (a world volume would block the sun)
    m, mn, ml = new_mat("Haze")
    for n in list(mn):
        if n.type == "BSDF_PRINCIPLED":
            mn.remove(n)
    vol = mn.new("ShaderNodeVolumePrincipled")
    vol.inputs["Density"].default_value = 0.00003
    vol.inputs["Color"].default_value = (0.80, 0.86, 0.97, 1)
    mout = next(n for n in mn if n.type == "OUTPUT_MATERIAL")
    ml.new(vol.outputs[0], mout.inputs["Volume"])
    bpy.ops.mesh.primitive_cube_add(size=1, location=(0, 0, 700))
    haze = bpy.context.active_object
    haze.name = "Atmosphere"
    haze.scale = (40000, 40000, 1500)
    haze.data.materials.append(m)
    haze.visible_shadow = False
    import mathutils
    sun_dir = mathutils.Vector((math.sin(az) * math.cos(el), math.cos(az) * math.cos(el), math.sin(el)))
    sun = bpy.data.lights.new("Sun", "SUN")
    sun.energy = 4.5
    sun.angle = math.radians(0.55)
    sun.color = (1.0, 0.95, 0.88)
    so = link(bpy.data.objects.new("Sun", sun))
    so.rotation_euler = sun_dir.to_track_quat("Z", "Y").to_euler()
    sc.render.engine = "CYCLES"
    sc.cycles.device = "CPU"
    sc.cycles.samples = 48
    sc.cycles.use_denoising = True
    sc.cycles.max_bounces = 4
    sc.cycles.diffuse_bounces = 2
    sc.cycles.glossy_bounces = 2
    sc.cycles.transparent_max_bounces = 4
    sc.render.resolution_x = 1920
    sc.render.resolution_y = 1080
    sc.render.image_settings.file_format = "PNG"
    sc.view_settings.view_transform = "AgX"
    try:
        sc.view_settings.look = "AgX - Medium High Contrast"
    except Exception:
        pass
    sc.view_settings.exposure = 0.0
    return sky


def add_camera(name, loc, target, lens=35):
    cam = bpy.data.cameras.new(name)
    cam.lens = lens
    cam.clip_start = 1.0
    cam.clip_end = 20000
    o = link(bpy.data.objects.new(name, cam))
    o.location = loc
    d = np.subtract(target, loc)
    yaw = math.atan2(d[1], d[0]) - math.pi / 2
    pitch = math.atan2(d[2], math.hypot(d[0], d[1]))
    o.rotation_euler = (math.pi / 2 + pitch, 0, yaw)
    return o


def map_camera(name, target, heading_deg, tilt_deg, range_m, lens=32):
    """Camera like a 3D map viewer: looks at target from `range_m` away, heading clockwise from north."""
    h, t = math.radians(heading_deg), math.radians(tilt_deg)
    fwd = (math.sin(h), math.cos(h))
    loc = (target[0] - fwd[0] * range_m * math.sin(t),
           target[1] - fwd[1] * range_m * math.sin(t),
           target[2] + range_m * math.cos(t))
    return add_camera(name, L(*loc), L(*target), lens)


def clear_view_camera(name, target, look_deg):
    """Ray-cast candidate positions in front of target; use the nearest one with a clear line of sight."""
    import mathutils
    bpy.context.view_layer.update()
    dg = bpy.context.evaluated_depsgraph_get()
    sc = bpy.context.scene
    tgt = mathutils.Vector(L(*target))
    for rng_m in (55, 70, 85, 100, 120):
        for dh in (0, -10, 10, -20, 20, -30, 30, -40, 40):
            for tilt in (80, 76, 72):
                h, t = math.radians(look_deg + dh), math.radians(tilt)
                loc = tgt - mathutils.Vector((math.sin(h) * rng_m * math.sin(t),
                                              math.cos(h) * rng_m * math.sin(t),
                                              -rng_m * math.cos(t)))
                direction = (tgt - loc).normalized()
                hit, pos, *_ = sc.ray_cast(dg, loc, direction, distance=rng_m + 5)
                if hit and (pos - tgt).length < 4.0:
                    # also make sure the camera itself is not inside a building
                    up_hit = sc.ray_cast(dg, loc, mathutils.Vector((0, 0, 1)), distance=200)[0]
                    if not up_hit:
                        print("clock camera", rng_m, dh, tilt)
                        return map_camera(name, target, look_deg + dh, tilt, rng_m, 42)
    return map_camera(name, target, look_deg, 60, 150, 40)


def render(cam, path, samples=None):
    sc = bpy.context.scene
    sc.camera = cam
    if samples:
        sc.cycles.samples = samples
    sc.render.filepath = path
    bpy.ops.render.render(write_still=True)
    print("rendered", path)


def main():
    reset_scene()
    img = bpy.data.images.load(os.path.join(DATA, "ortho.jpg"))
    img.colorspace_settings.name = "sRGB"
    build_terrain(img)
    build_surroundings()
    blds = load_buildings()
    print("buildings", len(blds))
    build_buildings(blds, img)
    build_bridges()
    print("trees", build_trees())
    st = build_station(blds)
    setup_world()
    walker_cam = None
    if st and os.path.exists(os.path.join(DATA, "man", "CesiumMan.glb")):
        fx, fy, fz, nx, ny, ztop = st
        # on Centralbahnplatz, facing the station entrance
        _, walker_cam = build_walker((fx + nx * 30, fy + ny * 30), math.degrees(math.atan2(-nx, -ny)))

    # Oblique "3D map" views: target point, heading (deg from north), tilt from vertical, range (m)
    cams = []
    for key, tgt, heading, tilt, rng_m, lens in (
        ("01_overview", (2611600, 1267350, 258), 160, 52, 2600, 30),
        ("02_muenster_rhine", (2611720, 1267380, 262), 190, 58, 700, 32),
        ("03_mittlere_bruecke", (2611330, 1267560, 252), 140, 55, 720, 32),
        ("07_kleinbasel", (2612150, 1267900, 256), 300, 50, 1100, 30),
    ):
        cams.append((key, map_camera("Cam_" + key, tgt, heading, tilt, rng_m, lens)))
    if st:
        fx, fy, fz, nx, ny, ztop = st
        look = math.degrees(math.atan2(-nx, -ny))
        cams.append(("04_basel_sbb", map_camera("Cam_SBB", (fx, fy, fz + 8), look - 10, 55, 320, 32)))
        cams.append(("05_sbb_clock", clear_view_camera("Cam_Clock", (fx + nx * 0.5, fy + ny * 0.5, fz + 14), look)))
        cams.append(("06_sbb_tracks", map_camera("Cam_Tracks", (fx - 60, fy - 170, fz), look + 35, 50, 1000, 30)))

    if walker_cam is not None:
        cams.append(("08_walker", walker_cam))
    sc = bpy.context.scene
    sc.camera = cams[0][1]
    walker = bpy.data.objects.get("Walker")
    sc.frame_set(int(walker["idle_frame"]) if walker else 1)
    bpy.ops.file.pack_all()   # self-contained .blend: aerial photos and logo travel with it
    bpy.ops.wm.save_as_mainfile(filepath=os.path.join(OUT, "basel_stadt.blend"), compress=True)
    only = os.environ.get("RENDER_ONLY")
    if os.environ.get("NO_RENDER"):
        return
    for key, cam in cams:
        if only and only not in key:
            continue
        if key == "08_walker" and walker:
            sc.frame_set(int(walker["idle_frame"]) + 10)    # mid-stride
        render(cam, os.path.join(OUT, f"{key}.png"))


if __name__ == "__main__":
    main()

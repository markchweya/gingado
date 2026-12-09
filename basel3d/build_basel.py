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


def facade_material():
    """Procedural facade: per-building plaster colour, window grid, shopfronts, plinth."""
    m, nodes, links = new_mat("Facade")
    b = bsdf_of(nodes)
    uv = nodes.new("ShaderNodeUVMap")
    uv.uv_map = "facade"
    sep = nodes.new("ShaderNodeSeparateXYZ")
    links.new(uv.outputs[0], sep.inputs[0])
    col = nodes.new("ShaderNodeVertexColor")
    col.layer_name = "bcol"

    def math(op, a, bval=None, clamp=False):
        n = nodes.new("ShaderNodeMath")
        n.operation = op
        n.use_clamp = clamp
        for i, v in enumerate((a, bval)):
            if v is None:
                continue
            if isinstance(v, (int, float)):
                n.inputs[i].default_value = v
            else:
                links.new(v, n.inputs[i])
        return n.outputs[0]

    u, v = sep.outputs[0], sep.outputs[1]
    # window grid: bay 3.1 m, storey 3.3 m
    fu = math("FRACT", math("DIVIDE", u, 3.1))
    fv = math("FRACT", math("DIVIDE", v, 3.3))
    in_u = math("MULTIPLY", math("GREATER_THAN", fu, 0.28), math("LESS_THAN", fu, 0.72))
    in_v = math("MULTIPLY", math("GREATER_THAN", fv, 0.30), math("LESS_THAN", fv, 0.86))
    wuv = nodes.new("ShaderNodeUVMap")
    wuv.uv_map = "wall"
    wsep = nodes.new("ShaderNodeSeparateXYZ")
    links.new(wuv.outputs[0], wsep.inputs[0])
    # storey index of this point; windows only on storeys fully inside the wall's height range
    storey = math("FLOOR", math("DIVIDE", v, 3.3))
    st_top = math("MULTIPLY", math("ADD", storey, 1.0), 3.3)
    st_bot = math("MULTIPLY", storey, 3.3)
    inside = math("MULTIPLY", math("LESS_THAN", st_top, math("ADD", wsep.outputs[0], 0.2)),
                  math("GREATER_THAN", st_bot, math("SUBTRACT", wsep.outputs[1], 0.2)))
    upper = math("MULTIPLY", math("GREATER_THAN", v, 3.6), inside)
    win = math("MULTIPLY", math("MULTIPLY", in_u, in_v), upper)
    # shopfronts on the ground floor
    gu = math("FRACT", math("DIVIDE", u, 6.2))
    shop = math("MULTIPLY",
                math("MULTIPLY", math("GREATER_THAN", gu, 0.08), math("LESS_THAN", gu, 0.92)),
                math("MULTIPLY", math("GREATER_THAN", v, 0.4), math("LESS_THAN", v, 3.0)))
    glass = math("MAXIMUM", win, shop)
    # window frame (lighter band just around glass)
    fr_u = math("MULTIPLY", math("GREATER_THAN", fu, 0.24), math("LESS_THAN", fu, 0.76))
    fr_v = math("MULTIPLY", math("GREATER_THAN", fv, 0.26), math("LESS_THAN", fv, 0.90))
    frame = math("SUBTRACT", math("MULTIPLY", math("MULTIPLY", fr_u, fr_v), upper), win, clamp=True)
    plinth = math("LESS_THAN", v, 0.6)

    noise = nodes.new("ShaderNodeTexNoise")
    noise.inputs["Scale"].default_value = 0.35
    noise.inputs["Detail"].default_value = 6
    links.new(uv.outputs[0], noise.inputs["Vector"])
    dirt = nodes.new("ShaderNodeMix")
    dirt.data_type = "RGBA"
    dirt.blend_type = "MULTIPLY"
    dirt.inputs[0].default_value = 0.35
    links.new(col.outputs[0], dirt.inputs[6])
    links.new(noise.outputs["Color"], dirt.inputs[7])
    # vertical grime towards the ground
    grime = math("MULTIPLY", math("SUBTRACT", 1.0, math("DIVIDE", v, 8.0), clamp=True), 0.25)
    wall = nodes.new("ShaderNodeMix")
    wall.data_type = "RGBA"
    wall.blend_type = "MULTIPLY"
    links.new(grime, wall.inputs[0])
    links.new(dirt.outputs[2], wall.inputs[6])
    wall.inputs[7].default_value = (0.55, 0.5, 0.45, 1)

    def mix(fac, a, bcol):
        n = nodes.new("ShaderNodeMix")
        n.data_type = "RGBA"
        links.new(fac, n.inputs[0])
        if isinstance(a, tuple):
            n.inputs[6].default_value = a
        else:
            links.new(a, n.inputs[6])
        if isinstance(bcol, tuple):
            n.inputs[7].default_value = bcol
        else:
            links.new(bcol, n.inputs[7])
        return n.outputs[2]

    c = mix(frame, wall.outputs[2], (0.78, 0.76, 0.72, 1))
    c = mix(plinth, c, (0.32, 0.30, 0.28, 1))
    c = mix(glass, c, (0.025, 0.035, 0.045, 1))
    links.new(c, b.inputs["Base Color"])
    rough = nodes.new("ShaderNodeMapRange")
    links.new(glass, rough.inputs[0])
    rough.inputs[3].default_value = 0.85
    rough.inputs[4].default_value = 0.06
    links.new(rough.outputs[0], b.inputs["Roughness"])
    spec = b.inputs.get("Specular IOR Level")
    if spec:
        links.new(math("ADD", math("MULTIPLY", glass, 0.5), 0.3), spec)
    bump = nodes.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = 0.6
    bump.inputs["Distance"].default_value = 0.15
    links.new(math("SUBTRACT", 1.0, math("MAXIMUM", glass, math("MULTIPLY", frame, 0.4))), bump.inputs["Height"])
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
    me.materials.append(ortho_material("Ground", img, rough=0.85))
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
    verts, fidx, fsize, mat, uv_o, uv_f, uv_w, cols = [], [], [], [], [], [], [], []
    n = 0
    for bi, (_id, attrs, faces) in enumerate(blds):
        zmin = min(p[2] for _, f in faces for p in f)
        rng = random.Random(_id)
        c = PALETTE[rng.randrange(len(PALETTE))]
        c = tuple(min(1, max(0, ch * 0.72 * rng.uniform(0.88, 1.08))) for ch in c) + (1.0,)
        uoff = rng.uniform(0, 3.1)
        cx = sum(p[0] for _, f in faces for p in f) / sum(len(f) for _, f in faces)
        cy = sum(p[1] for _, f in faces for p in f) / sum(len(f) for _, f in faces)
        if math.dist((cx, cy), SBB_ENTRANCE) < 90 and attrs.get("OBJEKTART") != "Hochhaus":
            c = (0.50, 0.37, 0.25, 1.0)   # Basel SBB: warm sandstone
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
            zs_sorted = sorted((p[2] for p in pts), reverse=True)
            wtop = zs_sorted[1] - zmin          # eave height: a gable's single peak gets no windows
            wbot = min(p[2] for p in pts) - zmin
            for p in pts:
                uv_w.append((wtop, wbot))
                verts.append(L(*p))
                uv_o.append(ortho_uv(p[0], p[1]))
                uv_f.append(((p[0] - p0[0]) * dx + (p[1] - p0[1]) * dy + uoff, p[2] - zmin))
                cols.append(c)
            fidx.extend(range(n, n + k))
            n += k
            fsize.append(k)
            mat.append(0 if kind == "R" else 1)
    me = build_mesh("Buildings", verts, fidx, fsize,
                    uvs={"ortho": uv_o, "facade": uv_f, "wall": uv_w}, mat_idx=mat, colors=cols)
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

    sc = bpy.context.scene
    sc.camera = cams[0][1]
    sc.frame_set(1)
    bpy.ops.file.pack_all()   # self-contained .blend: aerial photos and logo travel with it
    bpy.ops.wm.save_as_mainfile(filepath=os.path.join(OUT, "basel_stadt.blend"), compress=True)
    only = os.environ.get("RENDER_ONLY")
    if os.environ.get("NO_RENDER"):
        return
    for key, cam in cams:
        if only and only not in key:
            continue
        render(cam, os.path.join(OUT, f"{key}.png"))


if __name__ == "__main__":
    main()

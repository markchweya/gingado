"""Download and prepare the public open data for the Basel-Stadt Blender model.

    pip install numpy pillow rasterio cairosvg
    python fetch_data.py data/

Downloads (about 300 MB, roughly 3 GB unpacked during parsing):
  * swissBUILDINGS3D 3.0 LOD2 CityGML, tiles 1047-34 and 1047-43   (swisstopo, open data)
  * swissALTI3D 2 m terrain, 16 tiles                              (swisstopo, open data)
  * SWISSIMAGE aerial photo via WMTS, 0.5 m core and 5 m region    (swisstopo, open data)
  * OpenStreetMap trees, bridges, water and railways via Overpass  (ODbL)
  * SBB CFF FFS logo SVG from Wikimedia Commons                     (trademark of SBB AG)
  * CesiumMan rigged walking figure, Khronos glTF sample assets     (CC BY 4.0, Cesium)
"""
import concurrent.futures as cf
import io
import json
import os
import pickle
import sys
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
import zipfile

import numpy as np
from PIL import Image

OUT = sys.argv[1] if len(sys.argv) > 1 else "data"
os.makedirs(OUT, exist_ok=True)

X0, X1, Y0, Y1 = 2610300, 2613100, 1265950, 1268900     # LV95 extent of the detailed model
OVERPASS = "https://maps.mail.ru/osm/tools/overpass/api/interpreter"
UA = {"User-Agent": "basel3d-blender-model/1.0"}


def get(url, data=None, timeout=300):
    req = urllib.request.Request(url, data=data, headers=UA)
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read()


def path(*p):
    return os.path.join(OUT, *p)


# ------------------------------------------------------------------ terrain
def fetch_dem():
    import rasterio
    tiles = [(e, n) for e in range(2610, 2614) for n in range(1265, 1269)]

    def one(t):
        e, n = t
        f = path(f"alti_{e}_{n}.tif")
        if not os.path.exists(f):
            url = (f"https://data.geo.admin.ch/ch.swisstopo.swissalti3d/swissalti3d_2025_{e}-{n}/"
                   f"swissalti3d_2025_{e}-{n}_2_2056_5728.tif")
            open(f, "wb").write(get(url))
        return f

    with cf.ThreadPoolExecutor(8) as ex:
        files = list(ex.map(one, tiles))
    dem = np.full((int((Y1 - Y0) / 2), int((X1 - X0) / 2)), np.nan, np.float32)
    for f in files:
        with rasterio.open(f) as d:
            a, b = d.read(1), d.bounds
        ix, iy = int(round((b.left - X0) / 2)), int(round((Y1 - b.top) / 2))
        sx, sy, dx, dy = max(0, -ix), max(0, -iy), max(0, ix), max(0, iy)
        w = min(a.shape[1] - sx, dem.shape[1] - dx)
        h = min(a.shape[0] - sy, dem.shape[0] - dy)
        if w > 0 and h > 0:
            dem[dy:dy + h, dx:dx + w] = a[sy:sy + h, sx:sx + w]
    np.save(path("dem.npy"), dem)
    print("dem", dem.shape, float(np.nanmin(dem)), float(np.nanmax(dem)))


# ------------------------------------------------------------------ aerial imagery (WMTS, LV95 grid)
def wmts_mosaic(level, res, x0, x1, y0, y1, name, crop=True):
    span = res * 256
    c0, c1 = int((x0 - 2420000) // span), int((x1 - 2420000) // span)
    r0, r1 = int((1350000 - y1) // span), int((1350000 - y0) // span)
    big = Image.new("RGB", ((c1 - c0 + 1) * 256, (r1 - r0 + 1) * 256))

    def one(cr):
        c, r = cr
        url = f"https://wmts.geo.admin.ch/1.0.0/ch.swisstopo.swissimage/default/current/2056/{level}/{c}/{r}.jpeg"
        return c, r, Image.open(io.BytesIO(get(url, timeout=60))).convert("RGB")

    with cf.ThreadPoolExecutor(16) as ex:
        for c, r, im in ex.map(one, [(c, r) for c in range(c0, c1 + 1) for r in range(r0, r1 + 1)]):
            big.paste(im, ((c - c0) * 256, (r - r0) * 256))
    ox, oy = 2420000 + c0 * span, 1350000 - r0 * span
    if crop:
        left, top = int((x0 - ox) / res), int((oy - y1) / res)
        big = big.crop((left, top, left + int((x1 - x0) / res), top + int((y1 - y0) / res)))
    big.save(path(name), quality=93)
    print(name, big.size, "origin", ox, oy)
    return ox, oy, big.size


def fetch_imagery():
    wmts_mosaic(26, 0.5, X0, X1, Y0, Y1, "ortho.jpg")
    # 5 m regional image for the surroundings; build_basel.py expects this exact extent
    wmts_mosaic(21, 5.0, 2603700, 2619700, 1259400, 1275400, "wide.jpg", crop=False)


# ------------------------------------------------------------------ buildings (LOD2 CityGML)
B = "{http://www.opengis.net/citygml/building/2.0}"
G = "{http://www.opengis.net/gml}"
GEN = "{http://www.opengis.net/citygml/generics/2.0}"
KINDS = {B + "RoofSurface": "R", B + "WallSurface": "W", B + "GroundSurface": "G", B + "ClosureSurface": "C"}


def parse_citygml(fh):
    out = []
    for _, el in ET.iterparse(fh, events=("end",)):
        if el.tag != B + "Building":
            continue
        faces, attrs = [], {}
        for g in el.iter(GEN + "stringAttribute"):
            v = g.find(GEN + "value")
            if v is not None and g.get("name") == "OBJEKTART":
                attrs["OBJEKTART"] = v.text
        for surf in el.iter():
            k = KINDS.get(surf.tag)
            if not k:
                continue
            for ring in surf.iter(G + "exterior"):
                for pl in ring.iter(G + "posList"):
                    v = list(map(float, pl.text.split()))
                    pts = [(v[i], v[i + 1], v[i + 2]) for i in range(0, len(v), 3)]
                    if len(pts) > 1 and pts[0] == pts[-1]:
                        pts = pts[:-1]
                    if len(pts) >= 3:
                        faces.append((k, pts))
        if faces:
            xs = [p[0] for _, f in faces for p in f]
            ys = [p[1] for _, f in faces for p in f]
            cx, cy = (min(xs) + max(xs)) / 2, (min(ys) + max(ys)) / 2
            if X0 <= cx <= X1 and Y0 <= cy <= Y1:
                out.append((el.get(G + "id"), attrs, faces))
        el.clear()
    return out


def fetch_buildings():
    for tile in ("1047-34", "1047-43"):
        dst = path(f"bld_{tile}.pkl")
        if os.path.exists(dst):
            continue
        z = path(f"sb3d_{tile}.zip")
        if not os.path.exists(z):
            url = (f"https://data.geo.admin.ch/ch.swisstopo.swissbuildings3d_3_0/swissbuildings3d_3_0_2024_{tile}/"
                   f"swissbuildings3d_3_0_2024_{tile}_2056_5728.citygml.zip")
            open(z, "wb").write(get(url, timeout=900))
        with zipfile.ZipFile(z) as zf:
            name = next(n for n in zf.namelist() if n.endswith(".gml"))
            with zf.open(name) as fh:
                blds = parse_citygml(fh)
        pickle.dump(blds, open(dst, "wb"))
        print(tile, len(blds), "buildings")


# ------------------------------------------------------------------ OpenStreetMap
OSM_QUERY = """[out:json][timeout:120];
(
 way["natural"="water"](47.540,7.575,47.572,7.615);
 way["bridge"]["highway"](47.540,7.575,47.572,7.615);
 way["bridge"]["railway"](47.540,7.575,47.572,7.615);
 way["railway"~"rail|tram"](47.540,7.575,47.572,7.615);
 node["natural"="tree"](47.540,7.575,47.572,7.615);
 way["leisure"="park"](47.540,7.575,47.572,7.615);
);
out geom tags;"""


def fetch_osm():
    data = urllib.parse.urlencode({"data": OSM_QUERY}).encode()
    open(path("osm.json"), "wb").write(get(OVERPASS, data=data))
    print("osm", len(json.load(open(path("osm.json")))["elements"]), "elements")


ROADS_QUERY = """[out:json][timeout:180];
(
 way["highway"](47.540,7.575,47.572,7.615);
 way["railway"~"^(tram|rail|light_rail)$"](47.540,7.575,47.572,7.615);
);
out geom tags;"""


def fetch_roads():
    """Streets, footpaths, squares, tram and rail lines for the street-level surfaces."""
    data = urllib.parse.urlencode({"data": ROADS_QUERY}).encode()
    open(path("osm_roads.json"), "wb").write(get(OVERPASS, data=data))
    print("roads", len(json.load(open(path("osm_roads.json")))["elements"]), "ways")


# Poly Haven (CC0) photographed materials, 2k: asset id -> local name
TEXTURES = {"asphalt_02": "asphalt", "cobblestone_floor_08": "cobble", "concrete_pavement_02": "pavement",
            "plastered_wall_02": "plaster", "sandstone_cracks": "sandstone", "rocks_ground_05": "ballast"}
SKY = "kloofendal_48d_partly_cloudy_puresky"


def fetch_textures():
    os.makedirs(path("tex"), exist_ok=True)
    for aid, name in TEXTURES.items():
        files = json.loads(get(f"https://api.polyhaven.com/files/{aid}"))
        for key, suf in (("Diffuse", "diff"), ("nor_gl", "nor"), ("Rough", "rough")):
            if key in files and "2k" in files[key]:
                open(path("tex", f"{name}_{suf}.jpg"), "wb").write(get(files[key]["2k"]["jpg"]["url"]))
        print("texture", aid)
    hdri = json.loads(get(f"https://api.polyhaven.com/files/{SKY}"))["hdri"]["2k"]
    open(path("tex", "sky.exr"), "wb").write(get(hdri["exr"]["url"]))
    print("sky", SKY)


def fetch_logo():
    import cairosvg
    os.makedirs(path("logo"), exist_ok=True)
    svg = get("https://commons.wikimedia.org/wiki/Special:FilePath/SBB_CFF_FFS_logo.svg")
    open(path("logo", "SBB_CFF_FFS_logo.svg"), "wb").write(svg)
    cairosvg.svg2png(bytestring=svg, write_to=path("logo", "sbb.png"), output_width=3740)


def fetch_man():
    os.makedirs(path("man"), exist_ok=True)
    url = ("https://raw.githubusercontent.com/KhronosGroup/glTF-Sample-Assets/main/"
           "Models/CesiumMan/glTF-Binary/CesiumMan.glb")
    open(path("man", "CesiumMan.glb"), "wb").write(get(url))


if __name__ == "__main__":
    fetch_man()
    fetch_dem()
    fetch_imagery()
    fetch_osm()
    fetch_roads()
    fetch_textures()
    fetch_logo()
    fetch_buildings()

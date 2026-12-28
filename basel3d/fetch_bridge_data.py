"""Download what bridge_shot.py needs on top of fetch_data.py:  python fetch_bridge_data.py data

People and motion capture: Microsoft Rocketbox (MIT). Textures and sky: Poly Haven (CC0). Existing files are kept.
"""
import concurrent.futures as cf
import json
import os
import sys
import urllib.request

ROCKETBOX = "https://raw.githubusercontent.com/microsoft/Microsoft-Rocketbox/master/"
AVATARS = {          # folder: prefix of its texture files
    "Professions/Business_Male_02": "m008",
    "Adults/Female_Adult_05": "f005",
    "Adults/Female_Adult_07": "f007",
    "Adults/Female_Adult_09": "f009",
    "Adults/Female_Adult_14": "f017",
    "Adults/Female_Adult_15": "f018",
    "Adults/Male_Adult_02": "m003",
    "Adults/Male_Adult_03": "m004",
    "Adults/Male_Adult_07": "m013",
    "Adults/Male_Adult_12": "m007",
    "Adults/Male_Adult_13": "m010",
    "Adults/Male_Adult_20": "m027",
}
PARTS = ["body_color", "body_normal", "head_color", "head_normal", "opacity_color"]
NO_HAIR_CARDS = {"m007", "m010", "m027"}            # these have no opacity texture
CLIPS = ["m_walk_neutral", "m_walk_neutral_01", "m_walk_neutral_02", "m_walk_neutral_03", "m_walk_slow_01",
         "m_walk_fast_01", "m_walk_cool_02", "m_walk_stroll_01", "f_walk_neutral_01", "f_walk_neutral_02",
         "f_walk_neutral_03", "f_walk_slow_01", "f_walk_stroll_01", "f_walk_fast_01"]
TEXTURES = ["clay_roof_tiles_03", "grey_roof_tiles_02", "stone_brick_wall_001", "old_stone_wall"]
SKY = "hilly_terrain_01_puresky"


def get(url):
    req = urllib.request.Request(url, headers={"User-Agent": "blender-scene-builder"})
    return urllib.request.urlopen(req, timeout=180).read()


def save(url, path):
    if not os.path.exists(path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path + ".part", "wb") as f:
            f.write(get(url))
        os.replace(path + ".part", path)


def jobs(out):
    for a, prefix in AVATARS.items():
        name, root = a.split("/")[1], f"{ROCKETBOX}Assets/Avatars/{a}/"
        to = os.path.join(out, "rb", "av", name)
        yield f"{root}Export/{name}.fbx", os.path.join(to, f"{name}.fbx")
        for part in PARTS[:-1] if prefix in NO_HAIR_CARDS else PARTS:
            yield f"{root}Textures/{prefix}_{part}.tga", os.path.join(to, f"{prefix}_{part}.tga")
    for c in CLIPS:
        yield (f"{ROCKETBOX}Assets/Animations/all_animations_max_motextr_xy/{c}.max.fbx",
               os.path.join(out, "rb", "anim", f"{c}.max.fbx"))
    for t in TEXTURES:
        d = json.loads(get(f"https://api.polyhaven.com/files/{t}"))
        for key, short in (("Diffuse", "diff"), ("nor_gl", "nor"), ("Rough", "rough")):
            yield d[key]["2k"]["jpg"]["url"], os.path.join(out, "tex2", f"{t}_{short}.jpg")
    d = json.loads(get(f"https://api.polyhaven.com/files/{SKY}"))
    yield d["hdri"]["4k"]["hdr"]["url"], os.path.join(out, "tex2", "sky_morning.hdr")


if __name__ == "__main__":
    todo = list(jobs(sys.argv[1]))
    with cf.ThreadPoolExecutor(8) as ex:
        list(ex.map(lambda j: save(*j), todo))
    print(len(todo), "files ready")

# Basel-Stadt in Blender

A photo-textured 3D model of central Basel, built entirely from public open data and
rendered in Blender (Cycles) in the oblique look of a 3D map viewer.

![Overview](renders/01_overview.jpg)

| | |
|---|---|
| ![Basel SBB](renders/04_basel_sbb.jpg) | ![Station clock and SBB CFF FFS sign](renders/05_sbb_clock.jpg) |
| ![Münster and the Rhine](renders/02_muenster_rhine.jpg) | ![Mittlere Brücke](renders/03_mittlere_bruecke.jpg) |
| ![Kleinbasel](renders/07_kleinbasel.jpg) | ![Basel SBB track field](renders/06_sbb_tracks.jpg) |

## What is in the model

The detailed model covers 2.8 × 3.0 km (LV95 E 2610300–2613100, N 1265950–1268900). It takes in
Grossbasel's old town, the Münster, the Rhine and its bridges, Kleinbasel, Basel SBB and the
Badischer Bahnhof.

| Layer | Source | Detail |
|---|---|---|
| 9,524 buildings with real roof shapes | swisstopo swissBUILDINGS3D 3.0 (LOD2 CityGML) | roofs coloured from the aerial photo, procedural facades with windows, plinths and shopfronts |
| Terrain | swisstopo swissALTI3D, 2 m | 2 million vertices |
| Ground and roof colour | swisstopo SWISSIMAGE, 0.5 m | 5600 × 5900 texture |
| Surroundings to the horizon | SWISSIMAGE, 5 m | 18 × 17 km, including the German and French border areas |
| Rhine | water cells of the DTM | glossy water shader with flowing ripples |
| Bridges | OpenStreetMap | decks of all road and rail bridges |
| 3,170 street trees | OpenStreetMap `natural=tree` | instanced, randomly scaled and rotated |
| Basel SBB | OpenStreetMap entrances and LOD2 facade | backlit SBB CFF FFS sign above the entrance, Swiss railway-style wall clock on the central pavilion, double-sided platform clock on a mast in Centralbahnplatz |
| Light | Blender sky model (multiple scattering) and a sun lamp | late afternoon, sun from the south-west; thin haze box for aerial perspective |

The clocks show 16:37, matching the sun position.

## Rebuild it

```bash
pip install numpy pillow rasterio cairosvg
```

```bash
python fetch_data.py data
```

```bash
pip install bpy
```

```bash
python build_basel.py data out
```

Or with an installed Blender (Windows, macOS or Linux). Blender's bundled Python already has
numpy, which is all `build_basel.py` needs:

```bash
blender -b -P build_basel.py -- data out
```

`out/basel_stadt.blend` is self-contained: the textures are packed into it. Open it in Blender
and pick a camera (`Cam_01_overview`, `Cam_SBB`, `Cam_Clock`, …). Set `NO_RENDER=1` to write
only the `.blend`, or `RENDER_ONLY=sbb` to render a subset of the views.

## Attribution

* Buildings, terrain and aerial imagery: © swisstopo (Federal Office of Topography), open
  government data.
* Trees, bridges, station entrances: © OpenStreetMap contributors, ODbL.
* SBB CFF FFS logo: Wikimedia Commons; the logo is a trademark of SBB AG. It is used here only
  to depict the real station signage.

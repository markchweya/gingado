# Basel-Stadt in Blender

A photo-textured 3D model of central Basel, built entirely from public open data and
rendered in Blender (Cycles) in the oblique look of a 3D map viewer.

![Overview](renders/01_overview.jpg)

| | |
|---|---|
| ![Basel SBB](renders/04_basel_sbb.jpg) | ![Station clock and SBB CFF FFS sign](renders/05_sbb_clock.jpg) |
| ![Münster and the Rhine](renders/02_muenster_rhine.jpg) | ![Mittlere Brücke](renders/03_mittlere_bruecke.jpg) |
| ![Kleinbasel](renders/07_kleinbasel.jpg) | ![Basel SBB track field](renders/06_sbb_tracks.jpg) |
| ![Walking on Centralbahnplatz](renders/08_walker.jpg) | ![Rathaus on Marktplatz, at eye level](renders/09_marktplatz.jpg) |

## Walk through Basel with the arrow keys

The file contains a man you can walk through the city.

1. Open `basel_stadt.blend` in Blender 5.3 or newer (the file is saved by 5.3; older versions
   can't open it, but `build_basel.py` rebuilds it in any recent Blender). When Blender asks, choose **Allow Execution**, or
   open the Text Editor, select `walk_controller.py` and press **Run Script**.
2. In the 3D Viewport press **N**, open the **Basel** tab and click **Walk with arrow keys**.
3. Keys: **Up/Down** (or W/S) walk forward and back, **Left/Right** (or A/D) turn,
   **Shift** runs, **Esc** stops.

He starts on Centralbahnplatz in front of Basel SBB. He follows the terrain, climbs steps up
to 0.6 m, stops at walls, keeps out of the Rhine and can cross the bridges. The walk cycle
advances with the distance covered, so his feet don't slide. A third-person camera follows
him and moves in when a wall would block the view. The viewport switches to Material Preview
on start; switch it to Rendered for the full lighting.

## What is in the model

The detailed model covers 2.8 × 3.0 km (LV95 E 2610300–2613100, N 1265950–1268900). It takes in
Grossbasel's old town, the Münster, the Rhine and its bridges, Kleinbasel, Basel SBB and the
Badischer Bahnhof.

| Layer | Source | Detail |
|---|---|---|
| 9,524 buildings with real roof shapes | swisstopo swissBUILDINGS3D 3.0 (LOD2 CityGML) | roofs coloured from the aerial photo |
| Terrain | swisstopo swissALTI3D, 2 m | 2 million vertices |
| Ground and roof colour | swisstopo SWISSIMAGE, 0.5 m | 5600 × 5900 texture |
| Surroundings to the horizon | SWISSIMAGE, 5 m | 18 × 17 km, including the German and French border areas |
| Rhine | water cells of the DTM | glossy water shader with flowing ripples |
| Bridges | OpenStreetMap | decks of all road and rail bridges |
| Streets and squares | OpenStreetMap `highway`, `railway` | 5,600 ways laid on the terrain at their real widths: asphalt roads with lane and edge markings, raised pavements with granite kerbs, cobbled old-town lanes, paved squares, tram rails in the street and ballast with sleepers under the main-line tracks |
| Surface materials | Poly Haven photographed textures (CC0) | asphalt, cobblestones, concrete paving, plaster, sandstone and track ballast, each with colour, normal and roughness maps; the asphalt grain also runs under the aerial photo wherever no street covers the ground |
| 3,170 street trees | OpenStreetMap `natural=tree` | instanced, randomly scaled and rotated |
| Facades | procedural, per building, on photographed plaster and sandstone | three styles: arched windows with stone surrounds, keystones, quoins, string courses and arcaded ground floors; Basel town houses with green louvred shutters; modern buildings with plain wide windows. Each wall plane gets one window grid centred on it, so windows are never cut by roof slopes, corners or the triangles the wall is made of; each pane varies in tint, reflection and curtains |
| Walking man | CesiumMan rig (Khronos glTF sample assets) | re-dressed in jacket, jeans and shoes, with a modelled head and hair; arrow-key controller embedded in the file |
| Rathaus | LOD2 building on Marktplatz | painted in its red, with an eye-level camera from the square |
| Basel SBB | OpenStreetMap entrances and LOD2 facade | backlit SBB CFF FFS sign above the entrance, Swiss railway-style wall clock on the central pavilion, double-sided platform clock on a mast in Centralbahnplatz |
| Light | Blender sky model (multiple scattering), a sun lamp and a photographed cloudy sky (Poly Haven HDRI, CC0) | late afternoon, sun from the south-west; real clouds in the sky and in the windows; thin haze box for aerial perspective |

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
and pick a camera (`Cam_01_overview`, `Cam_SBB`, `Cam_Clock`, `Cam_Marktplatz`, …). Set `NO_RENDER=1` to write
only the `.blend`, or `RENDER_ONLY=sbb` to render a subset of the views.

## Workflow

`make_all.sh` runs every step in order, or only the steps you name:

```bash
pip install bpy numpy pillow rasterio cairosvg imageio-ffmpeg
```

```bash
./make_all.sh
```

| Step | Script | Result |
|---|---|---|
| `data` | `fetch_data.py` | open data and textures in `data/` |
| `model` | `build_basel.py` | `out/basel_stadt.blend` and the still renders (about 40 minutes on 4 cores) |
| `check` | `tools/test_walk.py` | confirms that walls and the Rhine stop the man |
| `film` | `film.py` | film frames and `basel_film.blend` in `out/film/` (about 3 hours on 4 cores, resumable) |
| `grade` | `grade_film.py` | `out/basel_film.mp4` |
| `bridge` | `fetch_bridge_data.py`, `bridge_shot.py` | the bridge scene in `out/bridge/` (needs the `film` step; several hours on 4 cores, resumable) |

For example, `./make_all.sh film grade` remakes only the film.

Other tools: `tools/test_people.py` checks the walk (cadence, speed, foot sliding).
`tools/render_view.py` renders a single camera (`--draft` for a quick look).
`tools/record_walk.py` and `tools/add_key_overlay.py` record the arrow-key controls with an
on-screen key display.

## Make the walkthrough film

`film.py` turns the model into a 30-second film: a flight over the Rhine, then the man walking
across Marktplatz, the Mittlere Brücke, Münsterplatz and Centralbahnplatz, then a pull-back over
the station. For the film it adds a low evening sun, distance haze, moving waves, motion blur, trees
with real leaves and a rebuilt Mittlere Brücke (stone arches, parapets, tram rails, lamps).
It also saves `basel_film.blend`, which plays on Blender's timeline. `grade_film.py` applies the
colour grade and encodes the MP4.

```bash
python film.py out/basel_stadt.blend out/film --samples 4
```

```bash
pip install imageio-ffmpeg && python grade_film.py out/film basel_film.mp4
```

Rendering takes a few hours on a 4-core CPU. Finished frames are kept, so it can be stopped and
restarted.

## The bridge scene

`bridge_shot.py` is the first scene finished to a higher standard: two shots on the Mittlere Brücke
in early morning light. It starts from `basel_film.blend` and

* replaces the stylised figure with a realistic man and thirteen passers-by (`people.py`), driven by
  motion capture: 112 steps a minute at 1.35 m/s, with the recorded root motion so feet do not slide
* takes the aerial photo off the roofs and the steep river bank: tile, slate, gravel, stone and ivy
* adds chimneys, a tram, overhead wires, granite coping and the Käppelijoch chapel
* lights it with a 12 degree sun, a matching sky photo and thin mist on the river only
* films it at 85 mm and 50 mm with shallow depth of field and slight handheld movement

The chapel and tram are modelled from general knowledge, not from measured drawings or photos.

## Attribution

* Buildings, terrain and aerial imagery: © swisstopo (Federal Office of Topography), open
  government data.
* Streets, trees, bridges, station entrances: © OpenStreetMap contributors, ODbL.
* Textures and sky: Poly Haven (polyhaven.com), CC0: asphalt_02, cobblestone_floor_08,
  concrete_pavement_02, plastered_wall_02, sandstone_cracks, rocks_ground_05 and
  kloofendal_48d_partly_cloudy_puresky.
* Walking figure: CesiumMan by Cesium, from the Khronos glTF Sample Assets, CC BY 4.0. Its
  original texture and logo are not used.
* People and motion capture in the bridge scene: Microsoft Rocketbox Avatar Library, MIT License,
  © 2020 Microsoft.
* Bridge scene textures and sky: Poly Haven, CC0: clay_roof_tiles_03, grey_roof_tiles_02,
  stone_brick_wall_001, old_stone_wall and hilly_terrain_01_puresky.
* SBB CFF FFS logo: Wikimedia Commons; the logo is a trademark of SBB AG. It is used here only
  to depict the real station signage.

# Japan Street — First-Person POV Walk (Blender)

A metre-scale, overcast late-afternoon Japanese neighbourhood street built in
Blender 4.2 (Cycles), with first-person walks along the south sidewalk: past a
convenience store, vending machine, shokudo, kissaten, pharmacy and bicycle
shop, across a side-street crossing.

## v2 photoreal refinement (15 s)

`output/japan_street_pov_v2.mp4` is a tightened 15-second (300-frame) recut
with the weakest v1 elements replaced layer by layer:

- **Pedestrians**: faceless CesiumMan rigs replaced by the three.js Mixamo
  characters **Xbot** (male surface scan) and **Michelle**, with authored
  wardrobe PBR assigned per bone-vertex-group (skin/shirt/trousers/shoes/hair).
  Michelle has no walk clip, so Xbot's walk is retargeted onto her rig with a
  rest-pose conjugation correction (`K = rest_d^-1 (Od^-1 Os) rest_s`);
  ground speeds are matched to the measured 1.46 m stride so feet don't skate.
  Choreography: a close head-on pass on the south sidewalk (~f211), a woman
  crossing the street ahead of the viewer (f190-300), and two north-sidewalk
  walkers passing each other.
- **Ground**: 2048 asphalt with aggregate, oil stains, repair patches and tar
  cracks plus roughness maps (polished wheel bands), patch-dark repair slabs,
  damp gutter strips, weeds in the curb joints, finer sidewalk with gum spots.
- **Buildings**: recessed upper windows (proud frames, sills) dressed with
  curtain/blinds/glass variants, drip-streak and wall-base grime decals,
  peeling stucco, moss-tinted kawara.
- **Props/vehicles**: lit vending header (のみもの), layered konbini interior
  (shelves + counter behind glass), real Japanese plates (品川580/300),
  bicycle baskets in woven texture + chain guards/racks/grips, bark-textured
  trunks, leaf-alpha canopy edges, flat-shaded leaf-mass crowns.
- **Light**: softer overcast (larger sun disc, cooler world) for the
  late-afternoon look; Filmic + Medium Contrast retained.

The original 28-second v1 video remains at `output/japan_street_pov.mp4`.

## Deliverables

| File | What |
|---|---|
| `output/japan_street_pov_v2.mp4` | v2 refinement render: 640×360, 20 fps, 300 frames (15 s), Cycles 16 samples adaptive (thr 0.13) + OIDN, motion blur |
| `output/japan_street_pov.mp4` | v1 walk: 640×360, 20 fps, 560 frames (28 s), Cycles 12 samples adaptive + OIDN denoise, motion blur |
| `output/japan_scene.blend` | Full scene, textures packed (30 MB, 1678 objects). Re-renderable at any resolution/samples |
| `output/stills/` | QA stills from the walk (frames 1/110/140/200/300/420/450/560) |
| `make_japan_textures.py` | Procedural Pillow/numpy textures (asphalt, stucco, kawara tiles, signage) |
| `build_japan.py` | Scene builder (ground, buildings/shops, poles+wires, trees, vehicles, bicycles, pedestrians, camera) |
| `render_japan_video.py` | Loads the blend, renders the PNG sequence (resumable), encodes MP4 (libx264 CRF 17) |

Collections follow the brief: `ENVIRONMENT`, `BUILDINGS`, `STREET_ASSETS`,
`VEHICLES`, `PEDESTRIANS`, `VEGETATION`, `LIGHTING`, `CAMERA`, `BACKGROUND`.

## Scene facts (researched before building)

- Sidewalks 2.95 m wide (MLIT standard: >2 m, >3.5 m for high-volume roads);
  carriageway 6.4 m, tactile guidance strips, zebra crossing, stop line + 止まれ paint.
- Utility poles 11.5 m, ~28–30 m spans, crossarms, transformer cans, 7.1–7.4 m
  street lights, sagging span wires and service drops to facades.
- Drink vending machines 1.83 m tall (1.027 × 0.731 × 1.830 m Fuji Electric size).
- Real Japanese signage text set in IPAexG (bundled with the `japanize-matplotlib`
  PyPI wheel): コンビニ / スーパー / 食堂 / パン屋 / 花屋 / 喫茶店 / くすり / 自転車 /
  青山荘 nameplates, 30 km/h and pedestrian-crossing road signs, 郵便 post box, 下水 manholes.
- Kawara (channel-tile) pitched roofs, tile-clad apartments, balconies with
  laundry, AC outdoor units, downspouts, antennas, one rooftop PV array.
- Four pedestrians from the CesiumMan rig (CC BY 4.0, see ATTRIBUTION.md),
  recoloured per-person by bone-zone polygon classification (skin/hair/shirt/
  trousers/shoes): one strolls ahead of the camera, one pair walks east,
  one passes head-on, one crosses on the north sidewalk.
- Kei van + sedan parked legally (left side), seven bicycles (rack outside the
  konbini, leaning on a pole, shop fronts).
- Lighting: gradient overcast sky (world shader), soft 0.7 rad sun disc,
  Filmic + Medium Contrast look, exposure +0.12, restrained emissive signage.

Camera: 22 mm (≈82° horizontal), eye 1.80 m on the sidewalk, stride bob
(0.72 m steps), lateral sway, head-roll, slow handheld drift, shutter 0.35
motion blur, and glances at the konbini, north facades and shokudo.

## Build / render

This sandbox has no system Blender; it uses the PyPI `bpy==4.2.0` wheel with
stub X11/GL libraries (see `../tools/make_stubs.py`):

```bash
# textures (needs: pip install pillow numpy japanize-matplotlib)
.venv/bin/python japan_street/make_japan_textures.py

# build scene + QA stills + save packed blend
LD_LIBRARY_PATH=$PWD/stublibs .venv/bin/python japan_street/build_japan.py \
    --frame 1,150,300,450,560 --samples 10 --res 640x360 --save

# full walk render (resumable) + MP4 encode
LD_LIBRARY_PATH=$PWD/stublibs .venv/bin/python japan_street/render_japan_video.py \
    --samples 12 --threshold 0.18
```

## Re-rendering at the brief's full specification

Open `output/japan_scene.blend` in Blender 4.x and set: 3840×2160, Cycles
samples 64–128 with adaptive threshold ~0.05 + OIDN, motion blur as saved.
The scene is true metre scale with packed textures, so it scales directly;
note the saved timeline is 20 fps / 28 s — for a 60–90 s piece, extend the
street eastward and lengthen the `CAM_KEYS` path in `build_japan.py`
(≈1.4 m/s walking speed), then rebuild.

# Village POV Tour — Blender 4.2 (bpy)

An 18-second first-person walk through an Indian village neighbourhood at
golden hour: down the dirt lane, past the hand-pump and neighbours' houses,
through the garden gate (mango tree, swing, hens, bicycle, clothesline),
up onto the veranda, through the plank door into a furnished village living
room. Built layer by layer at real-world scale in Blender 4.2 via the
`bpy` Python wheel. See **REALISM_CHECKLIST.md** for the layer-by-layer
real-life verification and honest limitations.

## Deliverables

| File | What |
|---|---|
| `output/village_pov_tour.mp4` | 18 s, 360 frames @ 20 fps, 640×360 (preview-quality render for this CPU-only sandbox) |
| `output/village_scene.blend` | Full scene, textures packed — open in Blender 4.2 and re-render at 1080p/64+ samples for final quality |
| `output/stills/` | Verification stills (`hires_gate.png`, `hires_interior.png` @ 960×540/s48, plus per-beat frames) |
| `output/frames/` | PNG sequence the MP4 was encoded from (git-ignored) |

## Rebuild / re-render

This sandbox has no Blender binary, no GPU, and apt is unreachable — Blender
4.2 comes from PyPI (`pip install bpy==4.2.0`) and a handful of missing
X11/GL system libraries are satisfied by generated stub `.so`s:

```bash
python3 -m venv .venv
.venv/bin/pip install bpy==4.2.0 imageio-ffmpeg pillow numpy
python3 tools/make_stubs.py          # ../tools — builds ./stublibs/*.so.1 stubs
export LD_LIBRARY_PATH=$PWD/stublibs # so `import bpy` works headless (Cycles CPU)

.venv/bin/python blender_village/make_textures.py                 # procedural PBR textures
.venv/bin/python blender_village/build_scene.py                   # build + save .blend
.venv/bin/python blender_village/build_scene.py --frame 201,341   # build + test stills
.venv/bin/python blender_village/render_video.py                  # render sequence + encode MP4
```

On a normal machine with Blender installed, just open
`output/village_scene.blend` (or run the scripts with Blender's Python) —
no stubs needed. Recommended final settings: Cycles, 1920×1080, 128 samples
+ OpenImageDenoise, or 64 samples for a good balance.

## Layout

- `build_scene.py` — the whole scene: terrain/lane, hero house + interior,
  garden (mango tree, fence/gate, swing, hand-pump, bicycle, clothesline,
  vegetable beds, hens), neighbourhood (flat-roof house, construction site,
  thatched hut, tile house), fields/tree-line horizon, golden-hour sun +
  gradient sky, and the baked handheld POV camera (eye 1.65 m, stride-synced
  bob/roll, animated gate + door, camera-invisible walking man for the POV shadow).
- `make_textures.py` — procedural tileable textures (plaster, Mangalore roof
  tiles, wood planks, brick, dirt/grass, thatch, concrete, cloth, canopy,
  leaf cards, wall calendar) as base-colour + bump pairs in `assets/textures/`.
- `render_video.py` — loads the `.blend`, renders the PNG sequence, encodes MP4.
- `assets/models/` — external Khronos glTF models (see ATTRIBUTION.md).
- `../tools/make_stubs.py` — generates the headless stub libraries (sandbox only).

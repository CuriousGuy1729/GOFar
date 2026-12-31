# Japan Street v3 — AI-textured photoreal rebuild (Blender 4.2 / Cycles)

A from-scratch rework of the Japan street scene: the street geometry is
rebuilt procedurally (researched dimensions as v1/v2), but surface detail now
comes from **AI-generated photographic textures** projected onto real 3D
geometry ("building skin" technique), plus subsurface-scattering skin and
projected fabric on the human models.

## Deliverables

| File | What |
|---|---|
| `output/japan_street_pov_v3.mp4` | 15 s POV walk: 1280×720, 20 fps, 300 frames, Cycles 12 spp adaptive (thr 0.15) + OIDN, motion blur |
| `output/stills/hero_4k_0150.png` / `hero_4k_0300.png` | True 3840×2160 stills (48 spp adaptive) |
| `output/japan_scene.blend` | Packed scene (gitignored, local deliverable) — `render_v3.py` sets resolution/samples itself; render the full 4K master on a workstation with `render_v3.py --res 3840x2160 --samples 128 --threshold 0.08` |
| `assets/textures_ai/` | AI-generated photographic textures (asphalt, sidewalk, stucco, kawara, canopy, shutter, facade elevation, vending front, konbini/cafe/bakery interiors) + derived bump maps |
| `build_japan_v3.py` | Scene builder |
| `make_v3_extra_textures.py` | PIL-generated denim/cotton/skin micro-textures, bump companions, bakery crop, vending crop |
| `render_v3.py` | Chunked animation renderer (resumable per chunk) |

## Technique notes

- **Building skin**: background masses carry segmented planes textured with a
  generated apartment-elevation photograph (windows, balconies, AC units baked
  into the image), keeping the generated facade proportions un-stretched.
  Foreground buildings keep real recessed-window geometry over AI stucco.
- **Ground**: AI asphalt/sidewalk color maps with derived bump + retained
  procedural roughness maps (wheel-polish bands, gum spots).
- **Humans**: Xbot gets SSS skin (subsurface weight 0.42, micro skin texture
  via object coordinates — stable under skinning) and woven cotton/denim
  clothing textures tint-compensated to each palette; Michelle keeps her
  textured outfit. Her walk is transferred from Xbot by **evaluated-matrix
  baking**: per frame, source posed bone matrices are converted into her
  armature space with `C = dst.matrix_local⁻¹ · src.matrix_local` and
  decomposed into loc/quat keys. QA of the first 720p render exposed two
  bugs that stills alone had hidden: (1) the NLA-strip walk used for the
  Xbot pedestrians never played (`repeat=0` clamps to 0.01 in Blender 4.2,
  collapsing the strip to ~0.2 frames with zero influence — both Xbots were
  frozen bind-pose statues sliding along their paths; the shipped v2 video
  has the same flaw, as does its strip code) — all four pedestrians now use
  direct actions with CYCLES modifiers; (2) formula retargets (copy /
  multiply / conjugation) all failed because Michelle's imported armature
  object carries a +90° X rotation that Xbot's lacks — the bake above
  absorbs that frame difference exactly. Verified numerically (world-space
  shoulder→elbow vectors match the source walk at every phase) and by
  front/side contact sheets.
- **Interiors**: konbini / kissaten / bakery / florist backdrops are AI
  interior photographs behind real glass planes; signage Japanese text remains
  our own crisp IPAexG rasterisations (AI text garbles).
- Lighting: softer overcast (1.35 rad sun disc), Filmic Medium Contrast.

## Sandbox limits (honest)

This sandbox has 2 CPU cores: a full 300-frame 4K video would take ~100 h.
Delivered instead: 720p video master (this machine's ceiling for 300 frames
in reasonable time), true-4K hero stills, and a 4K-configured blend for
workstation re-rendering. The Mint/Puttin-On-The-Ritz photoreal-human repos
were evaluated and rejected: their maps are KTX2/Basis-only, which Blender
4.2 cannot decode.

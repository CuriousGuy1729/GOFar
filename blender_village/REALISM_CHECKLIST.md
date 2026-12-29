# Realism checklist — layer-by-layer verification

How the scene was built and verified against real life. All dimensions are
real-world metres. Stills in `output/stills/` are the visual verification
(`hires_gate.png`, `hires_interior.png` rendered at 960×540 / 48 samples;
the MP4 is a faster 640×360 preview render — same scene, same camera).

## External models — honest sourcing note

You asked for web models instead of hand-built geometry. In this sandbox the
network only allows `github.com`, `pypi.org` and `registry.npmjs.org` —
Sketchfab, Poly Haven, Fab and Blender's own asset sites are unreachable, and
there is no GPU (2 CPU cores). What *was* reachable and used:

- **Lantern.glb** (CC0, Microsoft) and **Duck.glb** (Sony, SCEA license) from
  the Khronos glTF Sample Models on GitHub — real PBR models, credited in
  `assets/models/ATTRIBUTION.md`.
- Everything else is high-detail procedural modelling in Blender (measured
  dimensions, bevelled joins, recursive tree branching, ~2,400 grass tufts,
  170 scattered grass blades… plus procedural PBR textures with bump maps).

Replacing the procedural house/tree with scanned assets is a drop-in swap in
`build_scene.py` **if** you re-render in an environment with asset access —
the camera path, lighting and scale references below would stay valid.

## Layer 0 — Land, lane, light

| Element | Real-life reference | Verification |
|---|---|---|
| Terrain 76×76 m, gentle undulation, flattened at lane/plot | Village plots are levelled by use; fields roll gently | `ground_h()` mask; lane/yard stay flat so feet/shadow plant correctly |
| Dirt lane 3.0 m wide, feathered edges | Indian village lane (kachchi sadak) 2.5–3.5 m | Alpha-feathered strip, pebble scatter (`output/stills/final_0061.png`) |
| Sun elevation ≈17°, azimuth WSW, warm (1.0, 0.72, 0.44), 6.2 | Golden hour ~16:30–17:30, long shadows | Shadow of the walking man and gate/porch shadows stretch ENE across the lane |
| Sky gradient + sun glow, dusty horizon | Hazy late-afternoon horizon | Cheap gradient shader (Nishita atmosphere was replaced — it cost ~30% of render time on CPU) |
| Eye height 1.65 m, walk ≈21 m in 18 s (≈1.2 m/s), stride 0.72 m | Adult eye height; relaxed walking speed 1.2–1.4 m/s | Path length printed at build; bob/roll phase locked to distance travelled |

## Layer 1 — Hero house + interior

| Element | Real-life reference | Verification |
|---|---|---|
| Footprint 6.0×4.6 m, walls 3.05 m on 0.5 m plinth, 0.24 m walls | Single-storey village house, mud-brick/plaster, stone plinth | `hires_gate.png`: plinth, proportions vs 2.08 m door |
| Door 0.98×2.08 m, vertical planks + ledges + ring latch | Standard single door ≈0.9×2.0 m | Vertical plank grain (rotated texture), iron ring handle |
| Windows 0.92×1.08 m, sill ≈1.5 m abs., wooden shutters, one ajar w/ bars | Shuttered + barred village windows | North window ajar gap visible in `hires_gate.png` |
| Mangalore tile roof, 34° pitch, 0.62 m eaves, ridge tiles | Interlocking terracotta tiles, exposure ≈0.35 m/course | Texture repeat = 12 tiles × 0.30 m across, 6 courses × 0.38 m down-slope; bump from channel profile |
| Veranda: 1.75 m deep, 2 posts, shed tile roof, 2 stone steps | Front veranda (baithak/porch) | Floor top 0.60 m; camera rises exactly 0.60 m stepping up (t 14.2–15.2 s) |
| Interior: charpoy cot, mat rug, table + steel plates, shelf jars, calendar, shrine shelf + diya, grain sacks, trunk, hanging bulb | Furnished living room (baithak) | `hires_interior.png` — calendar/shrine/table/cot all readable; bulb 38 W warm point light (`use_custom_distance` 9 m) |
| Inner doorway to dark store room | Typical 2-room plan | Sack/trunk silhouettes in unlit inner room |

## Layer 2 — Garden

| Element | Real-life reference | Verification |
|---|---|---|
| Mango tree: trunk 3.4 m, canopy Ø≈5.5 m, recursive branching, bark bump, leaf-cluster cards | Mature mango/neem in courtyard | Trunk flare, limb taper (0.30→0.03 m), ~48 canopy blobs + 170 alpha cards; swing hangs at 3.05 m on a real limb point |
| Rope swing, gentle sway | Child's swing from branch | Plank seat, ropes are cylinders from limb attach point |
| Pole fence 1.1 m + picket gate (animated) | Bamboo/wood fencing | Gate opens 100° inward at t 10.0–11.6 s as camera passes |
| Hand-pump (cast-iron, green), bucket, wet puddle, **Duck.glb** (real model) | India Mark II hand-pump at lane edge | Spout/handle proportions; duck scaled to 0.30 m |
| Bicycle leaning on veranda (roadster: 28″ wheels Ø0.67 m, spokes, carrier) | Hero/Roadster-style village bicycle | Built from measured wheelbase (1.08 m); leans 13° on wall |
| Clothesline with sari + garment, clay pots (matka profiles), firewood stack, tulsi pedestal, vegetable ridges + marigolds, banana clump, papaya | Everyday courtyard objects | Lathe profiles from real matka shapes; sari = cloth_sari texture with sine-wave drape |
| Lantern (**Lantern.glb**, CC0 real model) lit on veranda | Hurricane lantern at dusk | 0.46 m tall, hangs from porch beam, warm glow light, slight sway |

## Layer 3 — Neighbourhood

| Element | Real-life reference | Verification |
|---|---|---|
| N1: flat-roof concrete house, parapet, black water tank | RCC flat-roof village house with Sintex-style tank | `final_0061.png` (t≈3 s glance across lane) |
| N2: brick house under construction — exposed brick, plate beams, bamboo scaffold, brick pile, sand heap | Common sight; construction pauses at lintel level | Scaffold poles/rails at 1.1 m + 2.2 m rail heights |
| N3: thatched hut, mud walls 2.3 m, 42° thatch | Older mud+thatch house | Steeper pitch than tile roof, ridge beam |
| N4: cream plaster tile-roof house; N5: flat-roof house south | Mixed village stock | Same builder, varied materials/roofs |
| Fields (green + wheat planes), tree-line horizon, electricity poles + sagging wires | Agricultural surroundings, rural electrification | Wire sag ≈0.3 m between poles; tree line at y≈33 m meets hazy horizon |

## Layer 4 — Life & motion

| Element | Real-life reference | Verification |
|---|---|---|
| Walking man's **shadow** (camera-invisible body, swing-synced legs/arms) | POV phone video — you see your shadow, not yourself | Shadow stretches ahead-right in lane frames (`final_0121.png`); falls on door at t≈15 s (`hires` door frame) |
| Gate + door animation timed to camera arrival | Passing through | Gate 100° open as camera crosses (t≈11.3 s); door 110° inward before camera reaches threshold (t≈16.2 s), no clipping (checked panel arc vs path) |
| Hens pecking (2, head-bob animation), 3 birds crossing sky (flapping), swing sway, lantern sway | Courtyard life | Baked per-frame keyframes, all deterministic (seed 1729) |
| Handheld camera: stride bob 2.8 cm, sway, roll ±0.85°, micro-wander | Phone POV walking video | Bob frequency = stride rate (distance/0.72 m); amplitude fades as pace slows indoors |

## Layer 5 — Camera beats (18 s)

1. **0–8 s** Lane walk north, glances: N1 across lane → hand-pump (t≈5 s) → ahead.
2. **8–12 s** Turn right, gate swings open, enter yard.
3. **12–14.5 s** Glance up into mango canopy/swing, hens in shade.
4. **14.5–16.5 s** Up veranda steps (eye +0.60 m), door opens inward, enter.
5. **16.5–18 s** Interior pan: rug → table → shrine/diya → calendar → dark inner room.

## Known limitations (honest)

- **Render quality:** the MP4 is 640×360/20 fps/≤10 adaptive samples +
  OpenImageDenoise — a deliberate trade for a 2-core CPU sandbox (~9 s/frame).
  Judge detail from the 960×540/48-sample stills; re-render the packed
  `.blend` at 1080p/64+ samples anywhere for final quality.
- **Textures are procedural** (FFT fractal noise + hand-drawn tile/plank/brick
  patterns with bump), not photographs — convincing at video distance, soft up close.
- **Foliage** is jittered canopy blobs + alpha leaf cards, not per-leaf geometry;
  far trees are simplified clusters.
- **Animals** (hens) are stylised low-poly; the duck and lantern are real glTF models.
- **No audio** (no ambient village sound was generated).
- **CesiumMan.glb** is included in `assets/models/` but unused — the POV man is
  represented by his (shadow-casting) body and camera motion only.
- A few background buildings (N5, far houses) have no interiors.

*Seed 1729 throughout — rebuilds are deterministic.*

# Realism checklist — Japan street POV

Verified against the brief, layer by layer, from rendered stills at frames
1 / 110 / 140 / 200 / 300 / 420 / 450 / 560.

## Layout & scale ✓
- Full 360° street: 6.4 m carriageway, 2.95 m sidewalks both sides, curbs,
  tactile guidance strips, buildings on both sides with facade depth
  (recessed shop glass, reveal frames, balconies, AC units, downspouts).
- Side street crossing at x = 10–17 m with zebra crossing, stop line,
  止まれ road paint, crossing signs, convex mirror, corner post box/bins.
- Background rows ±20 m, end-of-street blocks with a road gap continuing
  east, cross-street vista buildings north/south — no void in any direction.
- Cross-check stills looking in all directions: no missing faces, no
  floating geometry found after fixes (PV panel re-seated flush on its slope).

## Street furniture & vehicles ✓
- Utility poles 11.5 m at ~28 m spans with crossarms, transformers, street
  lights, guy wires, sagging span wires and service drops; speed-30 sign,
  pedestrian-crossing sign, manholes (下水), drainage grates, posters on poles.
- Two drink vending machines at the standard 1.83 m height with lit fronts
  (のみもの / あたたかい / つめたい legends), red 郵便 post box.
- Kei van and sedan parked on the left; seven bicycles with corrected wheel
  orientation (torus axis), baskets, racks outside the konbini.
- Media: no actual 3D models from shops were used (licence/time constraints of
  the sandbox); everything is procedural geometry — see limitations.

## People & life ✓
- 4 pedestrians (CesiumMan rig, recoloured): eastbound pair ahead (one just
  leaving the vending machine), one westbound head-on pass at the konbini
  (~f137), one on the north sidewalk passing mid-walk (~f340).
- Walk cycles time-scaled to match ground speed per pedestrian (0.64–1.07 m/s)
  to minimise foot skating; directions verified by toe-vector probe.

## Signs & text ✓
All Japanese text is real, font-set Japanese (IPAexG): コンビニ 24時間営業中,
スーパー, 食堂 (noren curtain too), パン屋, 花屋, 喫茶店, くすり, 自転車 blade
signs, 青山荘 nameplates, セール/お願い posters, 鮮魚・野菜 poster, 止まれ,
30 regulatory sign. No pseudo-kanji.

## Light & camera ✓
- Slightly overcast late afternoon: gradient world sky, soft sun (0.7 rad),
  Filmic + Medium Contrast, gentle saturation — no bloom blow-out, shop/vending
  emissives restrained.
- Eye 1.80 m (≈1.68 m above sidewalk), 22 mm lens, stride bob/sway/roll,
  glances at konbini (f110), north facades (f300), shokudo (f400), natural
  ease through the crossing; motion blur shutter 0.35.
- Trees sway gently (keyframed canopy roots).

## Honest limitations ✗ (by design/resolution of this build)
- Render is a 640×360 / 12-sample Cycles preview (28 s). The brief's 4K
  target is delivered as the packed `.blend` (true metre scale, re-renderable
  at 3840×2160 on a GPU workstation); 2 CPU cores here cannot finish 4K.
- Cafés/shops are facade-deep, not walk-in interiors (konbini has a real
  3.7 m cavity with textured shelving; others use a lit backdrop plane).
- Pedestrians share one low-poly rig: no facial features, fingers or hair
  geometry; clothing is flat-colour zones. Fine at street distance, soft up close.
- Foliage is displaced blobs with a leaf-cluster texture, not leaf cards/clumps.
- Textures are procedural (no photographic PBR maps): asphalt/tile/kawara
  read well at distance but repeat on long walls.
- Vehicles are stylised procedural kei shapes (no licensed car models found
  in-sandbox); interiors are dark glass only.
- No moving traffic or cyclists (parked vehicles/bicycles only); no rain.

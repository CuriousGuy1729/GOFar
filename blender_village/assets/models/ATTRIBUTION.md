# External 3D models — attribution

Two real PBR glTF models from the **Khronos glTF Sample Models** library
(https://github.com/KhronosGroup/glTF-Sample-Models), fetched via git in this
sandbox (the only reachable model source: Sketchfab/PolyHaven/Fab are not
reachable from this environment — see REALISM_CHECKLIST.md):

- **Lantern.glb** — "Lantern" by Microsoft. **CC0 1.0** (public domain).
  Used as the lit veranda lantern (scaled to 0.46 m, hung from the porch beam).
- **Duck.glb** — "Duck" © 2006 Sony Computer Entertainment Inc.
  Licensed under the **SCEA Shared Source License, Version 1.0**.
  Used at natural size (~0.30 m tall) by the hand-pump puddle.
  License text: https://web.archive.org/web/20160320123355/http://research.scea.com/scea_shared_source_license.html
- **CesiumMan.glb** — present in this folder for reference/future use
  (not used in the current cut; the walking man is an unseen shadow-caster).

Everything else (house, tree, neighbours, props, all textures) is modelled
procedurally in Blender/Python for this project — see `../../build_scene.py`
and `../../make_textures.py`.

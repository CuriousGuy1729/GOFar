#!/usr/bin/env python3
"""
Hybrid-realism Indian village POV tour — Blender 4.2 (bpy) scene builder.

Builds, layer by layer (all real-world metres, Z-up, lane along +Y):
  L0  Terrain + lane + yard path, golden-hour Nishita sky + sun
  L1  Hero house (plastered mud-brick, terracotta Mangalore-tile roof,
      veranda, plank door) + furnished interior room
  L2  Garden: pole fence + gate, mango tree with leaf-cluster foliage,
      swing, vegetable beds, clothesline, hand-pump, clay pots, bicycle
  L3  Neighbourhood: flat-roof concrete house, house under construction,
      thatched hut, second tile house, fields + tree line horizon
  L4  Life & motion: hens, sky birds, swaying swing, gate + door animation,
      shadow-caster walking man matched to the POV camera
  L5  Camera: 18 s handheld POV walk (lane -> gate -> yard -> veranda ->
      interior pan), eye height 1.65 m, stride-synced head bob/roll

External models (real PBR glTF from the Khronos sample library on GitHub):
  assets/models/Lantern.glb  -> lit lantern hanging on the veranda
  assets/models/Duck.glb     -> duck by the hand-pump puddle
(CesiumMan.glb is kept in assets/ but unused in v1 — see REALISM_CHECKLIST.)

Usage:
  python build_scene.py                      # build + save .blend (packed)
  python build_scene.py --frame 200          # build + render one still
  python build_scene.py --frame 200 --samples 64 --res 960x540
Rendered stills land in output/stills/.
"""
import argparse
import math
import os
import random
import sys
import bpy  # noqa: E402  (must precede mathutils)
from mathutils import Vector, Euler, Quaternion, Matrix  # noqa: E402

SEEED = 1729
random.seed(SEEED)

ROOT = os.path.dirname(os.path.abspath(__file__))
TEXDIR = os.path.join(ROOT, "assets", "textures")
MODELDIR = os.path.join(ROOT, "assets", "models")
OUTDIR = os.path.join(ROOT, "output")
FPS = 20
FRAMES = 360                      # 18.0 s @ 20 fps (render-time choice; see render_video.py)
rng = random.Random(SEEED)

# ----------------------------------------------------------------- utilities

def log(*a):
    print("[build]", *a, flush=True)


def v3(p):
    return Vector(p)


def smoothstep(a, b, x):
    t = min(1.0, max(0.0, (x - a) / (b - a))) if b > a else 0.0
    return t * t * (3 - 2 * t)


def lerp(a, b, t):
    return a + (b - a) * t


def rect_dist(x, y, x0, x1, y0, y1):
    dx = max(x0 - x, 0.0, x - x1)
    dy = max(y0 - y, 0.0, y - y1)
    return math.hypot(dx, dy)


def catmull(keys, t):
    """keys: [(time, Vector)] -> interpolated Vector (Catmull-Rom, clamped ends)."""
    if t <= keys[0][0]:
        return keys[0][1].copy()
    if t >= keys[-1][0]:
        return keys[-1][1].copy()
    i = 0
    while keys[i + 1][0] < t:
        i += 1
    p1, p2 = keys[i][1], keys[i + 1][1]
    p0 = keys[i - 1][1] if i > 0 else p1 + (p1 - p2)
    p3 = keys[i + 2][1] if i + 2 < len(keys) else p2 + (p2 - p1)
    u = (t - keys[i][0]) / (keys[i + 1][0] - keys[i][0])
    u2, u3 = u * u, u * u * u
    return 0.5 * ((2 * p1) + (-p0 + p2) * u + (2 * p0 - 5 * p1 + 4 * p2 - p3) * u2 +
                  (-p0 + 3 * p1 - 3 * p2 + p3) * u3)


def eased_keys(keys, t):
    """Smoothstep-eased lerp between (time, Vector) keys (for gaze targets)."""
    if t <= keys[0][0]:
        return keys[0][1].copy()
    if t >= keys[-1][0]:
        return keys[-1][1].copy()
    i = 0
    while keys[i + 1][0] < t:
        i += 1
    u = smoothstep(keys[i][0], keys[i + 1][0], t)
    return keys[i][1].lerp(keys[i + 1][1], u)


# ----------------------------------------------------------------- materials

_img_cache = {}
_mat_cache = {}


def load_img(name, srgb=True):
    key = (name, srgb)
    if key in _img_cache:
        return _img_cache[key]
    path = os.path.join(TEXDIR, name)
    img = bpy.data.images.load(path)
    img.colorspace_settings.name = 'sRGB' if srgb else 'Non-Color'
    _img_cache[key] = img
    return img


def make_mat(name, color=(0.8, 0.8, 0.8), rough=0.9, metal=0.0, tex=None,
             bump=None, repeat_m=3.0, scale_vec=None, uv_mode=False,
             uv_mirror=False, alpha_tex=False, bump_strength=0.35,
             emission=None, emission_strength=0.0, tint=None, rot_z=0.0, loc_off=(0,0,0)):
    if name in _mat_cache:
        return _mat_cache[name]
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    bsdf = nt.nodes["Principled BSDF"]
    bsdf.inputs["Roughness"].default_value = rough
    bsdf.inputs["Metallic"].default_value = metal
    bsdf.inputs["Base Color"].default_value = (*color, 1.0)
    tc = nt.nodes.new("ShaderNodeTexCoord")
    mapping = nt.nodes.new("ShaderNodeMapping")
    sv = scale_vec if scale_vec else (1.0 / repeat_m,) * 3
    mapping.inputs["Scale"].default_value = sv
    if rot_z:
        mapping.inputs["Rotation"].default_value = (0, 0, rot_z)
    if loc_off != (0, 0, 0):
        mapping.inputs["Location"].default_value = loc_off
    nt.links.new(tc.outputs["UV" if uv_mode else "Object"], mapping.inputs["Vector"])
    out_node = bsdf
    if tex:
        it = nt.nodes.new("ShaderNodeTexImage")
        it.image = load_img(tex, srgb=True)
        if not uv_mode:
            it.projection = 'BOX'
            it.projection_blend = 0.12
        if uv_mirror:
            it.extension = 'MIRROR'
        nt.links.new(mapping.outputs["Vector"], it.inputs["Vector"])
        src = it.outputs["Color"]
        if tint:
            mix = nt.nodes.new("ShaderNodeMixRGB")
            mix.blend_type = 'MULTIPLY'
            mix.inputs[0].default_value = 1.0
            mix.inputs[2].default_value = (*tint, 1.0)
            nt.links.new(src, mix.inputs[1])
            src = mix.outputs["Color"]
        nt.links.new(src, bsdf.inputs["Base Color"])
        if alpha_tex:
            nt.links.new(it.outputs["Alpha"], bsdf.inputs["Alpha"])
    if bump:
        bt = nt.nodes.new("ShaderNodeTexImage")
        bt.image = load_img(bump, srgb=False)
        if not uv_mode:
            bt.projection = 'BOX'
            bt.projection_blend = 0.12
        nt.links.new(mapping.outputs["Vector"], bt.inputs["Vector"])
        bmp = nt.nodes.new("ShaderNodeBump")
        bmp.inputs["Strength"].default_value = bump_strength
        bmp.inputs["Distance"].default_value = 0.04
        nt.links.new(bt.outputs["Color"], bmp.inputs["Height"])
        nt.links.new(bmp.outputs["Normal"], bsdf.inputs["Normal"])
    if emission is not None:
        bsdf.inputs["Emission Color"].default_value = (*emission, 1.0)
        bsdf.inputs["Emission Strength"].default_value = emission_strength
    _mat_cache[name] = mat
    return mat


def M(name, **kw):
    return make_mat(name, **kw)


# material library (created lazily via M())
def mats():
    if _mat_cache.get("_ready"):
        return _mat_cache
    # UV convention: all mesh UVs are in METRES; mapping scale = 1/repeat_m converts to tiles.
    M("plaster", color=(0.90, 0.84, 0.72), rough=0.96, tex="plaster.png",
      bump="plaster_bump.png", repeat_m=2.2, bump_strength=0.22, uv_mode=True)
    M("plaster_cream", color=(0.95, 0.91, 0.80), rough=0.96, tex="plaster.png",
      bump="plaster_bump.png", repeat_m=2.2, tint=(0.98, 0.96, 0.88), bump_strength=0.22, uv_mode=True)
    M("plaster_blue", color=(0.80, 0.86, 0.92), rough=0.96, tex="plaster.png",
      bump="plaster_bump.png", repeat_m=2.2, tint=(0.72, 0.82, 0.98), bump_strength=0.22, uv_mode=True)
    M("mud_wall", color=(0.82, 0.68, 0.50), rough=1.0, tex="plaster.png",
      bump="plaster_bump.png", repeat_m=2.6, tint=(0.80, 0.66, 0.48), bump_strength=0.5, uv_mode=True)
    M("brick", color=(0.85, 0.8, 0.75), rough=0.95, tex="brick.png",
      bump="brick_bump.png", repeat_m=1.6, bump_strength=0.45, uv_mode=True)
    M("stone_plinth", color=(0.55, 0.5, 0.45), rough=1.0, tex="concrete.png",
      bump="concrete_bump.png", repeat_m=2.4, tint=(0.58, 0.54, 0.48), bump_strength=0.5, uv_mode=True)
    M("concrete", color=(0.82, 0.81, 0.78), rough=0.92, tex="concrete.png",
      bump="concrete_bump.png", repeat_m=3.4, bump_strength=0.2, uv_mode=True)
    M("wood", color=(0.52, 0.38, 0.25), rough=0.85, tex="wood.png",
      bump="wood_bump.png", repeat_m=2.0, bump_strength=0.35, uv_mode=True)
    M("wood_dark", color=(0.38, 0.26, 0.16), rough=0.9, tex="wood.png",
      bump="wood_bump.png", repeat_m=2.0, tint=(0.6, 0.48, 0.36), bump_strength=0.4, uv_mode=True)
    M("wood_pole", color=(0.34, 0.26, 0.18), rough=0.95,
      bump="wood_bump.png", repeat_m=0.7, bump_strength=0.55, uv_mode=True)
    M("wood_door", color=(0.72, 0.60, 0.42), rough=0.85, tex="wood.png",
      bump="wood_bump.png", repeat_m=1.15, bump_strength=0.45, rot_z=1.5708, uv_mode=True)
    M("bark", color=(0.42, 0.32, 0.22), rough=1.0, tex="wood.png",
      bump="wood_bump.png", repeat_m=0.9, tint=(0.55, 0.45, 0.34), bump_strength=0.8, rot_z=1.5708, uv_mode=True)
    M("terracotta", color=(0.88, 0.82, 0.76), rough=0.92, tex="terracotta.png",
      bump="terracotta_bump.png", uv_mode=True, bump_strength=0.6, scale_vec=(1/3.6, 1/2.28, 1.0), tint=(0.80, 0.76, 0.72))
    M("terracotta_box", color=(0.88, 0.82, 0.76), rough=0.92, tex="terracotta.png",
      bump="terracotta_bump.png", repeat_m=1.2, bump_strength=0.55, uv_mode=True, tint=(0.80, 0.76, 0.72))
    M("thatch", color=(0.8, 0.72, 0.5), rough=1.0, tex="thatch.png",
      bump="thatch_bump.png", repeat_m=1.4, bump_strength=0.7, uv_mode=True)
    M("ground", color=(0.95, 0.93, 0.9), rough=1.0, tex="ground.png",
      bump="ground_bump.png", repeat_m=19.0, uv_mode=True, uv_mirror=True, bump_strength=0.5)
    M("crop_green", color=(0.9, 0.95, 0.85), rough=1.0, tex="ground.png",
      bump="ground_bump.png", repeat_m=14.0, uv_mode=True, tint=(0.55, 0.85, 0.45), bump_strength=0.4)
    M("crop_wheat", color=(0.95, 0.92, 0.8), rough=1.0, tex="ground.png",
      bump="ground_bump.png", repeat_m=14.0, uv_mode=True, tint=(1.25, 1.15, 0.62), bump_strength=0.4)
    M("soil_dark", color=(0.42, 0.32, 0.22), rough=1.0, tex="ground.png",
      bump="ground_bump.png", repeat_m=1.2, tint=(0.5, 0.4, 0.3), bump_strength=0.5, uv_mode=True)
    M("cloth_red", color=(0.9, 0.88, 0.85), rough=0.95, tex="cloth.png", repeat_m=0.9, uv_mode=True)
    M("cloth_sari", color=(0.95, 0.95, 0.95), rough=0.9, tex="cloth_sari.png", uv_mode=True,
      scale_vec=(1.25, 0.69, 1.0))
    M("cloth_white", color=(0.82, 0.84, 0.86), rough=0.95)
    M("canopy", color=(0.95, 0.98, 0.92), rough=0.95, tex="canopy.png",
      bump="canopy_bump.png", repeat_m=0.62, tint=(0.45, 0.62, 0.38), bump_strength=1.1, uv_mode=True)
    M("canopy_fine", color=(0.95, 0.98, 0.92), rough=0.95, tex="canopy.png",
      bump="canopy_bump.png", repeat_m=0.38, tint=(0.40, 0.55, 0.34), bump_strength=1.1, uv_mode=True)
    M("leaf_card", color=(1, 1, 1), rough=0.95, tex="leaf_card.png", alpha_tex=True, uv_mode=True, repeat_m=3.0)
    M("clay_pot", color=(0.62, 0.38, 0.24), rough=0.95, tex="plaster.png",
      bump="plaster_bump.png", repeat_m=0.8, tint=(0.75, 0.5, 0.34), bump_strength=0.35, uv_mode=True)
    M("steel", color=(0.62, 0.63, 0.65), rough=0.32, metal=0.9)
    M("iron_dark", color=(0.10, 0.10, 0.11), rough=0.55, metal=0.7)
    M("pump_green", color=(0.07, 0.20, 0.12), rough=0.45, metal=0.55)
    M("bike_teal", color=(0.015, 0.07, 0.08), rough=0.38, metal=0.65)
    M("tire", color=(0.05, 0.05, 0.05), rough=0.92)
    M("black_plastic", color=(0.035, 0.035, 0.04), rough=0.48)
    M("glass_dark", color=(0.10, 0.13, 0.14), rough=0.22, metal=0.1)
    M("marigold_o", color=(0.80, 0.42, 0.06), rough=0.9)
    M("marigold_y", color=(0.98, 0.75, 0.15), rough=0.9)
    M("shadow_man", color=(0.16, 0.13, 0.11), rough=0.95)
    M("hen_white", color=(0.88, 0.84, 0.76), rough=1.0)
    M("hen_brown", color=(0.55, 0.38, 0.24), rough=1.0)
    M("bulb", color=(1.0, 0.85, 0.6), rough=0.4, emission=(1.0, 0.72, 0.4), emission_strength=6.0)
    M("calendar", color=(1, 1, 1), rough=0.85, tex="calendar.png", uv_mode=True, scale_vec=(2.13, 1.67, 1.0))
    M("calendar_crop", color=(1, 1, 1), rough=0.85, tex="calendar.png", uv_mode=True, scale_vec=(1.4, 1.67, 1.0), loc_off=(0.12, 0.28, 0))
    M("_ready", color=(1, 1, 1))
    return _mat_cache


def mat(name):
    mats()
    return _mat_cache[name]


# ----------------------------------------------------------------- geometry helpers

def _add_dominant_uvs(me):
    """Planar-project UVs per face from vertex positions (metres)."""
    uv = me.uv_layers.new(name="UVMap")
    for poly in me.polygons:
        n = poly.normal
        ax = max(range(3), key=lambda i: abs(n[i]))
        axes = [i for i in range(3) if i != ax]
        for li in poly.loop_indices:
            v = me.vertices[me.loops[li].vertex_index].co
            uv.data[li].uv = (v[axes[0]], v[axes[1]])
    return uv


def _scale_uvs(obj, su, sv):
    if obj.data is not None and getattr(obj.data, "uv_layers", None) and len(obj.data.uv_layers):
        uv = obj.data.uv_layers.active
        if uv:
            for d in uv.data:
                d.uv = (d.uv.x * su, d.uv.y * sv)


def link_obj(mesh, name, loc=(0, 0, 0), rot=(0, 0, 0)):
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.collection.objects.link(obj)
    obj.location = loc
    obj.rotation_euler = rot
    return obj


def box(name, loc, dims, material=None, rot=(0, 0, 0), bevel=0.0):
    """Box with dimensions baked into the mesh (object coords stay in metres
    so BOX-projection textures keep constant texel density)."""
    dx, dy, dz = [d / 2 for d in dims]
    verts = [(-dx, -dy, -dz), (dx, -dy, -dz), (dx, dy, -dz), (-dx, dy, -dz),
             (-dx, -dy, dz), (dx, -dy, dz), (dx, dy, dz), (-dx, dy, dz)]
    faces = [(0, 1, 2, 3), (4, 7, 6, 5), (0, 4, 5, 1), (1, 5, 6, 2), (2, 6, 7, 3), (3, 7, 4, 0)]
    me = bpy.data.meshes.new(name)
    me.from_pydata(verts, [], faces)
    me.update()
    _add_dominant_uvs(me)
    obj = link_obj(me, name, loc, rot)
    if material:
        me.materials.append(material)
    if bevel > 0:
        mod = obj.modifiers.new("bev", 'BEVEL')
        mod.width = min(bevel, min(dims) * 0.24)
        mod.segments = 2
    return obj


def cyl(name, loc, r1, r2, depth, material=None, verts=14, rot=(0, 0, 0), smooth=True):
    bpy.ops.mesh.primitive_cone_add(vertices=verts, radius1=r1, radius2=r2, depth=depth,
                                    end_fill_type='NGON', location=loc, rotation=rot)
    obj = bpy.context.active_object
    obj.name = name
    if material:
        obj.data.materials.append(material)
    if smooth:
        for p in obj.data.polygons:
            p.use_smooth = True
    _scale_uvs(obj, 2 * math.pi * (r1 + r2) / 2, depth)
    return obj


def beam(name, p1, p2, r1, r2, material, verts=10):
    p1, p2 = v3(p1), v3(p2)
    d = p2 - p1
    ln = d.length
    obj = cyl(name, (p1 + p2) / 2, r1, r2, ln, material, verts=verts)
    obj.rotation_mode = 'QUATERNION'
    obj.rotation_quaternion = Vector((0, 0, 1)).rotation_difference(d.normalized())
    return obj


def ball(name, loc, radii, material, seg=18, rings=12, jitter=0.0, seed=0):
    bpy.ops.mesh.primitive_uv_sphere_add(radius=1.0, segments=seg, ring_count=rings, location=loc)
    obj = bpy.context.active_object
    obj.name = name
    rr = random.Random(seed)
    for v in obj.data.vertices:
        n = v.co.normalized()
        s = 1.0 + (rr.uniform(-jitter, jitter) if jitter else 0.0)
        v.co = Vector((v.co.x * radii[0] * s, v.co.y * radii[1] * s, v.co.z * radii[2] * s))
    for p in obj.data.polygons:
        p.use_smooth = True
    _scale_uvs(obj, 2 * math.pi * radii[0], math.pi * radii[2])
    if material:
        obj.data.materials.append(material)
    return obj


def ico(name, loc, radius, material, scale=(1, 1, 1), jitter=0.0, seed=0, subdiv=2):
    bpy.ops.mesh.primitive_ico_sphere_add(subdivisions=subdiv, radius=radius, location=loc)
    obj = bpy.context.active_object
    obj.name = name
    rr = random.Random(seed)
    for v in obj.data.vertices:
        s = 1.0 + (rr.uniform(-jitter, jitter) if jitter else 0.0)
        v.co = Vector((v.co.x * scale[0] * s, v.co.y * scale[1] * s, v.co.z * scale[2] * s))
    for p in obj.data.polygons:
        p.use_smooth = True
    # spherical UVs (metres) — ico spheres ship without a UV layer
    if not obj.data.uv_layers:
        uv = obj.data.uv_layers.new(name="UVMap")
        su = 2 * math.pi * radius * (scale[0] + scale[1]) / 2
        sv = math.pi * radius * (scale[2] + 0.5 * (scale[0] + scale[1])) / 2
        for poly in obj.data.polygons:
            for li in poly.loop_indices:
                v = obj.data.vertices[obj.data.loops[li].vertex_index].co
                d = v.normalized() if v.length > 1e-9 else Vector((0, 0, 1))
                u = 0.5 + math.atan2(d.y, d.x) / (2 * math.pi)
                vv = 0.5 - math.asin(max(-1.0, min(1.0, d.z))) / math.pi
                uv.data[li].uv = (u * su, vv * sv)
    if material:
        obj.data.materials.append(material)
    return obj


def torus(name, loc, major, minor, material, rot=(0, 0, 0), maj_seg=28, min_seg=10):
    bpy.ops.mesh.primitive_torus_add(major_radius=major, minor_radius=minor,
                                     major_segments=maj_seg, minor_segments=min_seg,
                                     location=loc, rotation=rot)
    obj = bpy.context.active_object
    obj.name = name
    if material:
        obj.data.materials.append(material)
    return obj


def quad_uv(name, corners, material, u_rep=1.0, v_rep=1.0, subdiv=0, wave=None):
    """Quad/grid through 4 corners with UVs in METRES (u along o->pue, v along o->pve).
    u_rep/v_rep kept for API compat and ignored."""
    n = subdiv + 1
    verts, faces, uvs = [], [], []
    o, pue, puv, pve = [v3(c) for c in corners]
    len_u = (pue - o).length
    len_v = (pve - o).length
    for j in range(n + 1):
        for i in range(n + 1):
            u, v = i / n, j / n
            p = (o * (1 - u) * (1 - v) + pue * u * (1 - v) + puv * u * v + pve * (1 - u) * v)
            if wave:
                p = p + wave(u, v)
            verts.append(tuple(p))
            uvs.append((u * len_u, v * len_v))
    for j in range(n):
        for i in range(n):
            a = j * (n + 1) + i
            faces.append((a, a + 1, a + n + 2, a + n + 1))
    me = bpy.data.meshes.new(name)
    me.from_pydata(verts, [], faces)
    me.update()
    uv = me.uv_layers.new(name="UVMap")
    for loop in me.loops:
        uv.data[loop.index].uv = uvs[loop.vertex_index]
    obj = link_obj(me, name)
    if material:
        me.materials.append(material)
    return obj


def lathe(name, profile, loc, material, segments=22, rot=(0, 0, 0)):
    """profile: [(radius, z), ...] bottom->top, spun around Z. UVs in metres."""
    verts, faces, uvs = [], [], []
    arc = [0.0]
    for i in range(1, len(profile)):
        arc.append(arc[-1] + math.hypot(profile[i][0] - profile[i - 1][0], profile[i][1] - profile[i - 1][1]))
    rings = []
    for pi, (r, z) in enumerate(profile):
        if r <= 0.0001:
            rings.append([len(verts)])
            verts.append((0.0, 0.0, z))
            uvs.append((0.0, arc[pi]))
        else:
            ring = []
            for i in range(segments + 1):
                a = 2 * math.pi * i / segments
                ring.append(len(verts))
                verts.append((r * math.cos(a), r * math.sin(a), z))
                uvs.append((a * r, arc[pi]))
            rings.append(ring)
    for s in range(len(profile) - 1):
        A, B = rings[s], rings[s + 1]
        if len(A) == 1 and len(B) == segments + 1:
            for i in range(segments):
                faces.append((A[0], B[i + 1], B[i]))
        elif len(B) == 1 and len(A) == segments + 1:
            for i in range(segments):
                faces.append((B[0], A[i], A[i + 1]))
        elif len(A) == segments + 1 and len(B) == segments + 1:
            for i in range(segments):
                faces.append((A[i], A[i + 1], B[i + 1], B[i]))
    me = bpy.data.meshes.new(name)
    me.from_pydata(verts, [], faces)
    me.update()
    uv = me.uv_layers.new(name="UVMap")
    for loop in me.loops:
        uv.data[loop.index].uv = uvs[loop.vertex_index]
    for p in me.polygons:
        p.use_smooth = True
    obj = link_obj(me, name, loc, rot)
    if material:
        me.materials.append(material)
    return obj


def empty(name, loc=(0, 0, 0), parent=None):
    o = bpy.data.objects.new(name, None)
    bpy.context.collection.objects.link(o)
    o.location = loc
    o.empty_display_size = 0.15
    if parent:
        o.parent = parent
    return o


def _parent_matrix(parent):
    if parent.parent is None:
        m = Matrix.Translation(parent.location)
        if parent.rotation_mode == 'QUATERNION':
            m = m @ parent.rotation_quaternion.to_matrix().to_4x4()
        else:
            m = m @ parent.rotation_euler.to_matrix().to_4x4()
        s = parent.scale
        return m @ Matrix.Diagonal((s.x, s.y, s.z, 1.0))
    bpy.context.view_layer.update()
    return parent.matrix_world


def parent_keep(child, parent):
    child.parent = parent
    child.matrix_parent_inverse = _parent_matrix(parent).inverted()


def prism_gable(name, loc, width_x, height, thick_y, material):
    """Triangular prism: profile in XZ (base width_x, apex centred), extruded along Y."""
    hw = width_x / 2
    prof = [(-hw, 0), (hw, 0), (0, height)]
    verts = [(x, -thick_y / 2, z) for x, z in prof] + [(x, thick_y / 2, z) for x, z in prof]
    faces = [(0, 1, 2), (5, 4, 3), (0, 3, 4, 1), (1, 4, 5, 2), (2, 5, 3, 0)]
    me = bpy.data.meshes.new(name)
    me.from_pydata(verts, [], faces)
    me.update()
    _add_dominant_uvs(me)
    o = link_obj(me, name, loc)
    if material:
        me.materials.append(material)
    return o


# ----------------------------------------------------------------- terrain

def ground_h(x, y):
    h = (0.30 * math.sin(x * 0.10 + 1.7) * math.cos(y * 0.085)
         + 0.16 * math.sin(y * 0.21 + x * 0.06)
         + 0.07 * math.sin(x * 0.55) * math.sin(y * 0.48))
    # flatten near lane and hero plot
    d_lane = rect_dist(x, y, -4.7, -1.3, -34, 32)
    d_plot = rect_dist(x, y, -1.4, 9.8, -4.2, 4.2)
    f = min(smoothstep(0.0, 3.0, d_lane), smoothstep(0.0, 2.5, d_plot))
    f = 0.05 + 0.95 * f
    return h * f


def build_terrain():
    size, seg = 76.0, 92
    verts, faces, uvs = [], [], []
    for j in range(seg + 1):
        for i in range(seg + 1):
            x = -size / 2 + size * i / seg
            y = -size / 2 + size * j / seg
            verts.append((x, y, ground_h(x, y)))
            uvs.append((x, y))
    for j in range(seg):
        for i in range(seg):
            a = j * (seg + 1) + i
            faces.append((a, a + 1, a + seg + 2, a + seg + 1))
    me = bpy.data.meshes.new("terrain")
    me.from_pydata(verts, [], faces)
    me.update()
    for p in me.polygons:
        p.use_smooth = True
    uv = me.uv_layers.new(name="UVMap")
    for loop in me.loops:
        uv.data[loop.index].uv = uvs[loop.vertex_index]
    g = link_obj(me, "terrain")
    me.materials.append(mat("ground"))
    # dirt lane strip (feathered edges via vertex alpha impossible -> use thin boxes segments? use plane with ramp alpha material below)
    lane_mat = lane_material()
    quad_uv("lane", [(-4.5, -32, 0.03), (-1.5, -32, 0.03), (-1.5, 30, 0.03), (-4.5, 30, 0.03)],
            lane_mat, u_rep=0.16, v_rep=3.2)
    # yard path gate -> porch steps
    quad_uv("yard_path", [(-0.95, -2.05, 0.045), (-0.55, -0.85, 0.045), (0.72, 0.62, 0.045), (0.28, -0.55, 0.045)],
            lane_mat)
    return g


def lane_material():
    if "lane_alpha" in _mat_cache:
        return _mat_cache["lane_alpha"]
    m = bpy.data.materials.new("lane_alpha")
    m.use_nodes = True
    nt = m.node_tree
    bsdf = nt.nodes["Principled BSDF"]
    bsdf.inputs["Roughness"].default_value = 1.0
    tc = nt.nodes.new("ShaderNodeTexCoord")
    sep = nt.nodes.new("ShaderNodeSeparateXYZ")
    ramp = nt.nodes.new("ShaderNodeValToRGB")
    ramp.color_ramp.elements[0].position = 0.0
    ramp.color_ramp.elements[0].color = (0, 0, 0, 1)
    ramp.color_ramp.elements[1].position = 1.0
    ramp.color_ramp.elements[1].color = (1, 1, 1, 1)
    e1 = ramp.color_ramp.elements.new(0.18); e1.color = (1, 1, 1, 1)
    e2 = ramp.color_ramp.elements.new(0.82); e2.color = (1, 1, 1, 1)
    # U wraps fractional part: use Math(frac) via Modulo by constants? UV u_rep small so u in 0..0.16: scale up x6 -> ramp on u*6? Instead ramp input = U * (1/u_rep_total)... lane u_rep=0.16 over 3m => U spans 0..0.16; multiply by 6.25
    mul = nt.nodes.new("ShaderNodeMath"); mul.operation = 'MULTIPLY'; mul.inputs[1].default_value = 0.3333
    nt.links.new(tc.outputs["UV"], sep.inputs["Vector"])
    nt.links.new(sep.outputs["X"], mul.inputs[0])
    nt.links.new(mul.outputs["Value"], ramp.inputs["Fac"])
    nt.links.new(ramp.outputs["Color"], bsdf.inputs["Alpha"])
    mapping = nt.nodes.new("ShaderNodeMapping")
    mapping.inputs["Scale"].default_value = (1/7.5, 1/7.5, 1.0)
    it = nt.nodes.new("ShaderNodeTexImage")
    it.image = load_img("ground.png", srgb=True)
    nt.links.new(tc.outputs["UV"], mapping.inputs["Vector"])
    nt.links.new(mapping.outputs["Vector"], it.inputs["Vector"])
    tint = nt.nodes.new("ShaderNodeMixRGB"); tint.blend_type = 'MULTIPLY'
    tint.inputs[0].default_value = 1.0
    tint.inputs[2].default_value = (1.08, 1.0, 0.88, 1.0)
    nt.links.new(it.outputs["Color"], tint.inputs[1])
    nt.links.new(tint.outputs["Color"], bsdf.inputs["Base Color"])
    bt = nt.nodes.new("ShaderNodeTexImage")
    bt.image = load_img("ground_bump.png", srgb=False)
    nt.links.new(mapping.outputs["Vector"], bt.inputs["Vector"])
    bmp = nt.nodes.new("ShaderNodeBump")
    bmp.inputs["Strength"].default_value = 0.5
    bmp.inputs["Distance"].default_value = 0.04
    nt.links.new(bt.outputs["Color"], bmp.inputs["Height"])
    nt.links.new(bmp.outputs["Normal"], bsdf.inputs["Normal"])
    _mat_cache["lane_alpha"] = m
    return m


# ----------------------------------------------------------------- house builder

def wall_segments(name, axis, fixed, a0, a1, z0, z1, t, openings, material, parent=None):
    """Wall along `axis` ('x' wall varies along X at fixed Y, or 'y') with rectangular
    openings [(oa0, oa1, oz0, oz1)] in (along, z). Returns list of objects."""
    objs = []
    spans = []
    cur = a0
    for (oa0, oa1, oz0, oz1) in sorted(openings):
        if oa0 > cur:
            spans.append((cur, oa0, z0, z1))
        spans.append((oa0, oa1, z1, oz1))          # above opening
        if oz0 > z0:
            spans.append((oa0, oa1, z0, oz0))      # below opening
        cur = max(cur, oa1)
    if cur < a1:
        spans.append((cur, a1, z0, z1))
    for k, (s0, s1, zz0, zz1) in enumerate(spans):
        if s1 - s0 < 0.01 or zz1 - zz0 < 0.01:
            continue
        ln, hh = s1 - s0, zz1 - zz0
        if axis == 'x':
            o = box(f"{name}_{k}", ((s0 + s1) / 2, fixed, (zz0 + zz1) / 2), (ln, t, hh), material)
        else:
            o = box(f"{name}_{k}", (fixed, (s0 + s1) / 2, (zz0 + zz1) / 2), (t, ln, hh), material)
        objs.append(o)
    return objs


def build_window(fx, cy, side, w=0.92, h=1.08, sill_z=1.02, wall_z0=0.5,
                 ajar=False, bars=True, shutters=True):
    """Window in a front/back wall. fx = outer face x (local), side 'W' (-X) or 'E' (+X).
    Returns list of parts (shutter pivots included; panels parented to pivots)."""
    zc = wall_z0 + sill_z + h / 2
    f = -1 if side == 'W' else 1
    parts = []
    ft = 0.07
    parts.append(box("win_f_t", (fx, cy, zc + h / 2 + ft / 2), (0.10, w + 2 * ft, ft), mat("wood_dark")))
    parts.append(box("win_f_b", (fx, cy, zc - h / 2 - ft / 2), (0.12, w + 2 * ft, ft), mat("wood_dark")))
    parts.append(box("win_f_l", (fx, cy - w / 2 - ft / 2, zc), (0.10, ft, h), mat("wood_dark")))
    parts.append(box("win_f_r", (fx, cy + w / 2 + ft / 2, zc), (0.10, ft, h), mat("wood_dark")))
    parts.append(box("win_sill", (fx + f * 0.04, cy, zc - h / 2 - 0.035), (0.20, w + 0.26, 0.055), mat("stone_plinth")))
    if bars:
        for i in range(4):
            yy = cy - w / 2 + w * (i + 1) / 5
            parts.append(cyl("win_bar", (fx - f * 0.02, yy, zc), 0.012, 0.012, h, mat("iron_dark"), verts=8))
    else:
        parts.append(box("win_glass", (fx - f * 0.03, cy, zc), (0.02, w, h), mat("glass_dark")))
    if shutters:
        for sgn, ang in ((-1, 0.0), (1, 0.42 if ajar else 0.0)):
            piv = empty("win_shut_piv", (fx + f * 0.055, cy + sgn * w / 2, zc))
            panel = box("win_shut", (fx + f * 0.055, cy + sgn * w / 4, zc), (0.035, w / 2 - 0.02, h - 0.04), mat("wood_dark"))
            parent_keep(panel, piv)
            if ang:
                piv.rotation_euler = (0, 0, -sgn * ang * (1 if side == 'W' else -1))
            parts.append(piv)
    return parts


def place_parts(parts, loc, yaw=0.0):
    """Move/rotate a list of static parts (built in house-local coords) into world."""
    loc = Vector(loc)
    qz = Quaternion((0, 0, 1), yaw) if yaw else None
    for o in parts:
        if o is None:
            continue
        if yaw:
            o.location = qz @ Vector(o.location) + loc
            if o.rotation_mode == 'QUATERNION':
                o.rotation_quaternion = qz @ o.rotation_quaternion
            else:
                o.rotation_mode = 'QUATERNION'
                o.rotation_quaternion = qz @ o.rotation_euler.to_quaternion()
        else:
            o.location = Vector(o.location) + loc


def build_house(name, w=6.0, d=4.6, wall_h=3.0, roof='tile', wall_mat_name="plaster",
                porch=False, windows_front=2, windows_side=0, hero=False):
    """House in LOCAL coords: centred at origin, front wall at x=-w/2 facing -X.
    Plinth top at z=0.5. Returns (parts, door_pivot_or_None, porch_info_or_None).
    Place with place_parts(parts, loc, yaw)."""
    parts = []
    door_piv = None
    porch_info = None
    wallm = mat(wall_mat_name)
    t = 0.24
    z0, z1 = 0.5, 0.5 + wall_h
    parts.append(box(name + "_plinth", (0, 0, 0.25), (w + 0.34, d + 0.34, 0.5), mat("stone_plinth")))
    door_w, door_h, door_cy = 0.98, 2.08, 0.1
    if windows_front == 2:
        wins_f = [(-1.42, 1.02), (1.62, 1.02)]
    elif windows_front == 1:
        wins_f = [(1.35, 1.02)]
    else:
        wins_f = []
    front_ops = [(door_cy - door_w / 2, door_cy + door_w / 2, z0, z0 + door_h)]
    for (wy, wz) in wins_f:
        front_ops.append((wy - 0.46, wy + 0.46, z0 + wz, z0 + wz + 1.08))
    parts += wall_segments(name + "_front", 'y', -w / 2 + t / 2, -d / 2, d / 2, z0, z1, t, front_ops, wallm, None)
    back_ops = [(-1.3, -0.5, z0 + 1.35, z0 + 2.15)] if hero else [(-0.9, 0.0, z0 + 1.3, z0 + 2.1)]
    parts += wall_segments(name + "_back", 'y', w / 2 - t / 2, -d / 2, d / 2, z0, z1, t, back_ops, wallm, None)
    side_ops_n = [(-1.2, -0.35, z0 + 1.2, z0 + 2.05)] if windows_side else []
    side_ops_s = [(0.6, 1.45, z0 + 1.2, z0 + 2.05)] if windows_side else []
    parts += wall_segments(name + "_north", 'x', d / 2 - t / 2, -w / 2, w / 2, z0, z1, t, side_ops_n, wallm, None)
    parts += wall_segments(name + "_south", 'x', -d / 2 + t / 2, -w / 2, w / 2, z0, z1, t, side_ops_s, wallm, None)
    for i, (wy, wz) in enumerate(wins_f):
        parts += build_window(-w / 2 + 0.04, wy, 'W', sill_z=wz, ajar=(hero and i == 0), bars=hero)
    if windows_side:
        for (sx, sy, sgn) in [(-0.78, d / 2 - 0.10, 1), (1.02, -d / 2 + 0.10, -1)]:
            parts.append(box(name + "_sidewin_frame", (sx, sy, z0 + 1.62), (0.98, 0.07, 0.98), mat("wood_dark")))
            parts.append(box(name + "_sidewin_dark", (sx, sy + sgn * 0.055, z0 + 1.62), (0.84, 0.05, 0.84), mat("wood_dark")))
    # door
    if hero:
        door_piv = empty(name + "_door_piv", (-w / 2 + 0.10, door_cy + door_w / 2, z0))
        panel = box(name + "_door", (-w / 2 + 0.10, door_cy, z0 + door_h / 2), (0.055, door_w - 0.03, door_h - 0.03),
                    mat("wood_door"), bevel=0.008)
        parent_keep(panel, door_piv)
        for bz in (0.35, 1.75):
            bat = box(name + "_doorbat", (-w / 2 + 0.045, door_cy, z0 + bz), (0.03, door_w - 0.08, 0.14), mat("wood_dark"))
            parent_keep(bat, door_piv)
        handle = torus(name + "_handle", (-w / 2 - 0.02, door_cy - 0.36, z0 + 1.02), 0.055, 0.012, mat("iron_dark"),
                       rot=(0, math.pi / 2, 0), maj_seg=16, min_seg=6)
        parent_keep(handle, door_piv)
        parts.append(door_piv)
    else:
        parts.append(box(name + "_door", (-w / 2 + 0.10, door_cy, z0 + door_h / 2), (0.055, door_w - 0.03, door_h - 0.03),
                         mat("wood_door"), bevel=0.008))
        for bz in (0.35, 1.75):
            parts.append(box(name + "_doorbat", (-w / 2 + 0.045, door_cy, z0 + bz), (0.03, door_w - 0.08, 0.14), mat("wood_dark")))
        parts.append(torus(name + "_handle", (-w / 2 - 0.02, door_cy - 0.36, z0 + 1.02), 0.055, 0.012, mat("iron_dark"),
                           rot=(0, math.pi / 2, 0), maj_seg=16, min_seg=6))
    for nm, loc, dm in [
        ("df_l", (-w / 2 + 0.05, door_cy - door_w / 2 - 0.05, z0 + door_h / 2 + 0.03), (0.12, 0.1, door_h + 0.06)),
        ("df_r", (-w / 2 + 0.05, door_cy + door_w / 2 + 0.05, z0 + door_h / 2 + 0.03), (0.12, 0.1, door_h + 0.06)),
        ("df_t", (-w / 2 + 0.05, door_cy, z0 + door_h + 0.05), (0.12, door_w + 0.2, 0.1)),
    ]:
        parts.append(box(name + "_" + nm, loc, dm, mat("wood_dark")))
    wall_top = z1
    if roof in ('tile', 'thatch'):
        pitch = math.radians(34 if roof == 'tile' else 42)
        rise = math.tan(pitch) * (w / 2)
        ridge_z = wall_top + rise
        ov_y, ov_x = 0.55, 0.62
        slope_len = (w / 2 + ov_x) / math.cos(pitch)
        eave_z = ridge_z - math.tan(pitch) * (w / 2 + ov_x)
        roof_mat = mat("terracotta" if roof == 'tile' else "thatch")
        for sgn in (-1, 1):
            rn = (0, d / 2 + ov_y, ridge_z + 0.03)
            rs = (0, -d / 2 - ov_y, ridge_z + 0.03)
            en = (sgn * (w / 2 + ov_x), d / 2 + ov_y, eave_z)
            es = (sgn * (w / 2 + ov_x), -d / 2 - ov_y, eave_z)
            corners = [rs, rn, en, es]
            if roof == 'tile':
                parts.append(quad_uv(name + f"_roof{sgn}", corners, roof_mat,
                                     u_rep=(d + 2 * ov_y) / 3.6, v_rep=slope_len / 2.28))
            else:
                parts.append(quad_uv(name + f"_roof{sgn}", corners, roof_mat,
                                     u_rep=(d + 2 * ov_y) / 2.4, v_rep=slope_len / 2.4))
            parts.append(box(name + "_fascia", (sgn * (w / 2 + ov_x - 0.02), 0, eave_z - 0.05),
                             (0.05, d + 2 * ov_y, 0.13), mat("wood_dark")))
        for sgn in (-1, 1):
            parts.append(prism_gable(name + "_gable", (0, sgn * (d / 2 - t / 2), wall_top), w, rise, t, wallm))
        if roof == 'tile':
            nseg = int((d + 2 * ov_y) / 0.44)
            for i in range(nseg):
                yy = -d / 2 - ov_y + 0.24 + i * 0.44
                parts.append(cyl(name + "_ridge", (0, yy, ridge_z + 0.055), 0.095, 0.095, 0.4,
                                 mat("terracotta_box"), verts=12, rot=(math.pi / 2, 0, 0)))
        else:
            parts.append(cyl(name + "_ridgebeam", (0, 0, ridge_z + 0.06), 0.06, 0.06, d + 1.4,
                             mat("wood_dark"), verts=10, rot=(math.pi / 2, 0, 0)))
    elif roof == 'flat':
        parts.append(box(name + "_roofslab", (0, 0, wall_top + 0.09), (w + 0.24, d + 0.24, 0.18), mat("concrete")))
        for (lx, ly, dx, dy) in [(0, d / 2 + 0.06, w + 0.24, 0.12), (0, -d / 2 - 0.06, w + 0.24, 0.12),
                                 (-w / 2 - 0.06, 0, 0.12, d + 0.24), (w / 2 + 0.06, 0, 0.12, d + 0.24)]:
            parts.append(box(name + "_parapet", (lx, ly, wall_top + 0.32), (dx, dy, 0.45), wallm))
    elif roof == 'none':
        for (lx, ly, dx, dy) in [(0, d / 2 - 0.12, w, 0.24), (0, -d / 2 + 0.12, w, 0.24)]:
            parts.append(box(name + "_plate", (lx, ly, wall_top + 0.06), (dx, dy, 0.12), mat("wood")))
    if porch:
        p_parts, porch_info = build_porch(name, w, d, z0, wall_top, door_cy)
        parts += p_parts
    return parts, door_piv, porch_info


def build_porch(name, w, d, z0, wall_top, door_cy):
    """Veranda on front (-X): floor slab, 2 posts, shed tile roof, steps. Returns (parts, info)."""
    parts = []
    px0 = -w / 2 - 1.75
    px1 = -w / 2 + 0.05
    parts.append(box(name + "_porchfloor", ((px0 + px1) / 2, 0, 0.30), (px1 - px0, d - 0.5, 0.60), mat("stone_plinth")))
    p_top_z, p_edge_z = wall_top - 0.55, wall_top - 1.08
    parts.append(quad_uv(name + "_porchroof",
                         [(px1 + 0.35, -(d - 0.3) / 2, p_top_z), (px1 + 0.35, (d - 0.3) / 2, p_top_z),
                          (px0 - 0.18, (d - 0.3) / 2, p_edge_z), (px0 - 0.18, -(d - 0.3) / 2, p_edge_z)],
                         mat("terracotta"), u_rep=(d - 0.3) / 3.6, v_rep=2.05 / 2.28))
    post_top = p_edge_z - 0.06
    for py in (-(d - 0.3) / 2 + 0.12, (d - 0.3) / 2 - 0.12):
        parts.append(cyl(name + "_post", (px0 + 0.14, py, (0.60 + post_top) / 2), 0.055, 0.048,
                         post_top - 0.60, mat("wood_pole"), verts=12))
        parts.append(box(name + "_postcap", (px0 + 0.14, py, 0.66), (0.17, 0.17, 0.09), mat("stone_plinth")))
    parts.append(box(name + "_porchbeam", (px0 + 0.14, 0, post_top - 0.03), (0.09, d - 0.3, 0.11), mat("wood_dark")))
    # steps: two stone slabs rising from yard (z=0) to porch floor (top 0.60)
    parts.append(box(name + "_step0", (px0 - 0.34, door_cy, 0.15), (0.34, 1.35, 0.30), mat("stone_plinth"), bevel=0.015))
    parts.append(box(name + "_step1", (px0 - 0.04, door_cy, 0.225), (0.34, 1.35, 0.45), mat("stone_plinth"), bevel=0.015))
    return parts, {"px0": px0, "p_edge_z": p_edge_z, "door_cy": door_cy, "floor_top": 0.60}


# ----------------------------------------------------------------- hero interior

def build_interior(name, w, d, z0):
    """Furnished living room (house-local coords). Returns parts list."""
    parts = []
    parts.append(box(name + "_infloor", (0, 0, z0 - 0.02), (w - 0.3, d - 0.3, 0.08), mat("concrete")))
    parts.append(quad_uv(name + "_rug", [(-1.15, -0.85, z0 + 0.045), (0.85, -0.85, z0 + 0.045),
                                         (0.85, 0.95, z0 + 0.045), (-1.15, 0.95, z0 + 0.045)],
                         mat("cloth_red"), u_rep=1.6, v_rep=1.6))
    parts.append(box(name + "_ceiling", (0.2, 0, z0 + 2.98), (w - 0.4, d - 0.4, 0.07), mat("mud_wall")))
    for bx in (-1.8, 0.2, 2.2):
        parts.append(box(name + "_cbeam", (bx, 0, z0 + 2.90), (0.14, d - 0.5, 0.16), mat("wood_dark")))
    parts += wall_segments(name + "_part", 'y', 1.5, -d / 2 + 0.12, d / 2 - 0.12, z0, z0 + 2.98, 0.15,
                           [(-0.15, 0.75, z0, z0 + 2.05)], mat("plaster"), None)
    parts.append(box(name + "_cotframe", (-0.9, -1.62, z0 + 0.34), (2.0, 0.95, 0.09), mat("wood_dark"), bevel=0.02))
    parts.append(box(name + "_cotmattress", (-0.9, -1.62, z0 + 0.43), (1.92, 0.88, 0.10), mat("cloth_red"), bevel=0.04))
    parts.append(ball(name + "_pillow", (-1.72, -1.62, z0 + 0.52), (0.26, 0.34, 0.10), mat("cloth_white"), seed=5))
    for (lx, ly) in [(-1.82, -2.02), (0.02, -2.02), (-1.82, -1.22), (0.02, -1.22)]:
        parts.append(cyl(name + "_cotleg", (lx, ly, z0 + 0.16), 0.035, 0.03, 0.32, mat("wood_dark"), verts=10))
    parts.append(box(name + "_blanket", (-0.35, -1.62, z0 + 0.53), (0.55, 0.8, 0.09), mat("cloth_red"), bevel=0.05))
    parts.append(box(name + "_tabletop", (0.55, -0.75, z0 + 0.62), (0.95, 0.55, 0.05), mat("wood"), bevel=0.015))
    for (lx, ly) in [(0.16, -0.96), (0.94, -0.96), (0.16, -0.54), (0.94, -0.54)]:
        parts.append(cyl(name + "_tableleg", (lx, ly, z0 + 0.30), 0.028, 0.024, 0.60, mat("wood_dark"), verts=10))
    parts.append(lathe(name + "_plate1", [(0.001, 0), (0.09, 0.004), (0.13, 0.02)], (0.42, -0.8, z0 + 0.65), mat("steel"), segments=18))
    parts.append(lathe(name + "_plate2", [(0.001, 0), (0.09, 0.004), (0.13, 0.02)], (0.72, -0.62, z0 + 0.65), mat("steel"), segments=18))
    parts.append(cyl(name + "_tumbler", (0.58, -0.95, z0 + 0.70), 0.032, 0.038, 0.09, mat("steel"), verts=14))
    parts.append(box(name + "_stool", (1.05, 1.05, z0 + 0.21), (0.34, 0.34, 0.42), mat("plastic_red"), bevel=0.03))
    parts.append(lathe(name + "_bucket", [(0.001, 0), (0.11, 0.01), (0.13, 0.24), (0.14, 0.26)], (1.15, 1.75, z0 + 0.02), mat("steel"), segments=18))
    parts.append(box(name + "_shelf", (-0.6, -d / 2 + 0.26, z0 + 1.55), (1.5, 0.26, 0.04), mat("wood")))
    for i, sx in enumerate([-1.15, -0.85, -0.55, -0.25, 0.05]):
        parts.append(cyl(name + "_jar", (sx, -d / 2 + 0.26, z0 + 1.66), 0.055, 0.06, 0.17,
                         mat("steel") if i % 2 else mat("clay_pot"), verts=12))
    parts.append(quad_uv(name + "_calendar", [(1.41, 1.62, z0 + 1.15), (1.41, 1.15, z0 + 1.15),
                                              (1.41, 1.15, z0 + 1.75), (1.41, 1.62, z0 + 1.75)],
                         mat("calendar"), u_rep=1.0, v_rep=1.0))
    parts.append(quad_uv(name + "_picture", [(-w / 2 + 0.26, 1.55, z0 + 1.25), (-w / 2 + 0.26, 2.05, z0 + 1.25),
                                             (-w / 2 + 0.26, 2.05, z0 + 1.85), (-w / 2 + 0.26, 1.55, z0 + 1.85)],
                         mat("calendar_crop"), u_rep=0.7, v_rep=0.7))
    parts.append(box(name + "_shrine_shelf", (1.38, -1.35, z0 + 1.18), (0.16, 0.55, 0.04), mat("wood_dark")))
    parts.append(torus(name + "_garland", (1.30, -1.35, z0 + 1.42), 0.13, 0.018, mat("marigold_o"), rot=(0, math.pi / 2, 0), maj_seg=20, min_seg=8))
    parts.append(lathe(name + "_diya", [(0.001, 0), (0.045, 0.01), (0.055, 0.035)], (1.34, -1.35, z0 + 1.21), mat("clay_pot"), segments=14))
    parts.append(ball(name + "_flame", (1.34, -1.35, z0 + 1.27), (0.016, 0.016, 0.03), mat("bulb"), seg=10, rings=8))
    parts.append(cyl(name + "_cord", (-0.2, 0.15, z0 + 2.72), 0.008, 0.008, 0.5, mat("iron_dark"), verts=6))
    parts.append(ball(name + "_bulbglass", (-0.2, 0.15, z0 + 2.42), (0.035, 0.035, 0.05), mat("bulb"), seg=12, rings=10))
    parts.append(box(name + "_trunk", (2.45, -1.2, z0 + 0.28), (0.75, 0.5, 0.55), mat("wood_dark"), bevel=0.03))
    parts.append(ball(name + "_sack1", (2.5, 0.9, z0 + 0.26), (0.34, 0.30, 0.26), mat("cloth_white"), seed=9, jitter=0.06))
    parts.append(ball(name + "_sack2", (2.35, 1.25, z0 + 0.24), (0.30, 0.27, 0.24), mat("cloth_red"), seed=11, jitter=0.06))
    return parts


def t_half(d):
    return 0.12


# ----------------------------------------------------------------- tree builder

def build_tree(name, loc, trunk_h=3.3, canopy_r=2.7, seed=3, leaf_cards=170, blob_jitter=0.32):
    """Recursive mango-like tree. Parts built in local coords then translated to loc.
    Returns (parts, blob_centers_local)."""
    rr = random.Random(seed)
    parts = []
    bark = mat("bark")
    endpoints = []
    p0 = v3((0, 0, 0))
    d0 = v3((rr.uniform(-0.05, 0.05), rr.uniform(-0.05, 0.05), 1)).normalized()
    pts = [p0.copy()]
    seg_len = trunk_h / 4
    pp, dd = p0.copy(), d0.copy()
    for i in range(4):
        pp = pp + dd * seg_len
        pts.append(pp.copy())
        dd = (dd + v3((rr.uniform(-0.16, 0.16), rr.uniform(-0.16, 0.16), 0.02))).normalized()
    for i in range(len(pts) - 1):
        r1 = 0.30 * (1 - i * 0.16)
        ext = pts[i + 1] + (pts[i + 1] - pts[i]) * 0.25
        parts.append(beam(name + "_trunk", pts[i], ext, r1, r1 * 0.70, bark, verts=12))
    parts.append(cyl(name + "_flare", (0, 0, 0.16), 0.42, 0.30, 0.34, bark, verts=12))

    def branch(bp, bdir, length, r0, depth):
        mid = bp + bdir * (length * 0.55) + v3((0, 0, length * 0.06))
        end_dir = (bdir * 0.55 + v3((0, 0, -0.10 if depth else 0.02))).normalized()
        end = mid + end_dir * (length * 0.52)
        parts.append(beam(name + "_limb", bp, mid, r0, r0 * 0.72, bark, verts=9))
        parts.append(beam(name + "_limb", mid, end, r0 * 0.72, r0 * 0.48, bark, verts=9))
        if depth >= 3 or r0 < 0.03:
            endpoints.append((end.copy(), r0))
            endpoints.append((mid.copy(), r0 * 1.4))
            return
        for _ in range(2):
            axis = v3((rr.uniform(-1, 1), rr.uniform(-1, 1), rr.uniform(-1, 1)))
            if axis.length < 0.1:
                axis = v3((1, 0, 0))
            axis.normalize()
            q = Quaternion(axis, rr.uniform(0.45, 0.85))
            nd = q @ end_dir
            nd.z = nd.z * 0.85 + 0.25
            nd.normalize()
            branch(end, nd, length * rr.uniform(0.62, 0.78), r0 * 0.62, depth + 1)

    top = pts[-1]
    for i in range(6):
        ang = i * (2 * math.pi / 6) + rr.uniform(-0.3, 0.3)
        d1 = v3((math.cos(ang) * rr.uniform(0.55, 0.85), math.sin(ang) * rr.uniform(0.55, 0.85),
                 rr.uniform(0.55, 0.85))).normalized()
        start = top + v3((rr.uniform(-0.3, 0.3), rr.uniform(-0.3, 0.3), rr.uniform(-0.5, 0.1)))
        branch(start, d1, rr.uniform(1.3, 1.8), 0.11, 1)
    canopy_m = mat("canopy")
    blob_centers = []
    for (ep, r0) in endpoints:
        blob_centers.append(ep.copy())
        rad = canopy_r * rr.uniform(0.30, 0.46)
        parts.append(ico(name + "_canopy", tuple(ep), rad, canopy_m,
                         scale=(rr.uniform(0.85, 1.2), rr.uniform(0.85, 1.2), rr.uniform(0.62, 0.85)),
                         jitter=blob_jitter, seed=rr.randrange(9999)))
    if leaf_cards > 0 and blob_centers:
        verts, faces, uvs = [], [], []
        for _ in range(leaf_cards):
            c = blob_centers[rr.randrange(len(blob_centers))]
            th, ph = rr.uniform(0, 2 * math.pi), rr.uniform(-0.9, 1.2)
            rad = canopy_r * rr.uniform(0.30, 0.44)
            cen = c + v3((math.cos(th) * math.cos(ph) * rad, math.sin(th) * math.cos(ph) * rad,
                          math.sin(ph) * rad * 0.75))
            s = rr.uniform(0.35, 0.65)
            a = rr.uniform(0, 2 * math.pi)
            u1 = v3((math.cos(a), math.sin(a), rr.uniform(-0.4, 0.4)))
            if u1.length < 0.05:
                u1 = v3((1, 0, 0))
            u1.normalize()
            u2 = u1.cross(v3((rr.uniform(-1, 1), rr.uniform(-1, 1), rr.uniform(-1, 1))))
            if u2.length < 0.05:
                u2 = v3((0, 0, 1))
            u2.normalize()
            base = len(verts)
            for (du, dv) in [(-1, -1), (1, -1), (1, 1), (-1, 1)]:
                verts.append(tuple(cen + u1 * (du * s / 2) + u2 * (dv * s / 2)))
            uvs += [(0, 0), (1, 0), (1, 1), (0, 1)]
            faces.append((base, base + 1, base + 2, base + 3))
        me = bpy.data.meshes.new(name + "_leafcards")
        me.from_pydata(verts, [], faces)
        me.update()
        uv = me.uv_layers.new(name="UVMap")
        for loop in me.loops:
            uv.data[loop.index].uv = uvs[loop.vertex_index]
        o = link_obj(me, name + "_leafcards")
        o.visible_shadow = False  # canopy blobs already cast the shade; alpha shadows are costly
        me.materials.append(mat("leaf_card"))
        parts.append(o)
    loc_v = v3(loc)
    for o in parts:
        o.location = Vector(o.location) + loc_v
    return parts, blob_centers


def far_tree(name, loc, seed=0, s=1.0):
    """Cheap horizon tree: trunk + limbs + irregular blob cluster."""
    rr = random.Random(seed)
    parts = []
    h = rr.uniform(2.4, 3.4) * s
    parts.append(cyl(name + "_trunk", (loc[0], loc[1], loc[2] + h / 2), 0.15 * s, 0.09 * s, h, mat("bark"), verts=8))
    crowns = []
    for i in range(4):
        a = rr.uniform(0, 2 * math.pi)
        top = (loc[0] + math.cos(a) * rr.uniform(0.7, 1.5) * s,
               loc[1] + math.sin(a) * rr.uniform(0.7, 1.5) * s,
               loc[2] + h + rr.uniform(0.1, 0.9) * s)
        crowns.append(top)
        parts.append(beam(name + "_limb", (loc[0], loc[1], loc[2] + h * 0.85), top, 0.06 * s, 0.03 * s, mat("bark"), verts=7))
    for top in crowns:
        parts.append(ico(name + "_canopy", top, rr.uniform(1.0, 1.6) * s, mat("canopy"),
                         scale=(rr.uniform(0.9, 1.25), rr.uniform(0.9, 1.25), 0.72), jitter=0.45, seed=rr.randrange(9999)))
    parts.append(ico(name + "_canopy", (loc[0], loc[1], loc[2] + h + 0.7 * s), rr.uniform(1.4, 2.0) * s,
                     mat("canopy"), scale=(1.15, 1.15, 0.75), jitter=0.45, seed=rr.randrange(9999)))
    return parts


# ----------------------------------------------------------------- garden builders

def build_fence_and_gate():
    xr0, xr1, yr0, yr1 = -0.8, 9.2, -3.8, 3.8
    gate_y0, gate_y1 = -2.15, -1.05
    woodm = mat("wood_pole")
    pts = []
    # perimeter points (counter-clockwise), skipping gate gap on west side
    def add_line(pa, pb):
        pa, pb = v3(pa), v3(pb)
        ln = (pb - pa).length
        n = max(1, int(ln / 1.7))
        for i in range(n):
            pts.append(pa.lerp(pb, i / n))
    add_line((xr0, yr1, 0), (xr1, yr1, 0))
    add_line((xr1, yr1, 0), (xr1, yr0, 0))
    add_line((xr1, yr0, 0), (xr0, yr0, 0))
    add_line((xr0, yr0, 0), (xr0, gate_y0, 0))
    add_line((xr0, gate_y1, 0), (xr0, yr1, 0))
    pts.append(v3((xr0, yr1, 0)))
    for i, p in enumerate(pts):
        h = 1.12 + 0.06 * math.sin(i * 2.3)
        cyl("fence_post", (p.x, p.y, h / 2), 0.045, 0.038, h, woodm, verts=9)
        if i + 1 < len(pts):
            q = pts[i + 1]
            if (q - p).length < 2.6:
                for zz in (0.42, 0.82):
                    beam("fence_rail", (p.x, p.y, zz), (q.x, q.y, zz + 0.02 * math.sin(i)), 0.028, 0.028, woodm, verts=8)
    # gate: pivot at south jamb (xr0, gate_y0), extends +Y
    piv = empty("gate_piv", (xr0, gate_y0, 0))
    gw = gate_y1 - gate_y0
    gparts = []
    for yy in (-0.02, 0.26, 0.54, 0.82, gw - 0.02):
        gparts.append(box("gate_picket", (xr0 - 0.02, gate_y0 + yy, 0.55), (0.045, 0.09, 1.02), mat("wood_dark")))
    for zz in (0.22, 0.88):
        gparts.append(box("gate_rail", (xr0 - 0.02, gate_y0 + gw / 2, zz), (0.04, gw - 0.04, 0.09), mat("wood")))
    gparts.append(beam("gate_diag", (xr0 - 0.045, gate_y0 + 0.06, 0.24), (xr0 - 0.045, gate_y0 + gw - 0.06, 0.86), 0.026, 0.026, mat("wood"), verts=8))
    for g in gparts:
        parent_keep(g, piv)
    return piv


def build_handpump(loc=(-1.55, -6.2)):
    root = empty("handpump_root", (loc[0], loc[1], 0))
    x, y = loc
    parts = []
    parts.append(cyl("pump_base", (x, y, 0.07), 0.58, 0.62, 0.14, mat("concrete"), verts=20))
    parts.append(cyl("pump_body", (x, y, 0.55), 0.085, 0.075, 0.85, mat("pump_green"), verts=14))
    parts.append(ball("pump_head", (x, y, 1.02), (0.11, 0.11, 0.09), mat("pump_green"), seed=2))
    # spout toward lane (-X) then down
    parts.append(beam("pump_spout", (x, y, 0.92), (x - 0.34, y, 0.90), 0.035, 0.032, mat("pump_green"), verts=10))
    parts.append(cyl("pump_nozzle", (x - 0.36, y, 0.80), 0.030, 0.034, 0.20, mat("pump_green"), verts=10))
    # handle lever angled up-back (+Y)
    parts.append(beam("pump_handle", (x, y + 0.02, 1.0), (x + 0.06, y + 0.78, 1.38), 0.028, 0.024, mat("iron_dark"), verts=10))
    parts.append(cyl("pump_grip", (x + 0.06, y + 0.80, 1.40), 0.032, 0.032, 0.20, mat("wood_dark"), verts=10, rot=(0, 0, math.pi / 2)))
    # bucket + puddle
    parts.append(lathe("pump_bucket", [(0.001, 0), (0.11, 0.01), (0.13, 0.22), (0.135, 0.24)], (x - 0.55, y + 0.35, 0.02), mat("steel"), segments=16))
    pud = cyl("puddle", (x - 0.42, y - 0.05, 0.025), 0.62, 0.62, 0.012, mat("puddle"), verts=22)
    parts.append(pud)
    for p in parts:
        if p.parent is None:
            parent_keep(p, root)
    return root


def build_bicycle(base_loc):
    """Roadster bicycle at world base_loc, forward = +Y, leaning +13 deg toward +X wall."""
    root = empty("bike_root", base_loc)
    wr, wb = 0.335, 1.08
    rear = v3((0, 0, wr)); front = v3((0, wb, wr))
    bb = v3((0, 0.42, wr + 0.02)); seat_t = v3((0, 0.30, wr + 0.52)); head_t = v3((0, 0.88, wr + 0.48))
    frame = mat("bike_teal")
    for (a, b) in [(rear, bb), (bb, seat_t), (seat_t, head_t), (bb, head_t), (seat_t, rear), (head_t, front)]:
        parent_keep(beam("bike_frame", a, b, 0.021, 0.021, frame, verts=8), root)
    for wc in (rear, front):
        parent_keep(torus("bike_tire", tuple(wc), wr - 0.03, 0.032, mat("tire"), rot=(0, math.pi / 2, 0), maj_seg=30, min_seg=10), root)
        parent_keep(torus("bike_rim", tuple(wc), wr - 0.055, 0.010, mat("steel"), rot=(0, math.pi / 2, 0), maj_seg=30, min_seg=6), root)
        parent_keep(cyl("bike_hub", tuple(wc), 0.028, 0.028, 0.07, mat("steel"), verts=10, rot=(math.pi / 2, 0, 0)), root)
        for i in range(8):
            a = i * math.pi / 4
            parent_keep(beam("bike_spoke", tuple(wc), tuple(wc + v3((0, math.cos(a), math.sin(a))) * (wr - 0.06)), 0.0035, 0.0035, mat("steel"), verts=5), root)
    parent_keep(ball("bike_seat", tuple(seat_t + v3((0, -0.03, 0.035))), (0.075, 0.13, 0.035), mat("hen_brown"), seed=4), root)
    parent_keep(beam("bike_hbar", (-0.21, 0.90, wr + 0.56), (0.21, 0.90, wr + 0.56), 0.016, 0.016, mat("steel"), verts=8), root)
    parent_keep(beam("bike_stem", tuple(head_t), (0, 0.90, wr + 0.55), 0.018, 0.018, frame, verts=8), root)
    parent_keep(box("bike_carrier", (0, 0.02, wr + 0.36), (0.20, 0.34, 0.02), mat("steel")), root)
    root.rotation_mode = 'QUATERNION'
    root.rotation_quaternion = Quaternion((0, 1, 0), math.radians(13))
    return root


def build_clothesline():
    p_a = v3((3.4, -3.55, 0)); p_b = v3((0.4, -3.55, 0))
    for p in (p_a, p_b):
        cyl("line_post", (p.x, p.y, 0.85), 0.04, 0.034, 1.7, mat("wood_pole"), verts=9)
    rope_a = p_a + v3((0, 0, 1.68)); rope_b = p_b + v3((0, 0, 1.68))
    mid = (rope_a + rope_b) / 2 + v3((0, 0, -0.13))
    beam("line_rope", rope_a, mid, 0.008, 0.008, mat("cloth_white"), verts=6)
    beam("line_rope", mid, rope_b, 0.008, 0.008, mat("cloth_white"), verts=6)
    # sari hanging (subdiv grid with wave)
    def wave_sari(u, vv):
        return v3((0, 0, 0.05 * math.sin(u * 9.0) * (1 - vv) + 0.02 * math.sin(u * 23.0 + vv * 4)))
    quad_uv("sari", [(rope_a.x - 0.75, rope_a.y, rope_a.z - 0.02), (rope_a.x + 0.05, rope_a.y, rope_a.z - 0.05),
                     (rope_a.x + 0.05, rope_a.y, rope_a.z - 1.45), (rope_a.x - 0.75, rope_a.y, rope_a.z - 1.42)],
            mat("cloth_sari"), u_rep=1.0, v_rep=1.0, subdiv=10, wave=wave_sari)
    quad_uv("garment", [(rope_b.x + 0.55, rope_b.y, rope_b.z - 0.02), (rope_b.x + 1.15, rope_b.y, rope_b.z - 0.04),
                        (rope_b.x + 1.15, rope_b.y, rope_b.z - 0.72), (rope_b.x + 0.55, rope_b.y, rope_b.z - 0.70)],
            mat("cloth_red"), u_rep=0.8, v_rep=0.8, subdiv=8,
            wave=lambda u, vv: v3((0, 0.015 * math.sin(u * 12), 0.03 * math.sin(u * 7) * (1 - vv))))


def build_pots_and_props():
    # clay pots cluster on veranda (world coords: hero house root at (5.2,0,0), front x=2.2)
    hp = (5.2, 0.0)
    prof_big = [(0.001, 0), (0.10, 0.01), (0.19, 0.10), (0.21, 0.22), (0.15, 0.36), (0.115, 0.40), (0.13, 0.44)]
    prof_med = [(0.001, 0), (0.08, 0.01), (0.15, 0.08), (0.16, 0.17), (0.11, 0.27), (0.09, 0.30), (0.10, 0.33)]
    lathe("pot_big", prof_big, (hp[0] - 2.85, 1.55, 0.60), mat("clay_pot"))
    lathe("pot_med", prof_med, (hp[0] - 2.55, 1.95, 0.60), mat("clay_pot"))
    lathe("pot_med2", prof_med, (hp[0] - 3.05, 1.95, 0.60), mat("clay_pot"))
    lathe("steel_glass", [(0.028, 0), (0.034, 0.005), (0.04, 0.09)], (hp[0] - 2.7, 1.3, 0.60), mat("steel"), segments=14)
    # firewood stack against north wall exterior (y = 2.3+)
    rr = random.Random(31)
    for row in range(3):
        for i in range(6 - row):
            yy = 2.55 + row * 0.0
            xx = 4.1 + i * 0.13 + row * 0.06
            zz = 0.12 + row * 0.115
            c = cyl("firewood", (xx, yy, zz), rr.uniform(0.045, 0.06), rr.uniform(0.045, 0.06), 0.95,
                    mat("wood_dark"), verts=10, rot=(math.pi / 2, 0, rr.uniform(-0.06, 0.06)))
    # tulsi pedestal near porch south end
    box("tulsi_base", (1.55, -2.35, 0.30), (0.42, 0.42, 0.60), mat("plaster_cream"), bevel=0.02)
    lathe("tulsi_pot", prof_med, (1.55, -2.35, 0.60), mat("clay_pot"))
    ball("tulsi_bush", (1.55, -2.35, 1.02), (0.20, 0.20, 0.17), mat("canopy_fine"), seed=8, jitter=0.15)
    # vegetable beds SE yard: soil ridges + leafy rows + marigolds
    for r_i, bx in enumerate((5.6, 6.3, 7.0)):
        box("veg_ridge", (bx, -2.9, 0.09), (0.5, 1.9, 0.18), mat("soil_dark"), bevel=0.06)
        for k in range(6):
            yy = -3.75 + k * 0.34
            ico("veg_leaf", (bx + rr.uniform(-0.12, 0.12), yy, 0.26), rr.uniform(0.10, 0.15),
                mat("canopy_fine"), scale=(1, 1, 0.7), jitter=0.25, seed=rr.randrange(999))
            if k % 2 == 0:
                ball("marigold_dot", (bx + rr.uniform(-0.18, 0.18), yy + 0.1, 0.34), (0.045, 0.045, 0.04),
                     mat("marigold_o" if r_i % 2 else "marigold_y"), seg=10, rings=8)
    # banana cluster NE corner
    for (bx, by, s) in [(8.35, 3.05, 1.0), (8.75, 2.55, 0.8), (8.15, 2.5, 0.7)]:
        cyl("banana_stem", (bx, by, 0.9 * s), 0.09 * s, 0.07 * s, 1.8 * s, mat("crop_green"), verts=10)
        for li in range(6):
            a = li * math.pi / 3 + rr.uniform(-0.3, 0.3)
            tip = (bx + math.cos(a) * 1.5 * s, by + math.sin(a) * 1.5 * s, 1.55 * s + rr.uniform(-0.2, 0.35))
            top = (bx, by, 1.85 * s)
            midp = ((top[0] + tip[0]) / 2, (top[1] + tip[1]) / 2, (top[2] + tip[2]) / 2 + 0.35 * s)
            quad_uv("banana_leaf", [top, (top[0] + math.cos(a + 0.35) * 0.3 * s, top[1] + math.sin(a + 0.35) * 0.3 * s, top[2] - 0.05),
                                    tip, (bx + math.cos(a - 0.35) * 0.3 * s, by + math.sin(a - 0.35) * 0.3 * s, 1.7 * s)],
                    mat("banana_leaf"), u_rep=1.2, v_rep=1.2)
    # banana bunch
    cic = 0
    for i in range(7):
        a = i * 2 * math.pi / 7
        ball("banana_fruit", (8.35 + 0.09 * math.cos(a), 3.05 + 0.09 * math.sin(a), 1.28), (0.035, 0.035, 0.09),
             mat("crop_wheat") if False else mat("marigold_y"), seg=8, rings=6)


def build_neighbourhood_extras():
    # haystack near N1
    cyl("hay_base", (-5.9, -2.2, 0.35), 0.95, 0.8, 0.7, mat("thatch"), verts=16)
    bpy.ops.mesh.primitive_cone_add(vertices=18, radius1=1.05, radius2=0.12, depth=1.7,
                                    end_fill_type='NGON', location=(-5.9, -2.2, 1.5))
    o = bpy.context.active_object; o.name = "haystack"; o.data.materials.append(mat("thatch"))
    # construction site extras at (5.0, 9.5): brick stack, sand heap, bamboo scaffold
    for r_i in range(4):
        for i in range(5):
            box("brick_pile", (3.1 + i * 0.24, 7.6 + (r_i % 2) * 0.13, 0.08 + r_i * 0.11),
                (0.21, 0.11, 0.09), mat("brick"), rot=(0, 0, 0.05 * ((i + r_i) % 3 - 1)))
    bpy.ops.mesh.primitive_cone_add(vertices=16, radius1=0.9, radius2=0.05, depth=0.75,
                                    end_fill_type='NGON', location=(3.6, 7.5, 0.37))
    o = bpy.context.active_object; o.name = "sand_heap"; o.data.materials.append(mat("soil_dark"))
    for px in (2.6, 4.2, 5.8, 7.4):
        cyl("scaffold_pole", (px, 6.9, 1.5), 0.035, 0.032, 3.0, mat("wood_pole"), verts=8)
    beam("scaffold_rail", (2.5, 6.9, 2.2), (7.5, 6.9, 2.2), 0.03, 0.03, mat("wood_pole"), verts=8)
    beam("scaffold_rail", (2.5, 6.9, 1.1), (7.5, 6.9, 1.1), 0.03, 0.03, mat("wood_pole"), verts=8)
    # electricity poles + sagging wires along lane west edge
    pole_tops = []
    for py in (-14, -2, 10, 22):
        x = -4.85
        cyl("pole", (x, py, 3.4), 0.09, 0.07, 6.8, mat("wood_dark"), verts=10)
        box("pole_arm", (x, py, 6.35), (0.08, 1.5, 0.09), mat("wood_dark"))
        pole_tops.append(((x, py - 0.62, 6.42), (x, py + 0.62, 6.42)))
    for a, b in zip(pole_tops[:-1], pole_tops[1:]):
        for k in (0, 1):
            pa, pb = v3(a[k]), v3(b[k])
            for s_i in range(3):
                u0, u1 = s_i / 3, (s_i + 1) / 3
                def sag(u):
                    p = pa.lerp(pb, u)
                    p.z -= 1.1 * 4 * u * (1 - u) * 0.28
                    return p
                beam("pole_wire", tuple(sag(u0)), tuple(sag(u1)), 0.008, 0.008, mat("iron_dark"), verts=5)
    # fields (large tinted planes slightly above terrain)
    quad_uv("field_e1", [(12, -16, 0.22), (30, -16, 0.22), (30, -2, 0.22), (12, -2, 0.22)], mat("crop_green"), u_rep=5, v_rep=4)
    quad_uv("field_e2", [(13, 6, 0.22), (31, 6, 0.22), (31, 20, 0.22), (13, 20, 0.22)], mat("crop_wheat"), u_rep=5, v_rep=4)
    quad_uv("field_w1", [(-30, 14, 0.22), (-13, 14, 0.22), (-13, 26, 0.22), (-30, 26, 0.22)], mat("crop_green"), u_rep=5, v_rep=4)
    # distant tree line north + sides
    rr = random.Random(77)
    for i, tx in enumerate(range(-26, 28, 4)):
        far_tree(f"far_tree{i}", (tx + rr.uniform(-1, 1), 33 + rr.uniform(-1.5, 1.5), ground_h(tx, 33)), seed=100 + i, s=rr.uniform(0.95, 1.3))
    for i, ty in enumerate(range(-24, 28, 6)):
        far_tree(f"far_tre_ew{i}", (26 + rr.uniform(-2, 2), ty, ground_h(26, ty)), seed=200 + i, s=rr.uniform(0.95, 1.3))
        far_tree(f"far_tre_ww{i}", (-25 + rr.uniform(-2, 2), ty + 2, ground_h(-25, ty)), seed=300 + i, s=rr.uniform(0.95, 1.3))


# ----------------------------------------------------------------- scatter

FOOTPRINTS = [  # (x0,x1,y0,y1) keep-out rects for grass/pebbles
    (-4.6, -1.4, -32, 30),       # lane
    (1.9, 8.6, -2.7, 2.7),       # hero house
    (-9.9, -5.3, -7.7, -3.3),    # N1
    (2.4, 7.6, 7.0, 12.0),       # N2 construction
    (-10.0, -5.6, 2.3, 6.7),     # N3 hut
    (-9.8, -5.0, 9.3, 13.7),     # N4
    (2.9, 8.1, -13.2, -8.8),     # N5
]


def in_keepout(x, y, pad=0.15):
    for (x0, x1, y0, y1) in FOOTPRINTS:
        if x0 - pad <= x <= x1 + pad and y0 - pad <= y <= y1 + pad:
            return True
    return False


def scatter_grass(count=2400):
    rr = random.Random(4242)
    verts, faces, cols = [], [], []
    def sample():
        if rr.random() < 0.45:    # denser in hero yard
            return rr.uniform(-0.7, 9.0), rr.uniform(-3.7, 3.7)
        return rr.uniform(-15, 15), rr.uniform(-26, 27)
    placed = 0
    tries = 0
    while placed < count and tries < count * 6:
        tries += 1
        x, y = sample()
        if in_keepout(x, y):
            continue
        z = ground_h(x, y)
        tint = rr.uniform(0.8, 1.2)
        base_c = (0.16 * tint, 0.26 * tint, 0.07 * tint)
        tip_c = (0.30 * tint, 0.42 * tint, 0.15 * tint)
        for _ in range(3):
            a = rr.uniform(0, 2 * math.pi)
            lean = rr.uniform(0.02, 0.10)
            h = rr.uniform(0.15, 0.29)
            w = 0.016
            dx, dy = math.cos(a), math.sin(a)
            px_, py_ = -dy, dx
            bx, by = x + rr.uniform(-0.05, 0.05), y + rr.uniform(-0.05, 0.05)
            bz = ground_h(bx, by)
            k = len(verts)
            verts += [(bx - px_ * w, by - py_ * w, bz), (bx + px_ * w, by + py_ * w, bz),
                      (bx + px_ * w * 0.25 + dx * lean, by + py_ * w * 0.25 + dy * lean, bz + h),
                      (bx - px_ * w * 0.25 + dx * lean, by - py_ * w * 0.25 + dy * lean, bz + h)]
            faces.append((k, k + 1, k + 2, k + 3))
            cols += [base_c, base_c, tip_c, tip_c]
        placed += 1
    me = bpy.data.meshes.new("grass")
    me.from_pydata(verts, [], faces)
    me.update()
    ca = me.color_attributes.new(name="Col", type='FLOAT_COLOR', domain='POINT')
    for i, c in enumerate(cols):
        ca.data[i].color = (*c, 1.0)
    gm = bpy.data.materials.new("grass_vcol")
    gm.use_nodes = True
    nt = gm.node_tree
    bsdf = nt.nodes["Principled BSDF"]
    bsdf.inputs["Roughness"].default_value = 1.0
    at = nt.nodes.new("ShaderNodeAttribute")
    at.attribute_name = "Col"
    nt.links.new(at.outputs["Color"], bsdf.inputs["Base Color"])
    me.materials.append(gm)
    o = link_obj(me, "grass_scatter")
    o.visible_shadow = False  # perf: 7k blades casting sun shadows dominates shadow rays
    log(f"grass tufts placed: {placed}")
    return o


def scatter_pebbles(count=170):
    rr = random.Random(555)
    # base low ico verts
    bpy.ops.mesh.primitive_ico_sphere_add(subdivisions=1, radius=1.0, location=(0, 0, -10))
    base = bpy.context.active_object
    bverts = [tuple(v.co) for v in base.data.vertices]
    bfaces = [tuple(p.vertices) for p in base.data.polygons]
    bpy.data.objects.remove(base, do_unlink=True)
    verts, faces = [], []
    placed = 0
    tries = 0
    while placed < count and tries < count * 8:
        tries += 1
        x, y = rr.uniform(-5.5, 3.0), rr.uniform(-18, 14)
        if abs(x + 3.0) < 1.35 and rr.random() < 0.55:
            pass  # allow some on lane
        elif in_keepout(x, y, pad=0.3):
            continue
        s = rr.uniform(0.03, 0.11)
        z = ground_h(x, y) + s * 0.3
        k = len(verts)
        for (vx, vy, vz) in bverts:
            verts.append((x + vx * s * rr.uniform(0.8, 1.3), y + vy * s, z + vz * s * 0.55))
        for f in bfaces:
            faces.append(tuple(k + i for i in f))
        placed += 1
    me = bpy.data.meshes.new("pebbles")
    me.from_pydata(verts, [], faces)
    me.update()
    o = link_obj(me, "pebble_scatter")
    o.visible_shadow = False
    me.materials.append(mat("stone_plinth"))
    return o


# ----------------------------------------------------------------- imported glTF props

def import_gltf_scaled(filepath, target_h, dest_center, yaw=0.0, hang_top=False):
    """Import glb, join meshes, scale to target height, place centre at dest_center
    (or top at dest_center if hang_top). Returns object."""
    before = set(bpy.data.objects)
    bpy.ops.import_scene.gltf(filepath=filepath)
    new_objs = [o for o in bpy.data.objects if o not in before]
    meshes = [o for o in new_objs if o.type == 'MESH']
    if not meshes:
        log("gltf import produced no meshes:", filepath)
        return None
    bpy.ops.object.select_all(action='DESELECT')
    for o in meshes:
        o.select_set(True)
    bpy.context.view_layer.objects.active = meshes[0]
    bpy.ops.object.join()
    obj = bpy.context.active_object
    bpy.context.view_layer.update()
    # world bbox from mesh verts
    mw = obj.matrix_world
    pts = [mw @ v.co for v in obj.data.vertices]
    mn = Vector((min(p.x for p in pts), min(p.y for p in pts), min(p.z for p in pts)))
    mx = Vector((max(p.x for p in pts), max(p.y for p in pts), max(p.z for p in pts)))
    h = max(mx.z - mn.z, 1e-6)
    s = target_h / h
    obj.scale = (s, s, s)
    bpy.context.view_layer.update()
    bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
    bpy.context.view_layer.update()
    mw = obj.matrix_world
    pts = [mw @ v.co for v in obj.data.vertices]
    mn = Vector((min(p.x for p in pts), min(p.y for p in pts), min(p.z for p in pts)))
    mx = Vector((max(p.x for p in pts), max(p.y for p in pts), max(p.z for p in pts)))
    centre = (mn + mx) / 2
    if hang_top:
        obj.location += v3(dest_center) - Vector((centre.x, centre.y, mx.z))
    else:
        obj.location += v3(dest_center) - Vector((centre.x, centre.y, mn.z))
    obj.rotation_euler = (obj.rotation_euler.x, obj.rotation_euler.y, yaw)
    bpy.context.view_layer.update()
    return obj


# ----------------------------------------------------------------- life: hens, birds, shadow man

def build_hen(name, loc, yaw, brown=False):
    root = empty(name + "_root", (loc[0], loc[1], 0))
    root.rotation_euler = (0, 0, yaw)
    m = mat("hen_brown" if brown else "hen_white")
    body = ball(name + "_body", (0, 0, 0.24), (0.11, 0.15, 0.12), m, seg=14, rings=10, seed=3)
    parent_keep(body, root)
    tail = cyl(name + "_tail", (0, -0.16, 0.34), 0.07, 0.02, 0.18, m, verts=10, rot=(0.7, 0, 0))
    parent_keep(tail, root)
    head_piv = empty(name + "_headpiv", (0, 0.13, 0.34))
    head = ball(name + "_head", (0, 0.16, 0.40), (0.045, 0.05, 0.045), m, seg=12, rings=9, seed=4)
    parent_keep(head, head_piv)
    beak = cyl(name + "_beak", (0, 0.215, 0.39), 0.014, 0.002, 0.045, mat("marigold_o"), verts=8, rot=(math.pi / 2, 0, 0))
    parent_keep(beak, head_piv)
    comb = ball(name + "_comb", (0, 0.155, 0.45), (0.018, 0.03, 0.025), mat("cloth_red"), seg=8, rings=6)
    parent_keep(comb, head_piv)
    parent_keep(head_piv, root)
    for sx in (-0.045, 0.045):
        leg = cyl(name + "_leg", (sx, 0.01, 0.08), 0.008, 0.008, 0.16, mat("marigold_y"), verts=6)
        parent_keep(leg, root)
    for _o in (body, tail, head, beak, comb):
        _o.visible_shadow = False
    return root, head_piv


def build_bird(name, seed=0):
    root = empty(name + "_root", (0, 0, 0))
    body = cyl(name + "_body", (0, 0, 0), 0.035, 0.012, 0.42, mat("iron_dark"), verts=8, rot=(math.pi / 2, 0, 0))
    parent_keep(body, root)
    body.visible_shadow = False
    wings = []
    for sgn in (-1, 1):
        piv = empty(name + "_wingpiv", (sgn * 0.03, 0.02, 0.02))
        verts = [(0, 0.10, 0), (sgn * 0.62, 0.16, 0), (sgn * 0.66, -0.06, 0), (0, -0.10, 0)]
        me = bpy.data.meshes.new(name + "_wing")
        me.from_pydata(verts, [], [(0, 1, 2, 3)])
        me.update()
        w = link_obj(me, name + "_wing")
        me.materials.append(mat("iron_dark"))
        w.visible_shadow = False
        parent_keep(w, piv)
        parent_keep(piv, root)
        wings.append((piv, sgn))
    return root, wings


def build_shadow_man():
    """Camera-invisible walking man (shadow + GI only) synced to POV camera."""
    root = empty("man_root", (0, 0, 0))
    bob = empty("man_bob", (0, 0, 0))
    parent_keep(bob, root)
    m = mat("shadow_man")
    torso = cyl("man_torso", (0, 0, 1.18), 0.145, 0.175, 0.62, m, verts=12)
    parent_keep(torso, bob)
    shoulders = ball("man_shoulders", (0, 0, 1.46), (0.21, 0.11, 0.10), m, seg=14, rings=10)
    parent_keep(shoulders, bob)
    hips = ball("man_hips", (0, 0, 0.92), (0.16, 0.11, 0.11), m, seg=14, rings=10)
    parent_keep(hips, bob)
    head = ball("man_head", (0, 0.01, 1.66), (0.095, 0.105, 0.115), m, seg=16, rings=12)
    parent_keep(head, bob)
    neck = cyl("man_neck", (0, 0, 1.54), 0.045, 0.05, 0.10, m, verts=10)
    parent_keep(neck, bob)
    legs = []
    for sgn in (-1, 1):
        piv = empty("man_legpiv", (sgn * 0.095, 0, 0.92))
        leg = cyl("man_leg", (sgn * 0.095, 0, 0.46), 0.058, 0.075, 0.92, m, verts=10)
        parent_keep(leg, piv)
        foot = box("man_foot", (sgn * 0.095, 0.06, 0.03), (0.09, 0.24, 0.05), m)
        parent_keep(foot, piv)
        parent_keep(piv, bob)
        legs.append((piv, sgn))
    arms = []
    for sgn in (-1, 1):
        piv = empty("man_armpiv", (sgn * 0.215, 0, 1.44))
        arm = cyl("man_arm", (sgn * 0.23, 0.01, 1.13), 0.042, 0.055, 0.62, m, verts=10)
        parent_keep(arm, piv)
        parent_keep(piv, bob)
        arms.append((piv, sgn))
    for o in bpy.data.objects:
        if o.name.startswith("man_") and o.type == 'MESH':
            o.visible_camera = False
            o.visible_diffuse = False
            o.visible_glossy = False
            o.visible_transmission = False
            o.visible_volume_scatter = False
            o.visible_shadow = True
    return root, bob, legs, arms


# ----------------------------------------------------------------- camera path + animation

# world ground z at (x,y): flat-ish lane/yard (terrain fn) + porch lift handled separately
POS_KEYS = [
    (0.0, Vector((-3.30, -15.5, 0))),
    (3.0, Vector((-3.10, -11.0, 0))),
    (6.0, Vector((-2.90, -6.5, 0))),
    (8.2, Vector((-2.40, -3.2, 0))),
    (9.8, Vector((-1.40, -2.0, 0))),
    (11.0, Vector((-0.60, -1.60, 0))),
    (12.4, Vector((0.30, -1.20, 0))),
    (13.8, Vector((0.15, -0.45, 0))),
    (15.0, Vector((0.75, 0.05, 0))),
    (15.9, Vector((1.85, 0.08, 0))),
    (16.8, Vector((3.05, 0.05, 0))),
    (18.0, Vector((4.35, 0.15, 0))),
]
# gaze targets (world points looked at)
TGT_KEYS = [
    (0.0, Vector((-4.6, -6.0, 1.6))),
    (2.6, Vector((-6.8, -7.5, 1.7))),
    (4.6, Vector((-1.6, -6.2, 1.0))),
    (6.4, Vector((-3.2, -2.0, 1.5))),
    (8.4, Vector((0.6, -1.3, 1.5))),
    (10.2, Vector((2.2, -0.2, 1.8))),
    (11.8, Vector((1.6, 0.8, 1.8))),
    (13.6, Vector((0.85, 2.0, 2.45))),
    (14.9, Vector((2.2, 0.1, 1.9))),
    (16.4, Vector((4.4, -0.3, 1.75))),
    (18.0, Vector((6.55, -0.15, 1.75))),
]
EYE = 1.65


def porch_lift(t):
    """Eye rises 0.48 m stepping onto veranda (t 15.1..16.0), stays up inside."""
    return 0.60 * smoothstep(14.2, 15.2, t)


def path_state(t):
    """Returns (pos=eye world, dist=smoothed travel distance for stride phase)."""
    p = catmull(POS_KEYS, t)
    gz = ground_h(p.x, p.y)
    # blend terrain eye base to flat 0 near plot (terrain fn already flattens; keep fn)
    eye_z = gz + EYE + porch_lift(t)
    return Vector((p.x, p.y, eye_z))


def bake_animation(cam, gate_piv, door_piv, swing_piv, hen1, hen2, birds, man, lantern_piv=None):
    sc = bpy.context.scene
    sc.frame_start, sc.frame_end = 1, FRAMES
    man_root, man_bob, man_legs, man_arms = man
    # pre-integrate distance for stride phase
    dist_at = {}
    dacc = 0.0
    prev = path_state(0.0)
    samples = {}
    for f in range(1, FRAMES + 1):
        t = (f - 1) / FPS
        p = path_state(t)
        samples[f] = p
    for f in range(1, FRAMES + 1):
        p = samples[f]
        if f > 1:
            step = (Vector((p.x, p.y, 0)) - Vector((prev.x, prev.y, 0))).length
            dacc += step
        dist_at[f] = dacc
        prev = p
    total_dist = dacc
    log(f"camera path length ~{total_dist:.1f} m")
    for f in range(1, FRAMES + 1):
        t = (f - 1) / FPS
        p = samples[f]
        p_prev = samples[max(1, f - 2)]
        speed = (p - p_prev).length * FPS / 2 if f > 2 else 0.0
        walk_amt = min(1.0, speed / 1.1)
        dist = dist_at[f]
        stride_phase = 2 * math.pi * dist / 0.72
        bob = walk_amt * (0.028 * math.sin(stride_phase) + 0.006 * math.sin(t * 7.3 + 1.0))
        sway = walk_amt * 0.018 * math.sin(stride_phase * 0.5)
        eye = p + Vector((sway * 0.4, 0, bob))
        tgt = eased_keys(TGT_KEYS, t)
        # handheld micro wander
        wander_yaw = math.radians(0.55) * (math.sin(t * 0.9) + 0.5 * math.sin(t * 2.17 + 2.0)) * (0.4 + 0.6 * walk_amt)
        wander_pitch = math.radians(0.35) * (math.sin(t * 1.31 + 0.7) + 0.5 * math.sin(t * 2.9)) * (0.4 + 0.6 * walk_amt)
        roll = walk_amt * math.radians(0.85) * math.sin(stride_phase * 0.5 + 0.4) + math.radians(0.25) * math.sin(t * 1.7)
        direction = tgt - eye
        q_track = direction.to_track_quat('-Z', 'Y')
        q_off = Euler((wander_pitch, wander_yaw, roll), 'XYZ').to_quaternion()
        cam.location = eye
        cam.rotation_mode = 'QUATERNION'
        cam.rotation_quaternion = q_track @ q_off
        cam.keyframe_insert("location", frame=f)
        cam.keyframe_insert("rotation_quaternion", frame=f)
        # shadow man follows feet (ground, no porch lift blend before threshold: use eye minus EYE minus bob approx via p)
        feet_z = p.z - EYE  # porch_lift included in p.z via eye base — man stands on same surface
        man_root.location = (p.x, p.y, feet_z)
        vel = Vector((p.x - p_prev.x, p.y - p_prev.y, 0))
        if vel.length > 1e-5:
            man_yaw = math.atan2(vel.x, vel.y)
        else:
            man_yaw = man_root.rotation_euler.z
        man_root.rotation_mode = 'XYZ'
        man_root.rotation_euler = (0, 0, man_yaw)
        man_root.keyframe_insert("location", frame=f)
        man_root.keyframe_insert("rotation_euler", frame=f)
        man_bob.location = (0, 0, bob * 0.9)
        man_bob.keyframe_insert("location", frame=f)
        swing_s = math.sin(stride_phase)
        for (piv, sgn) in man_legs:
            piv.rotation_mode = 'XYZ'
            piv.rotation_euler = (sgn * 0.48 * swing_s * walk_amt, 0, 0)
            piv.keyframe_insert("rotation_euler", frame=f)
        for (piv, sgn) in man_arms:
            piv.rotation_mode = 'XYZ'
            piv.rotation_euler = (-sgn * 0.38 * swing_s * walk_amt, 0, sgn * 0.06)
            piv.keyframe_insert("rotation_euler", frame=f)
        # gate + door
        g_ang = -1.78 * smoothstep(10.0, 11.6, t)
        gate_piv.rotation_mode = 'XYZ'
        gate_piv.rotation_euler = (0, 0, g_ang)
        gate_piv.keyframe_insert("rotation_euler", frame=f)
        d_ang = 1.92 * smoothstep(15.7, 16.9, t)
        door_piv.rotation_mode = 'XYZ'
        door_piv.rotation_euler = (0, 0, d_ang)
        door_piv.keyframe_insert("rotation_euler", frame=f)
        # swing
        if swing_piv:
            swing_piv.rotation_mode = 'XYZ'
            swing_piv.rotation_euler = (0.055 * math.sin(t * 1.85 + 0.5), 0, 0.02 * math.sin(t * 1.3))
            swing_piv.keyframe_insert("rotation_euler", frame=f)
        # hens pecking
        for (hpiv, phase) in ((hen1, 0.0), (hen2, 2.1)):
            peck = 0.62 * (max(0.0, math.sin(t * 2.4 + phase)) ** 5)
            hpiv.rotation_mode = 'XYZ'
            hpiv.rotation_euler = (peck, 0, 0.12 * math.sin(t * 0.4 + phase))
            hpiv.keyframe_insert("rotation_euler", frame=f)
        # lantern sway
        if lantern_piv:
            lantern_piv.rotation_mode = 'XYZ'
            lantern_piv.rotation_euler = (0.03 * math.sin(t * 1.4 + 1.2), 0.02 * math.sin(t * 1.1), 0)
            lantern_piv.keyframe_insert("rotation_euler", frame=f)
        # birds crossing NE sky early
        for (broot, wings, offs) in birds:
            u = min(1.0, max(0.0, (t - 1.5 - offs) / 13.0))
            broot.location = Vector((-26 + 52 * u, 24 + offs * 2.0 + 3 * math.sin(t * 0.8), 16.5 + offs * 1.3 + 0.6 * math.sin(t * 1.3 + offs)))
            broot.rotation_mode = 'XYZ'
            broot.rotation_euler = (0, 0, math.radians(-90) + 0.15 * math.sin(t * 0.9))
            broot.keyframe_insert("location", frame=f)
            broot.keyframe_insert("rotation_euler", frame=f)
            flap = 0.62 * math.sin(t * 9.0 + offs * 3.0)
            for (wpiv, sgn) in wings:
                wpiv.rotation_mode = 'XYZ'
                wpiv.rotation_euler = (0, sgn * flap, 0)
                wpiv.keyframe_insert("rotation_euler", frame=f)
    log("animation baked:", FRAMES, "frames")


# ----------------------------------------------------------------- world + lights

SUN_DIR_TO_SUN = Vector((-38, -16, 13)).normalized()


def build_world_and_lights():
    sc = bpy.context.scene
    world = bpy.data.worlds.new("World")
    sc.world = world
    world.use_nodes = True
    nt = world.node_tree
    bg = nt.nodes["Background"]
    # Cheap gradient sky (Nishita cost ~30% of render): Generated dir -> ramp + sun glow/disc
    tc = nt.nodes.new("ShaderNodeTexCoord")
    sep = nt.nodes.new("ShaderNodeSeparateXYZ")
    nt.links.new(tc.outputs["Generated"], sep.inputs["Vector"])
    remap = nt.nodes.new("ShaderNodeMapRange")
    remap.inputs["From Min"].default_value = -0.08
    remap.inputs["From Max"].default_value = 0.65
    remap.inputs["To Min"].default_value = 0.0
    remap.inputs["To Max"].default_value = 1.0
    nt.links.new(sep.outputs["Z"], remap.inputs["Value"])
    ramp = nt.nodes.new("ShaderNodeValToRGB")
    ramp.color_ramp.elements[0].position = 0.0
    ramp.color_ramp.elements[0].color = (0.85, 0.60, 0.36, 1.0)
    ramp.color_ramp.elements[1].position = 1.0
    ramp.color_ramp.elements[1].color = (0.16, 0.30, 0.62, 1.0)
    e_mid = ramp.color_ramp.elements.new(0.38)
    e_mid.color = (0.45, 0.58, 0.80, 1.0)
    nt.links.new(remap.outputs["Result"], ramp.inputs["Fac"])
    comb = nt.nodes.new("ShaderNodeCombineXYZ")
    comb.inputs["X"].default_value = SUN_DIR_TO_SUN.x
    comb.inputs["Y"].default_value = SUN_DIR_TO_SUN.y
    comb.inputs["Z"].default_value = SUN_DIR_TO_SUN.z
    dot = nt.nodes.new("ShaderNodeVectorMath"); dot.operation = 'DOT_PRODUCT'
    nt.links.new(tc.outputs["Generated"], dot.inputs[0])
    nt.links.new(comb.outputs["Vector"], dot.inputs[1])
    mx = nt.nodes.new("ShaderNodeMath"); mx.operation = 'MAXIMUM'; mx.inputs[1].default_value = 0.0
    nt.links.new(dot.outputs["Value"], mx.inputs[0])
    p1 = nt.nodes.new("ShaderNodeMath"); p1.operation = 'POWER'; p1.inputs[1].default_value = 180.0
    nt.links.new(mx.outputs["Value"], p1.inputs[0])
    p2 = nt.nodes.new("ShaderNodeMath"); p2.operation = 'POWER'; p2.inputs[1].default_value = 10.0
    nt.links.new(mx.outputs["Value"], p2.inputs[0])
    m1 = nt.nodes.new("ShaderNodeMath"); m1.operation = 'MULTIPLY'; m1.inputs[1].default_value = 3.0
    nt.links.new(p1.outputs["Value"], m1.inputs[0])
    m2 = nt.nodes.new("ShaderNodeMath"); m2.operation = 'MULTIPLY'; m2.inputs[1].default_value = 0.35
    nt.links.new(p2.outputs["Value"], m2.inputs[0])
    gs = nt.nodes.new("ShaderNodeMath"); gs.operation = 'ADD'
    nt.links.new(m1.outputs["Value"], gs.inputs[0]); nt.links.new(m2.outputs["Value"], gs.inputs[1])
    gcol = nt.nodes.new("ShaderNodeCombineRGB")
    for sock in ("R", "G", "B"):
        nt.links.new(gs.outputs["Value"], gcol.inputs[sock])
    sunmix = nt.nodes.new("ShaderNodeMixRGB"); sunmix.blend_type = 'MULTIPLY'; sunmix.inputs[0].default_value = 1.0
    sunmix.inputs[2].default_value = (1.0, 0.62, 0.30, 1.0)
    nt.links.new(gcol.outputs["Image"], sunmix.inputs[1])
    addn = nt.nodes.new("ShaderNodeMixRGB"); addn.blend_type = 'ADD'; addn.inputs[0].default_value = 1.0
    nt.links.new(ramp.outputs["Color"], addn.inputs[1])
    nt.links.new(sunmix.outputs["Color"], addn.inputs[2])
    nt.links.new(addn.outputs["Color"], bg.inputs["Color"])
    bg.inputs["Strength"].default_value = 1.05
    # sun light
    sun_data = bpy.data.lights.new("Sun", 'SUN')
    sun_data.energy = 6.2
    sun_data.color = (1.0, 0.72, 0.44)
    sun_data.angle = math.radians(1.6)
    sun = bpy.data.objects.new("Sun", sun_data)
    bpy.context.collection.objects.link(sun)
    sun.location = SUN_DIR_TO_SUN * 60
    direction = Vector((0, 0, 0)) - sun.location
    sun.rotation_mode = 'QUATERNION'
    sun.rotation_quaternion = direction.to_track_quat('-Z', 'Y')
    # interior bulb light (hero house local -> world: house root at (5.2,0,0), bulb local (-0.2,0.15, 0.5+2.42))
    bulb_data = bpy.data.lights.new("BulbLight", 'POINT')
    bulb_data.energy = 38.0
    bulb_data.color = (1.0, 0.74, 0.45)
    bulb_data.shadow_soft_size = 0.08
    bulb_data.use_custom_distance = True
    bulb_data.cutoff_distance = 9.0
    bulb = bpy.data.objects.new("BulbLight", bulb_data)
    bpy.context.collection.objects.link(bulb)
    bulb.location = (5.2 - 0.2, 0.15, 0.5 + 2.42)
    # lantern warm glow on veranda
    lant_data = bpy.data.lights.new("LanternGlow", 'POINT')
    lant_data.energy = 5.0
    lant_data.color = (1.0, 0.66, 0.34)
    lant_data.shadow_soft_size = 0.05
    lant_data.use_custom_distance = True
    lant_data.cutoff_distance = 6.0
    lant_data.use_shadow = False
    lant = bpy.data.objects.new("LanternGlow", lant_data)
    bpy.context.collection.objects.link(lant)
    lant.location = (5.2 - 4.35, 1.55, 0.5 + 2.30)
    return sun


# ----------------------------------------------------------------- extra hero props in world space

def build_swing(tree_loc):
    """Rope swing hanging from a branch over the yard (hero tree at (0.1,2.7))."""
    attach = v3((tree_loc[0] + 0.85, tree_loc[1] - 0.95, 3.05))
    piv = empty("swing_piv", tuple(attach))
    rope_len = 1.85
    seat_z = attach.z - rope_len
    for sx in (-0.22, 0.22):
        r = beam("swing_rope", tuple(attach + v3((sx, 0, 0))), (attach.x + sx, attach.y, attach.z - rope_len),
                 0.014, 0.014, mat("wood_dark"), verts=7)
        parent_keep(r, piv)
    seat = box("swing_seat", (attach.x, attach.y, seat_z), (0.62, 0.18, 0.045), mat("wood"), bevel=0.012)
    parent_keep(seat, piv)
    return piv


def build_neighbours():
    # N1 flat-roof across lane (front east: yaw PI)
    parts, _, _ = build_house("N1", w=5.2, d=4.2, wall_h=2.9, roof='flat', wall_mat_name="plaster_blue",
                              windows_front=2, windows_side=1)
    place_parts(parts, (-7.6, -5.5, ground_h(-7.6, -5.5) - 0.18), math.pi)
    cyl("N1_tank", (-7.6 - 1.2, -5.5 + 1.0, ground_h(-7.6, -5.5) - 0.18 + 0.5 + 2.9 + 0.18 + 0.55),
        0.55, 0.55, 1.1, mat("black_plastic"), verts=18)
    # N2 under construction (brick, no roof)
    parts, _, _ = build_house("N2", w=5.0, d=4.4, wall_h=2.3, roof='none', wall_mat_name="brick",
                              windows_front=2, windows_side=0)
    place_parts(parts, (5.0, 9.5, ground_h(5.0, 9.5) - 0.18), 0.0)
    # N3 thatched hut across lane
    parts, _, _ = build_house("N3", w=4.4, d=3.6, wall_h=2.3, roof='thatch', wall_mat_name="mud_wall",
                              windows_front=1, windows_side=0)
    place_parts(parts, (-7.8, 4.5, ground_h(-7.8, 4.5) - 0.18), math.pi)
    # N4 tile house north across lane
    parts, _, _ = build_house("N4", w=5.6, d=4.4, wall_h=2.95, roof='tile', wall_mat_name="plaster_cream",
                              windows_front=2, windows_side=1)
    place_parts(parts, (-7.4, 11.5, ground_h(-7.4, 11.5) - 0.18), math.pi)
    # N5 flat house south-east far
    parts, _, _ = build_house("N5", w=5.4, d=4.2, wall_h=2.9, roof='flat', wall_mat_name="plaster",
                              windows_front=2, windows_side=0)
    place_parts(parts, (5.5, -11.0, ground_h(5.5, -11.0) - 0.18), 0.0)


# ----------------------------------------------------------------- build all

def build_all():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    mats()
    # extra mats referenced earlier
    M("puddle", color=(0.16, 0.14, 0.11), rough=0.18, metal=0.0)
    M("plastic_red", color=(0.62, 0.10, 0.08), rough=0.5)
    M("banana_leaf", color=(0.85, 0.95, 0.8), rough=0.9, tex="canopy.png", bump="canopy_bump.png",
      uv_mode=True, tint=(0.6, 0.85, 0.5), bump_strength=0.5, repeat_m=1.4)

    log("L0 terrain/sky")
    build_terrain()
    build_world_and_lights()

    log("L1 hero house + interior")
    hero_parts, hero_door_piv, porch_info = build_house(
        "hero", w=6.0, d=4.6, wall_h=3.05, roof='tile', wall_mat_name="plaster",
        porch=True, windows_front=2, windows_side=1, hero=True)
    place_parts(hero_parts, (5.2, 0.0, 0.0), 0.0)
    int_parts = build_interior("hero", 6.0, 4.6, 0.5)
    place_parts(int_parts, (5.2, 0.0, 0.0), 0.0)

    log("L2 garden: fence/gate/tree/swing/props")
    gate_piv = build_fence_and_gate()
    build_handpump()
    tree_root, _ = build_tree("mango", (0.1, 2.7, ground_h(0.1, 2.7)), trunk_h=3.4, canopy_r=2.75, seed=3)
    swing_piv = build_swing((0.1, 2.7))
    build_clothesline()
    build_pots_and_props()
    # bicycle leaning on veranda west wall (world: wall face x=2.08, porch floor top z=0.60)
    build_bicycle((5.2 - 3.30, -2.05, 0.60))
    # papaya tree SE yard (slim trunk + sparse top cards via tree builder small)
    build_tree("papaya", (8.55, -3.15, ground_h(8.55, -3.15)), trunk_h=2.5, canopy_r=1.5, seed=21, leaf_cards=70)

    log("L3 neighbourhood + scatter")
    build_neighbours()
    build_neighbourhood_extras()
    scatter_grass(2400)
    scatter_pebbles(170)

    log("L4 life: hens, birds, imported props, shadow man")
    hen1_root, hen1_head = build_hen("hen1", (1.15, 1.75), yaw=0.7, brown=False)
    hen2_root, hen2_head = build_hen("hen2", (1.55, 2.15), yaw=-0.9, brown=True)
    birds = []
    for i in range(3):
        broot, bwings = build_bird(f"bird{i}", seed=i)
        birds.append((broot, bwings, i * 0.7))
    # lantern hanging at veranda beam near door north side
    lantern = import_gltf_scaled(os.path.join(MODELDIR, "Lantern.glb"), target_h=0.46,
                                 dest_center=(5.2 - 4.55, 1.55, 0.5 + 2.42), hang_top=True)
    lantern_piv = None
    if lantern:
        lantern_piv = empty("lantern_piv", (5.2 - 4.55, 1.55, 0.5 + 2.42))
        parent_keep(lantern, lantern_piv)
        # hook cord up to porch beam
        beam("lantern_cord", (5.2 - 4.55, 1.55, 0.5 + 2.42), (5.2 - 4.55, 1.55, porch_info["p_edge_z"] - 0.06),
             0.008, 0.008, mat("iron_dark"), verts=6)
        glow = ball("lantern_glowCore", (5.2 - 4.55, 1.55, 0.5 + 2.30), (0.05, 0.05, 0.07), mat("bulb"), seg=10, rings=8)
        parent_keep(glow, lantern_piv)
    # duck by hand-pump puddle
    duck = import_gltf_scaled(os.path.join(MODELDIR, "Duck.glb"), target_h=0.30,
                              dest_center=(-2.02, -6.45, 0.03), yaw=2.4)
    man = build_shadow_man()

    log("L5 camera + animation")
    cam_data = bpy.data.cameras.new("POVCam")
    cam_data.lens = 26.0
    cam_data.sensor_width = 36.0
    cam_data.clip_start = 0.05
    cam_data.clip_end = 400.0
    cam = bpy.data.objects.new("POVCam", cam_data)
    bpy.context.collection.objects.link(cam)
    bpy.context.scene.camera = cam
    bake_animation(cam, gate_piv, hero_door_piv, swing_piv, hen1_head, hen2_head, birds, man, lantern_piv)

    # render settings (defaults; render_video.py may override)
    sc = bpy.context.scene
    sc.frame_start, sc.frame_end = 1, FRAMES
    sc.render.fps = FPS
    sc.render.resolution_x, sc.render.resolution_y = 640, 360
    sc.render.resolution_percentage = 100
    sc.render.engine = 'CYCLES'
    cy = sc.cycles
    cy.samples = 10
    cy.use_adaptive_sampling = True
    cy.adaptive_threshold = 0.16
    cy.use_denoising = True
    cy.denoiser = 'OPENIMAGEDENOISE'
    cy.max_bounces = 5
    cy.diffuse_bounces = 2
    cy.glossy_bounces = 1
    cy.transmission_bounces = 1
    cy.transparent_max_bounces = 3
    cy.caustics_reflective = False
    cy.caustics_refractive = False
    cy.clamp_indirect = 5.0
    for _tgt in (sc.render, sc.cycles):
        try:
            _tgt.use_persistent_data = True
        except Exception:
            pass
    try:
        sc.cycles.use_light_tree = False
    except Exception:
        pass
    sc.render.use_motion_blur = True
    sc.render.motion_blur_shutter = 0.22
    sc.view_settings.view_transform = 'Filmic'
    sc.view_settings.look = 'Medium Contrast'
    sc.view_settings.exposure = -0.02
    log("build complete. objects:", len(bpy.data.objects))
    return sc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frame", default=None, help="still frame(s) after build, e.g. 200 or 200,340,420")
    ap.add_argument("--samples", type=int, default=None)
    ap.add_argument("--res", default=None, help="WIDTHxHEIGHT")
    ap.add_argument("--save", default=os.path.join(OUTDIR, "village_scene.blend"))
    ap.add_argument("--no-save", action="store_true")
    args = ap.parse_args()
    os.makedirs(OUTDIR, exist_ok=True)
    sc = build_all()
    if not args.no_save:
        os.makedirs(os.path.dirname(args.save), exist_ok=True)
        bpy.ops.file.pack_all()
        bpy.ops.wm.save_as_mainfile(filepath=args.save)
        log("saved", args.save, f"({os.path.getsize(args.save)/1e6:.1f} MB)")
    if args.frame:
        if args.samples:
            sc.cycles.samples = args.samples
        if args.res:
            w, h = args.res.split("x")
            sc.render.resolution_x, sc.render.resolution_y = int(w), int(h)
        frame_list = [int(x) for x in str(args.frame).split(",")]
        still_dir = os.path.join(OUTDIR, "stills")
        os.makedirs(still_dir, exist_ok=True)
        import time
        for fr in frame_list:
            sc.frame_set(fr)
            sc.render.filepath = os.path.join(still_dir, f"frame_{fr:04d}.png")
            t0 = time.time()
            bpy.ops.render.render(write_still=True)
            log(f"still frame {fr} rendered in {time.time()-t0:.1f}s -> {sc.render.filepath}")


if __name__ == "__main__":
    main()

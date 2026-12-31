#!/usr/bin/env python3
"""Japanese neighbourhood street, first-person POV walk. Blender 4.2 / bpy.
Overcast late-afternoon, full 360deg street: both sidewalks, shops, vending
machines, utility poles+wires, tactile paving, kei vehicles, bicycles,
pedestrians (CesiumMan, CC BY 4.0), signs with real Japanese text (IPAexG).
Usage: python build_japan.py --frame 1,150,300 --samples 12 --res 640x360 [--save]
Run with: LD_LIBRARY_PATH=stublibs .venv/bin/python build_japan.py ...
"""
import math
import os
import random
import sys
import time

import bpy
from mathutils import Matrix, Quaternion, Vector

bpy.ops.wm.read_factory_settings(use_empty=True)

ROOT = os.path.dirname(os.path.abspath(__file__))
TEX = os.path.join(ROOT, "assets", "textures")
TEXAI = os.path.join(ROOT, "assets", "textures_ai")
GLB = os.path.join(ROOT, "assets", "models", "CesiumMan.glb")
OUT = os.path.join(ROOT, "output")
FPS = 20
FRAMES = 300  # refinement: 15 s clip
SEEDR = random.Random(42)

# ---------------------------------------------------------------- collections
COLL_NAMES = ["ENVIRONMENT", "BUILDINGS", "STREET_ASSETS", "VEHICLES",
              "PEDESTRIANS", "VEGETATION", "LIGHTING", "CAMERA", "BACKGROUND"]
COLL = {}
for _n in COLL_NAMES:
    COLL[_n] = bpy.data.collections.new(_n)
    bpy.context.scene.collection.children.link(COLL[_n])


def to_coll(obj, name):
    for c in list(obj.users_collection):
        c.objects.unlink(obj)
    COLL[name].objects.link(obj)
    return obj


def srgb(c):
    def f(v):
        return v / 12.92 if v <= 0.04045 else ((v + 0.055) / 1.055) ** 2.4
    return tuple(f(v) for v in c)


# ---------------------------------------------------------------- materials
_MATS = {}
_IMGS = {}


def _img(name, bump=False):
    key = name + ("#bump" if bump else "")
    if key in _IMGS:
        return _IMGS[key]
    for _dir in (TEXAI, TEX):
        _p = os.path.join(_dir, name + ".png")
        if os.path.exists(_p):
            im = bpy.data.images.load(_p)
            break
    else:
        im = bpy.data.images.load(os.path.join(TEX, name + ".png"))
    im.colorspace_settings.name = "Non-Color" if bump else "sRGB"
    _IMGS[key] = im
    return im


def tex_mat(name, tex, tile=1.0, rough=0.85, metal=0.0, bump=None, bump_s=0.18,
            emission=0.0, tint=None, rough_map=None):
    """tile = texture repeats per UV metre (i.e. 1/world_tile_size)."""
    if name in _MATS:
        return _MATS[name]
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    nt = m.node_tree
    bsdf = nt.nodes["Principled BSDF"]
    bsdf.inputs["Roughness"].default_value = rough
    bsdf.inputs["Metallic"].default_value = metal
    tc = nt.nodes.new("ShaderNodeTexCoord")
    mp = nt.nodes.new("ShaderNodeMapping")
    mp.inputs["Scale"].default_value = (tile, tile, tile)
    itp = nt.nodes.new("ShaderNodeTexImage")
    itp.image = _img(tex)
    itp.extension = "REPEAT"
    nt.links.new(tc.outputs["UV"], mp.inputs["Vector"])
    nt.links.new(mp.outputs["Vector"], itp.inputs["Vector"])
    if tint is not None:
        mix = nt.nodes.new("ShaderNodeMixRGB")
        mix.blend_type = "MULTIPLY"
        mix.inputs["Fac"].default_value = 1.0
        mix.inputs["Color2"].default_value = (*srgb(tint), 1.0)
        nt.links.new(itp.outputs["Color"], mix.inputs["Color1"])
        nt.links.new(mix.outputs["Color"], bsdf.inputs["Base Color"])
    else:
        nt.links.new(itp.outputs["Color"], bsdf.inputs["Base Color"])
    if emission > 0:
        nt.links.new(itp.outputs["Color"], bsdf.inputs["Emission Color"])
        bsdf.inputs["Emission Strength"].default_value = emission
    if bump:
        btp = nt.nodes.new("ShaderNodeTexImage")
        btp.image = _img(bump, bump=True)
        btp.extension = "REPEAT"
        nt.links.new(mp.outputs["Vector"], btp.inputs["Vector"])
        bp = nt.nodes.new("ShaderNodeBump")
        bp.inputs["Strength"].default_value = bump_s
        bp.inputs["Distance"].default_value = 0.04
        nt.links.new(btp.outputs["Color"], bp.inputs["Height"])
        nt.links.new(bp.outputs["Normal"], bsdf.inputs["Normal"])
    if rough_map:
        rtp = nt.nodes.new("ShaderNodeTexImage")
        rtp.image = _img(rough_map, bump=True)
        rtp.extension = "REPEAT"
        nt.links.new(mp.outputs["Vector"], rtp.inputs["Vector"])
        nt.links.new(rtp.outputs["Color"], bsdf.inputs["Roughness"])
    _MATS[name] = m
    return m


def col_mat(name, rgb, rough=0.85, metal=0.0, emission=0.0, alpha=1.0, bump=None, bump_s=0.2):
    if name in _MATS:
        return _MATS[name]
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    b = m.node_tree.nodes["Principled BSDF"]
    b.inputs["Base Color"].default_value = (*srgb(rgb), 1.0)
    b.inputs["Roughness"].default_value = rough
    b.inputs["Metallic"].default_value = metal
    b.inputs["Alpha"].default_value = alpha
    if emission > 0:
        b.inputs["Emission Color"].default_value = (*srgb(rgb), 1.0)
        b.inputs["Emission Strength"].default_value = emission
    if bump:
        nt = m.node_tree
        tc = nt.nodes.new("ShaderNodeTexCoord")
        mp = nt.nodes.new("ShaderNodeMapping")
        mp.inputs["Scale"].default_value = (2.5, 2.5, 2.5)
        btp = nt.nodes.new("ShaderNodeTexImage")
        btp.image = _img(bump, bump=True)
        btp.extension = "REPEAT"
        nt.links.new(tc.outputs["UV"], mp.inputs["Vector"])
        nt.links.new(mp.outputs["Vector"], btp.inputs["Vector"])
        bp = nt.nodes.new("ShaderNodeBump")
        bp.inputs["Strength"].default_value = bump_s
        bp.inputs["Distance"].default_value = 0.03
        nt.links.new(btp.outputs["Color"], bp.inputs["Height"])
        nt.links.new(bp.outputs["Normal"], b.inputs["Normal"])
    _MATS[name] = m
    return m


def alpha_mat(name, tex, rough=0.6, emission=0.0, tile=1.0):
    if name in _MATS:
        return _MATS[name]
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    nt = m.node_tree
    b = nt.nodes["Principled BSDF"]
    b.inputs["Roughness"].default_value = rough
    itp = nt.nodes.new("ShaderNodeTexImage")
    itp.image = _img(tex)
    itp.extension = "REPEAT"
    if tile != 1.0:
        tc = nt.nodes.new("ShaderNodeTexCoord")
        mp = nt.nodes.new("ShaderNodeMapping")
        mp.inputs["Scale"].default_value = (tile, tile, tile)
        nt.links.new(tc.outputs["UV"], mp.inputs["Vector"])
        nt.links.new(mp.outputs["Vector"], itp.inputs["Vector"])
    nt.links.new(itp.outputs["Color"], b.inputs["Base Color"])
    nt.links.new(itp.outputs["Alpha"], b.inputs["Alpha"])
    if emission > 0:
        nt.links.new(itp.outputs["Color"], b.inputs["Emission Color"])
        b.inputs["Emission Strength"].default_value = emission
    _MATS[name] = m
    return m


# palette (built once)
M = {}
M["asphalt"] = tex_mat("asphalt_ai", "asphalt_color", tile=0.25, rough=0.94, bump="asphalt_bump_ai", bump_s=0.14, rough_map="asphalt_rough")
M["sidewalk"] = tex_mat("sidewalk_ai", "sidewalk_color", tile=0.5, rough=0.92, bump="sidewalk_bump_ai", bump_s=0.12, rough_map="sidewalk_rough")
M["stucco_light"] = tex_mat("stucco_light_ai", "stucco_color", tile=0.30, rough=0.92, bump="stucco_bump_ai", tint=(0.99, 0.98, 0.95))
M["stucco_warm"] = tex_mat("stucco_warm_ai", "stucco_color", tile=0.30, rough=0.94, bump="stucco_bump_ai", tint=(1.0, 0.90, 0.76))
M["mortar"] = tex_mat("mortar_dark", "mortar_dark", tile=0.34, rough=0.95, bump="mortar_dark_bump")
M["tile"] = tex_mat("tile_facade", "tile_facade", tile=0.625, rough=0.55, bump="tile_facade_bump", bump_s=0.14)
M["kawara"] = tex_mat("kawara_ai", "kawara_color", tile=0.30, rough=0.62, bump="kawara_bump_ai", bump_s=0.3)
M["shutter"] = tex_mat("shutter_ai", "shutter_color", tile=0.5, rough=0.62, metal=0.35, bump="shutter_bump_ai", bump_s=0.2)
M["awning"] = tex_mat("awning", "awning", tile=0.625, rough=0.85, bump="awning_bump", bump_s=0.08)
M["canopy_solid"] = tex_mat("canopy_ai", "canopy_color", tile=2.2, rough=0.95, bump="canopy_bump_ai", bump_s=0.2, tint=(0.92, 1.0, 0.88))
M["canopy"] = alpha_mat("canopy_leaves_m", "canopy_leaves", rough=0.95, tile=2.0)
M["manhole"] = tex_mat("manhole", "manhole", tile=1.0, rough=0.7, metal=0.55, bump="manhole_bump", bump_s=0.15)
M["konbini_interior"] = tex_mat("konbini_interior_ai", "konbini_interior", tile=1.0, rough=0.9, emission=0.65, tint=(1.0, 1.0, 0.98))
M["vending1"] = tex_mat("vending_front1_ai", "vending_front_crop", tile=1.0, rough=0.32, emission=0.55)
M["vending2"] = tex_mat("vending_front2_ai", "vending_front_crop", tile=1.0, rough=0.32, emission=0.5, tint=(0.88, 0.94, 1.0))
M["int_cafe"] = tex_mat("int_cafe_ai", "cafe_interior", tile=1.0, rough=0.9, emission=0.55)
M["int_bakery"] = tex_mat("int_bakery_ai", "bakery_interior", tile=1.0, rough=0.9, emission=0.55)
M["int_flora"] = tex_mat("int_flora_ai", "canopy_color", tile=1.2, rough=0.95, emission=0.22)
M["facade_bg"] = tex_mat("facade_bg_ai", "facade_bg_apartment", tile=1.0, rough=0.92)
M["sign_konbini"] = tex_mat("sign_konbini", "sign_konbini", tile=1.0, rough=0.5, emission=0.35)
M["sign_super"] = tex_mat("sign_super", "sign_super", tile=1.0, rough=0.5, emission=0.3)
for _k in ("shokudo", "panya", "hanaya", "kissaten", "kusuri", "jitensha"):
    M["sign_" + _k] = tex_mat("sign_" + _k, "sign_" + _k, tile=1.0, rough=0.5, emission=0.22)
M["speed30"] = alpha_mat("sign_speed30", "sign_speed30", rough=0.45)
M["crosswalk_sign"] = tex_mat("sign_crosswalk_sign", "sign_crosswalk", tile=1.0, rough=0.45)
M["road_stop"] = alpha_mat("road_stop", "road_stop", rough=0.9)
M["noren"] = tex_mat("noren", "noren", tile=1.0, rough=0.95, bump="noren_bump", bump_s=0.1)
M["mailbox_front"] = tex_mat("mailbox_front", "mailbox_front", tile=1.0, rough=0.45, emission=0.1)
M["poster_sale"] = tex_mat("poster_sale", "poster_sale", tile=1.0, rough=0.85)
M["poster_notice"] = tex_mat("poster_notice", "poster_notice", tile=1.0, rough=0.85)
M["poster_fish"] = tex_mat("poster_fish", "poster_fish", tile=1.0, rough=0.85)
M["nameplate"] = tex_mat("nameplate", "nameplate", tile=1.0, rough=0.4, metal=0.3)
M["leaf_card"] = alpha_mat("leaf_card_jp", "leaf_card_jp", rough=0.95)
M["glass_dark"] = col_mat("glass_dark", (0.30, 0.36, 0.44), rough=0.2, metal=0.75)
M["glass_pale"] = col_mat("glass_pale", (0.70, 0.73, 0.74), rough=0.4, metal=0.2)
M["glass_shop"] = col_mat("glass_shop", (0.50, 0.58, 0.62), rough=0.12, metal=0.0, alpha=0.18)
M["interior_warm"] = col_mat("interior_warm", (0.52, 0.36, 0.20), rough=0.9, emission=0.85)
M["interior_dim"] = col_mat("interior_dim", (0.30, 0.27, 0.22), rough=0.95, emission=0.4)
M["concrete"] = col_mat("concrete", (0.60, 0.60, 0.57), rough=0.92)
M["pole"] = tex_mat("pole_concrete", "mortar_dark", tile=0.5, rough=0.95, bump="mortar_dark_bump", bump_s=0.1)
M["wire"] = col_mat("wire", (0.05, 0.05, 0.06), rough=0.6)
M["wood_dark"] = col_mat("wood_dark", (0.30, 0.21, 0.13), rough=0.85)
M["wood_arm"] = col_mat("wood_arm", (0.42, 0.34, 0.25), rough=0.9)
M["trunk"] = tex_mat("bark", "bark", tile=2.4, rough=0.96, bump="bark_bump", bump_s=0.3, tint=(0.88, 0.84, 0.78))
M["metal"] = col_mat("metal", (0.58, 0.60, 0.62), rough=0.45, metal=0.75)
M["metal_dark"] = col_mat("metal_dark", (0.20, 0.20, 0.22), rough=0.55, metal=0.6)
M["tire"] = col_mat("tire", (0.045, 0.045, 0.05), rough=0.95, bump="tire_bump", bump_s=0.4)
M["frame_grey"] = col_mat("frame_grey", (0.52, 0.53, 0.54), rough=0.5, metal=0.5)
M["curtain"] = tex_mat("window_curtain_m", "window_curtain", tile=1.0, rough=0.92, emission=0.18)
M["blinds"] = tex_mat("window_blinds_m", "window_blinds", tile=1.0, rough=0.55, metal=0.35)
M["grunge"] = alpha_mat("grunge_decal_m", "grunge_decal", rough=0.95)
M["plate_kei"] = tex_mat("plate_kei_m", "plate_kei", tile=1.0, rough=0.35, metal=0.15, emission=0.06)
M["plate_white"] = tex_mat("plate_white_m", "plate_white", tile=1.0, rough=0.35, metal=0.15, emission=0.06)
M["vending_header"] = tex_mat("vending_header_m", "vending_header", tile=1.0, rough=0.3, emission=0.7)
M["basket"] = tex_mat("basket_weave_m", "basket_weave", tile=2.5, rough=0.6, metal=0.4, bump="basket_weave_bump", bump_s=0.25)
M["patch_dark"] = col_mat("patch_dark", (0.20, 0.20, 0.20), rough=0.96, bump="asphalt_bump", bump_s=0.08)
M["gutter_wet"] = col_mat("gutter_wet", (0.17, 0.17, 0.18), rough=0.55, bump="asphalt_bump", bump_s=0.06)
M["hub"] = col_mat("hub", (0.62, 0.63, 0.64), rough=0.4, metal=0.7)
M["white_paint"] = col_mat("white_paint", (0.88, 0.88, 0.86), rough=0.8)
M["yellow_line"] = col_mat("yellow_line", (0.82, 0.68, 0.30), rough=0.85)
M["tactile"] = tex_mat("tactile_pave_m", "tactile_pave", tile=3.13, rough=0.92, bump="tactile_pave_bump", bump_s=0.55)
M["redbox"] = col_mat("redbox", (0.68, 0.10, 0.07), rough=0.42, metal=0.25)
M["pv"] = col_mat("pv", (0.08, 0.12, 0.28), rough=0.22, metal=0.85)
M["terra"] = col_mat("terra", (0.62, 0.36, 0.24), rough=0.9)
M["van_white"] = col_mat("van_white", (0.82, 0.83, 0.84), rough=0.38, metal=0.55)
M["car_silver"] = col_mat("car_silver", (0.62, 0.65, 0.68), rough=0.35, metal=0.65)
M["car_blue"] = col_mat("car_blue", (0.22, 0.32, 0.48), rough=0.38, metal=0.6)
M["plate"] = col_mat("plate", (0.92, 0.92, 0.90), rough=0.5)
M["headlight"] = col_mat("headlight", (0.85, 0.88, 0.90), rough=0.25, metal=0.4, emission=0.15)
M["taillight"] = col_mat("taillight", (0.62, 0.08, 0.08), rough=0.3, emission=0.2)
M["bike_black"] = col_mat("bike_black", (0.08, 0.08, 0.09), rough=0.45, metal=0.7)
M["bike_red"] = col_mat("bike_red", (0.62, 0.12, 0.10), rough=0.4, metal=0.7)
M["bike_silver"] = col_mat("bike_silver", (0.60, 0.61, 0.63), rough=0.4, metal=0.8)
M["basalt"] = col_mat("basalt", (0.30, 0.30, 0.30), rough=0.95)


# ---------------------------------------------------------------- primitives
def _metre_uvs(obj):
    me = obj.data
    uv = me.uv_layers.active.data
    for poly in me.polygons:
        n = poly.normal
        ax = max(range(3), key=lambda i: abs(n[i]))
        o1, o2 = [i for i in range(3) if i != ax]
        for li in poly.loop_indices:
            v = me.vertices[me.loops[li].vertex_index].co
            uv[li].uv = (v[o1], v[o2])


def box(name, loc, dims, mat=None, rot=(0, 0, 0), coll="BUILDINGS", bevel=0.0):
    bpy.ops.mesh.primitive_cube_add(location=loc)
    o = bpy.context.active_object
    o.name = name
    o.dimensions = dims
    bpy.context.view_layer.objects.active = o
    bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
    o.rotation_euler = rot
    _metre_uvs(o)
    if mat:
        o.data.materials.append(mat)
    if bevel > 0:
        md = o.modifiers.new("bev", "BEVEL")
        md.width = bevel
        md.segments = 2
    return to_coll(o, coll)


def cyl(name, loc, radius, depth, mat=None, rot=(0, 0, 0), coll="STREET_ASSETS", verts=14):
    bpy.ops.mesh.primitive_cylinder_add(vertices=verts, radius=radius, depth=depth, location=loc)
    o = bpy.context.active_object
    o.name = name
    o.rotation_euler = rot
    if mat:
        o.data.materials.append(mat)
    return to_coll(o, coll)


def tube(name, p1, p2, r, mat, coll="STREET_ASSETS"):
    p1, p2 = Vector(p1), Vector(p2)
    d = p2 - p1
    bpy.ops.mesh.primitive_cylinder_add(vertices=10, radius=r, depth=d.length,
                                        location=(p1 + p2) / 2)
    o = bpy.context.active_object
    o.name = name
    o.rotation_mode = "QUATERNION"
    o.rotation_quaternion = Vector((0, 0, 1)).rotation_difference(d.normalized())
    if mat:
        o.data.materials.append(mat)
    return to_coll(o, coll)


def _orient(obj, normal, loc, scale_xy):
    n = Vector(normal).normalized()
    xax = Vector((0, 0, 1)).cross(n)
    if xax.length < 1e-4:
        xax = Vector((1, 0, 0))
    xax.normalize()
    yax = n.cross(xax)
    rot = Matrix((xax, yax, n)).transposed()
    obj.rotation_mode = "QUATERNION"
    obj.rotation_quaternion = rot.to_quaternion()
    obj.location = loc
    obj.scale = (scale_xy[0], scale_xy[1], 1.0)


def plane(name, loc, w, h, mat, normal=(0, -1, 0), coll="BUILDINGS", shadow=True):
    bpy.ops.mesh.primitive_plane_add(size=1.0, location=loc)
    o = bpy.context.active_object
    o.name = name
    _orient(o, normal, loc, (w, h))
    if mat:
        o.data.materials.append(mat)
    o.visible_shadow = shadow
    return to_coll(o, coll)


def prism_roof(name, cx, cy, z0, w, depth, rise, wall_mat, coll="BUILDINGS"):
    """Pitched roof: ridge along X, kawara slopes, wall-mat gable ends."""
    verts = []
    for sx in (-1, 1):
        verts += [(sx * w / 2, -depth / 2, 0), (sx * w / 2, depth / 2, 0),
                  (sx * w / 2, 0, rise)]
    faces = [(0, 1, 5, 2), (3, 4, 1, 0), (2, 5, 4, 3)]  # indices remapped below
    # verts: 0,1,2 at x- ; 3,4,5 at x+ ; slopes: front(0,3,5,2) back(1,4,5,2)... build explicit:
    faces = [(0, 3, 5, 2), (4, 1, 2, 5), (0, 2, 1), (3, 4, 5)]
    me = bpy.data.meshes.new(name + "Mesh")
    me.from_pydata(verts, [], faces)
    me.update()
    o = bpy.data.objects.new(name, me)
    COLL[coll].objects.link(o)
    o.location = (cx, cy, z0)
    uv = me.uv_layers.new(name="UVMap") if not me.uv_layers else me.uv_layers.active
    me.materials.append(M["kawara"])
    me.materials.append(wall_mat)
    for poly in me.polygons:
        poly.material_index = 0 if len(poly.vertices) == 4 else 1
        n = poly.normal
        ax = max(range(3), key=lambda i: abs(n[i]))
        o1, o2 = [i for i in range(3) if i != ax]
        for li in poly.loop_indices:
            v = me.vertices[me.loops[li].vertex_index].co
            uv.data[li].uv = (v[o1], v[o2])
    return o


def wire_curve(name, p1, p2, sag, mat, coll="STREET_ASSETS"):
    p1, p2 = Vector(p1), Vector(p2)
    cu = bpy.data.curves.new(name, "CURVE")
    cu.dimensions = "3D"
    cu.bevel_depth = 0.018
    cu.bevel_resolution = 2
    sp = cu.splines.new("POLY")
    pts = []
    for i in range(13):
        t = i / 12.0
        p = p1.lerp(p2, t)
        p.z -= sag * 4 * t * (1 - t)
        pts.append(p)
    sp.points.add(len(pts) - 1)
    for i, p in enumerate(pts):
        sp.points[i].co = (*p, 1.0)
    o = bpy.data.objects.new(name, cu)
    COLL[coll].objects.link(o)
    cu.materials.append(mat)
    return o


# ---------------------------------------------------------------- ground plan
FRONT = 6.45   # building front line |y|
SW_IN = 3.5    # sidewalk inner edge
ROAD_HALF = 3.2
X0, X1 = -46.0, 46.0
CROSS = (10.0, 17.0)  # cross street x-range


def segbox(name, x0, x1, y0, y1, ztop, thick, mat, coll="ENVIRONMENT"):
    return box(name, ((x0 + x1) / 2, (y0 + y1) / 2, ztop - thick / 2),
               (x1 - x0, y1 - y0, thick), mat, coll=coll)


def build_ground():
    segbox("base_ground", X0 - 8, X1 + 8, -42, 42, -0.04, 0.08, M["asphalt"])
    segbox("road_main", X0, X1, -ROAD_HALF, ROAD_HALF, 0.0, 0.1, M["asphalt"])
    segbox("road_cross", CROSS[0], CROSS[1], -40, 40, 0.004, 0.1, M["asphalt"])
    for s in (-1, 1):
        # curbs (split at cross street)
        segbox(f"curb{s}", X0, CROSS[0], s * ROAD_HALF, s * (ROAD_HALF + 0.3), 0.15, 0.15, M["concrete"])
        segbox(f"curb{s}b", CROSS[1], X1, s * ROAD_HALF, s * (ROAD_HALF + 0.3), 0.15, 0.15, M["concrete"])
        # sidewalks
        segbox(f"walk{s}", X0, CROSS[0], s * SW_IN, s * FRONT, 0.12, 0.14, M["sidewalk"])
        segbox(f"walk{s}b", CROSS[1], X1, s * SW_IN, s * FRONT, 0.12, 0.14, M["sidewalk"])
        # tactile paving strips
        segbox(f"tact{s}", X0, CROSS[0], s * 3.92, s * 4.24, 0.135, 0.015, M["tactile"])
        segbox(f"tact{s}b", CROSS[1], X1, s * 3.92, s * 4.24, 0.135, 0.015, M["tactile"])
        # edge lines
        segbox(f"edge{s}", X0, CROSS[0], s * 2.88, s * 3.02, 0.006, 0.012, M["white_paint"])
        segbox(f"edge{s}b", CROSS[1], X1, s * 2.88, s * 3.02, 0.006, 0.012, M["white_paint"])
    # cross-street sidewalks (west & east edges, beyond main fronts)
    for (xa, xb, tag) in ((CROSS[0] - 3.0, CROSS[0], "w"), (CROSS[1], CROSS[1] + 3.0, "e")):
        segbox(f"cwalk{tag}n", xa, xb, FRONT, 34, 0.12, 0.14, M["sidewalk"])
        segbox(f"cwalk{tag}s", xa, xb, -34, -FRONT, 0.12, 0.14, M["sidewalk"])
    # zebra crossing over main road at cross-street mouth
    for i, yy in enumerate((-2.45, -1.25, 0.0, 1.25, 2.45)):
        box(f"zebra{i}", (13.5, yy, 0.008), (3.4, 0.6, 0.012), M["white_paint"],
            coll="ENVIRONMENT")
    # stop line + painted text (west approach, south lane)
    box("stopline", (9.2, -1.6, 0.008), (0.45, 3.0, 0.012), M["white_paint"], coll="ENVIRONMENT")
    p = plane("road_stop_text", (7.6, -1.6, 0.012), 1.8, 0.9, M["road_stop"],
              normal=(0, 0, 1), coll="ENVIRONMENT", shadow=False)
    p.rotation_mode = "QUATERNION"
    bx = Vector((0, -1, 0)); by = Vector((1, 0, 0)); bz = Vector((0, 0, 1))
    p.rotation_quaternion = Matrix((bx, by, bz)).transposed().to_quaternion()
    # repaired asphalt patches
    for i, (px, py, pw, pd, pr) in enumerate(((-14, -1.1, 4.2, 2.0, 0.03), (3.5, 1.4, 3.4, 1.8, -0.02),
                                              (-25, 1.6, 5.0, 2.2, 0.01), (13.5, 7.5, 2.4, 4.6, 1.57))):
        box(f"patch{i}", (px, py, 0.004), (pw, pd, 0.014), M["patch_dark"], rot=(0, 0, pr), coll="ENVIRONMENT")
    # polished damp gutter strips along the curbs
    for s in (-1, 1):
        segbox(f"gutter{s}", X0, CROSS[0], s * 2.95, s * 3.45, 0.004, 0.01, M["gutter_wet"])
        segbox(f"gutter{s}b", CROSS[1], X1, s * 2.95, s * 3.45, 0.004, 0.01, M["gutter_wet"])
    # weeds sprouting in sidewalk/curb joints
    wrng = random.Random(7)
    for i in range(18):
        wx_ = wrng.uniform(X0 + 2, X1 - 2)
        if CROSS[0] - 1 < wx_ < CROSS[1] + 1:
            continue
        sy = wrng.choice((-1, 1))
        plane("weed", (wx_, sy * 3.53, 0.24), 0.3, 0.22, M["canopy"],
              normal=(wrng.uniform(-0.3, 0.3), -sy, 0.55), coll="VEGETATION", shadow=False)
    # manholes + drainage grates
    for i, (mx, my) in enumerate(((-12, 1.3), (5, -1.9), (13.5, 9.0), (-24, -0.8))):
        cyl(f"manhole{i}", (mx, my, 0.006), 0.35, 0.014, M["manhole"], coll="ENVIRONMENT", verts=24)
    for i, gx in enumerate((-30, -16, -2, 22, 34)):
        for s in (-1, 1):
            box(f"grate{i}_{s}", (gx, s * 3.28, 0.008), (1.3, 0.3, 0.016), M["metal_dark"],
                coll="ENVIRONMENT")


# ---------------------------------------------------------------- buildings
def ac_unit(x, y, z, side):
    box("ac", (x, y - side * 0.0, z), (0.82, 0.30, 0.58), M["metal"], coll="BUILDINGS")
    cyl("acfan", (x, y - side * 0.16, z), 0.21, 0.03, M["metal_dark"],
        rot=(math.radians(90), 0, 0), coll="BUILDINGS", verts=20)
    cyl("achub", (x, y - side * 0.18, z), 0.07, 0.03, M["metal"],
        rot=(math.radians(90), 0, 0), coll="BUILDINGS", verts=12)
    for dz in (-0.1, 0.0, 0.1):
        box("acgrille", (x, y - side * 0.185, z + dz), (0.4, 0.02, 0.025), M["metal"])


def balcony(x, side, zfloor):
    fy = side * FRONT
    out = -side  # toward road
    box("balc_slab", (x, fy + out * 0.5, zfloor), (2.3, 1.05, 0.12), M["concrete"])
    box("balc_front", (x, fy + out * 1.02, zfloor + 0.55), (2.3, 0.05, 0.75), M["metal"])
    box("balc_rail", (x, fy + out * 1.02, zfloor + 0.95), (2.3, 0.06, 0.06), M["metal_dark"])
    for sx in (-1, 1):
        box("balc_side", (x + sx * 1.12, fy + out * 0.52, zfloor + 0.5),
            (0.05, 1.0, 0.7), M["metal"])
    plane("balc_door", (x, fy - out * 0.02, zfloor + 1.15), 1.5, 2.1, M["glass_dark"],
          normal=(0, -side, 0))
    # laundry on the rail
    for i, c in enumerate(((0.75, 0.7, 0.65), (0.55, 0.65, 0.8))):
        box(f"laundry{i}", (x - 0.5 + i * 0.85, fy + out * 1.06, zfloor + 0.62),
            (0.55, 0.03, 0.62), col_mat(f"cloth{i}", c, rough=0.95))


def shopfront(x0, x1, side, kind):
    fy = side * FRONT
    out = -side
    w = x1 - x0
    cx = (x0 + x1) / 2
    cfg = {
        "shokudo": dict(fascia=None, glass="warm", door=0.75),
        "kissaten": dict(fascia=None, glass="dim", door=0.2),
        "panya": dict(fascia=None, glass="warm", door=0.5, awning=True),
        "hanaya": dict(fascia=None, glass="dim", door=0.5, awning=True),
        "kusuri": dict(fascia=None, glass="dim", door=0.15),
        "jitensha": dict(fascia="jitensha", glass="dim", door=0.85),
        "super": dict(fascia="super", glass="dim", door=0.5),
    }[kind]
    INTMAP = {"kissaten": M["int_cafe"], "panya": M["int_bakery"],
              "shokudo": M["int_cafe"], "hanaya": M["int_flora"]}
    gmat = INTMAP.get(kind, M["interior_warm"] if cfg["glass"] == "warm" else M["interior_dim"])
    # interior backdrop just outside the facade face, glass 12cm proud with reveal frame
    plane(f"{kind}_interior", (cx, fy + out * 0.015, 1.42), w * 0.94, 2.55, gmat,
          normal=(0, out, 0), shadow=False)
    gx0 = x0 + 0.35
    gx1 = x1 - 0.35
    gw = gx1 - gx0
    plane(f"{kind}_glass", (cx, fy + out * 0.14, 1.48), gw, 2.4, M["glass_shop"],
          normal=(0, out, 0), shadow=False)
    box(f"{kind}_rev_s0", (gx0, fy + out * 0.07, 1.48), (0.09, 0.16, 2.5), M["metal_dark"])
    box(f"{kind}_rev_s1", (gx1, fy + out * 0.07, 1.48), (0.09, 0.16, 2.5), M["metal_dark"])
    box(f"{kind}_rev_t", (cx, fy + out * 0.07, 2.72), (gw, 0.16, 0.1), M["metal_dark"])
    box(f"{kind}_rev_b", (cx, fy + out * 0.07, 0.26), (gw, 0.16, 0.1), M["metal_dark"])
    for i in range(1, 4):
        box(f"{kind}_mull", (gx0 + gw * i / 4, fy + out * 0.145, 1.48), (0.06, 0.03, 2.4), M["metal_dark"])
    # glazed door with frame
    dx = x0 + w * cfg["door"]
    plane(f"{kind}_door", (dx, fy + out * 0.09, 1.12), 0.92, 2.2, M["glass_shop"],
          normal=(0, out, 0), shadow=False)
    box(f"{kind}_dframe_l", (dx - 0.5, fy + out * 0.06, 1.12), (0.08, 0.12, 2.3), M["metal_dark"])
    box(f"{kind}_dframe_r", (dx + 0.5, fy + out * 0.06, 1.12), (0.08, 0.12, 2.3), M["metal_dark"])
    box(f"{kind}_dframe_t", (dx, fy + out * 0.06, 2.26), (1.08, 0.12, 0.09), M["metal_dark"])
    box(f"{kind}_handle", (dx + 0.34, fy + out * 0.13, 1.1), (0.04, 0.05, 0.5), M["metal"])
    # fascia band + optional fascia sign
    box(f"{kind}_fascia", (cx, fy + out * 0.05, 3.05), (w, 0.1, 1.0), M["concrete"])
    if cfg.get("fascia"):
        fmat = M["sign_super"] if kind == "super" else M["sign_jitensha"]
        plane(f"{kind}_fsign", (x0 + w * 0.3, fy + out * 0.11, 3.05), w * 0.5, 0.85, fmat,
              normal=(0, out, 0), shadow=False)
    if cfg.get("awning"):
        aw = box(f"{kind}_awning", (cx, fy + out * 0.62, 2.72), (w * 0.85, 1.35, 0.05), M["awning"])
        aw.rotation_euler = (math.radians(-18 * side), 0, 0)
        for sx in (-0.38, 0.38):
            tube(f"{kind}_awstrut", (cx + sx * w, fy + out * 0.05, 2.45),
                 (cx + sx * w, fy + out * 1.15, 2.62), 0.025, M["metal_dark"])
    if kind == "shokudo":
        plane("noren", (dx, fy + out * 0.16, 2.12), 1.5, 0.55, M["noren"],
              normal=(0, out, 0), shadow=False)
        box("menu_board", (dx + 1.1, fy + out * 0.55, 0.5), (0.62, 0.07, 0.95), M["white_paint"],
            rot=(math.radians(-8), 0, 0))
    if kind == "super":
        plane("poster_fish_wall", (x1 - 0.9, fy + out * 0.09, 1.7), 0.85, 1.15,
              M["poster_fish"], normal=(0, out, 0), shadow=False)
        for i in range(3):
            box(f"crate{i}", (x0 + 0.8, fy + out * 0.55, 0.22 + (0.42 if i == 2 else 0)),
                (0.6, 0.45, 0.4), col_mat(f"crate{i}", (0.25, 0.4, 0.7) if i < 2 else (0.7, 0.7, 0.68), rough=0.8))
    if kind == "kusuri":
        plane("poster_sale_win", (x0 + w * 0.62, fy + out * 0.17, 1.8), 0.8, 1.05,
              M["poster_sale"], normal=(0, out, 0), shadow=False)
    if kind == "jitensha":
        blade_sign(x1 - 0.3, side, "sign_jitensha")


def blade_sign(x, side, matkey, z=2.75, h=2.25, wdt=0.78):
    fy = side * FRONT
    out = -side
    box("blade_back", (x, fy + out * (wdt / 2 + 0.04), z), (0.07, wdt + 0.08, h + 0.06), M["metal_dark"])
    for sgn in (-1, 1):
        plane("blade", (x + sgn * 0.045, fy + out * (wdt / 2 + 0.04), z), wdt, h,
              M[matkey], normal=(sgn, 0, 0), shadow=False)
    tube("blade_arm", (x, fy - side * 0.05, z + h / 2 + 0.12),
         (x, fy + out * (wdt + 0.05), z + h / 2 + 0.12), 0.03, M["metal_dark"])


def residence_front(x0, x1, side, rng):
    fy = side * FRONT
    out = -side
    dx = x0 + 1.3
    box("door", (dx, fy + out * 0.05, 1.05), (0.98, 0.09, 2.05), M["wood_dark"])
    box("door_step", (dx, fy + out * 0.35, 0.09), (1.3, 0.6, 0.18), M["concrete"])
    box("door_frame", (dx, fy + out * 0.03, 2.16), (1.15, 0.07, 0.14), M["metal_dark"])
    plane("door_win", (x0 + (x1 - x0) * 0.62, fy + out * 0.04, 1.5), 1.5, 1.2,
          M["glass_pale"] if rng.random() < 0.5 else M["glass_dark"], normal=(0, out, 0))
    box("door_win2", (x0 + 2.75, fy + out * 0.035, 1.55), (0.85, 0.07, 1.05),
        M["glass_dark"] if rng.random() < 0.5 else M["glass_pale"])
    box("meter_box", (dx + 1.05, fy + out * 0.09, 1.35), (0.32, 0.16, 0.5), M["metal"])
    cyl("meter_dial", (dx + 1.05, fy + out * 0.18, 1.45), 0.06, 0.04, M["glass_dark"],
        rot=(math.radians(90), 0, 0), coll="BUILDINGS", verts=12)
    tube("gas_pipe", (dx + 1.45, fy + out * 0.07, 0.12), (dx + 1.45, fy + out * 0.07, 2.6),
         0.028, M["metal_dark"], coll="BUILDINGS")
    if rng.random() < 0.6:
        plane("nameplate", (dx + 0.85, fy + out * 0.05, 1.55), 0.52, 0.13, M["nameplate"],
              normal=(0, out, 0), shadow=False)
    cyl("porch_light", (dx + 0.75, fy + out * 0.1, 2.3), 0.05, 0.08,
        col_mat("porch_lamp", (0.9, 0.85, 0.7), rough=0.4, emission=0.4),
        rot=(math.radians(90), 0, 0), coll="BUILDINGS", verts=10)


def garage_front(x0, side):
    fy = side * FRONT
    out = -side
    cx = (x0 + x0 + 3.6) / 2
    box("garage_shutter", (cx, fy + out * 0.04, 1.2), (3.4, 0.09, 2.3), M["shutter"])
    box("garage_frame", (cx, fy + out * 0.02, 2.42), (3.6, 0.07, 0.14), M["metal_dark"])


def bldg(name, x0, x1, side, h, wall, roof="flat", shop=None, balcony_flag=False,
         garage=False, seed=1):
    rng = random.Random(seed * 131 + int(x0) * 7 + side)
    w = x1 - x0
    fy = side * FRONT
    cy = fy + side * 3.75
    out = -side
    box(name, ((x0 + x1) / 2, cy, h / 2 + 0.12), (w, 7.5, h), wall)
    zbase = 0.12
    # roof
    if roof == "pitch":
        prism_roof(name + "_roof", (x0 + x1) / 2, cy, zbase + h, w + 0.5, 8.4, 2.1, wall)
        box(name + "_ridge", ((x0 + x1) / 2, cy, zbase + h + 2.12), (w + 0.5, 0.16, 0.1), M["metal_dark"])
        tube(name + "_gutter", (x0, fy + out * 0.22, zbase + h - 0.05),
             (x1, fy + out * 0.22, zbase + h - 0.05), 0.045, M["metal"])
    else:
        box(name + "_parapet_f", ((x0 + x1) / 2, fy - side * 0.02, zbase + h + 0.18), (w, 0.18, 0.36), wall)
        box(name + "_parapet_b", ((x0 + x1) / 2, cy + side * 3.65, zbase + h + 0.18), (w, 0.18, 0.36), wall)
        for sx in (-1, 1):
            box(name + "_parapet_s", ((x0 if sx < 0 else x1), cy, zbase + h + 0.18), (0.18, 7.5, 0.36), wall)
        box(name + "_roofslab", ((x0 + x1) / 2, cy, zbase + h + 0.02), (w - 0.2, 7.1, 0.06), M["basalt"])
        if rng.random() < 0.5:
            cyl(name + "_tank", (x0 + w * rng.uniform(0.2, 0.8), cy + side * 1.5, zbase + h + 0.55),
                0.55, 1.1, M["metal"], coll="BUILDINGS", verts=16)
    # antenna
    if rng.random() < 0.75:
        ax_, ay_ = x0 + w * rng.uniform(0.25, 0.75), cy - side * rng.uniform(0.5, 2.0)
        az = zbase + h + (2.2 if roof == "pitch" else 0.3)
        tube(name + "_ant", (ax_, ay_, az), (ax_, ay_, az + 2.0), 0.022, M["metal_dark"], coll="BUILDINGS")
        for dz, ln in ((1.95, 1.1), (1.65, 0.85), (1.35, 0.6)):
            tube(name + "_antbar", (ax_ - ln / 2, ay_, az + dz), (ax_ + ln / 2, ay_, az + dz),
                 0.012, M["metal_dark"], coll="BUILDINGS")
    if roof == "pitch" and rng.random() < 0.4:
        pv = box(name + "_pv", ((x0 + x1) / 2 + 1.2, fy + side * 1.55, zbase + h + 1.10),
                 (2.6, 1.7, 0.06), M["pv"])
        pv.rotation_euler = (math.radians(27 * side), 0, 0)
    # upper windows
    cols = max(2, int(w / 2.3))
    rows = []
    z = zbase + 4.35
    while z < zbase + h - 0.9:
        rows.append(z)
        z += 2.85
    balc_done = False
    for ri, zc in enumerate(rows):
        for ci in range(cols):
            wx = x0 + w * (ci + 0.5) / cols
            if balcony_flag and not balc_done and ri == 0 and ci == cols // 2:
                balcony(wx, side, zc - 1.35)
                balc_done = True
                continue
            # recessed window: border frame proud of wall, dressing set back inside it
            for sx in (-1, 1):
                box("win_frame_s", (wx + sx * 0.51, fy + out * 0.06, zc), (0.08, 0.13, 1.36), M["frame_grey"])
            box("win_frame_t", (wx, fy + out * 0.06, zc + 0.66), (1.1, 0.13, 0.08), M["frame_grey"])
            r_ = rng.random()
            if r_ < 0.30:
                wmat, wshadow = M["curtain"], False
            elif r_ < 0.44:
                wmat, wshadow = M["blinds"], False
            elif r_ < 0.64:
                wmat, wshadow = M["glass_pale"], True
            else:
                wmat, wshadow = M["glass_dark"], True
            plane("win_glass", (wx, fy + out * 0.04, zc), 0.94, 1.24, wmat,
                  normal=(0, out, 0), shadow=wshadow)
            box("win_mull", (wx, fy + out * 0.055, zc), (0.05, 0.03, 1.24), M["metal_dark"])
            box("win_sill", (wx, fy + out * 0.07, zc - 0.70), (1.18, 0.16, 0.07), M["concrete"])
            if rng.random() < 0.55:
                plane("drip", (wx + rng.uniform(-0.15, 0.15), fy + out * 0.013, zc - 1.10),
                      0.62, 0.74, M["grunge"], normal=(0, out, 0), shadow=False)
            if rng.random() < 0.38:
                ac_unit(wx, fy + out * 0.17, zc - 1.05, side)
                if rng.random() < 0.7:
                    plane("ac_drip", (wx, fy + out * 0.013, zc - 1.64), 0.5, 0.55, M["grunge"],
                          normal=(0, out, 0), shadow=False)
    # downspout
    tube(name + "_spout", (x1 - 0.28, fy + out * 0.09, zbase + 0.2),
         (x1 - 0.28, fy + out * 0.09, zbase + h - 0.15), 0.045, M["metal_dark"], coll="BUILDINGS")
    # grime splash at the wall base
    plane(name + "_basegrime", ((x0 + x1) / 2, fy + out * 0.02, 0.75), w * 0.98, 1.3,
          M["grunge"], normal=(0, out, 0), shadow=False)
    # ground floor
    if shop:
        shopfront(x0, x1, side, shop)
    elif garage:
        garage_front(x0, side)
        residence_front(x0 + 3.8, x1, side, rng)
    else:
        residence_front(x0, x1, side, rng)
    return rng


def konbini_building():
    side = -1
    x0, x1, h = -17.0, -8.0, 5.6
    fy = side * FRONT
    out = -side
    # hollow front: back mass, header, pillars, floor/ceiling
    box("konbini_back", ((x0 + x1) / 2, fy + side * 5.6, h / 2 + 0.12), (x1 - x0, 3.8, h), M["stucco_light"])
    box("konbini_header", ((x0 + x1) / 2, fy + side * 0.75, 4.35), (x1 - x0, 1.5, 2.5), M["white_paint"])
    for px in (x0 + 0.35, x1 - 0.35):
        box("konbini_pillar", (px, fy + side * 0.75, 1.65), (0.7, 1.5, 3.3), M["metal_dark"])
    box("konbini_floor", ((x0 + x1) / 2, fy + side * 0.8, 0.16), (x1 - x0, 1.7, 0.08), M["concrete"])
    _kw = col_mat("konbini_wall", (0.78, 0.76, 0.72), rough=0.95)
    box("konbini_side_l", (x0 + 0.45, fy + side * 1.95, 1.62), (0.12, 3.5, 3.1), _kw)
    box("konbini_side_r", (x1 - 0.45, fy + side * 1.95, 1.62), (0.12, 3.5, 3.1), _kw)
    box("konbini_ceiling", ((x0 + x1) / 2, fy + side * 0.8, 3.25), (x1 - x0, 1.7, 0.1), M["white_paint"])
    box("konbini_roof", ((x0 + x1) / 2, fy + side * 3.75, h + 0.2), (x1 - x0, 7.6, 0.16), M["basalt"])
    box("konbini_para", ((x0 + x1) / 2, fy + out * 0.09, h + 0.35), (x1 - x0, 0.18, 0.34), M["white_paint"])
    # interior back wall texture
    plane("konbini_shelves", ((x0 + x1) / 2, fy + side * 5.4, 1.6), x1 - x0 - 0.8, 3.0,
          M["konbini_interior"], normal=(0, out, 0), shadow=False)
    plane("konbini_interior", ((x0 + x1) / 2, fy + side * 3.68, 1.6), x1 - x0 - 0.8, 3.0,
          M["konbini_interior"], normal=(0, out, 0), shadow=False)
    box("konbini_counter", ((x0 + x1) / 2 - 1.2, fy + side * 2.75, 0.85), (2.6, 0.7, 1.05),
        M["glass_pale"], coll="BUILDINGS")
    # glass front (doors in middle)
    box("konbini_glass", ((x0 + x1) / 2, fy + out * 0.03, 1.62), (x1 - x0 - 0.8, 0.04, 3.0), M["glass_shop"])
    bpy.context.scene.objects["konbini_glass"].visible_shadow = False
    for px in (x0 + 2.6, x0 + 4.5, x0 + 6.4):
        box("konbini_mull", (px, fy + out * 0.06, 1.62), (0.09, 0.08, 3.0), M["metal_dark"])
    # fascia sign
    plane("konbini_sign", ((x0 + x1) / 2, fy + out * 0.08, 4.5), 7.6, 1.5, M["sign_konbini"],
          normal=(0, out, 0), shadow=False)
    plane("poster_sale_konb", (x1 - 1.3, fy + out * 0.07, 2.1), 0.8, 1.05, M["poster_sale"],
          normal=(0, out, 0), shadow=False)
    # upper windows on header mass sides (small)
    cyl("konbini_tank", (-14.5, fy + side * 4.5, h + 0.85), 0.6, 1.3, M["metal"], coll="BUILDINGS", verts=16)


def build_buildings():
    S, N = -1, 1
    bldg("S1_apt", -40, -32, S, 9.0, M["tile"], "flat", balcony_flag=True, seed=11)
    bldg("S2_house", -32, -25, S, 5.8, M["stucco_warm"], "pitch", seed=12)
    bldg("S3_house", -25, -17, S, 5.6, M["stucco_light"], "pitch", seed=13)
    konbini_building()
    bldg("S5_garage", -8, -1, S, 7.2, M["stucco_light"], "flat", garage=True, balcony_flag=True, seed=15)
    bldg("S6_shokudo", -1, 4, S, 6.4, M["stucco_warm"], "pitch", shop="shokudo", seed=16)
    bldg("S7_kissaten", 4, 10, S, 6.2, M["mortar"], "flat", shop="kissaten", seed=17)
    bldg("S8_panya", 17, 24, S, 6.0, M["stucco_light"], "pitch", shop="panya", seed=18)
    bldg("S9_house", 24, 31, S, 6.3, M["stucco_warm"], "pitch", garage=True, seed=19)
    bldg("S10_apt", 31, 40, S, 10.0, M["mortar"], "flat", balcony_flag=True, seed=20)
    bldg("N1_apt", -40, -33, N, 10.0, M["tile"], "flat", balcony_flag=True, seed=21)
    bldg("N2_house", -33, -26, N, 5.9, M["stucco_light"], "pitch", seed=22)
    bldg("N3_super", -26, -18, N, 5.2, M["white_paint"], "flat", shop="super", seed=23)
    bldg("N4_hanaya", -18, -11, N, 6.1, M["stucco_warm"], "pitch", shop="hanaya", seed=24)
    bldg("N5_kusuri", -11, -4, N, 6.6, M["tile"], "flat", shop="kusuri", seed=25)
    bldg("N6_res", -4, 3, N, 7.6, M["stucco_light"], "flat", balcony_flag=True, seed=26)
    bldg("N7_jitensha", 3, 10, N, 6.0, M["mortar"], "flat", shop="jitensha", seed=27)
    bldg("N8_house", 17, 25, N, 6.2, M["stucco_warm"], "pitch", seed=28)
    bldg("N9_apt", 25, 33, N, 11.0, M["tile"], "flat", balcony_flag=True, seed=29)
    bldg("N10_house", 33, 41, N, 6.4, M["stucco_light"], "pitch", seed=30)
    # blade signs (street-readable, both sides where shops)
    blade_sign(-1.2, S, "sign_shokudo")
    blade_sign(4.4, S, "sign_kissaten")
    blade_sign(17.4, S, "sign_panya")
    blade_sign(-17.6, N, "sign_hanaya")
    blade_sign(-10.6, N, "sign_kusuri")
    blade_sign(17.4, N, "sign_kusuri")  # second pharmacy branch sign far side


def bg_building(name, cx, cy, w, d, h, facing):
    """Background massing: stucco box + AI facade-elevation planes on the street
    face (segmented so the 3-storey texture doesn't stretch)."""
    wall = SEEDR.choice([M["stucco_light"], M["stucco_warm"], M["mortar"]])
    box(name, (cx, cy, h / 2), (w, d, h), wall, coll="BACKGROUND")
    box(name + "_roof", (cx, cy, h + 0.15), (w - 0.3, d - 0.3, 0.3), M["basalt"], coll="BACKGROUND")
    ph = min(h, 9.2)
    if facing[1] != 0:  # faces along Y: frontage runs along X (length w)
        fy = cy + facing[1] * (d / 2 + 0.04)
        n = max(1, int(round(w / 12.5)))
        sw = w / n
        for i in range(n):
            plane(name + "_fac", (cx - w / 2 + sw * (i + 0.5), fy, ph / 2), sw * 0.99, ph,
                  M["facade_bg"], normal=(0, facing[1], 0), coll="BACKGROUND", shadow=False)
    else:  # faces along X: frontage runs along Y (length d)
        fx = cx + facing[0] * (w / 2 + 0.04)
        n = max(1, int(round(d / 12.5)))
        sw = d / n
        for i in range(n):
            plane(name + "_fac", (fx, cy - d / 2 + sw * (i + 0.5), ph / 2), sw * 0.99, ph,
                  M["facade_bg"], normal=(facing[0], 0, 0), coll="BACKGROUND", shadow=False)


def build_background():
    for i, (cx, h) in enumerate(((-32, 12), (-14, 15), (4, 11), (24, 14), (40, 10))):
        bg_building(f"bgN{i}", cx, 20.5, 15, 8, h, (0,-1))
    for i, (cx, h) in enumerate(((-24, 11), (-4, 14), (18, 10), (36, 13))):
        bg_building(f"bgS{i}", cx, -20.5, 15, 8, h, (0,1))
    bg_building("bgEastN", 50, 13.5, 8, 19, 13, (-1, 0))  # facing -X
    bg_building("bgEastS", 50, -13.5, 8, 19, 12, (-1, 0))
    bg_building("bgFarEast", 60, 0, 8, 34, 15, (-1, 0))
    bg_building("bgWest", -50, 0, 8, 46, 12, (1,0))
    bg_building("bgCrossN", 13.5, 36, 16, 8, 12, (0,-1))
    bg_building("bgCrossS", 13.5, -36, 16, 8, 11, (0,1))
    # cross-street side buildings (visible looking north/south at crossing)
    bg_building("crossE1", 24.5, 16, 7, 12, 8, (0,-1))
    bg_building("crossW1", 3.0, 16, 7, 12, 7, (0,-1))
    bg_building("crossE2", 24.5, -16, 7, 12, 9, (0,1))
    bg_building("crossW2", 3.0, -16, 7, 12, 8, (0,1))


# ---------------------------------------------------------------- street assets
def pole(x, side, lamp=True, transformer=True):
    y = side * 5.95
    z0 = 0.12
    cyl("pole", (x, y, z0 + 5.75), 0.17, 11.5,
        M["pole"], coll="STREET_ASSETS", verts=12)
    cyl("pole_base", (x, y, z0 + 0.35), 0.26, 0.7, M["concrete"], coll="STREET_ASSETS", verts=12)
    anchors = []
    for (zz, ln) in ((9.7, 2.1), (10.55, 1.7)):
        box("crossarm", (x, y, zz), (0.13, ln, 0.13), M["wood_arm"], coll="STREET_ASSETS")
        for sgn in (-1, 1):
            anchors.append(Vector((x, y + sgn * ln / 2, zz)))
    anchors.append(Vector((x, y, 11.45)))
    if transformer:
        cyl("transformer", (x, y - side * 0.42, 8.7), 0.34, 1.15, M["metal_dark"],
            coll="STREET_ASSETS", verts=14)
        cyl("trans_cap", (x, y - side * 0.42, 9.32), 0.2, 0.12, M["metal"], coll="STREET_ASSETS", verts=12)
    if lamp:
        out = -side
        tube("lamp_arm", (x, y + out * 0.1, 7.05), (x, y + out * 1.9, 7.35), 0.04, M["metal_dark"])
        box("lamp_head", (x, y + out * 2.0, 7.32), (0.28, 0.85, 0.12), M["metal"])
        box("lamp_lens", (x, y + out * 2.0, 7.25), (0.2, 0.7, 0.03), M["headlight"])
    # guy wire
    tube("guywire", (x, y, 10.2), (x + 2.6, y + side * 1.8, 0.12), 0.012, M["wire"])
    return anchors, Vector((x, y, 10.9))


def build_poles_wires():
    south = [pole(x, -1) for x in (-28, 0, 28)]
    north = [pole(x, 1) for x in (-14, 14, 42)]
    for group in (south, north):
        for a, b in zip(group, group[1:]):
            for pa, pb in zip(a[0], b[0]):
                wire_curve("wire", pa, pb, 0.65, M["wire"])
    # service drops pole -> nearest facades
    drops = [((-28, -1), (-26, -1)), ((0, -1), (-3.0, -1)), ((28, -1), (26, -1)),
             ((-14, 1), (-16, 1)), ((14, 1), (7.5, 1)), ((42, 1), (38, 1))]
    polemap = {}
    for x, s in ((-28, -1), (0, -1), (28, -1), (-14, 1), (14, 1), (42, 1)):
        polemap[(x, s)] = Vector((x, s * 5.95, 10.4))
    for (px, ps), (bx, bs) in drops:
        wire_curve("servicedrop", polemap[(px, ps)], (bx, bs * FRONT, 5.6), 0.85, M["wire"])


def vending(x, y, side, matkey, body_mat):
    out = -side
    box("vend_body", (x, y, 0.12 + 0.915), (1.03, 0.73, 1.83), body_mat, coll="STREET_ASSETS")
    plane("vend_front", (x, y + out * 0.375, 0.12 + 0.915), 1.03, 1.83, M[matkey],
          normal=(0, out, 0), coll="STREET_ASSETS", shadow=False)
    plane("vend_header", (x, y + out * 0.378, 0.12 + 1.66), 1.03, 0.30, M["vending_header"],
          normal=(0, out, 0), coll="STREET_ASSETS", shadow=False)
    for fx in (-0.42, 0.42):
        box("vend_foot", (x + fx, y, 0.15), (0.1, 0.5, 0.06), M["metal_dark"], coll="STREET_ASSETS")


def build_props():
    vending(-6.2, -5.95, -1, "vending1", M["white_paint"])
    vending(-19.5, 5.95, 1, "vending2", M["metal_dark"])
    vending(20.5, -5.95, -1, "vending2", M["metal_dark"])
    # red post box near SE corner of crossing
    cyl("postbox", (9.3, -5.8, 0.65), 0.26, 1.05, M["redbox"], verts=18)
    bpy.ops.mesh.primitive_uv_sphere_add(segments=18, ring_count=10, radius=0.26, location=(9.3, -5.8, 1.18))
    dome = bpy.context.active_object
    dome.name = "postbox_dome"
    dome.scale = (1, 1, 0.55)
    dome.data.materials.append(M["redbox"])
    to_coll(dome, "STREET_ASSETS")
    plane("postbox_front", (9.3, -5.52, 0.85), 0.44, 0.44, M["mailbox_front"],
          normal=(0, 1, 0), coll="STREET_ASSETS", shadow=False)
    # speed-limit sign (faces west toward approaching camera)
    tube("sign30_pole", (-21.6, -5.75, 0.12), (-21.6, -5.75, 3.1), 0.035, M["metal"])
    cyl("sign30", (-21.6, -5.75, 2.9), 0.31, 0.03, M["speed30"],
        rot=(0, math.radians(90), 0), verts=24)
    # pedestrian crossing sign at SW corner of cross street
    tube("signx_pole", (9.4, -5.7, 0.12), (9.4, -5.7, 3.0), 0.035, M["metal"])
    plane("signx", (9.4, -5.7, 2.72), 0.62, 0.62, M["crosswalk_sign"],
          normal=(-1, 0, 0), coll="STREET_ASSETS", shadow=False)
    # convex traffic mirror NE corner
    tube("mirror_pole", (17.45, 5.9, 0.12), (17.45, 5.9, 3.3), 0.045, M["metal"])
    cyl("mirror", (17.45, 5.55, 3.25), 0.30, 0.05, M["metal"],
        rot=(math.radians(75), 0, math.radians(35)), verts=20)
    # newspaper box by konbini
    box("newsbox", (-17.2, -5.9, 0.55), (0.55, 0.45, 0.95), M["redbox"], coll="STREET_ASSETS")
    plane("newsbox_glass", (-17.2, -5.66, 0.72), 0.42, 0.5, M["glass_pale"],
          normal=(0, 1, 0), coll="STREET_ASSETS", shadow=False)
    # trash bins at corner
    for i, c in enumerate(((0.3, 0.3, 0.32), (0.25, 0.45, 0.3), (0.55, 0.5, 0.3))):
        cyl("bin", (8.6 + i * 0.42, -5.95, 0.45), 0.17, 0.66, col_mat(f"bin{i}", c, rough=0.7), verts=12)
    # poster on south pole at x=0
    plane("pole_poster", (0, -5.72, 1.7), 0.5, 0.68, M["poster_sale"],
          normal=(0, 1, 0), coll="STREET_ASSETS", shadow=False)
    plane("pole_notice", (-28, -5.72, 1.65), 0.45, 0.6, M["poster_notice"],
          normal=(0, 1, 0), coll="STREET_ASSETS", shadow=False)
    # bicycle-parking sign near rack
    tube("bike_sign_pole", (-11.2, -5.85, 0.12), (-11.2, -5.85, 2.5), 0.03, M["metal"])
    plane("bike_sign", (-11.2, -5.85, 2.25), 0.5, 1.15, M["sign_jitensha"],
          normal=(0, 1, 0), coll="STREET_ASSETS", shadow=False)
    # flower pots outside hanaya (north)
    for i, px in enumerate((-16.8, -15.9, -15.0, -13.2)):
        cyl("pot", (px, 5.95, 0.28), 0.17, 0.32, M["terra"], coll="VEGETATION", verts=12)
        bpy.ops.mesh.primitive_ico_sphere_add(subdivisions=2, radius=0.34, location=(px, 5.95, 0.72))
        b = bpy.context.active_object
        b.name = "potplant"
        b.data.materials.append(M["canopy_solid"])
        to_coll(b, "VEGETATION")


# ---------------------------------------------------------------- vegetation
def tree(x, side, s=1.0, seed=3):
    rng = random.Random(seed)
    y = side * 5.55
    z0 = 0.12
    tube("trunk", (x, y, z0), (x + rng.uniform(-0.2, 0.2), y, z0 + 2.9 * s), 0.11 * s, M["trunk"], coll="VEGETATION")
    canopy_root = bpy.data.objects.new("tree_canopy", None)
    COLL["VEGETATION"].objects.link(canopy_root)
    canopy_root.location = (x, y, z0 + 2.6 * s)
    tops = []
    for i in range(5):
        bx = x + rng.uniform(-1.0, 1.0) * s
        by = y + rng.uniform(-0.5, 0.5) * s
        bz = z0 + rng.uniform(3.4, 4.3) * s
        tube("branch", (x, y, z0 + 2.3 * s), (bx, by, bz - 0.5), 0.05 * s, M["trunk"], coll="VEGETATION")
        tops.append((bx, by, bz))
    blobs = []
    for (bx, by, bz) in tops:
        bpy.ops.mesh.primitive_ico_sphere_add(subdivisions=2, radius=rng.uniform(0.8, 1.22) * s,
                                              location=(bx, by, bz))
        b = bpy.context.active_object
        b.name = "canopy_blob"
        for v in b.data.vertices:
            v.co *= rng.uniform(0.66, 1.36)
        b.scale = (1.15, 0.95, 0.8)
        b.data.materials.append(M["canopy_solid"])
        for _p in b.data.polygons:
            _p.use_smooth = False
        to_coll(b, "VEGETATION")
        blobs.append(b)
        pass  # leaf cards removed: displaced blobs read better at this scale
    # gentle parent for sway (identity-ish offset; use matrix inverse)
    bpy.context.view_layer.update()
    inv = canopy_root.matrix_world.inverted()
    for b in blobs:
        b.parent = canopy_root
        b.matrix_parent_inverse = inv
    return canopy_root


def build_vegetation():
    roots = []
    roots.append(tree(-22, 1, 1.05, 31))
    roots.append(tree(-6, 1, 0.95, 32))
    roots.append(tree(21, 1, 1.1, 33))
    roots.append(tree(36, 1, 1.0, 34))
    roots.append(tree(-18, -1, 1.0, 35))
    roots.append(tree(24, -1, 1.05, 36))
    roots.append(tree(38, -1, 0.95, 37))
    roots.append(tree(-34, -1, 1.1, 38))
    # sway animation
    for ri, root in enumerate(roots):
        ph = ri * 1.3
        for f in (1, 140, 280, 420, FRAMES):
            t = (f - 1) / FPS
            root.rotation_euler = (0.012 * math.sin(t * 1.4 + ph), 0.010 * math.sin(t * 1.1 + ph * 2), 0)
            root.keyframe_insert("rotation_euler", frame=f)


# ---------------------------------------------------------------- vehicles
def _grp(name, coll="VEHICLES"):
    g = bpy.data.objects.new(name, None)
    COLL[coll].objects.link(g)
    return g


def _adopt(g, o):  # group is at origin/identity while adopting: no depsgraph update needed
    o.parent = g
    o.matrix_parent_inverse = g.matrix_world.inverted()
    return o


def _gbox(g, name, loc, dims, mat, bevel=0.0, rot=(0, 0, 0)):
    o = box(name, loc, dims, mat, rot=rot, coll="VEHICLES", bevel=bevel)
    return _adopt(g, o)


def kei_van(pos, yaw, matkey, scale=1.0):
    g = _grp("kei_van")
    body = M[matkey]
    _gbox(g, "van_lower", (0, 0, 0.78), (3.35, 1.46, 1.15), body, bevel=0.09)
    _gbox(g, "van_cabin", (0.02, 0, 1.62), (3.05, 1.42, 0.72), body, bevel=0.1)
    _gbox(g, "van_glassband", (0.02, 0, 1.66), (2.92, 1.47, 0.46), M["glass_dark"], bevel=0.06)
    for px in (-1.38, -0.45, 0.55, 1.42):
        _gbox(g, "van_pillar", (px, 0, 1.66), (0.1, 1.49, 0.5), body)
    _gbox(g, "van_windshield", (1.5, 0, 1.6), (0.06, 1.3, 0.62), M["glass_dark"],
          rot=(0, math.radians(-16), 0))
    for sx in (-1, 1):
        for sy in (-1, 1):
            bpy.ops.mesh.primitive_cylinder_add(vertices=16, radius=0.30, depth=0.18,
                                                location=((1.08 if sx > 0 else -1.08), sy * 0.66, 0.30),
                                                rotation=(math.radians(90), 0, 0))
            w = bpy.context.active_object
            w.name = "van_wheel"
            w.data.materials.append(M["tire"])
            to_coll(w, "VEHICLES")
            _adopt(g, w)
            bpy.ops.mesh.primitive_cylinder_add(vertices=12, radius=0.15, depth=0.2,
                                                location=((1.08 if sx > 0 else -1.08), sy * 0.66, 0.30),
                                                rotation=(math.radians(90), 0, 0))
            hb = bpy.context.active_object
            hb.name = "van_hub"
            hb.data.materials.append(M["hub"])
            to_coll(hb, "VEHICLES")
            _adopt(g, hb)
    for sy in (-1, 1):
        _gbox(g, "van_headlight", (1.68, sy * 0.48, 0.95), (0.06, 0.42, 0.2), M["headlight"])
        _gbox(g, "van_taillight", (-1.68, sy * 0.5, 1.0), (0.06, 0.34, 0.28), M["taillight"])
        _gbox(g, "van_mirror", (1.42, sy * 0.82, 1.5), (0.08, 0.14, 0.22), M["metal_dark"])
    _gbox(g, "van_bump_f", (1.7, 0, 0.5), (0.14, 1.4, 0.3), M["metal_dark"])
    _gbox(g, "van_bump_r", (-1.7, 0, 0.5), (0.14, 1.4, 0.3), M["metal_dark"])
    _gbox(g, "van_plate_f", (1.78, 0, 0.62), (0.03, 0.36, 0.18), M["plate_kei"])
    _gbox(g, "van_plate_r", (-1.78, 0, 0.78), (0.03, 0.36, 0.18), M["plate_kei"])
    g.location = pos
    g.rotation_euler = (0, 0, yaw)
    g.scale = (scale, scale, scale)
    return g


def sedan(pos, yaw, matkey):
    g = _grp("sedan")
    body = M[matkey]
    _gbox(g, "car_lower", (0, 0, 0.62), (4.25, 1.68, 0.72), body, bevel=0.12)
    _gbox(g, "car_cabin", (-0.18, 0, 1.18), (2.25, 1.56, 0.52), body, bevel=0.14)
    _gbox(g, "car_glass", (-0.18, 0, 1.2), (2.1, 1.6, 0.34), M["glass_dark"], bevel=0.08)
    for px in (-1.15, -0.18, 0.8):
        _gbox(g, "car_pillar", (px, 0, 1.2), (0.09, 1.62, 0.38), body)
    for sx in (-1, 1):
        for sy in (-1, 1):
            bpy.ops.mesh.primitive_cylinder_add(vertices=16, radius=0.32, depth=0.2,
                                                location=(sx * 1.42, sy * 0.74, 0.32),
                                                rotation=(math.radians(90), 0, 0))
            w = bpy.context.active_object
            w.name = "car_wheel"
            w.data.materials.append(M["tire"])
            to_coll(w, "VEHICLES")
            _adopt(g, w)
    for sy in (-1, 1):
        _gbox(g, "car_headlight", (2.12, sy * 0.52, 0.78), (0.07, 0.5, 0.18), M["headlight"])
        _gbox(g, "car_taillight", (-2.12, sy * 0.54, 0.82), (0.07, 0.44, 0.16), M["taillight"])
    _gbox(g, "car_plate_f", (2.16, 0, 0.55), (0.03, 0.36, 0.18), M["plate_white"])
    _gbox(g, "car_plate_r", (-2.16, 0, 0.68), (0.03, 0.36, 0.18), M["plate_white"])
    g.location = pos
    g.rotation_euler = (0, 0, yaw)
    return g


def bicycle(pos, yaw, matkey, lean=0.0):
    g = _grp("bicycle")
    fr = M[matkey]
    rear = Vector((-0.52, 0, 0.34)); front = Vector((0.52, 0, 0.34))
    seat = Vector((-0.16, 0, 0.92)); head = Vector((0.40, 0, 0.94))
    bb = Vector((-0.02, 0, 0.40))
    links = [(rear, seat), (seat, head), (head, bb), (bb, seat), (bb, rear), (head, front)]
    for a, b in links:
        t = tube("bike_frame", a, b, 0.021, fr, coll="VEHICLES")
        _adopt(g, t)
    for c in (rear, front):
        bpy.ops.mesh.primitive_torus_add(major_radius=0.34, minor_radius=0.022,
                                         major_segments=20, minor_segments=8,
                                         location=c, rotation=(math.radians(90), 0, 0))
        w = bpy.context.active_object
        w.name = "bike_wheel"
        w.data.materials.append(M["tire"])
        to_coll(w, "VEHICLES")
        _adopt(g, w)
        for a in (0, 60, 120):
            ar = math.radians(a)
            d = Vector((0.33 * math.cos(ar), 0, 0.33 * math.sin(ar)))
            sp = tube("spoke", c - d, c + d, 0.006, M["hub"], coll="VEHICLES")
            _adopt(g, sp)
    hb = tube("handlebar", head + Vector((0.03, -0.21, 0.10)), head + Vector((0.03, 0.21, 0.10)),
              0.018, M["metal_dark"], coll="VEHICLES")
    _adopt(g, hb)
    _gbox(g, "bike_seat", (-0.18, 0, 0.97), (0.24, 0.14, 0.05), M["metal_dark"])
    _gbox(g, "bike_basket", (0.50, 0, 0.74), (0.24, 0.30, 0.20), M["basket"], bevel=0.03)
    _gbox(g, "bike_rack", (-0.52, 0, 0.74), (0.30, 0.20, 0.03), M["metal_dark"])
    for gy in (-0.19, 0.19):
        gt = tube("bike_grip", head + Vector((0.03, gy * 0.8, 0.10)), head + Vector((0.03, gy, 0.10)),
                  0.024, M["tire"], coll="VEHICLES")
        _adopt(g, gt)
    bpy.ops.mesh.primitive_cylinder_add(vertices=20, radius=0.11, depth=0.03,
                                        location=bb + Vector((0, 0.035, 0)),
                                        rotation=(math.radians(90), 0, 0))
    cg = bpy.context.active_object
    cg.name = "bike_chainguard"
    cg.data.materials.append(fr)
    to_coll(cg, "VEHICLES")
    _adopt(g, cg)
    _gbox(g, "bike_stand", (-0.3, 0.08, 0.16), (0.04, 0.04, 0.34), M["metal_dark"],
          rot=(math.radians(25), 0, 0))
    g.location = pos
    g.rotation_euler = (lean, 0, yaw)
    return g


def build_vehicles():
    kei_van((-16, 2.35, 0.0), 0.0, "car_blue")
    kei_van((33, 2.35, 0.0), 0.0, "van_white")
    sedan((24, -2.35, 0.0), math.pi, "car_silver")
    sedan((-30, -2.35, 0.0), math.pi, "car_blue")
    # bicycle rack outside konbini (south)
    tube("rack", (-14.6, -5.95, 0.55), (-11.4, -5.95, 0.55), 0.03, M["metal"])
    bicycle((-14.0, -6.08, 0.12), math.radians(90), "bike_red", lean=0.10)
    bicycle((-13.0, -6.08, 0.12), math.radians(90), "bike_black", lean=-0.08)
    bicycle((-12.0, -6.08, 0.12), math.radians(90), "bike_silver", lean=0.06)
    # leaning on the x=0 pole, by jitensha shop, and near super
    bicycle((0.35, -5.62, 0.12), math.radians(-24), "bike_black", lean=0.18)
    bicycle((4.6, 6.05, 0.12), math.radians(96), "bike_red", lean=0.09)
    bicycle((5.8, 6.05, 0.12), math.radians(88), "bike_silver", lean=-0.07)
    bicycle((-20.5, 6.0, 0.12), math.radians(93), "bike_black", lean=0.12)


# ---------------------------------------------------------------- pedestrians
PED_FORWARD = -1  # local walking axis sign (flip after QA still)


def prep_action(src, scale_t=0.72, phase=0.0):
    a = src.copy()
    for fc in a.fcurves:
        for kp in fc.keyframe_points:
            kp.co.x = kp.co.x * scale_t + phase
            kp.handle_left.x = kp.handle_left.x * scale_t + phase
            kp.handle_right.x = kp.handle_right.x * scale_t + phase
        kp0 = fc.keyframe_points[0]
        m = fc.modifiers.new("CYCLES")
        m.mode_before = "REPEAT"
        m.mode_after = "REPEAT"
    return a


def yaw_for(dx, dy):
    """Yaw so the model's local -Y (its forward) points along (dx, dy)."""
    base = math.atan2(dx, -dy)
    return base if PED_FORWARD < 0 else base + math.pi


def make_ped(orig_arm, orig_mesh, name, action, scale, basis, cats=None, palette=None):
    root = bpy.data.objects.new(name + "_root", None)
    COLL["PEDESTRIANS"].objects.link(root)
    arm = orig_arm.copy()
    arm.name = name + "_arm"
    COLL["PEDESTRIANS"].objects.link(arm)
    mesh = orig_mesh.copy()
    mesh.name = name + "_mesh"
    mesh.data = orig_mesh.data.copy()
    if cats is not None and palette is not None:
        apply_palette(mesh, cats, palette, name)
    COLL["PEDESTRIANS"].objects.link(mesh)
    if mesh.modifiers and "Armature" in mesh.modifiers:
        mesh.modifiers["Armature"].object = arm
    arm.parent = root
    arm.matrix_parent_inverse = basis
    mesh.parent = arm
    mesh.matrix_parent_inverse = Matrix.Identity(4)
    arm.animation_data_create()
    arm.animation_data.action = action
    root.scale = (scale, scale, scale)
    return root


def ped_path(root, p0, p1, yaw=None, z=0.12):
    if yaw is None:
        yaw = yaw_for(p1[0] - p0[0], p1[1] - p0[1])
    root.location = (*p0, z)
    root.rotation_euler = (0, 0, yaw)
    root.keyframe_insert("location", frame=1)
    root.keyframe_insert("rotation_euler", frame=1)
    root.location = (*p1, z)
    root.keyframe_insert("location", frame=FRAMES)
    root.keyframe_insert("rotation_euler", frame=FRAMES)
    root.location = (*p0, z)
    root.rotation_euler = (0, 0, yaw)
    if root.animation_data and root.animation_data.action:
        for fc in root.animation_data.action.fcurves:
            if fc.data_path in ("location", "rotation_euler"):
                for kp in fc.keyframe_points:
                    kp.interpolation = "LINEAR"


PED_CATS = ["skin", "shirt", "pants", "shoes", "hair"]


def ped_categories(orig_mesh):
    """Classify bind-pose polygons by rest world position (unscaled figure):
    head/hair cap, neck, sleeves vs forearms, torso/hips, legs, feet."""
    bpy.context.view_layer.update()
    mw = orig_mesh.matrix_world
    me = orig_mesh.data
    cats = []
    for poly in me.polygons:
        c = Vector((0, 0, 0))
        for vi in poly.vertices:
            c += mw @ me.vertices[vi].co
        c /= len(poly.vertices)
        pz, py = c.z, abs(c.y)
        if pz > 1.37:
            ci = 4                      # hair cap
        elif pz > 1.21:
            ci = 0                      # head
        elif py > 0.33 and pz > 0.70:
            ci = 0                      # forearms / hands
        elif py > 0.17 and pz > 0.84:
            ci = 1                      # sleeves / shoulders
        elif pz > 1.12 and py < 0.13:
            ci = 0                      # neck
        elif pz < 0.11:
            ci = 3                      # shoes
        elif pz < 0.73:
            ci = 2                      # hips + trousers
        else:
            ci = 1                      # torso
        cats.append(ci)
    return cats


def obj_mat(name, tex, scale=6.0, tint_lin=(1, 1, 1), rough=0.9, sss=0.0, bump_s=0.0):
    """Object-coordinate tiled texture material (stable under skinning):
    AI/photographic micro-textures projected through the object's bind space."""
    if name in _MATS:
        return _MATS[name]
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    nt = m.node_tree
    b = nt.nodes["Principled BSDF"]
    b.inputs["Roughness"].default_value = rough
    tc = nt.nodes.new("ShaderNodeTexCoord")
    mp = nt.nodes.new("ShaderNodeMapping")
    mp.inputs["Scale"].default_value = (scale, scale, scale)
    itp = nt.nodes.new("ShaderNodeTexImage")
    itp.image = _img(tex)
    itp.extension = "REPEAT"
    nt.links.new(tc.outputs["Object"], mp.inputs["Vector"])
    nt.links.new(mp.outputs["Vector"], itp.inputs["Vector"])
    mix = nt.nodes.new("ShaderNodeMixRGB")
    mix.blend_type = "MULTIPLY"
    mix.inputs["Fac"].default_value = 1.0
    mix.inputs["Color2"].default_value = (*tint_lin, 1.0)
    nt.links.new(itp.outputs["Color"], mix.inputs["Color1"])
    nt.links.new(mix.outputs["Color"], b.inputs["Base Color"])
    if bump_s > 0:
        bp = nt.nodes.new("ShaderNodeBump")
        bp.inputs["Strength"].default_value = bump_s
        bp.inputs["Distance"].default_value = 0.012
        nt.links.new(itp.outputs["Color"], bp.inputs["Height"])
        nt.links.new(bp.outputs["Normal"], b.inputs["Normal"])
    if sss > 0 and "Subsurface Weight" in b.inputs:
        b.inputs["Subsurface Weight"].default_value = sss
        if "Subsurface Radius" in b.inputs:
            b.inputs["Subsurface Radius"].default_value = (0.85, 0.45, 0.30)
        if "Subsurface Scale" in b.inputs:
            b.inputs["Subsurface Scale"].default_value = 0.6
    _MATS[name] = m
    return m


def _lin_ratio(pal_srgb, texavg_srgb):
    pl = srgb(pal_srgb)
    tl = srgb(texavg_srgb)
    return tuple(max(0.15, min(3.2, pl[i] / max(tl[i], 0.03))) for i in range(3))


def apply_palette(mesh_obj, cats, palette, tag):
    me = mesh_obj.data
    me.materials.clear()
    skin = obj_mat(f"{tag}_skin", "skin_color", scale=7.0,
                   tint_lin=_lin_ratio(palette["skin"], (0.78, 0.63, 0.53)),
                   rough=0.55, sss=0.42, bump_s=0.15)
    shirt = obj_mat(f"{tag}_shirt", "cotton_color", scale=5.0,
                    tint_lin=_lin_ratio(palette["shirt"], (0.59, 0.59, 0.58)),
                    rough=0.92, bump_s=0.12)
    p = palette["pants"]
    if p[2] >= p[0] and p[2] >= p[1]:
        pants = obj_mat(f"{tag}_pants", "denim_color", scale=5.0,
                        tint_lin=_lin_ratio(p, (0.17, 0.24, 0.38)), rough=0.9, bump_s=0.12)
    else:
        pants = obj_mat(f"{tag}_pants", "cotton_color", scale=5.0,
                        tint_lin=_lin_ratio(p, (0.59, 0.59, 0.58)), rough=0.94, bump_s=0.12)
    shoes = obj_mat(f"{tag}_shoes", "cotton_color", scale=6.0,
                    tint_lin=_lin_ratio(palette["shoes"], (0.59, 0.59, 0.58)),
                    rough=0.42, bump_s=0.08)
    hair = col_mat(f"{tag}_hair", palette["hair"], rough=0.5)
    for mat in (skin, shirt, pants, shoes, hair):
        me.materials.append(mat)
    for poly, ci in zip(me.polygons, cats):
        poly.material_index = ci


def _bone_cats(mesh_obj):
    """Per-polygon wardrobe category from dominant bone vertex group (Xbot)."""
    me = mesh_obj.data
    names = [g.name for g in mesh_obj.vertex_groups]

    def cat_of(bname):
        b = bname.split(":")[-1]
        if b in ("Head", "Neck"):
            return 0                       # skin
        if b in ("LeftArm", "RightArm", "Spine", "Spine1", "Spine2", "Chest") or "Shoulder" in b or "Clavicle" in b:
            return 1                       # shirt (upper arm = short sleeve)
        if b in ("Hips", "LeftUpLeg", "RightUpLeg", "LeftLeg", "RightLeg"):
            return 2                       # pants
        if b in ("LeftFoot", "RightFoot", "LeftToeBase", "RightToeBase"):
            return 3                       # shoes
        return 0                           # hands / forearms -> skin
    cats = []
    for poly in me.polygons:
        if not names:
            cats.append(1)
            continue
        acc = {}
        for vi in poly.vertices:
            for g in me.vertices[vi].groups:
                acc[g.group] = acc.get(g.group, 0.0) + g.weight
        top = max(acc, key=acc.get) if acc else 0
        cats.append(cat_of(names[top]))
    # hair cap: skin-classified polys high on the skull facing up (bind pose, world)
    bpy.context.view_layer.update()
    mw = mesh_obj.matrix_world
    nm = mw.to_3x3().normalized()
    for i, poly in enumerate(me.polygons):
        if cats[i] == 0:
            c = Vector((0, 0, 0))
            for vi in poly.vertices:
                c += mw @ me.vertices[vi].co
            c /= len(poly.vertices)
            wn = (nm @ poly.normal).z
            if (c.z > 1.66 and wn > -0.2) or (c.z > 1.56 and wn > 0.45):
                cats[i] = 4                  # hair
    return cats


def _retarget_walk(src_action, src_arm, dst_arm, new_name):
    """Transfer src walk to dst rig by evaluated-matrix baking.

    For each source frame, read evaluated posed bone matrices in src
    armature space, convert into dst armature space with
    C = dst.matrix_local^-1 * src.matrix_local (the two rigs' imported
    object frames differ by a -90deg X rotation -- ignoring this was the
    root cause of every arm/leg failure of the copy/multiply/conjugation
    approaches), then decompose L_d = Mrel_d^-1 * Pd(parent)^-1 * Pd
    into location/quaternion keys (LINEAR, sign-continuous)."""
    sc = bpy.context.scene
    sb = {b.name: b for b in src_arm.data.bones}
    db = {b.name: b for b in dst_arm.data.bones}
    C = dst_arm.matrix_local.inverted() @ src_arm.matrix_local.copy()

    def _rel(b):
        m = b.matrix_local.copy()
        if b.parent:
            m = b.parent.matrix_local.inverted() @ m
        return m

    Mdrel_inv = {n: _rel(db[n]).inverted() for n in db}
    saved = None
    if src_arm.animation_data:
        saved = (src_arm.animation_data.action,
                 [t.mute for t in src_arm.animation_data.nla_tracks])
        src_arm.animation_data.action = src_action
        for t in src_arm.animation_data.nla_tracks:
            t.mute = True
    else:
        src_arm.animation_data_create()
        src_arm.animation_data.action = src_action
    f0, f1 = src_action.frame_range
    frames = list(range(int(round(f0)), int(round(f1)) + 1))
    names = [n for n in db if n in sb]
    locs = {n: [] for n in names}
    quats = {n: [] for n in names}
    prev = {}
    for t in frames:
        sc.frame_set(t)
        dg = bpy.context.evaluated_depsgraph_get()
        sev = src_arm.evaluated_get(dg)
        Ps = {pb.name: pb.matrix.copy() for pb in sev.pose.bones}
        Pd = {n: (C @ Ps[n]) for n in names}
        for n in names:
            par = db[n].parent.name if db[n].parent else None
            Pp = Pd[par] if par in Pd else Matrix.Identity(4)
            L = Mdrel_inv[n] @ Pp.inverted() @ Pd[n]
            locs[n].append(L.translation.copy())
            q = L.to_quaternion()
            if n in prev and q.dot(prev[n]) < 0:
                q.negate()
            prev[n] = q.copy()
            quats[n].append(q)
    if saved is not None:
        src_arm.animation_data.action = saved[0]
        for tr, m in zip(src_arm.animation_data.nla_tracks, saved[1]):
            tr.mute = m
    act = bpy.data.actions.new(new_name)
    for n in names:
        for i in range(3):
            nf = act.fcurves.new(f'pose.bones["{n}"].location', index=i)
            nf.keyframe_points.add(len(frames))
            for j, kp in enumerate(nf.keyframe_points):
                kp.co = (frames[j], locs[n][j][i])
                kp.interpolation = "LINEAR"
            nf.update()
        for i in range(4):
            nf = act.fcurves.new(f'pose.bones["{n}"].rotation_quaternion', index=i)
            nf.keyframe_points.add(len(frames))
            for j, kp in enumerate(nf.keyframe_points):
                kp.co = (frames[j], (quats[n][j].w, quats[n][j].x,
                                     quats[n][j].y, quats[n][j].z)[i])
                kp.interpolation = "LINEAR"
            nf.update()
    return act

def _walk_strip(arm, action, start_frame, speed, phase=0.0):
    """NLA strip: Xbot walk stride is 1.46 m per 23.2-frame cycle @24fps authoring;
    scene runs at FPS, so strip scale s gives speed = 1.46*FPS/(23.2*s)."""
    if arm.animation_data is None:
        arm.animation_data_create()
    arm.animation_data.action = None
    for tr in list(arm.animation_data.nla_tracks):
        arm.animation_data.nla_tracks.remove(tr)
    # phase: shift a copy of the action so the strip window starts mid-cycle
    act = action.copy()
    pf = phase * 23.2
    for fc in act.fcurves:
        for kp in fc.keyframe_points:
            kp.co.x += pf
            kp.handle_left.x += pf
            kp.handle_right.x += pf
    trk = arm.animation_data.nla_tracks.new()
    trk.name = "walk"
    st = trk.strips.new(act.name, int(start_frame), act)
    st.scale = 1.46 * FPS / (23.2 * speed)
    st.repeat = 0                        # infinite
    return st


def _spawn(root_name, arm, meshes, action, scale, start_frame, speed, phase, keys, zlift=0.0,
           mode="strip", yaw_keys=None):
    """Parent armature+meshes under a root, animate timed (frame, pos, yaw) keys."""
    root = bpy.data.objects.new(root_name + "_root", None)
    COLL["PEDESTRIANS"].objects.link(root)
    arm.parent = root
    arm.matrix_parent_inverse = Matrix.Identity(4)
    for m in meshes:
        m.parent = arm
        for mod in m.modifiers:
            if mod.type == "ARMATURE":
                mod.object = arm
        to_coll(m, "PEDESTRIANS")
    to_coll(arm, "PEDESTRIANS")
    root.scale = (scale, scale, scale)
    if mode == "action":
        if arm.animation_data is None:
            arm.animation_data_create()
        for tr in list(arm.animation_data.nla_tracks):
            arm.animation_data.nla_tracks.remove(tr)
        arm.animation_data.action = prep_action(action, scale_t=1.2586 / speed, phase=phase * 23.2)
    else:
        _walk_strip(arm, action, start_frame, speed, phase)
    for f, pos in keys:
        root.location = (pos[0], pos[1], pos[2] + zlift)
        root.keyframe_insert("location", frame=f)
    if yaw_keys:
        for f, yw in yaw_keys:
            root.rotation_euler = (0, 0, yw)
            root.keyframe_insert("rotation_euler", frame=f)
    else:
        yaw = yaw_for(keys[-1][1][0] - keys[0][1][0], keys[-1][1][1] - keys[0][1][1])
        root.rotation_euler = (0, 0, yaw)
        root.keyframe_insert("rotation_euler", frame=1)
        root.keyframe_insert("rotation_euler", frame=FRAMES)
    if root.animation_data and root.animation_data.action:
        for fc in root.animation_data.action.fcurves:
            if fc.data_path in ("location", "rotation_euler"):
                for kp in fc.keyframe_points:
                    kp.interpolation = "LINEAR"
    return root


def _import_char(path, want_arm_bone="mixamorig:Hips"):
    sc = bpy.context.scene
    before = set(sc.objects)
    bpy.ops.import_scene.gltf(filepath=path)
    new = [o for o in sc.objects if o not in before]
    arm = None
    meshes = []
    for o in new:
        if o.type == "ARMATURE" and want_arm_bone in o.data.bones:
            arm = o
        elif o.type == "MESH" and len(o.data.vertices) > 100:
            meshes.append(o)
    # drop stray helper geometry (icospheres, conversion empties handled by caller)
    keep = set(meshes) | ({arm} if arm else set())
    for o in new:
        if o not in keep and o.parent is None:
            bpy.data.objects.remove(o, do_unlink=True)
    return arm, meshes


def _clone_char(arm, meshes, tag):
    na = arm.copy()
    na.name = tag + "_arm"
    COLL["PEDESTRIANS"].objects.link(na)
    nmeshes = []
    for m in meshes:
        nm = m.copy()
        nm.data = m.data.copy()
        nm.name = tag + "_" + m.name
        COLL["PEDESTRIANS"].objects.link(nm)
        for mod in nm.modifiers:
            if mod.type == "ARMATURE":
                mod.object = na
        nmeshes.append(nm)
    return na, nmeshes


def build_pedestrians():
    # ---- Xbot (male Mixamo scan, hyperreal surface) with authored wardrobe
    xarm, xmeshes = _import_char(os.path.join(ROOT, "assets", "models", "Xbot.glb"))
    xwalk = next(a for a in bpy.data.actions if a.name.startswith("walk"))
    XC = {m.name: _bone_cats(m) for m in xmeshes if m.vertex_groups}
    PAL = {
        "pedB": dict(skin=(0.82, 0.60, 0.46), shirt=(0.24, 0.35, 0.56), pants=(0.17, 0.17, 0.19),
                     shoes=(0.32, 0.21, 0.13), hair=(0.13, 0.10, 0.08)),
        "pedD": dict(skin=(0.75, 0.53, 0.39), shirt=(0.90, 0.89, 0.85), pants=(0.34, 0.36, 0.27),
                     shoes=(0.16, 0.14, 0.13), hair=(0.08, 0.07, 0.06)),
    }
    # pedB: the original Xbot, blue shirt, walks west on the south sidewalk (close head-on pass ~f209)
    for m in xmeshes:
        if m.name in XC:
            apply_palette(m, XC[m.name], PAL["pedB"], "pedB")
    _spawn("pedB", xarm, xmeshes, xwalk, 0.96, 1, 1.38, 0.3,
           [(1, (9.0, -5.15, 0.26)), (FRAMES, (9.0 - 1.38 * (FRAMES - 1) / FPS, -5.15, 0.26))], mode="action")
    # pedD: clone in white shirt, strolls east ahead of the camera (same direction, pulls away slowly)
    darm, dmeshes = _clone_char(xarm, xmeshes, "pedD")
    for m in dmeshes:
        src = next(s for s in xmeshes if m.name.endswith(s.name))
        if src.name in XC:
            apply_palette(m, XC[src.name], PAL["pedD"], "pedD")
    _spawn("pedD", darm, dmeshes, xwalk, 1.0, 1, 1.52, 0.65,
           [(1, (-16.0, 5.15, 0.26)), (FRAMES, (-16.0 + 1.52 * (FRAMES - 1) / FPS, 5.15, 0.26))], mode="action")
    # ---- Michelle (female Mixamo, textured outfit) with Xbot walk retargeted
    marm, mmeshes = _import_char(os.path.join(ROOT, "assets", "models", "Michelle.glb"))
    mwalk = _retarget_walk(xwalk, xarm, marm, "MichelleWalk")
    SW = 0.26 + 0.033          # sidewalk top + her -0.033 m walk dip
    # pedA: original Michelle, north sidewalk westbound (passes camera's x ~f185)
    _spawn("pedA", marm, mmeshes, mwalk, 1.01, 1, 1.42, 0.15,
           [(1, (6.0, 5.80, SW)), (FRAMES, (6.0 - 1.42 * (FRAMES - 1) / FPS, 5.80, SW))],
           mode="action")
    # pedC: clone crossing the street in front of the viewer, starts at f150
    carm, cmeshes = _clone_char(marm, mmeshes, "pedC")
    _spawn("pedC", carm, cmeshes, mwalk, 0.97, 1, 1.27, 0.45,
           [(1, (-9.3, 5.70, SW)), (175, (1.2, 5.70, SW)), (190, (1.6, 4.4, SW)),
            (215, (1.6, 1.2, 0.13)), (285, (1.6, -2.55, 0.13)), (300, (1.6, -3.0, 0.15))],
           zlift=0.0, mode="action",
           yaw_keys=[(1, math.pi / 2), (175, math.pi / 2), (190, 0.0), (300, 0.0)])


# ---------------------------------------------------------------- lighting/world
def build_lighting():
    sc = bpy.context.scene
    world = bpy.data.worlds.new("OvercastSky")
    sc.world = world
    world.use_nodes = True
    nt = world.node_tree
    bg = nt.nodes["Background"]
    bg.inputs["Strength"].default_value = 1.18
    tc = nt.nodes.new("ShaderNodeTexCoord")
    sep = nt.nodes.new("ShaderNodeSeparateXYZ")
    mr = nt.nodes.new("ShaderNodeMapRange")
    mr.inputs["From Min"].default_value = -1.0
    mr.inputs["From Max"].default_value = 1.0
    mr.inputs["To Min"].default_value = 0.0
    mr.inputs["To Max"].default_value = 1.0
    ramp = nt.nodes.new("ShaderNodeValToRGB")
    ramp.color_ramp.elements[0].position = 0.0
    ramp.color_ramp.elements[0].color = (0.44, 0.47, 0.50, 1)
    ramp.color_ramp.elements[1].position = 1.0
    ramp.color_ramp.elements[1].color = (0.14, 0.20, 0.33, 1)
    e = ramp.color_ramp.elements.new(0.42)
    e.color = (0.36, 0.41, 0.49, 1)
    nt.links.new(tc.outputs["Generated"], sep.inputs["Vector"])
    nt.links.new(sep.outputs["Z"], mr.inputs["Value"])
    nt.links.new(mr.outputs["Result"], ramp.inputs["Fac"])
    nt.links.new(ramp.outputs["Color"], bg.inputs["Color"])
    sun_data = bpy.data.lights.new("Sun", "SUN")
    sun_data.energy = 1.5
    sun_data.angle = 1.35
    sun_data.color = (1.0, 0.95, 0.88)
    sun = bpy.data.objects.new("Sun", sun_data)
    COLL["LIGHTING"].objects.link(sun)
    sun.rotation_euler = (math.radians(56), math.radians(10), math.radians(-125))


# ---------------------------------------------------------------- camera
CAM_KEYS = [  # (frame, look target) - 15 s retime of the v1 beats
    (1, Vector((-8, -3.2, 1.55))),
    (59, Vector((-9.5, -5.0, 1.3))),
    (107, Vector((4, -0.5, 1.5))),
    (161, Vector((10, 4.5, 1.9))),
    (214, Vector((3, -3.4, 1.45))),
    (257, Vector((6, 2.5, 1.6))),
    (300, Vector((10, -1.5, 1.5))),
]
CAM_X0, CAM_X1 = -22.0, -1.0
CAM_Y = -4.6
EYE_Z = 1.80


def smoothstep(t):
    return t * t * (3 - 2 * t)


def cam_target(f):
    for i in range(len(CAM_KEYS) - 1):
        f0, t0 = CAM_KEYS[i]
        f1, t1 = CAM_KEYS[i + 1]
        if f0 <= f <= f1:
            u = smoothstep((f - f0) / max(1, f1 - f0))
            return t0.lerp(t1, u)
    return CAM_KEYS[-1][1]


def build_camera():
    sc = bpy.context.scene
    cam_data = bpy.data.cameras.new("POVCam")
    cam_data.lens = 22.0
    cam_data.sensor_width = 36.0
    cam_data.clip_end = 300.0
    cam = bpy.data.objects.new("POVCam", cam_data)
    COLL["CAMERA"].objects.link(cam)
    sc.camera = cam
    cam.rotation_mode = "QUATERNION"
    speed = (CAM_X1 - CAM_X0) / ((FRAMES - 1) / FPS)
    frames = list(range(1, FRAMES + 1, 5)) + [FRAMES]
    for f in frames:
        t = (f - 1) / FPS
        dist = speed * t
        x = CAM_X0 + dist
        y = CAM_Y + 0.05 * math.sin(2 * math.pi * dist / 1.44)
        z = EYE_Z + 0.026 * math.sin(2 * math.pi * dist / 0.72)
        pos = Vector((x, y, z))
        tgt = cam_target(f)
        q = (tgt - pos).to_track_quat("-Z", "Y")
        yn = 0.0045 * math.sin(t * 1.9) + 0.0025 * math.sin(t * 4.7 + 1.3)
        pn = 0.0035 * math.sin(t * 1.5 + 0.7) + 0.002 * math.sin(t * 5.3)
        roll = 0.010 * math.sin(2 * math.pi * dist / 1.44 + 0.5)
        qn = Quaternion((1, 0, 0), pn) @ Quaternion((0, 1, 0), yn)
        qr = Quaternion((0, 0, 1), roll)
        cam.rotation_quaternion = q @ qn @ qr
        cam.location = pos
        cam.keyframe_insert("location", frame=f)
        cam.keyframe_insert("rotation_quaternion", frame=f)
    if cam.animation_data and cam.animation_data.action:
        for fc in cam.animation_data.action.fcurves:
            for kp in fc.keyframe_points:
                kp.interpolation = "LINEAR"
    return cam


# ---------------------------------------------------------------- render setup
def setup_render(samples, res, threshold=0.15):
    sc = bpy.context.scene
    sc.render.engine = "CYCLES"
    sc.cycles.device = "CPU"
    sc.cycles.samples = samples
    sc.cycles.use_adaptive_sampling = True
    sc.cycles.adaptive_threshold = threshold
    sc.cycles.use_denoising = True
    sc.cycles.denoiser = "OPENIMAGEDENOISE"
    sc.cycles.use_light_tree = False
    sc.cycles.max_bounces = 5
    sc.cycles.diffuse_bounces = 2
    sc.cycles.glossy_bounces = 2
    sc.cycles.transmission_bounces = 2
    sc.cycles.transparent_max_bounces = 4
    sc.cycles.use_persistent_data = True
    sc.render.resolution_x = res[0]
    sc.render.resolution_y = res[1]
    sc.render.fps = FPS
    sc.frame_start = 1
    sc.frame_end = FRAMES
    sc.render.use_motion_blur = True
    sc.render.motion_blur_shutter = 0.35
    sc.view_settings.view_transform = "Filmic"
    sc.view_settings.exposure = 0.30
    sc.view_settings.look = "Medium Contrast"
    sc.view_settings.gamma = 1.0


def parse_cli():
    args = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else sys.argv[1:]
    opt = {"frames": "1", "samples": 16, "res": (640, 360), "save": False}
    i = 0
    while i < len(args):
        a = args[i]
        if a == "--frame":
            opt["frames"] = args[i + 1]; i += 2
        elif a == "--samples":
            opt["samples"] = int(args[i + 1]); i += 2
        elif a == "--res":
            w, h = args[i + 1].split("x"); opt["res"] = (int(w), int(h)); i += 2
        elif a == "--save":
            opt["save"] = True; i += 1
        else:
            i += 1
    return opt


def main():
    t0 = time.time()
    build_ground()
    build_buildings()
    build_background()
    build_poles_wires()
    build_props()
    build_vegetation()
    build_vehicles()
    build_pedestrians()
    build_lighting()
    build_camera()
    opt = parse_cli()
    setup_render(opt["samples"], opt["res"])
    sc = bpy.context.scene
    n_obj = len(sc.objects)
    print(f"BUILD DONE objects={n_obj} in {time.time() - t0:.1f}s")
    blend_path = os.path.join(OUT, "japan_scene.blend")
    if opt["save"]:
        bpy.ops.file.pack_all()
        bpy.ops.wm.save_as_mainfile(filepath=blend_path)
        print("SAVED", blend_path, os.path.getsize(blend_path) // 1024, "KB")
    still_dir = os.path.join(OUT, "stills")
    os.makedirs(still_dir, exist_ok=True)
    for fs in opt["frames"].split(","):
        fs = fs.strip()
        if not fs:
            continue
        f = int(fs)
        sc.frame_set(f)
        sc.render.filepath = os.path.join(still_dir, f"still_{f:04d}.png")
        t1 = time.time()
        bpy.ops.render.render(write_still=True)
        print(f"STILL frame {f} in {time.time() - t1:.1f}s -> {sc.render.filepath}")


if __name__ == "__main__":
    main()

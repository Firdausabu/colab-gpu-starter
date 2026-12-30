"""Cinematic 10-second Blender Cycles animation:
Low-flying supersonic fighter jet strafing & bombing run on a modern steel
naval warship cutting through rough open ocean waters at golden-hour dusk.

Specs:
  - 1920x1080 (1080p), 24 fps, 240 frames (10.0s)
  - Shot 1 (Frames 1-72):    35mm Low Chase Tracking Shot (right wingtip)
  - Shot 2 (Frames 73-144):  50mm Weapon Release & Dive Follow (whip-pan + DOF)
  - Shot 3 (Frames 145-240): 24mm Wide Hero Impact Shot (ocean crest level)

Supports two FX modes:
  --fx-mode procedural  (Default: fast, deterministic, Colab-safe volumetric
                         Blackbody 1200K-4500K fireball/smoke/steam + ballistic
                         seawater splash plumes & droplets)
  --fx-mode mantaflow   (Real Mantaflow OpenVDB Gas 192-256 + Liquid Splash
                         baking; requires large RAM/disk & bake time)

Example (Colab preview of all 3 shots):
  blender --background --python src/render_jet_warship.py -- \
      --width 1280 --height 720 --samples 32 --preview-frames 36,108,182 \
      --output outputs/jet_preview

Example (Full 1080p 240-frame render):
  blender --background --python src/render_jet_warship.py -- \
      --width 1920 --height 1080 --fps 24 --frames 240 --samples 128 \
      --output outputs/jet_frames --save-blend outputs/jet_warship_run.blend
"""

import argparse
import math
import os
import random
import sys
import bpy
from mathutils import Euler, Matrix, Vector


# ---------------------------------------------------------------------------
# Constants & Key Positions
# ---------------------------------------------------------------------------

SHIP_BASE_POS = Vector((0.0, 85.0, 0.0))
SHIP_YAW_DEG = 24.0  # Angled slightly across frame for dramatic profile
IMPACT_POS = Vector((0.0, 85.0, 4.4))  # Midship impact point

FPS_DEFAULT = 24
TOTAL_FRAMES_DEFAULT = 240

TRACER_START_FRAME = 78
TRACER_END_FRAME = 138
BOMB_L_RELEASE_FRAME = 92
BOMB_R_RELEASE_FRAME = 98
BOMB_L_IMPACT_FRAME = 164
BOMB_R_IMPACT_FRAME = 168


# ---------------------------------------------------------------------------
# CLI & Compatibility Helpers (Blender 3.6 / 4.2+)
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    argv = sys.argv
    argv = argv[argv.index("--") + 1 :] if "--" in argv else []

    p = argparse.ArgumentParser(description="Render fighter jet vs warship cinematic in Blender Cycles")
    p.add_argument("--width", type=int, default=1920)
    p.add_argument("--height", type=int, default=1080)
    p.add_argument("--fps", type=int, default=FPS_DEFAULT)
    p.add_argument("--frames", type=int, default=TOTAL_FRAMES_DEFAULT)
    p.add_argument("--samples", type=int, default=128)
    p.add_argument("--ocean-res", type=int, default=24, help="Ocean Modifier render resolution")
    p.add_argument("--sun-elevation", type=float, default=5.0, help="Nishita sun elevation in degrees (4-6 recommended)")
    p.add_argument("--fx-mode", choices=("procedural", "mantaflow"), default="procedural")
    p.add_argument("--vdb-res", type=int, default=192, help="Mantaflow domain resolution when --fx-mode mantaflow")
    p.add_argument("--backend", choices=("auto", "CUDA", "OPTIX", "CPU"), default="auto")
    p.add_argument("--output", type=str, default="outputs/jet_frames")
    p.add_argument("--save-blend", type=str, default="")
    p.add_argument("--preview-frames", type=str, default="", help="Comma-separated frame numbers for quick lookdev renders")
    p.add_argument("--start-frame", type=int, default=1)
    p.add_argument("--end-frame", type=int, default=0, help="0 means use --frames")
    p.add_argument("--no-motion-blur", action="store_true")
    p.add_argument("--no-volumetrics", action="store_true", help="Disable coastal mist cube for ultra-fast drafts")
    return p.parse_args(argv)


def clear_scene() -> None:
    bpy.ops.wm.read_factory_settings(use_empty=True)


def get_or_create_collection(name: str):
    if name in bpy.data.collections:
        return bpy.data.collections[name]
    col = bpy.data.collections.new(name)
    bpy.context.scene.collection.children.link(col)
    return col


def link_to_collection(obj, col) -> None:
    for c in list(obj.users_collection):
        c.objects.unlink(obj)
    col.objects.link(obj)


def set_bsdf(bsdf, names, value) -> None:
    if isinstance(names, str):
        names = [names]
    for name in names:
        if name in bsdf.inputs:
            bsdf.inputs[name].default_value = value
            return


def set_smooth(obj) -> None:
    if obj.type != "MESH":
        return
    mesh = obj.data
    vals = [True] * len(mesh.polygons)
    if vals:
        mesh.polygons.foreach_set("use_smooth", vals)
        mesh.update()


def make_box(name: str, location, size, mat=None, rotation=(0.0, 0.0, 0.0), bevel=0.0, parent=None, col=None):
    bpy.ops.mesh.primitive_cube_add(size=1.0, location=location, rotation=rotation)
    obj = bpy.context.active_object
    obj.name = name
    obj.scale = size
    bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
    if bevel > 0.0:
        mod = obj.modifiers.new("Bevel", "BEVEL")
        mod.width = bevel
        mod.segments = 2
        mod.limit_method = "ANGLE"
    if mat is not None:
        obj.data.materials.append(mat)
    if parent is not None:
        obj.parent = parent
    if col is not None:
        link_to_collection(obj, col)
    return obj


def make_cylinder(name: str, location, radius: float, depth: float, mat=None, rotation=(0.0, 0.0, 0.0), verts=20, parent=None, col=None):
    bpy.ops.mesh.primitive_cylinder_add(vertices=verts, radius=radius, depth=depth, location=location, rotation=rotation)
    obj = bpy.context.active_object
    obj.name = name
    set_smooth(obj)
    if mat is not None:
        obj.data.materials.append(mat)
    if parent is not None:
        obj.parent = parent
    if col is not None:
        link_to_collection(obj, col)
    return obj


def make_mesh_from_verts(name: str, verts, faces, mat=None, parent=None, col=None, smooth=True):
    mesh = bpy.data.meshes.new(name + "_Mesh")
    mesh.from_pydata(verts, [], faces)
    mesh.update()
    obj = bpy.data.objects.new(name, mesh)
    (col or bpy.context.scene.collection).objects.link(obj)
    if smooth:
        set_smooth(obj)
    if mat is not None:
        obj.data.materials.append(mat)
    if parent is not None:
        obj.parent = parent
    return obj


def keyframe_visibility(obj, visible_ranges):
    """visible_ranges: list of (start_frame, end_frame) inclusive."""
    # Sample keyframes cleanly at boundaries
    all_points = sorted(set([1, TOTAL_FRAMES_DEFAULT] + [f for a, b in visible_ranges for f in (a - 1, a, b, b + 1) if 1 <= f <= TOTAL_FRAMES_DEFAULT]))
    for f in all_points:
        vis = any(a <= f <= b for a, b in visible_ranges)
        obj.hide_viewport = not vis
        obj.hide_render = not vis
        obj.keyframe_insert(data_path="hide_viewport", frame=f)
        obj.keyframe_insert(data_path="hide_render", frame=f)
    if obj.animation_data and obj.animation_data.action:
        for fc in obj.animation_data.action.fcurves:
            for kp in fc.keyframe_points:
                kp.interpolation = "CONSTANT"


def smoothstep(edge0: float, edge1: float, x: float) -> float:
    t = max(0.0, min(1.0, (x - edge0) / max(1e-6, edge1 - edge0)))
    return t * t * (3.0 - 2.0 * t)


def catmull_rom(p0: Vector, p1: Vector, p2: Vector, p3: Vector, t: float) -> Vector:
    t2 = t * t
    t3 = t2 * t
    return 0.5 * (
        (2.0 * p1)
        + (-p0 + p2) * t
        + (2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3) * t2
        + (-p0 + 3.0 * p1 - 3.0 * p2 + p3) * t3
    )


def eval_spline(keyframes, frame: float) -> Vector:
    """keyframes: list of (frame, Vector)."""
    if frame <= keyframes[0][0]:
        return keyframes[0][1].copy()
    if frame >= keyframes[-1][0]:
        return keyframes[-1][1].copy()
    for i in range(len(keyframes) - 1):
        f1, p1 = keyframes[i]
        f2, p2 = keyframes[i + 1]
        if f1 <= frame <= f2:
            t = (frame - f1) / max(1e-6, f2 - f1)
            p0 = keyframes[max(0, i - 1)][1]
            p3 = keyframes[min(len(keyframes) - 1, i + 2)][1]
            return catmull_rom(p0, p1, p2, p3, t)
    return keyframes[-1][1].copy()


def eval_scalar(keyframes, frame: float) -> float:
    if frame <= keyframes[0][0]:
        return keyframes[0][1]
    if frame >= keyframes[-1][0]:
        return keyframes[-1][1]
    for i in range(len(keyframes) - 1):
        f1, v1 = keyframes[i]
        f2, v2 = keyframes[i + 1]
        if f1 <= frame <= f2:
            t = smoothstep(f1, f2, frame)
            return v1 + (v2 - v1) * t
    return keyframes[-1][1]


# ---------------------------------------------------------------------------
# Deterministic Jet Flight Path
# ---------------------------------------------------------------------------

JET_POS_KEYS = [
    (1,   Vector((-26.0, -108.0, 14.5))),
    (36,  Vector((-19.5, -62.0,  17.5))),
    (72,  Vector((-12.5, -16.0,  22.5))),
    (96,  Vector((-8.5,  17.0,   19.2))),
    (120, Vector((-5.2,  46.0,   13.8))),
    (144, Vector((-1.8,  68.0,   10.2))),
    (170, Vector((7.5,   104.0,  20.5))),
    (205, Vector((19.0,  144.0,  34.5))),
    (240, Vector((32.0,  188.0,  49.0))),
]

JET_ROLL_DEG_KEYS = [
    (1,   38.0),
    (36,  25.0),
    (72,  9.0),
    (96,  -12.0),
    (120, -18.0),
    (144, 18.0),
    (175, 38.0),
    (240, 12.0),
]


def jet_pose(frame: float):
    """Return (position: Vector, matrix_3x3_rot: Matrix, euler: Euler) for jet facing +Y."""
    pos = eval_spline(JET_POS_KEYS, frame)
    pos_next = eval_spline(JET_POS_KEYS, min(240.0, frame + 0.5))
    fwd = (pos_next - pos).normalized()

    world_up = Vector((0.0, 0.0, 1.0))
    right = fwd.cross(world_up).normalized()
    up = right.cross(fwd).normalized()

    # Apply bank roll around forward (+Y) axis
    roll_rad = math.radians(eval_scalar(JET_ROLL_DEG_KEYS, frame))
    rot_roll = Matrix.Rotation(roll_rad, 3, fwd)
    right = (rot_roll @ right).normalized()
    up = (rot_roll @ up).normalized()

    # Columns correspond to local (X=right, Y=fwd, Z=up)
    rot_mat = Matrix((right, fwd, up)).transposed()
    return pos, rot_mat, rot_mat.to_euler("XYZ")


# ---------------------------------------------------------------------------
# PBR Material Builders
# ---------------------------------------------------------------------------

def build_jet_materials():
    # 1. Iconic F-15EX two-tone tactical blue-gray & slate-gray camouflage (matches reference photo!)
    paint = bpy.data.materials.new("JetTacticalGray")
    paint.use_nodes = True
    n, l = paint.node_tree.nodes, paint.node_tree.links
    bsdf = n.get("Principled BSDF")
    tc = n.new("ShaderNodeTexCoord")

    # Organic splinter-blob camouflage mask (Steel Blue over Slate Gray)
    camo_noise = n.new("ShaderNodeTexNoise")
    camo_noise.inputs["Scale"].default_value = 0.42
    camo_noise.inputs["Detail"].default_value = 3.0
    camo_noise.inputs["Roughness"].default_value = 0.48
    camo_noise.inputs["Distortion"].default_value = 0.65

    camo_ramp = n.new("ShaderNodeValToRGB")
    camo_ramp.color_ramp.elements[0].position = 0.47
    camo_ramp.color_ramp.elements[0].color = (0.175, 0.200, 0.228, 1.0)   # Cool medium slate gray
    camo_ramp.color_ramp.elements[1].position = 0.515
    camo_ramp.color_ramp.elements[1].color = (0.052, 0.128, 0.192, 1.0)   # Deep tactical steel-blue

    # Fine airflow oil/soot streaks along fuselage length (Y)
    mapping_streak = n.new("ShaderNodeMapping")
    mapping_streak.inputs["Scale"].default_value = (4.8, 0.45, 4.8)
    noise_streak = n.new("ShaderNodeTexNoise")
    noise_streak.inputs["Scale"].default_value = 4.2
    noise_streak.inputs["Detail"].default_value = 8.0
    noise_streak.inputs["Roughness"].default_value = 0.65

    streak_ramp = n.new("ShaderNodeValToRGB")
    streak_ramp.color_ramp.elements[0].position = 0.34
    streak_ramp.color_ramp.elements[0].color = (0.76, 0.77, 0.79, 1.0)
    streak_ramp.color_ramp.elements[1].position = 0.76
    streak_ramp.color_ramp.elements[1].color = (1.0, 1.0, 1.0, 1.0)

    # Ambient occlusion grime in seams, pylons & intake corners
    ao = n.new("ShaderNodeAmbientOcclusion")
    ao.samples = 8
    ao.inputs["Distance"].default_value = 0.9

    mix_streak = n.new("ShaderNodeMix")
    mix_streak.data_type = "RGBA"
    mix_streak.blend_type = "MULTIPLY"
    mix_streak.inputs["Factor"].default_value = 0.58

    mix_ao = n.new("ShaderNodeMix")
    mix_ao.data_type = "RGBA"
    mix_ao.blend_type = "MULTIPLY"
    mix_ao.inputs["Factor"].default_value = 0.52

    # Roughness variation (0.42 - 0.54)
    noise_rough = n.new("ShaderNodeTexNoise")
    noise_rough.inputs["Scale"].default_value = 7.0
    noise_rough.inputs["Detail"].default_value = 7.0
    map_rough = n.new("ShaderNodeMapRange")
    map_rough.inputs["From Min"].default_value = 0.25
    map_rough.inputs["From Max"].default_value = 0.78
    map_rough.inputs["To Min"].default_value = 0.40
    map_rough.inputs["To Max"].default_value = 0.54

    bump = n.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = 0.055
    bump.inputs["Distance"].default_value = 0.008

    l.new(tc.outputs["Object"], camo_noise.inputs["Vector"])
    l.new(camo_noise.outputs["Fac"], camo_ramp.inputs["Fac"])
    l.new(tc.outputs["Object"], mapping_streak.inputs["Vector"])
    l.new(mapping_streak.outputs["Vector"], noise_streak.inputs["Vector"])
    l.new(noise_streak.outputs["Fac"], streak_ramp.inputs["Fac"])
    l.new(camo_ramp.outputs["Color"], mix_streak.inputs[6])
    l.new(streak_ramp.outputs["Color"], mix_streak.inputs[7])
    l.new(mix_streak.outputs[2], mix_ao.inputs[6])
    l.new(ao.outputs["Color"], mix_ao.inputs[7])
    l.new(mix_ao.outputs[2], bsdf.inputs["Base Color"])

    l.new(tc.outputs["Object"], noise_rough.inputs["Vector"])
    l.new(noise_rough.outputs["Fac"], map_rough.inputs["Value"])
    l.new(map_rough.outputs["Result"], bsdf.inputs["Roughness"])

    l.new(noise_streak.outputs["Fac"], bump.inputs["Height"])
    l.new(bump.outputs["Normal"], bsdf.inputs["Normal"])
    set_bsdf(bsdf, "Metallic", 0.26)
    set_bsdf(bsdf, ["Coat Weight", "Clearcoat"], 0.14)
    set_bsdf(bsdf, ["Coat Roughness", "Clearcoat Roughness"], 0.34)

    # Solid slate gray for drop tanks / radome / tail booms
    slate_gray = bpy.data.materials.new("JetSlateGray")
    slate_gray.use_nodes = True
    sbsdf = slate_gray.node_tree.nodes.get("Principled BSDF")
    set_bsdf(sbsdf, "Base Color", (0.155, 0.175, 0.200, 1.0))
    set_bsdf(sbsdf, "Roughness", 0.46)
    set_bsdf(sbsdf, "Metallic", 0.24)

    # Deep blue-gray for nose radome tip matching reference F-15EX
    radome_blue = bpy.data.materials.new("JetRadomeBlue")
    radome_blue.use_nodes = True
    rbsdf = radome_blue.node_tree.nodes.get("Principled BSDF")
    set_bsdf(rbsdf, "Base Color", (0.048, 0.122, 0.185, 1.0))
    set_bsdf(rbsdf, "Roughness", 0.48)
    set_bsdf(rbsdf, "Metallic", 0.18)

    # 2. Scorched titanium exhaust nozzles (Roughness 0.25-0.35, Metallic 0.95, iridescent heat tint)
    titanium = bpy.data.materials.new("ScorchedTitanium")
    titanium.use_nodes = True
    n, l = titanium.node_tree.nodes, titanium.node_tree.links
    bsdf = n.get("Principled BSDF")
    lw = n.new("ShaderNodeLayerWeight")
    lw.inputs["Blend"].default_value = 0.45
    noise = n.new("ShaderNodeTexNoise")
    noise.inputs["Scale"].default_value = 16.0
    noise.inputs["Detail"].default_value = 6.0

    ramp = n.new("ShaderNodeValToRGB")
    elems = ramp.color_ramp.elements
    elems[0].position = 0.05
    elems[0].color = (0.11, 0.10, 0.095, 1.0)  # Scorched gunmetal
    elems[1].position = 0.92
    elems[1].color = (0.26, 0.40, 0.68, 1.0)   # Heat-blued titanium edge
    e_mid1 = ramp.color_ramp.elements.new(0.42)
    e_mid1.color = (0.54, 0.34, 0.18, 1.0)     # Straw bronze heat tint
    e_mid2 = ramp.color_ramp.elements.new(0.70)
    e_mid2.color = (0.44, 0.24, 0.52, 1.0)     # Violet iridescent band

    r_rough = n.new("ShaderNodeMapRange")
    r_rough.inputs["To Min"].default_value = 0.24
    r_rough.inputs["To Max"].default_value = 0.34

    l.new(lw.outputs["Facing"], ramp.inputs["Fac"])
    l.new(ramp.outputs["Color"], bsdf.inputs["Base Color"])
    l.new(noise.outputs["Fac"], r_rough.inputs["Value"])
    l.new(r_rough.outputs["Result"], bsdf.inputs["Roughness"])
    set_bsdf(bsdf, "Metallic", 0.95)

    # 3. Clear smoked bubble canopy glass (see pilots inside!) with subtle anti-reflective glint
    canopy = bpy.data.materials.new("CanopyClearGlass")
    canopy.use_nodes = True
    bsdf = canopy.node_tree.nodes.get("Principled BSDF")
    set_bsdf(bsdf, "Base Color", (0.78, 0.84, 0.90, 1.0))
    set_bsdf(bsdf, ["Transmission Weight", "Transmission"], 0.88)
    set_bsdf(bsdf, "IOR", 1.50)
    set_bsdf(bsdf, "Roughness", 0.02)
    set_bsdf(bsdf, "Metallic", 0.08)
    set_bsdf(bsdf, ["Coat Weight", "Clearcoat"], 1.0)
    set_bsdf(bsdf, ["Coat Roughness", "Clearcoat Roughness"], 0.015)

    # 4. Dark trim / canopy bow frame / cockpit tub / missile / nav materials
    dark_trim = bpy.data.materials.new("JetDarkTrim")
    dark_trim.use_nodes = True
    bsdf = dark_trim.node_tree.nodes.get("Principled BSDF")
    set_bsdf(bsdf, "Base Color", (0.045, 0.050, 0.058, 1.0))
    set_bsdf(bsdf, "Roughness", 0.38)
    set_bsdf(bsdf, "Metallic", 0.55)

    missile_white = bpy.data.materials.new("MissileWhite")
    missile_white.use_nodes = True
    bsdf = missile_white.node_tree.nodes.get("Principled BSDF")
    set_bsdf(bsdf, "Base Color", (0.68, 0.71, 0.74, 1.0))
    set_bsdf(bsdf, "Roughness", 0.36)
    set_bsdf(bsdf, "Metallic", 0.15)

    helmet_red = bpy.data.materials.new("HelmetAccentRed")
    helmet_red.use_nodes = True
    bsdf = helmet_red.node_tree.nodes.get("Principled BSDF")
    set_bsdf(bsdf, "Base Color", (0.58, 0.06, 0.05, 1.0))
    set_bsdf(bsdf, "Roughness", 0.25)
    set_bsdf(bsdf, "Metallic", 0.25)

    nav_white = bpy.data.materials.new("WingtipNavLight")
    nav_white.use_nodes = True
    bsdf = nav_white.node_tree.nodes.get("Principled BSDF")
    set_bsdf(bsdf, "Base Color", (0.95, 0.98, 1.0, 1.0))
    set_bsdf(bsdf, ["Emission Color", "Emission"], (0.95, 0.98, 1.0, 1.0))
    set_bsdf(bsdf, "Emission Strength", 18.0)

    olive_bomb = bpy.data.materials.new("OrdnanceOlive")
    olive_bomb.use_nodes = True
    bsdf = olive_bomb.node_tree.nodes.get("Principled BSDF")
    set_bsdf(bsdf, "Base Color", (0.14, 0.17, 0.12, 1.0))
    set_bsdf(bsdf, "Roughness", 0.46)
    set_bsdf(bsdf, "Metallic", 0.35)

    yellow_band = bpy.data.materials.new("OrdnanceYellowBand")
    yellow_band.use_nodes = True
    bsdf = yellow_band.node_tree.nodes.get("Principled BSDF")
    set_bsdf(bsdf, "Base Color", (0.92, 0.72, 0.08, 1.0))
    set_bsdf(bsdf, "Roughness", 0.38)
    set_bsdf(bsdf, "Metallic", 0.15)

    # 5. Twin Afterburner plasma (inner white-blue core + outer blue-orange plume)
    ab_outer = bpy.data.materials.new("AfterburnerOuter")
    ab_outer.use_nodes = True
    n, l = ab_outer.node_tree.nodes, ab_outer.node_tree.links
    n.clear()
    tc = n.new("ShaderNodeTexCoord")
    sep = n.new("ShaderNodeSeparateXYZ")
    ramp = n.new("ShaderNodeValToRGB")
    ramp.color_ramp.elements[0].position = 0.05
    ramp.color_ramp.elements[0].color = (0.20, 0.58, 1.0, 1.0)  # Blue supersonic root at nozzle
    ramp.color_ramp.elements[1].position = 0.95
    ramp.color_ramp.elements[1].color = (1.0, 0.28, 0.04, 1.0)  # Tail orange-red tip
    e_mid = ramp.color_ramp.elements.new(0.48)
    e_mid.color = (1.0, 0.62, 0.16, 1.0)

    em = n.new("ShaderNodeEmission")
    em.inputs["Strength"].default_value = 38.0
    trans = n.new("ShaderNodeBsdfTransparent")
    mix = n.new("ShaderNodeMixShader")
    lw = n.new("ShaderNodeLayerWeight")
    lw.inputs["Blend"].default_value = 0.5
    inv_z = n.new("ShaderNodeMath")
    inv_z.operation = "SUBTRACT"
    inv_z.inputs[0].default_value = 1.0
    math_fade = n.new("ShaderNodeMath")
    math_fade.operation = "MULTIPLY"
    out = n.new("ShaderNodeOutputMaterial")

    l.new(tc.outputs["Generated"], sep.inputs["Vector"])
    l.new(sep.outputs["Z"], ramp.inputs["Fac"])
    l.new(ramp.outputs["Color"], em.inputs["Color"])
    l.new(sep.outputs["Z"], inv_z.inputs[1])
    l.new(inv_z.outputs["Value"], math_fade.inputs[0])
    l.new(lw.outputs["Facing"], math_fade.inputs[1])
    l.new(math_fade.outputs["Value"], mix.inputs["Fac"])
    l.new(trans.outputs["BSDF"], mix.inputs[1])
    l.new(em.outputs["Emission"], mix.inputs[2])
    l.new(mix.outputs["Shader"], out.inputs["Surface"])

    ab_core = bpy.data.materials.new("AfterburnerCore")
    ab_core.use_nodes = True
    n, l = ab_core.node_tree.nodes, ab_core.node_tree.links
    n.clear()
    em = n.new("ShaderNodeEmission")
    em.inputs["Color"].default_value = (0.72, 0.88, 1.0, 1.0)
    em.inputs["Strength"].default_value = 75.0
    out = n.new("ShaderNodeOutputMaterial")
    l.new(em.outputs["Emission"], out.inputs["Surface"])

    return {
        "paint": paint,
        "slate": slate_gray,
        "radome": radome_blue,
        "titanium": titanium,
        "canopy": canopy,
        "dark": dark_trim,
        "missile": missile_white,
        "helmet_red": helmet_red,
        "nav_white": nav_white,
        "olive": olive_bomb,
        "yellow": yellow_band,
        "ab_outer": ab_outer,
        "ab_core": ab_core,
    }


def build_warship_materials():
    # Authentic cool naval haze-gray painted steel (reads unmistakably gray under warm dusk sun)
    # + Steel panel variation & AO crevice grime
    # + Edge wear exposing raw dark iron (Metallic 0.9, Roughness 0.38)
    # + Heavy vertical rust streaks near waterline (Z < 4.5m)
    # + Wet sea-spray specular variation along lower hull (Roughness 0.08-0.14)
    hull = bpy.data.materials.new("WarshipSteel")
    hull.use_nodes = True
    n, l = hull.node_tree.nodes, hull.node_tree.links
    bsdf = n.get("Principled BSDF")

    geom = n.new("ShaderNodeNewGeometry")
    sep_pos = n.new("ShaderNodeSeparateXYZ")
    l.new(geom.outputs["Position"], sep_pos.inputs["Vector"])

    # Large steel plate variation so flat walls don't look plastic/flat
    noise_plates = n.new("ShaderNodeTexNoise")
    noise_plates.inputs["Scale"].default_value = 0.65
    noise_plates.inputs["Detail"].default_value = 4.0
    noise_plates.inputs["Roughness"].default_value = 0.55

    plate_ramp = n.new("ShaderNodeValToRGB")
    plate_ramp.color_ramp.elements[0].position = 0.25
    plate_ramp.color_ramp.elements[0].color = (0.095, 0.112, 0.135, 1.0)  # Deep naval steel gray
    plate_ramp.color_ramp.elements[1].position = 0.78
    plate_ramp.color_ramp.elements[1].color = (0.165, 0.185, 0.210, 1.0)  # Haze gray

    # Vertical rust streaks near waterline
    map_rust = n.new("ShaderNodeMapping")
    map_rust.inputs["Scale"].default_value = (0.55, 0.55, 0.14)
    noise_rust = n.new("ShaderNodeTexNoise")
    noise_rust.inputs["Scale"].default_value = 3.8
    noise_rust.inputs["Detail"].default_value = 10.0
    noise_rust.inputs["Roughness"].default_value = 0.72

    rust_height = n.new("ShaderNodeMapRange")
    rust_height.clamp = True
    rust_height.inputs["From Min"].default_value = 0.2
    rust_height.inputs["From Max"].default_value = 5.4
    rust_height.inputs["To Min"].default_value = 1.0
    rust_height.inputs["To Max"].default_value = 0.0

    rust_mask = n.new("ShaderNodeMath")
    rust_mask.operation = "MULTIPLY"
    rust_ramp = n.new("ShaderNodeValToRGB")
    rust_ramp.color_ramp.elements[0].position = 0.26
    rust_ramp.color_ramp.elements[0].color = (0.0, 0.0, 0.0, 1.0)
    rust_ramp.color_ramp.elements[1].position = 0.58
    rust_ramp.color_ramp.elements[1].color = (1.0, 1.0, 1.0, 1.0)

    # Edge wear via Pointiness
    edge_ramp = n.new("ShaderNodeValToRGB")
    edge_ramp.color_ramp.elements[0].position = 0.51
    edge_ramp.color_ramp.elements[0].color = (0.0, 0.0, 0.0, 1.0)
    edge_ramp.color_ramp.elements[1].position = 0.56
    edge_ramp.color_ramp.elements[1].color = (1.0, 1.0, 1.0, 1.0)

    # Ambient occlusion grime in deckhouse corners, railings & turrets
    ao = n.new("ShaderNodeAmbientOcclusion")
    ao.samples = 8
    ao.inputs["Distance"].default_value = 2.6

    # Wet sea-spray zone (Z < 3.8m)
    wet_mask = n.new("ShaderNodeMapRange")
    wet_mask.clamp = True
    wet_mask.inputs["From Min"].default_value = 0.0
    wet_mask.inputs["From Max"].default_value = 4.0
    wet_mask.inputs["To Min"].default_value = 1.0
    wet_mask.inputs["To Max"].default_value = 0.0

    # Base steel + rust + edge wear + AO grime
    mix_rust = n.new("ShaderNodeMix")
    mix_rust.data_type = "RGBA"
    mix_rust.inputs[7].default_value = (0.16, 0.06, 0.025, 1.0)  # Dark oxidized rust

    mix_edge = n.new("ShaderNodeMix")
    mix_edge.data_type = "RGBA"
    mix_edge.inputs[7].default_value = (0.08, 0.09, 0.105, 1.0)  # Exposed dark iron

    mix_ao = n.new("ShaderNodeMix")
    mix_ao.data_type = "RGBA"
    mix_ao.blend_type = "MULTIPLY"
    mix_ao.inputs["Factor"].default_value = 0.65

    # Metallic blend: 0.25 painted steel -> 0.90 exposed iron edges
    met_mix = n.new("ShaderNodeMapRange")
    met_mix.inputs["To Min"].default_value = 0.25
    met_mix.inputs["To Max"].default_value = 0.90

    # Roughness blend: 0.58-0.72 dry -> 0.38 edge wear -> 0.10 wet lower hull
    noise_micro = n.new("ShaderNodeTexNoise")
    noise_micro.inputs["Scale"].default_value = 14.0
    noise_micro.inputs["Detail"].default_value = 9.0
    dry_rough = n.new("ShaderNodeMapRange")
    dry_rough.inputs["To Min"].default_value = 0.56
    dry_rough.inputs["To Max"].default_value = 0.72

    rough_edge = n.new("ShaderNodeMix")
    rough_edge.data_type = "FLOAT"
    rough_edge.inputs[3].default_value = 0.38

    rough_wet = n.new("ShaderNodeMix")
    rough_wet.data_type = "FLOAT"
    rough_wet.inputs[3].default_value = 0.10

    bump = n.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = 0.22
    bump.inputs["Distance"].default_value = 0.04

    l.new(geom.outputs["Position"], noise_plates.inputs["Vector"])
    l.new(noise_plates.outputs["Fac"], plate_ramp.inputs["Fac"])

    l.new(geom.outputs["Position"], map_rust.inputs["Vector"])
    l.new(map_rust.outputs["Vector"], noise_rust.inputs["Vector"])
    l.new(sep_pos.outputs["Z"], rust_height.inputs["Value"])
    l.new(noise_rust.outputs["Fac"], rust_mask.inputs[0])
    l.new(rust_height.outputs["Result"], rust_mask.inputs[1])
    l.new(rust_mask.outputs["Value"], rust_ramp.inputs["Fac"])

    l.new(rust_ramp.outputs["Color"], mix_rust.inputs["Factor"])
    l.new(plate_ramp.outputs["Color"], mix_rust.inputs[6])

    l.new(geom.outputs["Pointiness"], edge_ramp.inputs["Fac"])
    l.new(mix_rust.outputs[2], mix_edge.inputs[6])
    l.new(edge_ramp.outputs["Color"], mix_edge.inputs["Factor"])

    l.new(mix_edge.outputs[2], mix_ao.inputs[6])
    l.new(ao.outputs["Color"], mix_ao.inputs[7])
    l.new(mix_ao.outputs[2], bsdf.inputs["Base Color"])

    l.new(edge_ramp.outputs["Color"], met_mix.inputs["Value"])
    l.new(met_mix.outputs["Result"], bsdf.inputs["Metallic"])

    l.new(geom.outputs["Position"], noise_micro.inputs["Vector"])
    l.new(noise_micro.outputs["Fac"], dry_rough.inputs["Value"])
    l.new(edge_ramp.outputs["Color"], rough_edge.inputs["Factor"])
    l.new(dry_rough.outputs["Result"], rough_edge.inputs[2])

    l.new(sep_pos.outputs["Z"], wet_mask.inputs["Value"])
    l.new(wet_mask.outputs["Result"], rough_wet.inputs["Factor"])
    l.new(rough_edge.outputs[0], rough_wet.inputs[2])
    l.new(rough_wet.outputs[0], bsdf.inputs["Roughness"])

    l.new(noise_rust.outputs["Fac"], bump.inputs["Height"])
    l.new(bump.outputs["Normal"], bsdf.inputs["Normal"])

    # Anti-skid dark steel deck
    deck = bpy.data.materials.new("WarshipDeck")
    deck.use_nodes = True
    bsdf = deck.node_tree.nodes.get("Principled BSDF")
    set_bsdf(bsdf, "Base Color", (0.055, 0.062, 0.072, 1.0))
    set_bsdf(bsdf, "Roughness", 0.68)
    set_bsdf(bsdf, "Metallic", 0.25)

    # Scorched blast-damaged steel & soot material
    scorched = bpy.data.materials.new("ScorchedDamageSteel")
    scorched.use_nodes = True
    sn, sl = scorched.node_tree.nodes, scorched.node_tree.links
    sbsdf = sn.get("Principled BSDF")
    snoise = sn.new("ShaderNodeTexNoise")
    snoise.inputs["Scale"].default_value = 4.5
    snoise.inputs["Detail"].default_value = 9.0
    sramp = sn.new("ShaderNodeValToRGB")
    sramp.color_ramp.elements[0].position = 0.3
    sramp.color_ramp.elements[0].color = (0.015, 0.015, 0.016, 1.0)  # Charred soot black
    sramp.color_ramp.elements[1].position = 0.8
    sramp.color_ramp.elements[1].color = (0.08, 0.045, 0.025, 1.0)   # Heat-scorched steel
    sbump = sn.new("ShaderNodeBump")
    sbump.inputs["Strength"].default_value = 0.45
    sl.new(snoise.outputs["Fac"], sramp.inputs["Fac"])
    sl.new(sramp.outputs["Color"], sbsdf.inputs["Base Color"])
    sl.new(snoise.outputs["Fac"], sbump.inputs["Height"])
    sl.new(sbump.outputs["Normal"], sbsdf.inputs["Normal"])
    set_bsdf(sbsdf, "Roughness", 0.82)
    set_bsdf(sbsdf, "Metallic", 0.55)

    # Dark armored waterline / bridge glass / radar panels
    bridge_glass = bpy.data.materials.new("BridgeGlass")
    bridge_glass.use_nodes = True
    bsdf = bridge_glass.node_tree.nodes.get("Principled BSDF")
    set_bsdf(bsdf, "Base Color", (0.02, 0.035, 0.05, 1.0))
    set_bsdf(bsdf, "Roughness", 0.04)
    set_bsdf(bsdf, "Metallic", 0.72)
    set_bsdf(bsdf, ["Coat Weight", "Clearcoat"], 1.0)

    deck_line = bpy.data.materials.new("DeckMarking")
    deck_line.use_nodes = True
    bsdf = deck_line.node_tree.nodes.get("Principled BSDF")
    set_bsdf(bsdf, "Base Color", (0.68, 0.67, 0.63, 1.0))
    set_bsdf(bsdf, "Roughness", 0.72)

    dark_iron = bpy.data.materials.new("WarshipDarkIron")
    dark_iron.use_nodes = True
    bsdf = dark_iron.node_tree.nodes.get("Principled BSDF")
    set_bsdf(bsdf, "Base Color", (0.045, 0.050, 0.058, 1.0))
    set_bsdf(bsdf, "Roughness", 0.40)
    set_bsdf(bsdf, "Metallic", 0.90)

    red_boot = bpy.data.materials.new("HullBootRed")
    red_boot.use_nodes = True
    bsdf = red_boot.node_tree.nodes.get("Principled BSDF")
    set_bsdf(bsdf, "Base Color", (0.16, 0.035, 0.030, 1.0))
    set_bsdf(bsdf, "Roughness", 0.14)  # Always wet near waterline
    set_bsdf(bsdf, "Metallic", 0.12)

    nav_red = bpy.data.materials.new("NavLightRed")
    nav_red.use_nodes = True
    bsdf = nav_red.node_tree.nodes.get("Principled BSDF")
    set_bsdf(bsdf, "Base Color", (1.0, 0.1, 0.05, 1.0))
    set_bsdf(bsdf, ["Emission Color", "Emission"], (1.0, 0.12, 0.06, 1.0))
    set_bsdf(bsdf, "Emission Strength", 14.0)

    return {
        "hull": hull,
        "deck": deck,
        "scorched": scorched,
        "glass": bridge_glass,
        "marking": deck_line,
        "iron": dark_iron,
        "boot_red": red_boot,
        "nav_red": nav_red,
    }


def build_ocean_material():
    # Refractive dark teal-navy seawater (IOR 1.333, Transmission 1.0, Roughness 0.04, SSS in crests)
    # + white foam driven by Ocean Modifier 'foam' attribute
    mat = bpy.data.materials.new("OceanSeawater")
    mat.use_nodes = True
    n, l = mat.node_tree.nodes, mat.node_tree.links
    n.clear()

    out = n.new("ShaderNodeOutputMaterial")
    mix_shader = n.new("ShaderNodeMixShader")

    water_bsdf = n.new("ShaderNodeBsdfPrincipled")
    set_bsdf(water_bsdf, "Base Color", (0.004, 0.018, 0.028, 1.0))
    set_bsdf(water_bsdf, "IOR", 1.333)
    set_bsdf(water_bsdf, ["Transmission Weight", "Transmission"], 0.85)
    set_bsdf(water_bsdf, "Roughness", 0.04)
    set_bsdf(water_bsdf, ["Subsurface Weight", "Subsurface"], 0.12)
    set_bsdf(water_bsdf, "Subsurface Scale", 0.30)
    set_bsdf(water_bsdf, ["Coat Weight", "Clearcoat"], 0.75)
    set_bsdf(water_bsdf, ["Coat Roughness", "Clearcoat Roughness"], 0.02)

    # Subtle micro-chop ripples
    tc = n.new("ShaderNodeTexCoord")
    noise = n.new("ShaderNodeTexNoise")
    noise.inputs["Scale"].default_value = 34.0
    noise.inputs["Detail"].default_value = 8.0
    noise.inputs["Roughness"].default_value = 0.58
    bump = n.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = 0.22
    bump.inputs["Distance"].default_value = 0.08
    l.new(tc.outputs["Object"], noise.inputs["Vector"])
    l.new(noise.outputs["Fac"], bump.inputs["Height"])
    l.new(bump.outputs["Normal"], water_bsdf.inputs["Normal"])

    # Tighter foam shader driven by Ocean Modifier 'foam' layer
    foam_attr = n.new("ShaderNodeAttribute")
    foam_attr.attribute_name = "foam"
    foam_ramp = n.new("ShaderNodeValToRGB")
    foam_ramp.color_ramp.elements[0].position = 0.38
    foam_ramp.color_ramp.elements[0].color = (0.0, 0.0, 0.0, 1.0)
    foam_ramp.color_ramp.elements[1].position = 0.78
    foam_ramp.color_ramp.elements[1].color = (1.0, 1.0, 1.0, 1.0)

    foam_noise = n.new("ShaderNodeTexNoise")
    foam_noise.inputs["Scale"].default_value = 28.0
    foam_noise.inputs["Detail"].default_value = 6.0
    foam_mul = n.new("ShaderNodeMath")
    foam_mul.operation = "MULTIPLY"
    foam_bsdf = n.new("ShaderNodeBsdfPrincipled")
    set_bsdf(foam_bsdf, "Base Color", (0.72, 0.76, 0.78, 1.0))
    set_bsdf(foam_bsdf, "Roughness", 0.55)

    l.new(tc.outputs["Object"], foam_noise.inputs["Vector"])
    l.new(foam_attr.outputs["Fac"], foam_ramp.inputs["Fac"])
    l.new(foam_ramp.outputs["Color"], foam_mul.inputs[0])
    l.new(foam_noise.outputs["Fac"], foam_mul.inputs[1])
    l.new(foam_mul.outputs["Value"], mix_shader.inputs["Fac"])
    l.new(water_bsdf.outputs["BSDF"], mix_shader.inputs[1])
    l.new(foam_bsdf.outputs["BSDF"], mix_shader.inputs[2])
    l.new(mix_shader.outputs["Shader"], out.inputs["Surface"])

    return mat


def build_splash_material():
    mat = bpy.data.materials.new("BallisticSeawaterSplash")
    mat.use_nodes = True
    bsdf = mat.node_tree.nodes.get("Principled BSDF")
    set_bsdf(bsdf, "Base Color", (0.58, 0.65, 0.68, 1.0))
    set_bsdf(bsdf, "Roughness", 0.14)
    set_bsdf(bsdf, "IOR", 1.333)
    set_bsdf(bsdf, ["Transmission Weight", "Transmission"], 0.45)
    set_bsdf(bsdf, ["Subsurface Weight", "Subsurface"], 0.35)
    set_bsdf(bsdf, "Subsurface Scale", 0.45)
    return mat


# ---------------------------------------------------------------------------
# Environment: Ocean, Distant Horizon & Coastal Mist Volume
# ---------------------------------------------------------------------------

def build_ocean_and_atmosphere(ocean_res: int, sun_elev_deg: float, use_volumetrics: bool):
    col = get_or_create_collection("Environment")
    ocean_mat = build_ocean_material()

    # Primary high-resolution Ocean Modifier surface (200m spatial size)
    bpy.ops.mesh.primitive_plane_add(size=1.0, location=(0.0, 72.0, 0.0))
    ocean = bpy.context.active_object
    ocean.name = "OceanPrimary"
    link_to_collection(ocean, col)
    ocean.data.materials.append(ocean_mat)

    mod = ocean.modifiers.new("Ocean", "OCEAN")
    mod.geometry_mode = "GENERATE"
    mod.spatial_size = 200
    mod.resolution = ocean_res
    if hasattr(mod, "viewport_resolution"):
        mod.viewport_resolution = min(16, ocean_res)
    mod.depth = 200.0
    mod.choppiness = 1.65
    mod.wave_scale = 1.45
    mod.wave_alignment = 0.25
    mod.wind_velocity = 14.0
    mod.use_foam = True
    mod.foam_layer_name = "foam"
    mod.foam_coverage = 0.06

    # Animate ocean waves cleanly across 240 frames
    mod.time = 1.0
    mod.keyframe_insert(data_path="time", frame=1)
    mod.time = 6.4
    mod.keyframe_insert(data_path="time", frame=TOTAL_FRAMES_DEFAULT)
    if ocean.animation_data and ocean.animation_data.action:
        for fc in ocean.animation_data.action.fcurves:
            for kp in fc.keyframe_points:
                kp.interpolation = "LINEAR"

    # Outer dark sea skirt so camera horizon never exposes a dark cutoff gap
    skirt_mat = bpy.data.materials.new("OceanHorizonSkirt")
    skirt_mat.use_nodes = True
    bsdf = skirt_mat.node_tree.nodes.get("Principled BSDF")
    set_bsdf(bsdf, "Base Color", (0.010, 0.028, 0.044, 1.0))
    set_bsdf(bsdf, "Roughness", 0.14)
    set_bsdf(bsdf, "IOR", 1.333)
    set_bsdf(bsdf, ["Coat Weight", "Clearcoat"], 0.45)

    bpy.ops.mesh.primitive_plane_add(size=4200.0, location=(0.0, 260.0, -0.55))
    skirt = bpy.context.active_object
    skirt.name = "OceanHorizonSkirt"
    skirt.data.materials.append(skirt_mat)
    link_to_collection(skirt, col)

    # Nishita Physical Sky Texture (moody golden-hour evening dusk, 4°-6° sun)
    scene = bpy.context.scene
    world = bpy.data.worlds.new("GoldenDuskWorld")
    scene.world = world
    world.use_nodes = True
    n, l = world.node_tree.nodes, world.node_tree.links
    n.clear()

    sky = n.new("ShaderNodeTexSky")
    sky.sky_type = "NISHITA"
    sky.sun_disc = True
    sky.sun_size = math.radians(1.1)
    sky.sun_intensity = 0.85
    sky.sun_elevation = math.radians(sun_elev_deg)
    sky.sun_rotation = math.radians(118.0)  # Raking warm golden-orange side-back light
    sky.altitude = 12.0
    sky.air_density = 1.85
    sky.dust_density = 1.95
    sky.ozone_density = 2.8  # Deeper cool steel-blue twilight sky contrast

    bg = n.new("ShaderNodeBackground")
    bg.inputs["Strength"].default_value = 0.45
    out = n.new("ShaderNodeOutputWorld")
    l.new(sky.outputs["Color"], bg.inputs["Color"])
    l.new(bg.outputs["Background"], out.inputs["Surface"])

    # Bounded subtle coastal mist hugging ocean surface with smooth radial edge fade
    if use_volumetrics:
        mist_mat = bpy.data.materials.new("CoastalMistVolume")
        mist_mat.use_nodes = True
        mn, ml = mist_mat.node_tree.nodes, mist_mat.node_tree.links
        mn.clear()

        geom = mn.new("ShaderNodeNewGeometry")
        sep = mn.new("ShaderNodeSeparateXYZ")
        height_map = mn.new("ShaderNodeMapRange")
        height_map.clamp = True
        height_map.inputs["From Min"].default_value = 0.0
        height_map.inputs["From Max"].default_value = 18.0
        height_map.inputs["To Min"].default_value = 0.0011
        height_map.inputs["To Max"].default_value = 0.0

        tc_m = mn.new("ShaderNodeTexCoord")
        obj_len = mn.new("ShaderNodeVectorMath")
        obj_len.operation = "LENGTH"
        edge_fade = mn.new("ShaderNodeMapRange")
        edge_fade.clamp = True
        edge_fade.inputs["From Min"].default_value = 0.35
        edge_fade.inputs["From Max"].default_value = 0.50
        edge_fade.inputs["To Min"].default_value = 1.0
        edge_fade.inputs["To Max"].default_value = 0.0

        noise = mn.new("ShaderNodeTexNoise")
        noise.inputs["Scale"].default_value = 0.032
        noise.inputs["Detail"].default_value = 4.0
        noise_map = mn.new("ShaderNodeMapRange")
        noise_map.clamp = True
        noise_map.inputs["From Min"].default_value = 0.25
        noise_map.inputs["From Max"].default_value = 0.78
        noise_map.inputs["To Min"].default_value = 0.45
        noise_map.inputs["To Max"].default_value = 1.10

        mul = mn.new("ShaderNodeMath")
        mul.operation = "MULTIPLY"
        mul2 = mn.new("ShaderNodeMath")
        mul2.operation = "MULTIPLY"

        vol = mn.new("ShaderNodeVolumeScatter")
        vol.inputs["Color"].default_value = (0.72, 0.70, 0.74, 1.0)
        vol.inputs["Anisotropy"].default_value = 0.65

        mout = mn.new("ShaderNodeOutputMaterial")
        ml.new(geom.outputs["Position"], sep.inputs["Vector"])
        ml.new(sep.outputs["Z"], height_map.inputs["Value"])
        ml.new(tc_m.outputs["Object"], obj_len.inputs[0])
        ml.new(obj_len.outputs["Value"], edge_fade.inputs["Value"])
        ml.new(geom.outputs["Position"], noise.inputs["Vector"])
        ml.new(noise.outputs["Fac"], noise_map.inputs["Value"])
        ml.new(height_map.outputs["Result"], mul.inputs[0])
        ml.new(noise_map.outputs["Result"], mul.inputs[1])
        ml.new(mul.outputs["Value"], mul2.inputs[0])
        ml.new(edge_fade.outputs["Result"], mul2.inputs[1])
        ml.new(mul2.outputs["Value"], vol.inputs["Density"])
        ml.new(vol.outputs["Volume"], mout.inputs["Volume"])

        bpy.ops.mesh.primitive_cube_add(size=1.0, location=(0.0, 55.0, 11.0))
        mist_box = bpy.context.active_object
        mist_box.name = "CoastalMistDomain"
        mist_box.scale = (440.0, 480.0, 28.0)
        mist_box.data.materials.append(mist_mat)
        link_to_collection(mist_box, col)

    return ocean


# ---------------------------------------------------------------------------
# Hero Asset 1: Modern Steel Naval Warship (Stealth Guided-Missile Destroyer)
# ---------------------------------------------------------------------------

def build_warship():
    col = get_or_create_collection("Warship")
    mats = build_warship_materials()

    root = bpy.data.objects.new("WarshipRoot", None)
    col.objects.link(root)
    root.location = SHIP_BASE_POS.copy()
    root.rotation_euler = (0.0, 0.0, math.radians(180.0 + SHIP_YAW_DEG))  # Facing toward -Y/left-front

    # Flared stealth destroyer hull built from lofted stations along local Y (-39m stern to +39m bow)
    stations = [
        # (y, half_beam_bot, half_beam_mid, half_beam_top, z_bot, z_mid, z_deck)
        (-39.0, 3.8, 4.7, 4.8, -2.5, 1.8, 4.6),
        (-28.0, 4.4, 5.5, 5.6, -2.8, 1.8, 4.9),
        (-10.0, 4.8, 5.9, 5.8, -3.0, 2.0, 5.2),
        (10.0,  4.5, 5.6, 5.5, -3.0, 2.0, 5.5),
        (24.0,  2.8, 4.1, 4.4, -2.6, 2.2, 6.2),
        (34.0,  0.9, 1.8, 2.4, -2.2, 2.4, 7.0),
        (41.0,  0.08, 0.16, 0.25, -1.8, 2.8, 7.8),
    ]
    verts = []
    faces = []
    ring_size = 6
    for y, bb, bm, bt, zb, zm, zd in stations:
        verts.extend([
            (-bb, y, zb), (-bm, y, zm), (-bt, y, zd),
            (bt, y, zd),  (bm, y, zm),  (bb, y, zb),
        ])
    for i in range(len(stations) - 1):
        a = i * ring_size
        b = (i + 1) * ring_size
        for k in range(ring_size):
            kn = (k + 1) % ring_size
            faces.append((a + k, b + k, b + kn, a + kn))
    # Cap stern
    faces.append((0, 5, 4, 3, 2, 1))
    hull = make_mesh_from_verts("WarshipHull", verts, faces, mat=mats["hull"], parent=root, col=col, smooth=False)

    # Anti-fouling waterline boot stripe
    make_box("HullBootStripe", (0.0, 0.0, 0.45), (11.55, 68.0, 1.25), mats["boot_red"], parent=root, col=col)

    # Dark anti-skid main deck & helipad markings
    make_box("MainDeck", (0.0, -4.0, 5.25), (9.8, 56.0, 0.25), mats["deck"], parent=root, col=col)
    make_cylinder("HelipadCircle", (0.0, -30.5, 4.92), 4.0, 0.06, mats["marking"], verts=28, parent=root, col=col)
    make_cylinder("HelipadInner", (0.0, -30.5, 4.95), 3.6, 0.06, mats["deck"], verts=28, parent=root, col=col)

    # Hangar & Aft Superstructure (intact before impact, buckled/scorched after frame 164)
    make_box("AftHangar", (0.0, -17.5, 7.6), (8.2, 12.5, 4.8), mats["hull"], bevel=0.12, parent=root, col=col)
    make_box("HangarDoor", (0.0, -23.85, 7.1), (4.8, 0.25, 3.6), mats["iron"], parent=root, col=col)
    aft_stack = make_box("AftStack", (0.0, -9.2, 10.6), (5.0, 6.2, 4.8), mats["hull"], bevel=0.15, parent=root, col=col)
    stack_cap = make_box("StackCap", (0.0, -9.2, 13.1), (3.8, 4.6, 0.6), mats["scorched"], parent=root, col=col)
    # Exhaust louver grilles on stack sides
    for side in (-1, 1):
        make_box(f"StackLouver_{side}", (side * 2.54, -9.2, 11.4), (0.12, 3.8, 1.5), mats["iron"], parent=root, col=col)

    # Damage animation: aft stack buckles & tilts outward upon bomb impact (frame 164)
    aft_stack.rotation_euler = (0.0, 0.0, 0.0)
    aft_stack.keyframe_insert(data_path="rotation_euler", frame=163)
    aft_stack.rotation_euler = (math.radians(-6.5), math.radians(9.0), math.radians(-5.0))
    aft_stack.keyframe_insert(data_path="rotation_euler", frame=174)
    stack_cap.rotation_euler = (0.0, 0.0, 0.0)
    stack_cap.location = (0.0, -9.2, 13.1)
    stack_cap.keyframe_insert(data_path="rotation_euler", frame=163)
    stack_cap.keyframe_insert(data_path="location", frame=163)
    stack_cap.rotation_euler = (math.radians(-14.0), math.radians(22.0), math.radians(18.0))
    stack_cap.location = (1.1, -9.6, 12.6)
    stack_cap.keyframe_insert(data_path="rotation_euler", frame=176)
    stack_cap.keyframe_insert(data_path="location", frame=176)

    # Scorched blast crater & torn hull plates appearing on midship at impact (frame 164+)
    crater = make_box("BlastCraterMidship", (0.0, -2.5, 6.2), (12.2, 10.5, 5.2), mats["scorched"], bevel=0.35, parent=root, col=col)
    keyframe_visibility(crater, [(BOMB_L_IMPACT_FRAME, TOTAL_FRAMES_DEFAULT)])
    for j, (dx, dy, dz, rx, ry, rz) in enumerate([
        (-5.6, -1.8, 5.4, 24, -38, 12),
        (5.4, -3.2, 5.8, -18, 42, -25),
        (-4.8, -5.0, 7.2, 35, -22, 40),
        (3.8, -0.5, 8.2, -30, 15, -35),
        (0.2, -6.4, 9.6, 48, 12, 22),
    ]):
        shard = make_box(f"TornHullPlate_{j}", (dx, dy, dz), (1.8, 3.2, 0.18), mats["scorched"],
                         rotation=(math.radians(rx), math.radians(ry), math.radians(rz)), parent=root, col=col)
        keyframe_visibility(shard, [(BOMB_L_IMPACT_FRAME, TOTAL_FRAMES_DEFAULT)])

    # Forward Deckhouse & Angled Stealth Bridge
    make_box("FwdDeckhouse", (0.0, 7.5, 8.0), (8.4, 18.0, 5.4), mats["hull"], bevel=0.14, parent=root, col=col)
    make_box("BridgeTier", (0.0, 10.8, 11.8), (6.6, 9.2, 3.1), mats["hull"], bevel=0.12, parent=root, col=col)
    make_box("BridgeRoofRim", (0.0, 10.8, 13.4), (6.9, 9.5, 0.25), mats["iron"], parent=root, col=col)
    make_box("BridgeWindows", (0.0, 14.9, 12.1), (6.0, 1.4, 1.05), mats["glass"], parent=root, col=col)
    make_box("BridgeSideGlassL", (-3.32, 12.6, 12.1), (0.14, 3.6, 1.0), mats["glass"], parent=root, col=col)
    make_box("BridgeSideGlassR", (3.32, 12.6, 12.1), (0.14, 3.6, 1.0), mats["glass"], parent=root, col=col)
    # Bridge window mullions & side bridge wings
    for wx in (-2.0, -0.7, 0.7, 2.0):
        make_box(f"BridgeMullion_{wx}", (wx, 15.62, 12.1), (0.14, 0.14, 1.15), mats["hull"], parent=root, col=col)
    for side in (-1, 1):
        make_box(f"BridgeWing_{side}", (side * 4.45, 13.5, 11.4), (2.4, 2.2, 0.35), mats["hull"], parent=root, col=col)
        make_box(f"BridgeWingRail_{side}", (side * 5.6, 13.5, 12.0), (0.12, 2.2, 0.9), mats["iron"], parent=root, col=col)

    # Hull details: watertight doors, portholes, rub strake & bow anchors
    for side in (-1, 1):
        make_box(f"RubStrake_{side}", (side * 5.75, -1.0, 3.2), (0.28, 56.0, 0.32), mats["iron"], parent=root, col=col)
        make_box(f"DeckRail_{side}", (side * 4.85, -4.0, 5.95), (0.08, 54.0, 0.08), mats["iron"], parent=root, col=col)
        for ry in range(-28, 22, 6):
            make_box(f"RailPost_{side}_{ry}", (side * 4.85, ry, 5.65), (0.08, 0.08, 0.72), mats["iron"], parent=root, col=col)
        for py in range(-18, 16, 4):
            make_box(f"Porthole_{side}_{py}", (side * 5.82, py, 3.95), (0.12, 0.55, 0.42), mats["glass"], parent=root, col=col)
        for dy in (-14.0, 2.5, 11.5):
            make_box(f"WTDoor_{side}_{dy}", (side * 4.24, dy, 6.4), (0.12, 1.05, 2.0), mats["iron"], parent=root, col=col)
        # Life raft canisters along deckhouse sides
        for ly in (-11.0, -9.2, -7.4):
            make_cylinder(f"LifeRaft_{side}_{ly}", (side * 4.55, ly, 6.2), 0.32, 1.15, mats["marking"],
                          rotation=(math.radians(90), 0.0, 0.0), verts=10, parent=root, col=col)
        # Bow anchor hawsepipe pocket
        make_box(f"Anchor_{side}", (side * 2.65, 30.2, 4.9), (0.55, 1.35, 1.55), mats["iron"], parent=root, col=col)

    # Phased-array AEGIS radar panels with frames
    for name, loc, rot in [
        ("RadarFwdL", (-2.6, 15.2, 10.0), (0.0, 0.0, math.radians(-22))),
        ("RadarFwdR", (2.6, 15.2, 10.0), (0.0, 0.0, math.radians(22))),
        ("RadarSideL", (-4.25, 11.0, 9.5), (0.0, 0.0, math.radians(-90))),
        ("RadarSideR", (4.25, 11.0, 9.5), (0.0, 0.0, math.radians(90))),
    ]:
        make_box(name, loc, (2.2, 0.16, 1.8), mats["iron"], rotation=rot, parent=root, col=col)

    # Integrated Stealth Radar Mast with lattice struts & cross-arms
    make_cylinder("MainMast", (0.0, 7.6, 19.2), 0.75, 12.4, mats["hull"], verts=8, parent=root, col=col)
    make_box("MastYardarm", (0.0, 7.6, 21.8), (6.8, 0.35, 0.32), mats["iron"], parent=root, col=col)
    make_box("MastYardarmLow", (0.0, 7.6, 18.6), (4.6, 0.28, 0.28), mats["iron"], parent=root, col=col)
    make_box("MastRadarBar", (0.0, 7.6, 24.4), (3.4, 0.45, 0.55), mats["hull"], parent=root, col=col)
    make_cylinder("MastSpire", (0.0, 7.6, 26.8), 0.12, 4.4, mats["iron"], verts=8, parent=root, col=col)
    make_box("MastNavLight", (0.0, 7.6, 29.05), (0.28, 0.28, 0.28), mats["nav_red"], parent=root, col=col)
    for side in (-1, 1):
        make_cylinder(f"MastStrut_{side}", (side * 1.4, 7.2, 16.5), 0.14, 7.5, mats["iron"],
                      rotation=(0.0, math.radians(side * 18), 0.0), verts=8, parent=root, col=col)
        make_cylinder(f"WhipAnt_{side}", (side * 3.1, 7.6, 24.6), 0.04, 5.6, mats["iron"], verts=6, parent=root, col=col)

    # Secondary Aft Mast
    make_cylinder("AftMast", (0.0, -3.5, 15.8), 0.42, 7.5, mats["hull"], verts=8, parent=root, col=col)
    make_box("AftRadar", (0.0, -3.5, 18.8), (2.4, 0.38, 0.38), mats["iron"], parent=root, col=col)

    # Main 5-inch Naval Gun Turret (forward deck)
    make_box("MainTurret", (0.0, 26.2, 6.8), (2.6, 3.2, 1.85), mats["hull"], bevel=0.14, parent=root, col=col)
    make_box("TurretMantlet", (0.0, 27.8, 6.95), (1.1, 0.6, 0.75), mats["iron"], parent=root, col=col)
    make_cylinder("MainGunBarrel", (0.0, 30.2, 7.0), 0.16, 6.2, mats["iron"], rotation=(math.radians(85), 0.0, 0.0), parent=root, col=col)

    # VLS Missile Cell Hatch Array
    make_box("VLS_Forward", (0.0, 20.6, 5.75), (4.2, 5.2, 0.45), mats["iron"], parent=root, col=col)

    # CIWS & RHIB side boats / Satcom domes
    make_cylinder("CIWS_Dome", (0.0, -13.5, 11.1), 0.72, 1.9, mats["marking"], parent=root, col=col)
    for side in (-1, 1):
        make_box(f"RHIB_{side}", (side * 4.55, -2.5, 6.1), (1.3, 5.4, 0.9), mats["iron"], parent=root, col=col)
        make_box(f"RadarSat_{side}", (side * 3.1, 4.2, 11.0), (0.95, 0.95, 1.1), mats["marking"], parent=root, col=col)

    # Animated slow forward steaming centered on IMPACT_POS at frame 165 + ocean swell roll/pitch
    for f in range(1, TOTAL_FRAMES_DEFAULT + 1, 6):
        t = (f - BOMB_L_IMPACT_FRAME) / float(TOTAL_FRAMES_DEFAULT - 1)
        drift = Vector((-math.sin(math.radians(SHIP_YAW_DEG)), -math.cos(math.radians(SHIP_YAW_DEG)), 0.0)) * (t * 8.5)
        root.location = SHIP_BASE_POS + drift
        root.location.z = math.sin(f * 0.09) * 0.35
        root.rotation_euler = (
            math.radians(math.sin(f * 0.075) * 1.4),
            math.radians(math.cos(f * 0.062) * 2.1),
            math.radians(180.0 + SHIP_YAW_DEG),
        )
        root.keyframe_insert(data_path="location", frame=f)
        root.keyframe_insert(data_path="rotation_euler", frame=f)

    # Crisp Kelvin bow wake foam strips trailing astern
    wake_mat = bpy.data.materials.new("ShipWakeFoam")
    wake_mat.use_nodes = True
    bsdf = wake_mat.node_tree.nodes.get("Principled BSDF")
    set_bsdf(bsdf, "Base Color", (0.74, 0.78, 0.80, 1.0))
    set_bsdf(bsdf, "Roughness", 0.58)
    for side in (-1, 1):
        make_box(
            f"WakeArm_{side}",
            (side * 6.8, -14.0, 0.16),
            (1.6, 58.0, 0.14),
            wake_mat,
            rotation=(0.0, 0.0, math.radians(-side * 12.0)),
            parent=root,
            col=col,
        )

    return root


# ---------------------------------------------------------------------------
# Hero Asset 2: Twin-Engine Supersonic Tactical Fighter Jet
# ---------------------------------------------------------------------------

def make_loft_ring(verts, y, pts_xz):
    for x, z in pts_xz:
        verts.append((x, y, z))


def loft_closed_profile(name: str, stations, mat, parent, col, smooth=True):
    """stations: list of (y, [(x, z), ...]) all with equal ring vertex count."""
    verts, faces = [], []
    n_ring = len(stations[0][1])
    for y, pts in stations:
        make_loft_ring(verts, y, pts)
    for i in range(len(stations) - 1):
        a = i * n_ring
        b = (i + 1) * n_ring
        for k in range(n_ring):
            kn = (k + 1) % n_ring
            faces.append((a + k, b + k, b + kn, a + kn))
    # Cap front & back
    faces.append(tuple(range(n_ring - 1, -1, -1)))
    last = (len(stations) - 1) * n_ring
    faces.append(tuple(range(last, last + n_ring)))
    return make_mesh_from_verts(name, verts, faces, mat=mat, parent=parent, col=col, smooth=smooth)


def build_drop_tank(name: str, loc, mat, dark_mat, parent, col):
    """Sculpted aerodynamic external wing fuel tank with cruciform tail fins."""
    tank = bpy.data.objects.new(name, None)
    col.objects.link(tank)
    tank.location = loc
    tank.parent = parent

    stations = []
    segs = 14
    for y, r in [
        (2.35, 0.03), (1.85, 0.16), (1.05, 0.27), (0.0, 0.30),
        (-1.05, 0.27), (-1.85, 0.18), (-2.35, 0.04),
    ]:
        pts = [(math.cos(2 * math.pi * i / segs) * r, math.sin(2 * math.pi * i / segs) * r) for i in range(segs)]
        stations.append((y, pts))
    loft_closed_profile(f"{name}_Body", stations, mat, tank, col, smooth=True)
    for ang in (45, 135):
        make_box(f"{name}_Fin_{ang}", (0.0, -1.95, 0.0), (0.58, 0.45, 0.025), dark_mat,
                 rotation=(0.0, math.radians(ang), 0.0), parent=tank, col=col)


def build_amraam_missile(name: str, loc, mats, parent, col):
    """White AIM-120 AMRAAM air-to-air missile with clipped cruciform fins."""
    m = bpy.data.objects.new(name, None)
    col.objects.link(m)
    m.location = loc
    m.parent = parent
    make_cylinder(f"{name}_Body", (0.0, 0.0, 0.0), 0.075, 2.55, mats["missile"],
                  rotation=(math.radians(90), 0.0, 0.0), verts=12, parent=m, col=col)
    bpy.ops.mesh.primitive_cone_add(vertices=12, radius1=0.075, radius2=0.008, depth=0.45,
                                    location=(0.0, 1.50, 0.0), rotation=(math.radians(-90), 0.0, 0.0))
    nose = bpy.context.active_object
    nose.name = f"{name}_Nose"
    set_smooth(nose)
    nose.data.materials.append(mats["missile"])
    nose.parent = m
    link_to_collection(nose, col)
    make_cylinder(f"{name}_Band1", (0.0, 0.85, 0.0), 0.079, 0.07, mats["yellow"],
                  rotation=(math.radians(90), 0.0, 0.0), verts=12, parent=m, col=col)
    make_cylinder(f"{name}_Band2", (0.0, -0.35, 0.0), 0.079, 0.09, mats["dark"],
                  rotation=(math.radians(90), 0.0, 0.0), verts=12, parent=m, col=col)
    for ang in (45, 135):
        make_box(f"{name}_MidFin_{ang}", (0.0, 0.08, 0.0), (0.36, 0.28, 0.02), mats["dark"],
                 rotation=(0.0, math.radians(ang), 0.0), parent=m, col=col)
        make_box(f"{name}_TailFin_{ang}", (0.0, -1.12, 0.0), (0.38, 0.30, 0.02), mats["dark"],
                 rotation=(0.0, math.radians(ang), 0.0), parent=m, col=col)


def build_fighter_jet():
    """Detailed F-15EX / F-15E Strike Eagle matching reference photo (two-tone blue-gray camo,
    tandem bubble canopy + pilots, angled intakes, CFTs, drop tanks, AMRAAMs, straight twin tails,
    feathered scorched titanium nozzles, and right wing-root 20mm Vulcan cannon)."""
    col = get_or_create_collection("FighterJet")
    mats = build_jet_materials()

    root = bpy.data.objects.new("JetRoot", None)
    col.objects.link(root)

    # 1. Curved ogive radome nose (deep tactical blue-gray matching reference F-15EX)
    radome_stations = []
    segs = 16
    for y, rx, rz, zc in [
        (7.95, 0.03, 0.03, -0.10),
        (7.35, 0.24, 0.20, -0.09),
        (6.45, 0.45, 0.38, -0.06),
        (5.45, 0.62, 0.50, -0.02),
        (4.55, 0.72, 0.56, 0.02),
    ]:
        pts = [(math.cos(2 * math.pi * i / segs) * rx, zc + math.sin(2 * math.pi * i / segs) * rz) for i in range(segs)]
        radome_stations.append((y, pts))
    loft_closed_profile("JetRadome", radome_stations, mats["radome"], root, col, smooth=True)

    # Nose probes / dorsal anti-coll & AOA blade antennas
    make_cylinder("NosePitot", (0.0, 8.15, -0.10), 0.015, 0.55, mats["dark"],
                  rotation=(math.radians(90), 0.0, 0.0), verts=8, parent=root, col=col)
    for ax, ay, az in [(0.0, 5.15, -0.52), (-0.34, 4.95, -0.45), (0.34, 4.95, -0.45), (0.0, 0.15, 0.78)]:
        make_box(f"Antenna_{ax}_{ay}", (ax, ay, az), (0.03, 0.22, 0.24), mats["dark"], parent=root, col=col)

    # 2. Wide blended lifting-body fuselage + twin rounded engine tunnels
    def fuse_ring(hw, spine_h, bell_h, eng_h):
        return [
            (-hw, -0.10), (-hw * 0.92, eng_h * 0.55), (-0.75, eng_h),
            (0.0, spine_h),
            (0.75, eng_h), (hw * 0.92, eng_h * 0.55), (hw, -0.10),
            (hw * 0.85, -bell_h), (0.65, -bell_h * 1.05), (0.0, -bell_h * 0.92),
            (-0.65, -bell_h * 1.05), (-hw * 0.85, -bell_h),
        ]

    fuse_stations = [
        (4.65,  fuse_ring(0.74, 0.54, 0.44, 0.42)),
        (3.45,  fuse_ring(0.95, 0.58, 0.48, 0.50)),
        (1.65,  fuse_ring(1.42, 0.68, 0.48, 0.56)),
        (-0.85, fuse_ring(1.68, 0.66, 0.46, 0.64)),
        (-3.65, fuse_ring(1.74, 0.56, 0.44, 0.68)),
        (-5.75, fuse_ring(1.52, 0.42, 0.36, 0.58)),
    ]
    loft_closed_profile("JetFuselage", fuse_stations, mats["paint"], root, col, smooth=True)

    # Spine engine tunnel fairings (distinct rounded twin-engine humps behind canopy)
    for side in (-1, 1):
        make_cylinder(f"EngineHump_{side}", (side * 0.72, -3.15, 0.32), 0.58, 5.2, mats["paint"],
                      rotation=(math.radians(90), 0.0, 0.0), verts=16, parent=root, col=col)
        # Bare gunmetal/titanium thermal deck right ahead of nozzle
        make_cylinder(f"ThermalShroud_{side}", (side * 0.72, -5.55, 0.08), 0.56, 1.15, mats["titanium"],
                      rotation=(math.radians(90), 0.0, 0.0), verts=16, parent=root, col=col)

    # 3. Recessed Tandem Cockpit Tub + 2 Ejection Seats + 2 Pilot Helmets
    make_box("CockpitTub", (0.0, 2.55, 0.42), (0.86, 3.1, 0.28), mats["dark"], parent=root, col=col)
    for i, (py, pz, hmat) in enumerate([(3.15, 0.78, mats["slate"]), (1.92, 0.88, mats["helmet_red"])]):
        # Ejection seat headrest & shoulder frame
        make_box(f"EjectSeat_{i}", (0.0, py - 0.16, pz - 0.08), (0.36, 0.20, 0.46), mats["dark"], parent=root, col=col)
        # Pilot helmet
        bpy.ops.mesh.primitive_uv_sphere_add(segments=14, ring_count=10, radius=0.145, location=(0.0, py, pz))
        hlm = bpy.context.active_object
        hlm.name = f"PilotHelmet_{i}"
        set_smooth(hlm)
        hlm.data.materials.append(hmat)
        hlm.parent = root
        link_to_collection(hlm, col)

    # Low-profile sculpted tandem bubble canopy (clear smoked glass so pilots read inside!)
    can_stations = []
    csegs = 14
    for y, rx, rz, zb in [
        (4.25, 0.08, 0.06, 0.50),
        (3.55, 0.46, 0.44, 0.46),
        (2.55, 0.54, 0.62, 0.48),
        (1.35, 0.50, 0.56, 0.52),
        (0.25, 0.26, 0.24, 0.58),
    ]:
        pts = [(math.cos(math.pi * i / (csegs - 1)) * rx, zb + math.sin(math.pi * i / (csegs - 1)) * rz) for i in range(csegs)]
        can_stations.append((y, pts))
    loft_closed_profile("JetCanopy", can_stations, mats["canopy"], root, col, smooth=True)

    # Dark structural canopy bow frame arch & sill rails
    bpy.ops.mesh.primitive_torus_add(major_radius=0.51, minor_radius=0.04, location=(0.0, 3.22, 0.52),
                                     rotation=(math.radians(82), 0.0, 0.0))
    bow = bpy.context.active_object
    bow.name = "CanopyBowFrame"
    bow.scale = (1.02, 1.0, 1.0)
    bow.data.materials.append(mats["dark"])
    bow.parent = root
    link_to_collection(bow, col)
    make_box("CanopySpineFrame", (0.0, 0.35, 0.72), (0.28, 0.95, 0.16), mats["dark"], parent=root, col=col)

    # 4. Iconic F-15 Elements (Left & Right Symmetrical)
    for side in (-1, 1):
        # High-mounted cropped-delta airfoil wing (tapered thickness, crisp swept edges!)
        w_stations = [
            (side * 1.18, [(2.35, 0.26), (1.15, 0.42), (-2.65, 0.22), (-3.75, 0.08), (-3.75, -0.02), (-1.2, -0.08), (1.45, -0.02)]),
            (side * 3.15, [(0.35, 0.16), (-0.75, 0.24), (-3.15, 0.12), (-3.85, 0.02), (-3.85, -0.04), (-1.2, -0.06), (0.15, -0.02)]),
            (side * 5.38, [(-2.35, 0.05), (-2.95, 0.09), (-3.92, 0.02), (-4.05, -0.02), (-4.05, -0.05), (-2.95, -0.05), (-2.35, -0.02)]),
        ]
        verts, faces = [], []
        nr = len(w_stations[0][1])
        for x, pts_yz in w_stations:
            for y, z in pts_yz:
                verts.append((x, y, z))
        for i in range(len(w_stations) - 1):
            a, b = i * nr, (i + 1) * nr
            for k in range(nr):
                kn = (k + 1) % nr
                faces.append((a + k, b + k, b + kn, a + kn))
        faces.append(tuple(range(nr - 1, -1, -1)))
        last = (len(w_stations) - 1) * nr
        faces.append(tuple(range(last, last + nr)))
        make_mesh_from_verts(f"JetWing_{side}", verts, faces, mat=mats["paint"], parent=root, col=col, smooth=False)

        # Wingtip navigation beacon & yellow warning stripe
        make_box(f"WingtipLight_{side}", (side * 5.38, -2.55, 0.02), (0.16, 0.22, 0.10), mats["nav_white"], parent=root, col=col)
        make_box(f"WingtipStripe_{side}", (side * 5.18, -3.95, 0.01), (0.36, 0.14, 0.08), mats["yellow"], parent=root, col=col)

        # Swept dogtooth horizontal stabilators (low & aft)
        s_stations = [
            (side * 1.15, [(-4.85, 0.08), (-5.75, 0.14), (-6.85, 0.05), (-6.85, -0.04), (-5.75, -0.06)]),
            (side * 3.35, [(-6.35, 0.02), (-6.75, 0.05), (-7.35, 0.0), (-7.35, -0.04), (-6.75, -0.04)]),
        ]
        sv, sf = [], []
        snr = len(s_stations[0][1])
        for x, pts_yz in s_stations:
            for y, z in pts_yz:
                sv.append((x, y, z))
        for k in range(snr):
            kn = (k + 1) % snr
            sf.append((k, snr + k, snr + kn, kn))
        sf.append(tuple(range(snr - 1, -1, -1)))
        sf.append(tuple(range(snr, 2 * snr)))
        make_mesh_from_verts(f"JetTailPlane_{side}", sv, sf, mat=mats["paint"], parent=root, col=col, smooth=False)

        # Twin aft tail booms flanking nozzles (signature F-15 feature)
        make_box(f"TailBoom_{side}", (side * 1.24, -5.85, 0.08), (0.34, 2.25, 0.42), mats["slate"], bevel=0.06, parent=root, col=col)

        # Tall UPRIGHT (0° cant!) twin vertical stabilizers with ECM tip pods & red/white band!
        fin_verts = [
            (side * 1.24 - 0.06, -3.75, 0.28), (side * 1.24 - 0.05, -6.15, 0.28),
            (side * 1.24 - 0.04, -6.38, 3.05), (side * 1.24 - 0.04, -5.18, 3.05),
            (side * 1.24 + 0.06, -3.75, 0.28), (side * 1.24 + 0.05, -6.15, 0.28),
            (side * 1.24 + 0.04, -6.38, 3.05), (side * 1.24 + 0.04, -5.18, 3.05),
        ]
        fin_faces = [(0, 1, 2, 3), (4, 7, 6, 5), (0, 4, 5, 1), (1, 5, 6, 2), (2, 6, 7, 3), (3, 7, 4, 0)]
        make_mesh_from_verts(f"JetTailFin_{side}", fin_verts, fin_faces, mat=mats["paint"], parent=root, col=col, smooth=False)
        # Top ECM pod & red accent band matching ET 40FTS tail caps
        make_cylinder(f"TailECMPod_{side}", (side * 1.24, -5.82, 3.08), 0.11, 1.38, mats["slate"],
                      rotation=(math.radians(90), 0.0, 0.0), verts=10, parent=root, col=col)
        make_box(f"TailTipBand_{side}", (side * 1.24, -5.78, 2.74), (0.11, 1.22, 0.18), mats["helmet_red"], parent=root, col=col)

        # Angled F-15 Variable-Ramp Rectangular Air Intake (raked backward lip + dark hollow throat!)
        in_verts = [
            (side * 0.86, 2.95, 0.34), (side * 1.68, 2.95, 0.34),
            (side * 1.68, 2.52, -0.44), (side * 0.86, 2.52, -0.44),
            (side * 0.88, -0.65, 0.36), (side * 1.64, -0.65, 0.36),
            (side * 1.64, -0.65, -0.42), (side * 0.88, -0.65, -0.42),
        ]
        make_mesh_from_verts(f"JetIntake_{side}", in_verts, fin_faces, mat=mats["paint"], parent=root, col=col, smooth=False)
        make_box(f"JetIntakeThroat_{side}", (side * 1.27, 2.72, -0.05), (0.68, 0.18, 0.64), mats["dark"],
                 rotation=(math.radians(22), 0.0, 0.0), parent=root, col=col)
        # Upper intake ramp brow fairing blending smoothly forward
        make_box(f"IntakeBrow_{side}", (side * 1.27, 3.12, 0.30), (0.82, 0.62, 0.08), mats["paint"],
                 rotation=(math.radians(-10), 0.0, 0.0), parent=root, col=col)

        # Conformal Fuel Tank (CFT) hugging lower outer fuselage side (classic Strike Eagle!)
        cft_stations = [
            (1.15,  [(side * 1.38, -0.10), (side * 1.54, 0.08), (side * 1.66, -0.22), (side * 1.48, -0.52)]),
            (-0.45, [(side * 1.40, -0.06), (side * 1.76, 0.12), (side * 1.92, -0.28), (side * 1.52, -0.62)]),
            (-2.65, [(side * 1.40, -0.08), (side * 1.74, 0.10), (side * 1.88, -0.26), (side * 1.50, -0.58)]),
            (-4.45, [(side * 1.38, -0.10), (side * 1.56, 0.02), (side * 1.62, -0.22), (side * 1.44, -0.44)]),
        ]
        loft_closed_profile(f"JetCFT_{side}", cft_stations, mats["slate"], root, col, smooth=True)

        # 2x AIM-120 AMRAAM Missiles mounted on CFT stub rails
        for j, (mx, mz) in enumerate([(side * 2.02, -0.18), (side * 1.84, -0.56)]):
            make_box(f"MissileRail_{side}_{j}", (mx * 0.96, -1.25, mz + 0.06), (0.08, 1.8, 0.08), mats["dark"], parent=root, col=col)
            build_amraam_missile(f"AMRAAM_{side}_{j}", (mx, -1.05, mz), mats, root, col)

        # Inner wing pylon + sculpted external drop fuel tank
        make_box(f"TankPylon_{side}", (side * 2.68, -1.05, -0.24), (0.14, 1.85, 0.36), mats["dark"], parent=root, col=col)
        build_drop_tank(f"DropTank_{side}", (side * 2.68, -1.15, -0.62), mats["slate"], mats["dark"], root, col)

        # Outer wing pylon carrying heavy Mk-84 unguided bombs (dropped in Shot 2!)
        make_box(f"BombPylon_{side}", (side * 3.82, -0.85, -0.26), (0.14, 1.55, 0.36), mats["dark"], parent=root, col=col)

        # Twin Feathered Scorched Titanium Exhaust Nozzles (16 actuator petals!)
        make_cylinder(f"ExhaustBase_{side}", (side * 0.72, -6.18, 0.04), 0.50, 0.55, mats["dark"],
                      rotation=(math.radians(90), 0.0, 0.0), verts=16, parent=root, col=col)
        make_cylinder(f"ExhaustNozzle_{side}", (side * 0.72, -6.58, 0.04), 0.44, 0.85, mats["titanium"],
                      rotation=(math.radians(90), 0.0, 0.0), verts=16, parent=root, col=col)
        for p in range(12):
            ang = 2.0 * math.pi * p / 12.0
            px = side * 0.72 + math.cos(ang) * 0.44
            pz = 0.04 + math.sin(ang) * 0.44
            make_box(f"NozzlePetal_{side}_{p}", (px, -6.68, pz), (0.14, 0.62, 0.03), mats["titanium"],
                     rotation=(0.0, -ang + math.pi * 0.5, 0.0), parent=root, col=col)

        # Twin supersonic afterburners (outer blue-orange cone + hot inner blue core)
        bpy.ops.mesh.primitive_cone_add(vertices=20, radius1=0.40, radius2=0.06, depth=4.6,
                                        location=(side * 0.72, -9.15, 0.04), rotation=(math.radians(90), 0.0, 0.0))
        ab_out = bpy.context.active_object
        ab_out.name = f"AfterburnerOuter_{side}"
        set_smooth(ab_out)
        ab_out.data.materials.append(mats["ab_outer"])
        ab_out.parent = root
        link_to_collection(ab_out, col)

        bpy.ops.mesh.primitive_cone_add(vertices=16, radius1=0.22, radius2=0.03, depth=2.8,
                                        location=(side * 0.72, -8.15, 0.04), rotation=(math.radians(90), 0.0, 0.0))
        ab_in = bpy.context.active_object
        ab_in.name = f"AfterburnerCore_{side}"
        set_smooth(ab_in)
        ab_in.data.materials.append(mats["ab_core"])
        ab_in.parent = root
        link_to_collection(ab_in, col)

        # Dynamic flickering afterburner point light illuminating tail & ocean mist
        bpy.ops.object.light_add(type="POINT", location=(side * 0.72, -8.6, 0.0))
        ab_light = bpy.context.active_object
        ab_light.name = f"AfterburnerLight_{side}"
        ab_light.data.color = (1.0, 0.56, 0.24)
        ab_light.data.shadow_soft_size = 0.8
        ab_light.parent = root
        link_to_collection(ab_light, col)
        for f in range(1, TOTAL_FRAMES_DEFAULT + 1, 2):
            ab_light.data.energy = 11000.0 + 3800.0 * math.sin(f * 1.9 + side)
            ab_light.data.keyframe_insert(data_path="energy", frame=f)
            s_len = 0.94 + 0.14 * math.sin(f * 2.3 + side * 1.5)
            ab_out.scale = (1.0, 1.0, s_len)
            ab_out.keyframe_insert(data_path="scale", frame=f)

    # Right wing-root M61 Vulcan 20mm cannon fairing
    make_cylinder("VulcanCannonFairing", (1.68, 2.35, 0.36), 0.09, 0.95, mats["dark"],
                  rotation=(math.radians(90), 0.0, 0.0), verts=10, parent=root, col=col)

    # Animate jet root every frame for exact sync with cameras & ordnance
    for f in range(1, TOTAL_FRAMES_DEFAULT + 1):
        pos, _, euler = jet_pose(f)
        root.location = pos
        root.rotation_euler = euler
        root.keyframe_insert(data_path="location", frame=f)
        root.keyframe_insert(data_path="rotation_euler", frame=f)

    return root, mats


# ---------------------------------------------------------------------------
# Ordnance: 2 Heavy Unguided Bombs + 20mm Tracer Rounds & Hull Ricochet Sparks
# ---------------------------------------------------------------------------

def build_single_bomb(name: str, mats, col):
    b_root = bpy.data.objects.new(name, None)
    col.objects.link(b_root)

    # Streamlined Mk-84 style heavy bomb body pointing +Y
    make_cylinder(f"{name}_Body", (0.0, 0.0, 0.0), 0.23, 2.25, mats["olive"], rotation=(math.radians(90), 0.0, 0.0), verts=16, parent=b_root, col=col)
    bpy.ops.mesh.primitive_uv_sphere_add(segments=16, ring_count=10, radius=0.23, location=(0.0, 1.12, 0.0))
    nose = bpy.context.active_object
    nose.name = f"{name}_Nose"
    nose.scale = (1.0, 1.95, 1.0)
    set_smooth(nose)
    nose.data.materials.append(mats["olive"])
    nose.parent = b_root
    link_to_collection(nose, col)

    make_cylinder(f"{name}_Band", (0.0, 0.72, 0.0), 0.236, 0.14, mats["yellow"], rotation=(math.radians(90), 0.0, 0.0), verts=16, parent=b_root, col=col)
    for ang in (0, 90):
        make_box(f"{name}_Fin_{ang}", (0.0, -1.25, 0.0), (0.68, 0.56, 0.03), mats["dark"], rotation=(0.0, math.radians(ang), 0.0), parent=b_root, col=col)
    return b_root


def build_bombs(mats):
    col = get_or_create_collection("Ordnance")
    specs = [
        ("Bomb_Left",  Vector((-3.82, -0.85, -0.68)), BOMB_L_RELEASE_FRAME, BOMB_L_IMPACT_FRAME, IMPACT_POS + Vector((-1.4, -1.2, 0.0))),
        ("Bomb_Right", Vector((3.82,  -0.85, -0.68)), BOMB_R_RELEASE_FRAME, BOMB_R_IMPACT_FRAME, IMPACT_POS + Vector((1.6,  1.0,  0.0))),
    ]
    bombs = []
    for name, pylon_local, rel_f, imp_f, target in specs:
        bomb = build_single_bomb(name, mats, col)

        # Compute exact ballistic arc from release position/velocity to midship target
        p_rel_pos, p_rel_rot, _ = jet_pose(rel_f)
        p_prev_pos, p_prev_rot, _ = jet_pose(rel_f - 1)
        p0 = p_rel_pos + (p_rel_rot @ pylon_local)
        p_prev = p_prev_pos + (p_prev_rot @ pylon_local)
        v0 = (p0 - p_prev) * float(FPS_DEFAULT)  # m/s

        T = (imp_f - rel_f) / float(FPS_DEFAULT)
        # Solve constant acceleration so bomb arrives cleanly at midship target at frame imp_f
        accel = 2.0 * (target - p0 - v0 * T) / (T * T)

        for f in range(1, imp_f + 1):
            if f < rel_f:
                jp, jr, je = jet_pose(f)
                bomb.location = jp + (jr @ pylon_local)
                bomb.rotation_euler = je
            else:
                t = (f - rel_f) / float(FPS_DEFAULT)
                pos = p0 + v0 * t + 0.5 * accel * t * t
                vel = v0 + accel * t
                bomb.location = pos
                if vel.length > 1e-4:
                    quat = vel.normalized().to_track_quat("Y", "Z")
                    bomb.rotation_euler = quat.to_euler("XYZ")
            bomb.keyframe_insert(data_path="location", frame=f)
            bomb.keyframe_insert(data_path="rotation_euler", frame=f)

        keyframe_visibility(bomb, [(1, imp_f - 1)])
        bombs.append(bomb)
    return bombs


def build_tracers_and_sparks():
    col = get_or_create_collection("Tracers")

    tracer_mat = bpy.data.materials.new("TracerGlow")
    tracer_mat.use_nodes = True
    bsdf = tracer_mat.node_tree.nodes.get("Principled BSDF")
    set_bsdf(bsdf, "Base Color", (1.0, 0.72, 0.25, 1.0))
    set_bsdf(bsdf, ["Emission Color", "Emission"], (1.0, 0.58, 0.16, 1.0))
    set_bsdf(bsdf, "Emission Strength", 65.0)

    spark_mat = bpy.data.materials.new("RicochetSpark")
    spark_mat.use_nodes = True
    bsdf = spark_mat.node_tree.nodes.get("Principled BSDF")
    set_bsdf(bsdf, "Base Color", (1.0, 0.88, 0.45, 1.0))
    set_bsdf(bsdf, ["Emission Color", "Emission"], (1.0, 0.78, 0.28, 1.0))
    set_bsdf(bsdf, "Emission Strength", 85.0)

    rng = random.Random(101)
    gun_local = Vector((1.68, 2.85, 0.36))  # Right wing-root M61 Vulcan cannon

    # 20mm tracer stream fired from frame 78 to 138
    for idx, f_fire in enumerate(range(TRACER_START_FRAME, TRACER_END_FRAME, 2)):
        jp, jr, _ = jet_pose(f_fire)
        origin = jp + (jr @ gun_local)
        spread = Vector((rng.uniform(-3.6, 3.6), rng.uniform(-6.5, 6.5), rng.uniform(-1.6, 1.8)))
        target = IMPACT_POS + Vector((-3.8, 0.0, -0.6)) + spread
        flight_frames = 22 if f_fire < 126 else max(12, 162 - f_fire)
        f_hit = min(166, f_fire + flight_frames)

        dir_vec = (target - origin).normalized()
        quat = dir_vec.to_track_quat("Y", "Z")

        t_obj = make_box(f"Tracer_{idx}", origin, (0.11, 4.8, 0.11), tracer_mat, col=col)
        t_obj.rotation_euler = quat.to_euler("XYZ")
        t_obj.location = origin
        t_obj.keyframe_insert(data_path="location", frame=f_fire)
        t_obj.location = target
        t_obj.keyframe_insert(data_path="location", frame=f_hit)
        if t_obj.animation_data and t_obj.animation_data.action:
            for fc in t_obj.animation_data.action.fcurves:
                for kp in fc.keyframe_points:
                    kp.interpolation = "LINEAR"
        keyframe_visibility(t_obj, [(f_fire, f_hit)])

        # Ricochet spark bursts on the armored hull visible in Shot 3 (frames 145-166)
        if f_hit >= 145:
            for s in range(4):
                ric_dir = Vector((rng.uniform(-1.0, -0.2), rng.uniform(-0.8, 0.6), rng.uniform(0.35, 1.15))).normalized()
                sp = make_box(f"Spark_{idx}_{s}", target, (0.07, 1.4, 0.07), spark_mat, col=col)
                sp.rotation_euler = ric_dir.to_track_quat("Y", "Z").to_euler("XYZ")
                sp.location = target
                sp.keyframe_insert(data_path="location", frame=f_hit)
                sp.location = target + ric_dir * rng.uniform(6.0, 12.0)
                sp.keyframe_insert(data_path="location", frame=min(240, f_hit + 9))
                keyframe_visibility(sp, [(f_hit, min(240, f_hit + 8))])


# ---------------------------------------------------------------------------
# Fireball, Black Oil Smoke, White Steam & Ballistic Water Plumes
# ---------------------------------------------------------------------------

def build_volume_shader(name: str, mode: str = "fire"):
    """Rock-solid Object-space radial volume shader for Blender 4.2 Cycles.
    mode: 'fire' (fiery orange-red Blackbody core), 'smoke' (dense charcoal-black oil smoke),
          or 'steam' (vaporized seawater white-gray mist).
    """
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    n, l = mat.node_tree.nodes, mat.node_tree.links
    n.clear()

    out = n.new("ShaderNodeOutputMaterial")
    pv = n.new("ShaderNodeVolumePrincipled")

    tc = n.new("ShaderNodeTexCoord")
    # Object space on unit-radius icosphere: length is 0 at center, 1.0 at surface!
    vec_len = n.new("ShaderNodeVectorMath")
    vec_len.operation = "LENGTH"
    radial = n.new("ShaderNodeMapRange")
    radial.clamp = True
    radial.inputs["From Min"].default_value = 0.0
    radial.inputs["From Max"].default_value = 0.96
    radial.inputs["To Min"].default_value = 1.0
    radial.inputs["To Max"].default_value = 0.0

    # Turbulent 3D billow noise
    noise = n.new("ShaderNodeTexNoise")
    noise.inputs["Scale"].default_value = 2.6 if mode == "smoke" else 3.2
    noise.inputs["Detail"].default_value = 8.0
    noise.inputs["Roughness"].default_value = 0.68
    noise.inputs["Distortion"].default_value = 1.45

    noise_map = n.new("ShaderNodeMapRange")
    noise_map.clamp = True
    noise_map.inputs["From Min"].default_value = 0.30 if mode == "smoke" else 0.25
    noise_map.inputs["From Max"].default_value = 0.72
    noise_map.inputs["To Min"].default_value = 0.0
    noise_map.inputs["To Max"].default_value = 1.0

    mul_dens = n.new("ShaderNodeMath")
    mul_dens.operation = "MULTIPLY"

    dens_gain = n.new("ShaderNodeMath")
    dens_gain.operation = "MULTIPLY"
    if mode == "smoke":
        dens_gain.inputs[1].default_value = 5.2   # Heavy opaque black oil smoke
        pv.inputs["Color"].default_value = (0.018, 0.019, 0.022, 1.0)
        pv.inputs["Anisotropy"].default_value = 0.22
        pv.inputs["Blackbody Intensity"].default_value = 0.0
    elif mode == "steam":
        dens_gain.inputs[1].default_value = 2.6   # Vaporized seawater white steam
        pv.inputs["Color"].default_value = (0.76, 0.79, 0.82, 1.0)
        pv.inputs["Anisotropy"].default_value = 0.45
        pv.inputs["Blackbody Intensity"].default_value = 0.0
    else:
        dens_gain.inputs[1].default_value = 3.4   # Fiery blast core
        pv.inputs["Color"].default_value = (0.05, 0.035, 0.03, 1.0)
        pv.inputs["Anisotropy"].default_value = 0.35

        temp_map = n.new("ShaderNodeMapRange")
        temp_map.clamp = True
        temp_map.inputs["From Min"].default_value = 0.08
        temp_map.inputs["From Max"].default_value = 0.85
        temp_map.inputs["To Min"].default_value = 1350.0   # Deep red-orange outer flame
        temp_map.inputs["To Max"].default_value = 3600.0   # Blazing golden-yellow core

        em_strength = n.new("ShaderNodeMapRange")
        em_strength.name = "FireEmissionStrength"
        em_strength.clamp = True
        em_strength.inputs["From Min"].default_value = 0.14
        em_strength.inputs["From Max"].default_value = 0.78
        em_strength.inputs["To Min"].default_value = 0.0
        em_strength.inputs["To Max"].default_value = 22.0

        l.new(mul_dens.outputs["Value"], temp_map.inputs["Value"])
        l.new(temp_map.outputs["Result"], pv.inputs["Temperature"])
        l.new(mul_dens.outputs["Value"], em_strength.inputs["Value"])
        l.new(em_strength.outputs["Result"], pv.inputs["Blackbody Intensity"])

    l.new(tc.outputs["Object"], vec_len.inputs[0])
    l.new(vec_len.outputs["Value"], radial.inputs["Value"])
    l.new(tc.outputs["Object"], noise.inputs["Vector"])
    l.new(noise.outputs["Fac"], noise_map.inputs["Value"])
    l.new(radial.outputs["Result"], mul_dens.inputs[0])
    l.new(noise_map.outputs["Result"], mul_dens.inputs[1])
    l.new(mul_dens.outputs["Value"], dens_gain.inputs[0])
    l.new(dens_gain.outputs["Value"], pv.inputs["Density"])
    l.new(pv.outputs["Volume"], out.inputs["Volume"])
    return mat


def build_blackbody_fire_smoke_material(name: str, is_steam: bool = False):
    return build_volume_shader(name, mode="steam" if is_steam else "fire")


def build_procedural_explosion_and_splash():
    col = get_or_create_collection("ImpactFX")
    fire_mat = build_volume_shader("ExplosionFireVDB", mode="fire")
    smoke_mat = build_volume_shader("ThickBlackSmokeVDB", mode="smoke")
    steam_mat = build_volume_shader("VaporizedSteamVDB", mode="steam")
    splash_mat = build_splash_material()

    # Debris & burning ember materials
    debris_mat = bpy.data.materials.new("BrokenSteelDebris")
    debris_mat.use_nodes = True
    dbsdf = debris_mat.node_tree.nodes.get("Principled BSDF")
    set_bsdf(dbsdf, "Base Color", (0.035, 0.038, 0.042, 1.0))
    set_bsdf(dbsdf, "Roughness", 0.58)
    set_bsdf(dbsdf, "Metallic", 0.85)

    ember_mat = bpy.data.materials.new("BurningEmber")
    ember_mat.use_nodes = True
    ebsdf = ember_mat.node_tree.nodes.get("Principled BSDF")
    set_bsdf(ebsdf, "Base Color", (1.0, 0.35, 0.04, 1.0))
    set_bsdf(ebsdf, ["Emission Color", "Emission"], (1.0, 0.38, 0.05, 1.0))
    set_bsdf(ebsdf, "Emission Strength", 28.0)

    # Animate fire emission cooling smoothly after initial blast
    em_node = fire_mat.node_tree.nodes.get("FireEmissionStrength")
    if em_node:
        for f, peak in [(163, 0.0), (166, 38.0), (176, 28.0), (192, 18.0), (220, 10.0), (240, 6.0)]:
            em_node.inputs["To Max"].default_value = peak
            em_node.inputs["To Max"].keyframe_insert(data_path="default_value", frame=f)

    rng = random.Random(2026)

    # 1. Warm orange blast light (moderated so it never whites out the entire frame!)
    bpy.ops.object.light_add(type="POINT", location=IMPACT_POS + Vector((0.0, 0.0, 5.5)))
    flash = bpy.context.active_object
    flash.name = "ExplosionFlashLight"
    flash.data.color = (1.0, 0.52, 0.16)
    flash.data.shadow_soft_size = 3.5
    link_to_collection(flash, col)
    for f, e in [(1, 0.0), (163, 0.0), (166, 280000.0), (174, 190000.0), (195, 110000.0), (222, 68000.0), (240, 42000.0)]:
        flash.data.energy = e
        flash.data.keyframe_insert(data_path="energy", frame=f)

    # 2. Fiery orange-red-yellow blast core puffs (anchored right on midship breach)
    for i in range(7):
        bpy.ops.mesh.primitive_ico_sphere_add(subdivisions=3, radius=1.0, location=IMPACT_POS)
        fire = bpy.context.active_object
        fire.name = f"FireCorePuff_{i}"
        set_smooth(fire)
        fire.data.materials.append(fire_mat)
        link_to_collection(fire, col)

        start_f = BOMB_L_IMPACT_FRAME + i * 2
        offset = Vector((rng.uniform(-4.0, 4.0), rng.uniform(-4.5, 4.5), rng.uniform(0.5, 4.2)))
        drift = Vector((rng.uniform(1.5, 4.8), rng.uniform(-1.5, 2.5), rng.uniform(4.5, 11.5)))

        fire.location = IMPACT_POS + offset
        fire.scale = (0.8, 0.8, 0.8)
        fire.keyframe_insert(data_path="location", frame=start_f)
        fire.keyframe_insert(data_path="scale", frame=start_f)

        mid_f = min(240, start_f + 16)
        fire.location = IMPACT_POS + offset + drift * 0.5
        s_mid = rng.uniform(4.8, 7.6)
        fire.scale = (s_mid, s_mid * 0.92, s_mid * 1.15)
        fire.keyframe_insert(data_path="location", frame=mid_f)
        fire.keyframe_insert(data_path="scale", frame=mid_f)

        fire.location = IMPACT_POS + offset + drift
        s_end = rng.uniform(5.8, 9.2)
        fire.scale = (s_end, s_end, s_end * 1.18)
        fire.keyframe_insert(data_path="location", frame=240)
        fire.keyframe_insert(data_path="scale", frame=240)
        keyframe_visibility(fire, [(start_f, 240)])

    # 3. Towering dense billowing BLACK oil smoke column rising high above the burning ship!
    for i in range(12):
        bpy.ops.mesh.primitive_ico_sphere_add(subdivisions=3, radius=1.0, location=IMPACT_POS)
        sm = bpy.context.active_object
        sm.name = f"BlackSmokePuff_{i}"
        set_smooth(sm)
        sm.data.materials.append(smoke_mat)
        link_to_collection(sm, col)

        start_f = BOMB_L_IMPACT_FRAME + 2 + i * 2
        offset = Vector((rng.uniform(-5.5, 5.5), rng.uniform(-6.0, 6.0), rng.uniform(2.5, 6.5)))
        wind_drift = Vector((rng.uniform(4.0, 14.5), rng.uniform(-3.0, 5.0), rng.uniform(12.0, 34.0)))

        sm.location = IMPACT_POS + offset
        sm.scale = (1.0, 1.0, 1.0)
        sm.keyframe_insert(data_path="location", frame=start_f)
        sm.keyframe_insert(data_path="scale", frame=start_f)

        mid_f = min(240, start_f + 22)
        sm.location = IMPACT_POS + offset + wind_drift * 0.45
        s_mid = rng.uniform(5.8, 9.8)
        sm.scale = (s_mid * 1.15, s_mid, s_mid * 1.1)
        sm.keyframe_insert(data_path="location", frame=mid_f)
        sm.keyframe_insert(data_path="scale", frame=mid_f)

        sm.location = IMPACT_POS + offset + wind_drift
        s_end = rng.uniform(9.0, 15.5)
        sm.scale = (s_end * 1.25, s_end, s_end * 1.18)
        sm.keyframe_insert(data_path="location", frame=240)
        sm.keyframe_insert(data_path="scale", frame=240)
        keyframe_visibility(sm, [(start_f, 240)])

    # 4. Thick white steam clouds from vaporized seawater at waterline
    for i in range(6):
        bpy.ops.mesh.primitive_ico_sphere_add(subdivisions=3, radius=1.0, location=IMPACT_POS)
        st = bpy.context.active_object
        st.name = f"SteamPlume_{i}"
        set_smooth(st)
        st.data.materials.append(steam_mat)
        link_to_collection(st, col)

        start_f = BOMB_L_IMPACT_FRAME + 3 + i * 3
        base = Vector((IMPACT_POS.x + rng.uniform(-9.0, 7.0), IMPACT_POS.y + rng.uniform(-6.5, 6.5), 1.6))
        st.location = base
        st.scale = (0.9, 0.9, 0.9)
        st.keyframe_insert(data_path="location", frame=start_f)
        st.keyframe_insert(data_path="scale", frame=start_f)

        st.location = base + Vector((rng.uniform(-4.0, 12.0), rng.uniform(-4.0, 4.0), rng.uniform(6.0, 14.0)))
        s_end = rng.uniform(6.0, 10.5)
        st.scale = (s_end * 1.25, s_end, s_end * 0.85)
        st.keyframe_insert(data_path="location", frame=240)
        st.keyframe_insert(data_path="scale", frame=240)
        keyframe_visibility(st, [(start_f, 240)])

    # 5. Towering ballistic seawater splash columns hugging the sides of the warship
    for i in range(12):
        side = -1 if i % 2 == 0 else 1
        base_x = side * rng.uniform(5.2, 8.6)
        base_y = IMPACT_POS.y + rng.uniform(-9.0, 9.0)
        bpy.ops.mesh.primitive_cone_add(vertices=18, radius1=rng.uniform(2.0, 3.8), radius2=rng.uniform(0.35, 0.95), depth=1.0, location=(base_x, base_y, 0.2))
        plume = bpy.context.active_object
        plume.name = f"WaterPlume_{i}"
        set_smooth(plume)
        plume.data.materials.append(splash_mat)
        link_to_collection(plume, col)

        start_f = BOMB_L_IMPACT_FRAME + rng.randint(0, 4)
        peak_h = rng.uniform(14.0, 27.0)
        tilt = math.radians(side * rng.uniform(8.0, 22.0))
        plume.rotation_euler = (math.radians(rng.uniform(-10, 10)), tilt, 0.0)

        plume.scale = (0.3, 0.3, 0.5)
        plume.location = (base_x, base_y, 0.2)
        plume.keyframe_insert(data_path="scale", frame=start_f)
        plume.keyframe_insert(data_path="location", frame=start_f)

        peak_f = min(240, start_f + 24)
        plume.scale = (1.1, 1.1, peak_h)
        plume.location = (base_x + side * 2.2, base_y, peak_h * 0.44)
        plume.keyframe_insert(data_path="scale", frame=peak_f)
        plume.keyframe_insert(data_path="location", frame=peak_f)

        plume.scale = (1.45, 1.45, peak_h * 0.58)
        plume.location = (base_x + side * 4.2, base_y, peak_h * 0.22)
        plume.keyframe_insert(data_path="scale", frame=240)
        plume.keyframe_insert(data_path="location", frame=240)
        keyframe_visibility(plume, [(start_f, 240)])

    # 6. Flying broken steel hull debris, bent girders & burning embers blasted outward!
    for i in range(42):
        sx = rng.uniform(0.55, 2.2)
        sy = rng.uniform(0.35, 1.8)
        sz = rng.uniform(0.08, 0.32)
        shard = make_box(f"BrokenDebris_{i}", IMPACT_POS, (sx, sy, sz), debris_mat, col=col)
        start_f = BOMB_L_IMPACT_FRAME + rng.randint(0, 5)
        v_launch = Vector((rng.uniform(-22.0, 22.0), rng.uniform(-18.0, 18.0), rng.uniform(14.0, 32.0)))
        spin = Vector((rng.uniform(-6.0, 6.0), rng.uniform(-6.0, 6.0), rng.uniform(-6.0, 6.0)))
        for k in range(0, 78, 6):
            f = start_f + k
            if f > 240:
                break
            t = k / float(FPS_DEFAULT)
            p = IMPACT_POS + Vector((0.0, 0.0, 2.0)) + v_launch * t + Vector((0.0, 0.0, -9.81 * t * t * 0.62))
            shard.location = p
            shard.rotation_euler = (spin.x * t, spin.y * t, spin.z * t)
            shard.keyframe_insert(data_path="location", frame=f)
            shard.keyframe_insert(data_path="rotation_euler", frame=f)
        keyframe_visibility(shard, [(start_f, 240)])

    # Small hot burning embers streaking out from the fireball
    for i in range(28):
        emb = make_box(f"BurningEmber_{i}", IMPACT_POS, (0.22, 0.95, 0.14), ember_mat, col=col)
        start_f = BOMB_L_IMPACT_FRAME + rng.randint(0, 8)
        v_launch = Vector((rng.uniform(-26.0, 26.0), rng.uniform(-20.0, 20.0), rng.uniform(12.0, 28.0)))
        emb.rotation_euler = v_launch.normalized().to_track_quat("Y", "Z").to_euler("XYZ")
        for k in range(0, 70, 6):
            f = start_f + k
            if f > 240:
                break
            t = k / float(FPS_DEFAULT)
            p = IMPACT_POS + Vector((0.0, 0.0, 2.4)) + v_launch * t + Vector((0.0, 0.0, -9.81 * t * t * 0.45))
            emb.location = p
            emb.keyframe_insert(data_path="location", frame=f)
        keyframe_visibility(emb, [(start_f, 240)])


def build_mantaflow_fx(vdb_res: int):
    """Real Mantaflow Gas (192-256) + Liquid Splash domains for heavy offline bakes."""
    col = get_or_create_collection("MantaflowFX")
    fire_mat = build_blackbody_fire_smoke_material("MantaflowBlackbodyVDB", is_steam=False)
    splash_mat = build_splash_material()

    # 1. Gas (Fire + Smoke) Domain
    bpy.ops.mesh.primitive_cube_add(size=1.0, location=IMPACT_POS + Vector((4.0, 0.0, 18.0)))
    gas_dom = bpy.context.active_object
    gas_dom.name = "MantaflowGasDomain"
    gas_dom.scale = (36.0, 36.0, 44.0)
    gas_dom.data.materials.append(fire_mat)
    link_to_collection(gas_dom, col)
    fmod = gas_dom.modifiers.new("Fluid", "FLUID")
    fmod.fluid_type = "DOMAIN"
    ds = fmod.domain_settings
    ds.domain_type = "GAS"
    ds.resolution_max = vdb_res
    ds.cache_frame_start = BOMB_L_IMPACT_FRAME
    ds.cache_frame_end = TOTAL_FRAMES_DEFAULT
    ds.use_noise = True
    ds.noise_scale = 2
    ds.vorticity = 1.4
    ds.alpha = 0.25
    ds.beta = 1.65

    bpy.ops.mesh.primitive_uv_sphere_add(radius=3.5, location=IMPACT_POS + Vector((0.0, 0.0, 1.0)))
    gas_flow = bpy.context.active_object
    gas_flow.name = "MantaflowFireEmitter"
    link_to_collection(gas_flow, col)
    em = gas_flow.modifiers.new("Fluid", "FLUID")
    em.fluid_type = "FLOW"
    em.flow_settings.flow_type = "BOTH"
    em.flow_settings.flow_behavior = "INFLOW"
    em.flow_settings.fuel_amount = 3.2
    em.flow_settings.temperature = 3.8
    em.flow_settings.smoke_color = (0.05, 0.05, 0.055)
    em.flow_settings.use_inflow = False
    em.flow_settings.keyframe_insert(data_path="use_inflow", frame=BOMB_L_IMPACT_FRAME - 1)
    em.flow_settings.use_inflow = True
    em.flow_settings.keyframe_insert(data_path="use_inflow", frame=BOMB_L_IMPACT_FRAME)
    em.flow_settings.use_inflow = False
    em.flow_settings.keyframe_insert(data_path="use_inflow", frame=BOMB_L_IMPACT_FRAME + 24)

    # 2. Liquid Splash Domain
    bpy.ops.mesh.primitive_cube_add(size=1.0, location=IMPACT_POS + Vector((0.0, 0.0, 12.0)))
    liq_dom = bpy.context.active_object
    liq_dom.name = "MantaflowLiquidDomain"
    liq_dom.scale = (34.0, 34.0, 32.0)
    liq_dom.data.materials.append(splash_mat)
    link_to_collection(liq_dom, col)
    lmod = liq_dom.modifiers.new("Fluid", "FLUID")
    lmod.fluid_type = "DOMAIN"
    lds = lmod.domain_settings
    lds.domain_type = "LIQUID"
    lds.resolution_max = min(128, vdb_res)
    lds.use_mesh = True
    lds.cache_frame_start = BOMB_L_IMPACT_FRAME
    lds.cache_frame_end = TOTAL_FRAMES_DEFAULT

    bpy.ops.mesh.primitive_cylinder_add(radius=4.0, depth=1.5, location=IMPACT_POS + Vector((0.0, 0.0, -2.5)))
    liq_flow = bpy.context.active_object
    liq_flow.name = "MantaflowSplashEmitter"
    link_to_collection(liq_flow, col)
    lf = liq_flow.modifiers.new("Fluid", "FLUID")
    lf.fluid_type = "FLOW"
    lf.flow_settings.flow_type = "LIQUID"
    lf.flow_settings.flow_behavior = "INFLOW"
    lf.flow_settings.use_initial_velocity = True
    lf.flow_settings.velocity_normal = 22.0

    # Add explosion flash point light so water & ship still catch the blast
    bpy.ops.object.light_add(type="POINT", location=IMPACT_POS + Vector((0.0, 0.0, 6.5)))
    flash = bpy.context.active_object
    flash.name = "ExplosionFlashLight"
    flash.data.color = (1.0, 0.62, 0.24)
    link_to_collection(flash, col)
    for f, e in [(1, 0.0), (163, 0.0), (165, 2800000.0), (186, 480000.0), (240, 65000.0)]:
        flash.data.energy = e
        flash.data.keyframe_insert(data_path="energy", frame=f)

    print(f"[Mantaflow] Baking Gas ({vdb_res}) + Liquid domains...")
    bpy.ops.fluid.bake_all()


# ---------------------------------------------------------------------------
# Cameras & 3-Shot Cinematic Editing via Timeline Markers
# ---------------------------------------------------------------------------

def aim_camera(cam, target: Vector, roll_rad: float = 0.0):
    direction = (target - cam.location).normalized()
    quat = direction.to_track_quat("-Z", "Y")
    euler = quat.to_euler("XYZ")
    if abs(roll_rad) > 1e-6:
        mat = quat.to_matrix() @ Matrix.Rotation(roll_rad, 3, "Z")
        euler = mat.to_euler("XYZ")
    cam.rotation_euler = euler


def build_cameras(jet_root):
    scene = bpy.context.scene
    col = get_or_create_collection("Cameras")

    # Shot 1 (Frames 1-72): 35mm Low Chase Tracking Shot behind & slightly below right wingtip
    cam1_data = bpy.data.cameras.new("Cam1_LowChase_35mm")
    cam1_data.lens = 35.0
    cam1_data.clip_end = 2500.0
    cam1 = bpy.data.objects.new("Cam1_LowChase_35mm", cam1_data)
    col.objects.link(cam1)

    for f in range(1, 73):
        jp, jr, _ = jet_pose(f)
        # Tightly behind & slightly below right wingtip + subtle supersonic buffet shake
        shake = Vector((
            math.sin(f * 2.1) * 0.16 + math.cos(f * 4.3) * 0.07,
            math.cos(f * 1.7) * 0.12,
            math.sin(f * 2.9) * 0.14 + math.sin(f * 5.1) * 0.06,
        ))
        local_off = Vector((6.4, -17.2, 0.95))
        cam1.location = jp + (jr @ local_off) + shake
        # Aim ahead past the jet straight toward the warship silhouette on the horizon
        target = jp.lerp(SHIP_BASE_POS + Vector((0.0, 0.0, 7.5)), 0.36) + Vector((0.0, 10.0, 0.5))
        aim_camera(cam1, target, roll_rad=math.radians(math.sin(f * 0.06) * 3.5))
        cam1.keyframe_insert(data_path="location", frame=f)
        cam1.keyframe_insert(data_path="rotation_euler", frame=f)

    # Shot 2 (Frames 73-144): 50mm Weapon Release & Dive Follow (whip-pan + shallow DOF)
    cam2_data = bpy.data.cameras.new("Cam2_DiveRelease_50mm")
    cam2_data.lens = 50.0
    cam2_data.clip_end = 2500.0
    cam2_data.dof.use_dof = True
    cam2_data.dof.focus_object = jet_root
    cam2_data.dof.aperture_fstop = 2.8
    cam2 = bpy.data.objects.new("Cam2_DiveRelease_50mm", cam2_data)
    col.objects.link(cam2)

    for f in range(73, 145):
        jp, jr, _ = jet_pose(f)
        whip = smoothstep(73.0, 84.0, float(f))
        start_off = Vector((19.5, -16.0, 3.0))
        side_off = Vector((17.5, 5.2, 2.2))
        off = start_off.lerp(side_off, whip)
        shake = Vector((math.sin(f * 1.8) * 0.08, 0.0, math.cos(f * 2.4) * 0.08))
        cam2.location = jp + off + shake
        # Look slightly beneath nose during release so both bombs + tracers frame crisply
        lead = Vector((0.0, 1.6, -1.15)) * whip
        aim_camera(cam2, jp + lead)
        cam2.keyframe_insert(data_path="location", frame=f)
        cam2.keyframe_insert(data_path="rotation_euler", frame=f)

    # Shot 3 (Frames 145-240): 24mm Wide Hero Impact Shot just above wave crests
    cam3_data = bpy.data.cameras.new("Cam3_HeroImpact_24mm")
    cam3_data.lens = 24.0
    cam3_data.clip_end = 2500.0
    cam3 = bpy.data.objects.new("Cam3_HeroImpact_24mm", cam3_data)
    col.objects.link(cam3)

    base_pos3 = Vector((-46.0, 48.0, 4.6))
    for f in range(145, 241):
        # Gentle ocean bob + visceral shockwave shake upon bomb impact
        bob = Vector((math.sin(f * 0.07) * 0.35, 0.0, math.cos(f * 0.11) * 0.28))
        if f >= BOMB_L_IMPACT_FRAME:
            dt = (f - BOMB_L_IMPACT_FRAME) / float(FPS_DEFAULT)
            amp = 1.65 * math.exp(-dt * 2.6)
            bob += Vector((math.sin(f * 3.9) * amp, math.cos(f * 3.1) * amp * 0.6, math.sin(f * 4.7) * amp))
        cam3.location = base_pos3 + bob
        # Slight upward tilt as explosion & water plume tower skyward
        tilt_up = smoothstep(BOMB_L_IMPACT_FRAME, 215.0, float(f)) * 4.8
        aim_camera(cam3, IMPACT_POS + Vector((1.5, 0.0, 5.2 + tilt_up)))
        cam3.keyframe_insert(data_path="location", frame=f)
        cam3.keyframe_insert(data_path="rotation_euler", frame=f)

    # Bind cameras to Timeline Markers for automatic shot cuts
    scene.timeline_markers.clear()
    for frame, mname, cam in [
        (1,   "Shot1_LowChase_35mm",   cam1),
        (73,  "Shot2_DiveRelease_50mm", cam2),
        (145, "Shot3_HeroImpact_24mm", cam3),
    ]:
        mk = scene.timeline_markers.new(name=mname, frame=frame)
        mk.camera = cam

    scene.camera = cam1
    return {1: cam1, 73: cam2, 145: cam3}


def pick_camera_for_frame(frame: int, cams):
    if frame >= 145:
        return cams[145]
    if frame >= 73:
        return cams[73]
    return cams[1]


# ---------------------------------------------------------------------------
# Render Engine, AgX Color Management & Compositor Glare (Fog Glow)
# ---------------------------------------------------------------------------

def configure_cycles_and_compositor(args):
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.render.use_persistent_data = True
    scene.cycles.samples = args.samples
    scene.cycles.use_adaptive_sampling = True
    scene.cycles.adaptive_threshold = 0.035
    scene.cycles.max_bounces = 8
    scene.cycles.diffuse_bounces = 3
    scene.cycles.glossy_bounces = 4
    scene.cycles.transmission_bounces = 6
    scene.cycles.volume_bounces = 2
    scene.cycles.transparent_max_bounces = 6
    scene.cycles.sample_clamp_indirect = 10.0

    # Motion blur (Shutter 0.5)
    scene.render.use_motion_blur = not args.no_motion_blur
    scene.render.motion_blur_shutter = 0.5

    # GPU Backend selection (CUDA default for rock-solid Colab T4 compatibility)
    prefs = bpy.context.preferences.addons.get("cycles")
    gpu_enabled = False
    order = ["CUDA", "OPTIX"] if args.backend == "auto" else ([] if args.backend == "CPU" else [args.backend])
    if prefs and order:
        cprefs = prefs.preferences
        for compute_type in order:
            try:
                cprefs.compute_device_type = compute_type
                cprefs.get_devices()
                has_gpu = False
                for dev in cprefs.devices:
                    if dev.type == compute_type:
                        dev.use = True
                        has_gpu = True
                        print(f"[Cycles] Using GPU device: {dev.name} ({compute_type})")
                    else:
                        dev.use = False
                if has_gpu:
                    scene.cycles.device = "GPU"
                    gpu_enabled = True
                    break
            except Exception as exc:
                print(f"[Cycles] {compute_type} unavailable: {exc}")

    if not gpu_enabled:
        scene.cycles.device = "CPU"
        print("[Cycles] WARNING: Using CPU rendering.")

    # OpenImageDenoise (reliable on Colab T4, avoids OptiX denoiser crash)
    scene.cycles.use_denoising = True
    try:
        scene.cycles.denoiser = "OPENIMAGEDENOISE"
        scene.cycles.denoising_input_passes = "RGB_ALBEDO_NORMAL"
        print("[Cycles] Using OpenImageDenoise (RGB_ALBEDO_NORMAL)")
    except Exception:
        scene.cycles.use_denoising = False

    # AgX Color Management with Medium High Contrast look
    for vt in ("AgX", "Filmic"):
        try:
            scene.view_settings.view_transform = vt
            break
        except Exception:
            continue
    for lk in ("AgX - Medium High Contrast", "Medium High Contrast", "None"):
        try:
            scene.view_settings.look = lk
            break
        except Exception:
            continue
    scene.view_settings.exposure = -1.35

    # Compositor Glare (Fog Glow) on afterburners, tracers, sparks & explosion core only
    scene.use_nodes = True
    tree = scene.node_tree
    tree.nodes.clear()
    rl = tree.nodes.new("CompositorNodeRLayers")
    glare = tree.nodes.new("CompositorNodeGlare")
    glare.glare_type = "FOG_GLOW"
    glare.quality = "HIGH"
    glare.threshold = 3.2
    glare.size = 7
    glare.mix = -0.55
    comp = tree.nodes.new("CompositorNodeComposite")
    tree.links.new(rl.outputs["Image"], glare.inputs["Image"])
    tree.links.new(glare.outputs["Image"], comp.inputs["Image"])

    scene.render.fps = args.fps
    scene.frame_start = args.start_frame
    scene.frame_end = args.end_frame if args.end_frame > 0 else args.frames
    scene.render.resolution_x = args.width
    scene.render.resolution_y = args.height
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"

    abs_out = os.path.abspath(args.output)
    os.makedirs(abs_out, exist_ok=True)
    scene.render.filepath = os.path.join(abs_out, "frame_")
    return abs_out


# ---------------------------------------------------------------------------
# Entry Point
# ---------------------------------------------------------------------------

def main() -> None:
    args = parse_args()
    clear_scene()
    build_ocean_and_atmosphere(args.ocean_res, args.sun_elevation, use_volumetrics=not args.no_volumetrics)
    build_warship()
    jet_root, jet_mats = build_fighter_jet()
    build_bombs(jet_mats)
    build_tracers_and_sparks()
    if args.fx_mode == "mantaflow":
        build_mantaflow_fx(args.vdb_res)
    else:
        build_procedural_explosion_and_splash()
    cams = build_cameras(jet_root)
    abs_out = configure_cycles_and_compositor(args)

    if args.save_blend:
        blend_abs = os.path.abspath(args.save_blend)
        os.makedirs(os.path.dirname(blend_abs), exist_ok=True)
        bpy.ops.wm.save_as_mainfile(filepath=blend_abs)
        print(f"[Blender] Saved scene: {blend_abs}")

    if args.preview_frames.strip():
        frames = [int(x.strip()) for x in args.preview_frames.split(",") if x.strip()]
        for f in frames:
            bpy.context.scene.frame_set(f)
            bpy.context.scene.camera = pick_camera_for_frame(f, cams)
            out_path = os.path.join(abs_out, f"preview_{f:04d}.png")
            bpy.context.scene.render.filepath = out_path
            bpy.ops.render.render(write_still=True)
            print(f"[Blender] Preview saved: {out_path}")
    else:
        bpy.ops.render.render(animation=True)
        print(f"[Blender] Animation complete: {abs_out}")


if __name__ == "__main__":
    main()

"""Procedural 5-second top-down drone shot of a car driving on a road
in warm evening lighting (30-degree sun) using Blender Cycles GPU.

Run headless via:
    blender --background --python src/render_blender.py -- \
        --output outputs/frames --save-blend outputs/car_drone_evening.blend
"""

import argparse
import math
import os
import random
import sys
import bpy
from mathutils import Vector


# ---------------------------------------------------------------------------
# Helpers (Blender 3.6 & 4.x compatible)
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    argv = sys.argv
    if "--" in argv:
        argv = argv[argv.index("--") + 1 :]
    else:
        argv = []

    parser = argparse.ArgumentParser(description="Render car drone shot in Blender")
    parser.add_argument("--width", type=int, default=1280, help="Frame width")
    parser.add_argument("--height", type=int, default=720, help="Frame height")
    parser.add_argument("--fps", type=int, default=24, help="Frames per second")
    parser.add_argument("--duration", type=float, default=5.0, help="Duration in seconds")
    parser.add_argument("--samples", type=int, default=32, help="Cycles samples per frame")
    parser.add_argument("--output", type=str, default="outputs/frames", help="Output frames dir")
    parser.add_argument("--save-blend", type=str, default="outputs/car_drone_evening.blend", help="Optional .blend path")
    parser.add_argument("--sun-elevation", type=float, default=30.0, help="Sun elevation angle in degrees")
    parser.add_argument("--preview-frame", type=int, default=0, help="If >0, render only this single frame for quick test")
    return parser.parse_args(argv)


def clear_scene() -> None:
    bpy.ops.wm.read_factory_settings(use_empty=True)


def set_bsdf(bsdf, names, value) -> None:
    """Safely set a Principled BSDF socket across Blender 3.x / 4.x."""
    if isinstance(names, str):
        names = [names]
    for name in names:
        if name in bsdf.inputs:
            bsdf.inputs[name].default_value = value
            return


def make_material(
    name: str,
    color=(0.5, 0.5, 0.5, 1.0),
    roughness: float = 0.5,
    metallic: float = 0.0,
    coat: float = 0.0,
    emission=None,
    emission_strength: float = 0.0,
):
    mat = bpy.data.materials.new(name=name)
    mat.use_nodes = True
    bsdf = mat.node_tree.nodes.get("Principled BSDF")
    set_bsdf(bsdf, "Base Color", color)
    set_bsdf(bsdf, "Roughness", roughness)
    set_bsdf(bsdf, "Metallic", metallic)
    if coat > 0.0:
        set_bsdf(bsdf, ["Coat Weight", "Clearcoat"], coat)
        set_bsdf(bsdf, ["Coat Roughness", "Clearcoat Roughness"], 0.08)
    if emission is not None:
        set_bsdf(bsdf, ["Emission Color", "Emission"], emission)
        set_bsdf(bsdf, "Emission Strength", emission_strength)
    return mat


def make_asphalt_material():
    mat = bpy.data.materials.new(name="Asphalt")
    mat.use_nodes = True
    nodes = mat.node_tree.nodes
    links = mat.node_tree.links
    bsdf = nodes.get("Principled BSDF")

    tex_coord = nodes.new("ShaderNodeTexCoord")
    noise = nodes.new("ShaderNodeTexNoise")
    noise.inputs["Scale"].default_value = 45.0
    noise.inputs["Detail"].default_value = 8.0
    noise.inputs["Roughness"].default_value = 0.65

    color_ramp = nodes.new("ShaderNodeValToRGB")
    color_ramp.color_ramp.elements[0].position = 0.25
    color_ramp.color_ramp.elements[0].color = (0.045, 0.047, 0.052, 1.0)
    color_ramp.color_ramp.elements[1].position = 0.80
    color_ramp.color_ramp.elements[1].color = (0.10, 0.10, 0.108, 1.0)

    bump = nodes.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = 0.12
    bump.inputs["Distance"].default_value = 0.02

    links.new(tex_coord.outputs["Object"], noise.inputs["Vector"])
    links.new(noise.outputs["Fac"], color_ramp.inputs["Fac"])
    links.new(color_ramp.outputs["Color"], bsdf.inputs["Base Color"])
    links.new(noise.outputs["Fac"], bump.inputs["Height"])
    links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])

    set_bsdf(bsdf, "Roughness", 0.78)
    return mat


def make_grass_material():
    mat = bpy.data.materials.new(name="EveningGrass")
    mat.use_nodes = True
    nodes = mat.node_tree.nodes
    links = mat.node_tree.links
    bsdf = nodes.get("Principled BSDF")

    tex_coord = nodes.new("ShaderNodeTexCoord")
    noise = nodes.new("ShaderNodeTexNoise")
    noise.inputs["Scale"].default_value = 18.0
    noise.inputs["Detail"].default_value = 6.0

    ramp = nodes.new("ShaderNodeValToRGB")
    ramp.color_ramp.elements[0].position = 0.3
    ramp.color_ramp.elements[0].color = (0.07, 0.12, 0.04, 1.0)
    ramp.color_ramp.elements[1].position = 0.75
    ramp.color_ramp.elements[1].color = (0.15, 0.21, 0.07, 1.0)

    links.new(tex_coord.outputs["Object"], noise.inputs["Vector"])
    links.new(noise.outputs["Fac"], ramp.inputs["Fac"])
    links.new(ramp.outputs["Color"], bsdf.inputs["Base Color"])
    set_bsdf(bsdf, "Roughness", 0.92)
    return mat


def add_box(name: str, location, scale, material, bevel_width: float = 0.0, parent=None):
    bpy.ops.mesh.primitive_cube_add(size=1.0, location=location)
    obj = bpy.context.active_object
    obj.name = name
    obj.scale = scale
    bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
    if material is not None:
        obj.data.materials.append(material)
    if bevel_width > 0.0:
        bev = obj.modifiers.new(name="Bevel", type="BEVEL")
        bev.width = bevel_width
        bev.segments = 2
        bev.limit_method = "ANGLE"
    if parent is not None:
        obj.parent = parent
    return obj


# ---------------------------------------------------------------------------
# Scene builders
# ---------------------------------------------------------------------------

def build_environment(road_length: float = 160.0) -> None:
    road_width = 9.0
    asphalt_mat = make_asphalt_material()
    grass_mat = make_grass_material()
    white_line_mat = make_material("WhiteLine", color=(0.92, 0.90, 0.85, 1.0), roughness=0.6)
    yellow_line_mat = make_material("YellowLine", color=(0.95, 0.70, 0.12, 1.0), roughness=0.6)
    concrete_mat = make_material("Concrete", color=(0.35, 0.34, 0.32, 1.0), roughness=0.85)
    metal_mat = make_material("GuardrailMetal", color=(0.55, 0.57, 0.60, 1.0), roughness=0.35, metallic=0.85)
    trunk_mat = make_material("TreeTrunk", color=(0.18, 0.11, 0.06, 1.0), roughness=0.92)
    foliage_mats = [
        make_material("Foliage1", color=(0.11, 0.22, 0.07, 1.0), roughness=0.85),
        make_material("Foliage2", color=(0.16, 0.26, 0.08, 1.0), roughness=0.85),
        make_material("Foliage3", color=(0.20, 0.23, 0.06, 1.0), roughness=0.88),
    ]
    pole_mat = make_material("PoleMetal", color=(0.22, 0.24, 0.26, 1.0), roughness=0.45, metallic=0.8)
    lamp_glow_mat = make_material(
        "LampGlow",
        color=(1.0, 0.85, 0.55, 1.0),
        emission=(1.0, 0.78, 0.42, 1.0),
        emission_strength=8.0,
    )

    # Ground terrain
    bpy.ops.mesh.primitive_plane_add(size=1.0, location=(0.0, 0.0, -0.05))
    ground = bpy.context.active_object
    ground.name = "Ground"
    ground.scale = (200.0, road_length + 80.0, 1.0)
    ground.data.materials.append(grass_mat)

    # Asphalt road
    add_box("Road", (0.0, 0.0, -0.02), (road_width, road_length, 0.04), asphalt_mat)

    # Concrete curbs / shoulders
    for side in (-1, 1):
        add_box(f"Curb_{side}", (side * (road_width / 2 + 0.55), 0.0, 0.03), (1.1, road_length, 0.10), concrete_mat)
        # Guardrail beam
        add_box(f"Guardrail_{side}", (side * (road_width / 2 + 1.05), 0.0, 0.58), (0.10, road_length, 0.26), metal_mat)
        # Guardrail posts
        for y in range(-int(road_length / 2), int(road_length / 2) + 1, 4):
            add_box(f"GuardPost_{side}_{y}", (side * (road_width / 2 + 1.08), y, 0.34), (0.10, 0.10, 0.68), metal_mat)

    # Solid white edge lines
    for side in (-1, 1):
        add_box(f"EdgeLine_{side}", (side * (road_width / 2 - 0.35), 0.0, 0.005), (0.14, road_length, 0.01), white_line_mat)

    # Dashed yellow center line
    dash_y = -road_length / 2 + 2.0
    idx = 0
    while dash_y < road_length / 2:
        add_box(f"CenterDash_{idx}", (0.0, dash_y, 0.005), (0.16, 3.2, 0.01), yellow_line_mat)
        dash_y += 6.5
        idx += 1

    # Streetlights along the right side (opposite the evening sun for nice rhythm)
    for y in range(-60, 70, 20):
        px = road_width / 2 + 1.65
        add_box(f"LightPole_{y}", (px, y, 3.4), (0.14, 0.14, 6.8), pole_mat)
        add_box(f"LightArm_{y}", (px - 0.9, y, 6.7), (1.9, 0.12, 0.12), pole_mat)
        add_box(f"LightHead_{y}", (px - 1.7, y, 6.58), (0.45, 0.28, 0.10), lamp_glow_mat)

    # Procedural trees casting long diagonal shadows across the road
    rng = random.Random(42)
    for side in (-1, 1):
        y = -road_length / 2 + 6.0
        t_idx = 0
        while y < road_length / 2 - 6.0:
            x = side * (road_width / 2 + rng.uniform(3.2, 14.0))
            trunk_h = rng.uniform(2.6, 4.2)
            canopy_r = rng.uniform(1.8, 3.1)

            bpy.ops.mesh.primitive_cylinder_add(
                vertices=10,
                radius=rng.uniform(0.20, 0.30),
                depth=trunk_h,
                location=(x, y, trunk_h / 2),
            )
            trunk = bpy.context.active_object
            trunk.name = f"TreeTrunk_{side}_{t_idx}"
            trunk.data.materials.append(trunk_mat)

            bpy.ops.mesh.primitive_ico_sphere_add(
                subdivisions=2,
                radius=canopy_r,
                location=(x, y, trunk_h + canopy_r * 0.55),
            )
            canopy = bpy.context.active_object
            canopy.name = f"TreeCanopy_{side}_{t_idx}"
            canopy.scale = (rng.uniform(0.9, 1.2), rng.uniform(0.9, 1.2), rng.uniform(0.75, 1.05))
            bpy.ops.object.shade_smooth()
            canopy.data.materials.append(rng.choice(foliage_mats))

            y += rng.uniform(6.5, 11.0)
            t_idx += 1


def build_car(lane_x: float = 2.1):
    """Build a sleek procedural sports sedan facing +Y."""
    car_root = bpy.data.objects.new("CarRoot", None)
    bpy.context.collection.objects.link(car_root)
    car_root.location = (lane_x, 0.0, 0.0)

    paint_mat = make_material(
        "CarPaint",
        color=(0.72, 0.07, 0.09, 1.0),  # Metallic crimson red
        roughness=0.18,
        metallic=0.75,
        coat=1.0,
    )
    glass_mat = make_material("CarGlass", color=(0.03, 0.04, 0.06, 1.0), roughness=0.05, metallic=0.1, coat=1.0)
    trim_mat = make_material("CarTrim", color=(0.06, 0.06, 0.07, 1.0), roughness=0.45, metallic=0.3)
    tire_mat = make_material("TireRubber", color=(0.03, 0.03, 0.035, 1.0), roughness=0.85)
    rim_mat = make_material("AlloyRim", color=(0.78, 0.80, 0.82, 1.0), roughness=0.22, metallic=0.92)
    headlight_mat = make_material(
        "Headlight",
        color=(1.0, 0.96, 0.88, 1.0),
        emission=(1.0, 0.95, 0.82, 1.0),
        emission_strength=18.0,
    )
    taillight_mat = make_material(
        "Taillight",
        color=(1.0, 0.08, 0.06, 1.0),
        emission=(1.0, 0.06, 0.04, 1.0),
        emission_strength=14.0,
    )

    # Lower body chassis
    add_box("CarChassis", (0.0, 0.0, 0.62), (1.88, 4.55, 0.64), paint_mat, bevel_width=0.14, parent=car_root)
    # Sculpted hood accent
    add_box("CarHood", (0.0, 1.15, 0.93), (1.62, 1.55, 0.14), paint_mat, bevel_width=0.06, parent=car_root)
    # Upper cabin / roof
    add_box("CarCabin", (0.0, -0.22, 1.18), (1.56, 2.15, 0.56), paint_mat, bevel_width=0.16, parent=car_root)
    # Tinted glass greenhouse slightly wider/taller-cut feel
    add_box("CarGlassWrap", (0.0, -0.22, 1.15), (1.59, 1.98, 0.36), glass_mat, bevel_width=0.08, parent=car_root)
    # Roof panel on top so top-down shot shows sleek painted roof
    add_box("CarRoofTop", (0.0, -0.28, 1.44), (1.36, 1.42, 0.06), paint_mat, bevel_width=0.03, parent=car_root)
    # Subtle dark lip spoiler
    add_box("CarSpoiler", (0.0, -2.18, 0.98), (1.62, 0.22, 0.08), trim_mat, bevel_width=0.02, parent=car_root)
    # Side mirrors
    for side in (-1, 1):
        add_box(f"CarMirror_{side}", (side * 1.03, 0.62, 0.98), (0.24, 0.16, 0.10), paint_mat, bevel_width=0.03, parent=car_root)

    # Headlights & Taillights
    for side in (-1, 1):
        add_box(f"Headlight_{side}", (side * 0.64, 2.26, 0.68), (0.38, 0.08, 0.16), headlight_mat, parent=car_root)
        add_box(f"Taillight_{side}", (side * 0.62, -2.26, 0.72), (0.44, 0.08, 0.14), taillight_mat, parent=car_root)

        # Subtle headlight spot beams illuminating the evening asphalt
        bpy.ops.object.light_add(type="SPOT", location=(side * 0.64, 2.35, 0.66))
        spot = bpy.context.active_object
        spot.name = f"HeadlightBeam_{side}"
        spot.data.energy = 650.0
        spot.data.color = (1.0, 0.94, 0.80)
        spot.data.spot_size = math.radians(48)
        spot.data.spot_blend = 0.55
        # Point forward (+Y) and slightly downward
        spot.rotation_euler = (math.radians(82), 0.0, 0.0)
        spot.parent = car_root

    # Wheels
    wheels = []
    wheel_radius = 0.34
    wheel_positions = [
        (-0.92, 1.38, wheel_radius),
        (0.92, 1.38, wheel_radius),
        (-0.92, -1.38, wheel_radius),
        (0.92, -1.38, wheel_radius),
    ]
    for i, pos in enumerate(wheel_positions):
        bpy.ops.mesh.primitive_cylinder_add(
            vertices=24,
            radius=wheel_radius,
            depth=0.26,
            location=pos,
            rotation=(0.0, math.radians(90), 0.0),
        )
        wheel = bpy.context.active_object
        wheel.name = f"Wheel_{i}"
        bpy.ops.object.shade_smooth()
        wheel.data.materials.append(tire_mat)
        wheel.parent = car_root

        bpy.ops.mesh.primitive_cylinder_add(
            vertices=16,
            radius=wheel_radius * 0.62,
            depth=0.28,
            location=pos,
            rotation=(0.0, math.radians(90), 0.0),
        )
        rim = bpy.context.active_object
        rim.name = f"Rim_{i}"
        bpy.ops.object.shade_smooth()
        rim.data.materials.append(rim_mat)
        rim.parent = wheel
        rim.matrix_parent_inverse = wheel.matrix_world.inverted()
        wheels.append(wheel)

    return car_root, wheels, wheel_radius


def setup_evening_lighting(sun_elevation_deg: float = 30.0) -> None:
    scene = bpy.context.scene

    # World: warm golden-hour evening sky ambient
    world = bpy.data.worlds.new("EveningWorld")
    scene.world = world
    world.use_nodes = True
    nodes = world.node_tree.nodes
    links = world.node_tree.links
    nodes.clear()

    bg = nodes.new("ShaderNodeBackground")
    bg.inputs["Color"].default_value = (0.36, 0.28, 0.34, 1.0)  # Subtle dusk purple-amber sky fill
    bg.inputs["Strength"].default_value = 0.75
    out = nodes.new("ShaderNodeOutputWorld")
    links.new(bg.outputs["Background"], out.inputs["Surface"])

    # Sun light at exact elevation (default 30 deg above horizon)
    # In Blender, a Sun with rotation_euler.x = 0 shines straight down (-Z).
    # Pitching by (90 - elevation) tilts the rays to `elevation` degrees above horizon.
    tilt_from_zenith = math.radians(90.0 - sun_elevation_deg)
    sun_azimuth = math.radians(58.0)  # Angled across road for dramatic diagonal shadows

    bpy.ops.object.light_add(type="SUN", location=(0.0, 0.0, 20.0))
    sun = bpy.context.active_object
    sun.name = "EveningSun_30deg"
    sun.rotation_euler = (tilt_from_zenith, 0.0, sun_azimuth)
    sun.data.energy = 4.8
    sun.data.color = (1.0, 0.70, 0.42)  # Warm golden-hour evening sunlight
    sun.data.angle = math.radians(1.6)  # Soft realistic shadow edges


def setup_camera_and_animation(
    car_root,
    wheels,
    wheel_radius: float,
    fps: int,
    duration: float,
) -> None:
    scene = bpy.context.scene
    total_frames = int(round(fps * duration))
    scene.render.fps = fps
    scene.frame_start = 1
    scene.frame_end = total_frames

    start_y = -20.0
    end_y = 26.0  # 46 meters in 5s ≈ 33 km/h smooth cinematic cruise

    # Animate car forward along +Y
    car_root.location.y = start_y
    car_root.keyframe_insert(data_path="location", index=1, frame=1)
    car_root.location.y = end_y
    car_root.keyframe_insert(data_path="location", index=1, frame=total_frames)

    # Set linear interpolation for steady highway speed
    if car_root.animation_data and car_root.animation_data.action:
        for fc in car_root.animation_data.action.fcurves:
            for kp in fc.keyframe_points:
                kp.interpolation = "LINEAR"

    # Spin wheels proportionally
    distance = end_y - start_y
    total_spin = distance / wheel_radius
    for wheel in wheels:
        wheel.rotation_euler[0] = 0.0
        wheel.keyframe_insert(data_path="rotation_euler", index=0, frame=1)
        wheel.rotation_euler[0] = -total_spin
        wheel.keyframe_insert(data_path="rotation_euler", index=0, frame=total_frames)
        if wheel.animation_data and wheel.animation_data.action:
            for fc in wheel.animation_data.action.fcurves:
                for kp in fc.keyframe_points:
                    kp.interpolation = "LINEAR"

    # Top-down drone camera smoothly tracking the car with gentle lateral drift
    bpy.ops.object.camera_add(location=(3.2, start_y - 3.5, 22.0))
    cam = bpy.context.active_object
    cam.name = "DroneTopCamera"
    cam.data.lens = 35.0
    cam.data.clip_end = 500.0
    scene.camera = cam

    # Target empty hovering slightly ahead of the car
    cam_target = bpy.data.objects.new("CameraTarget", None)
    bpy.context.collection.objects.link(cam_target)
    cam_target.location = (0.0, 2.0, 0.7)
    cam_target.parent = car_root

    track = cam.constraints.new(type="TRACK_TO")
    track.target = cam_target
    track.track_axis = "TRACK_NEGATIVE_Z"
    track.up_axis = "UP_Y"

    # Drone flight path (high top-shot, subtle smooth side sweep)
    cam.location = Vector((3.2, start_y - 3.5, 23.0))
    cam.keyframe_insert(data_path="location", frame=1)
    cam.location = Vector((-1.8, end_y - 2.0, 20.5))
    cam.keyframe_insert(data_path="location", frame=total_frames)

    if cam.animation_data and cam.animation_data.action:
        for fc in cam.animation_data.action.fcurves:
            for kp in fc.keyframe_points:
                kp.interpolation = "BEZIER"


def configure_render(width: int, height: int, samples: int, output_dir: str) -> None:
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.render.use_persistent_data = True  # Reuse BVH & textures across frames
    scene.cycles.samples = samples
    scene.cycles.use_adaptive_sampling = True
    scene.cycles.adaptive_threshold = 0.05
    scene.cycles.use_denoising = True
    scene.cycles.max_bounces = 4
    scene.cycles.diffuse_bounces = 2
    scene.cycles.glossy_bounces = 2
    scene.cycles.transmission_bounces = 2
    scene.cycles.transparent_max_bounces = 2
    scene.cycles.volume_bounces = 0
    scene.cycles.sample_clamp_indirect = 8.0

    # Try GPU (CUDA first on Colab for rock-solid compatibility, then OptiX), otherwise CPU
    prefs = bpy.context.preferences.addons.get("cycles")
    gpu_enabled = False
    if prefs:
        cprefs = prefs.preferences
        for compute_type in ("CUDA", "OPTIX"):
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

    # Use OpenImageDenoise instead of OptiX denoiser (Colab T4 lacks OptiX denoiser runtime)
    if scene.cycles.use_denoising:
        try:
            scene.cycles.denoiser = "OPENIMAGEDENOISE"
            scene.cycles.denoising_input_passes = "RGB_ALBEDO_NORMAL"
            print("[Cycles] Using OpenImageDenoise denoiser")
        except Exception:
            scene.cycles.use_denoising = False
            print("[Cycles] Denoiser unavailable, continuing without denoising")

    if not gpu_enabled:
        scene.cycles.device = "CPU"
        print("[Cycles] WARNING: Falling back to CPU rendering (much slower!).")

    # Filmic / AgX look for rich evening highlights
    for vt in ("AgX", "Filmic"):
        try:
            scene.view_settings.view_transform = vt
            break
        except Exception:
            continue
    scene.view_settings.exposure = 0.15

    scene.render.resolution_x = width
    scene.render.resolution_y = height
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"

    abs_output = os.path.abspath(output_dir)
    os.makedirs(abs_output, exist_ok=True)
    scene.render.filepath = os.path.join(abs_output, "frame_")


def main() -> None:
    args = parse_args()
    clear_scene()
    build_environment()
    car_root, wheels, wheel_radius = build_car(lane_x=2.1)
    setup_evening_lighting(sun_elevation_deg=args.sun_elevation)
    setup_camera_and_animation(car_root, wheels, wheel_radius, fps=args.fps, duration=args.duration)
    configure_render(args.width, args.height, args.samples, args.output)

    if args.save_blend:
        os.makedirs(os.path.dirname(os.path.abspath(args.save_blend)), exist_ok=True)
        bpy.ops.wm.save_as_mainfile(filepath=os.path.abspath(args.save_blend))
        print(f"[Blender] Saved scene file: {args.save_blend}")

    if args.preview_frame > 0:
        bpy.context.scene.frame_set(args.preview_frame)
        preview_path = os.path.join(os.path.abspath(args.output), f"preview_{args.preview_frame:04d}.png")
        bpy.context.scene.render.filepath = preview_path
        bpy.ops.render.render(write_still=True)
        print(f"[Blender] Rendered preview frame to {preview_path}")
    else:
        bpy.ops.render.render(animation=True)
        print(f"[Blender] Finished rendering animation to {os.path.abspath(args.output)}")


if __name__ == "__main__":
    main()

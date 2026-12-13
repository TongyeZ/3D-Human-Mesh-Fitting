"""Render a sequence of OBJ meshes to an MP4 using Blender.

Run through the companion ``frames-to-video`` shell command so Blender opens
this file in background mode and passes CLI arguments after ``--``.
"""

import argparse
import math
import os
import re
import sys
from collections import defaultdict
from pathlib import Path

import bpy
from mathutils import Vector


def parse_args():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    parser = argparse.ArgumentParser(description="Render per-frame OBJ meshes to MP4 with Blender.")
    parser.add_argument("--input", required=True, help="Folder containing OBJ meshes, usually a MEGA meshes/ folder.")
    parser.add_argument("--output", required=True, help="Destination .mp4 file.")
    parser.add_argument("--render-dir", default=os.environ.get("FRAMES_TO_VIDEO_RENDER_DIR"),
                        help="Temporary PNG directory (normally set by the wrapper).")
    parser.add_argument("--pattern", default="*.obj", help="OBJ filename pattern (default: *.obj).")
    parser.add_argument("--fps", type=float, default=30.0, help="Output frame rate (default: 30).")
    parser.add_argument("--width", type=int, default=1280, help="Output width (default: 1280).")
    parser.add_argument("--height", type=int, default=720, help="Output height (default: 720).")
    parser.add_argument("--engine", choices=("auto", "BLENDER_EEVEE_NEXT", "BLENDER_EEVEE", "CYCLES"),
                        default="auto", help="Render engine (default: auto-detect Blender Eevee).")
    parser.add_argument("--samples", type=int, default=16, help="Cycles samples (default: 16).")
    parser.add_argument("--color", default="0.08,0.55,0.82",
                        help="Mesh RGB color, comma-separated values from 0 to 1.")
    args = parser.parse_args(argv)
    if args.fps <= 0 or args.width <= 0 or args.height <= 0:
        parser.error("fps, width, and height must be positive")
    try:
        rgb = tuple(float(value) for value in args.color.split(","))
    except ValueError:
        parser.error("--color must contain three comma-separated numbers")
    if len(rgb) != 3 or any(value < 0 or value > 1 for value in rgb):
        parser.error("--color must contain three values from 0 to 1")
    args.rgb = rgb
    args.input = Path(args.input).expanduser().resolve()
    args.output = Path(args.output).expanduser().resolve()
    if not args.render_dir:
        parser.error("--render-dir is required when running without the frames-to-video wrapper")
    args.render_dir = Path(args.render_dir).expanduser().resolve()
    if args.output.suffix.lower() != ".mp4":
        parser.error("--output must end in .mp4")
    return args


def collect_frames(folder, pattern):
    files = sorted(folder.glob(pattern))
    if not files:
        raise FileNotFoundError("No OBJ files matching {!r} in {}".format(pattern, folder))
    groups = defaultdict(list)
    for path in files:
        # MEGA exports frame_00000000_person_00.obj. Keep all people from a
        # source frame together; generic names become one mesh per frame.
        match = re.match(r"^(frame_\d+)_person_\d+", path.stem)
        key = match.group(1) if match else path.stem
        groups[key].append(path)

    def sort_key(item):
        key = item[0]
        match = re.search(r"(\d+)", key)
        return (int(match.group(1)) if match else 0, key)

    return [sorted(paths) for _, paths in sorted(groups.items(), key=sort_key)]


def read_bounds(files_by_frame):
    minimum = [float("inf")] * 3
    maximum = [float("-inf")] * 3
    vertex_count = 0
    for paths in files_by_frame:
        for path in paths:
            with path.open("r", encoding="utf-8", errors="replace") as source:
                for line in source:
                    if not line.startswith("v "):
                        continue
                    fields = line.split()
                    if len(fields) < 4:
                        continue
                    try:
                        point = [float(fields[i]) for i in (1, 2, 3)]
                    except ValueError:
                        continue
                    for axis in range(3):
                        minimum[axis] = min(minimum[axis], point[axis])
                        maximum[axis] = max(maximum[axis], point[axis])
                    vertex_count += 1
    if not vertex_count:
        raise ValueError("The input OBJ files contain no readable vertex records")
    source_center = Vector(tuple((minimum[i] + maximum[i]) / 2 for i in range(3)))
    source_extent = Vector(tuple(maximum[i] - minimum[i] for i in range(3)))
    # Blender's OBJ importer maps Y-up OBJ coordinates into Blender's Z-up
    # world by rotating +90 degrees around X: (x, y, z) -> (x, -z, y).
    center = Vector((source_center.x, -source_center.z, source_center.y))
    extent = Vector((source_extent.x, source_extent.z, source_extent.y))
    return center, extent


def aim_at(obj, target):
    obj.rotation_euler = (Vector(target) - obj.location).to_track_quat("-Z", "Y").to_euler()


def remove_imported_objects(objects):
    meshes = [obj.data for obj in objects if obj.type == "MESH"]
    for obj in objects:
        bpy.data.objects.remove(obj, do_unlink=True)
    for mesh in meshes:
        if mesh.users == 0:
            bpy.data.meshes.remove(mesh)


def import_obj(path):
    before = set(bpy.data.objects)
    if hasattr(bpy.ops.wm, "obj_import"):
        bpy.ops.wm.obj_import(filepath=str(path))
    elif hasattr(bpy.ops, "import_scene") and hasattr(bpy.ops.import_scene, "obj"):
        bpy.ops.import_scene.obj(filepath=str(path))
    else:
        raise RuntimeError("This Blender build has no OBJ import operator")
    return [obj for obj in bpy.data.objects if obj not in before]


def make_material(rgb):
    material = bpy.data.materials.new("MEGA mesh blue")
    material.diffuse_color = (*rgb, 1.0)
    material.use_nodes = True
    shader = material.node_tree.nodes.get("Principled BSDF")
    if shader:
        shader.inputs["Base Color"].default_value = (*rgb, 1.0)
        shader.inputs["Roughness"].default_value = 0.48
        if "Metallic" in shader.inputs:
            shader.inputs["Metallic"].default_value = 0.05
    return material


def add_area_light(name, location, target, energy, size):
    data = bpy.data.lights.new(name, type="AREA")
    data.energy = energy
    data.shape = "DISK"
    data.size = size
    obj = bpy.data.objects.new(name, data)
    bpy.context.scene.collection.objects.link(obj)
    obj.location = location
    aim_at(obj, target)
    return obj


def configure_scene(args, center, extent):
    scene = bpy.context.scene
    # Remove the default cube, camera, and lights so rerunning the script in a
    # saved startup file cannot leave extra objects in the render.
    for obj in list(bpy.data.objects):
        bpy.data.objects.remove(obj, do_unlink=True)

    available_engines = set(scene.render.bl_rna.properties["engine"].enum_items.keys())
    if args.engine == "auto":
        engine = next((candidate for candidate in ("BLENDER_EEVEE_NEXT", "BLENDER_EEVEE", "CYCLES")
                       if candidate in available_engines), None)
    else:
        engine = args.engine if args.engine in available_engines else None
    if engine is None:
        raise RuntimeError("No supported render engine found. Blender provides: {}".format(
            ", ".join(sorted(available_engines))))
    print("Using Blender render engine: {}".format(engine))
    scene.render.engine = engine
    scene.render.resolution_x = args.width
    scene.render.resolution_y = args.height
    scene.render.resolution_percentage = 100
    scene.render.fps = round(args.fps)
    scene.render.fps_base = scene.render.fps / args.fps
    # Blender 5.x may omit direct FFmpeg output from the Render Image format
    # enum. Render PNGs here; the companion encoder then creates the MP4.
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGB"
    scene.render.image_settings.color_depth = "8"
    scene.render.image_settings.compression = 10
    scene.render.film_transparent = False
    scene.render.image_settings.color_mode = "RGB"
    scene.view_settings.view_transform = "Standard"
    scene.view_settings.exposure = 0
    scene.view_settings.gamma = 1

    world = scene.world or bpy.data.worlds.new("Mesh video background")
    scene.world = world
    world.use_nodes = True
    background = world.node_tree.nodes.get("Background")
    if background:
        background.inputs["Color"].default_value = (0.018, 0.025, 0.04, 1)
        background.inputs["Strength"].default_value = 0.8

    # OBJ import maps the MEGA camera axis onto Blender world -Y, and the
    # source vertical axis onto world +Z. Look along -Y with Z up.
    camera_data = bpy.data.cameras.new("Mesh sequence camera")
    camera = bpy.data.objects.new("Mesh sequence camera", camera_data)
    scene.collection.objects.link(camera)
    distance = 3.0 * max(extent.x, extent.y, extent.z, 0.1)
    camera.location = center + Vector((0, distance, 0))
    aim_at(camera, center)
    camera_data.type = "ORTHO"
    aspect = args.width / args.height
    span_x = max(extent.x, 0.1)
    span_y = max(extent.z, 0.1)
    camera_data.ortho_scale = 1.18 * max(span_x, span_y * aspect)
    camera_data.lens = 50
    camera_data.clip_start = 0.01
    camera_data.clip_end = 1000
    scene.camera = camera

    span = max(extent.x, extent.z, 0.1)
    light_distance = max(extent.y, span) * 2.5
    target = center
    add_area_light("Key light", center + Vector((-span, light_distance, span * 1.5)), target, 900, span * 2)
    add_area_light("Fill light", center + Vector((span * 1.3, light_distance * 0.7, span * 0.3)), target, 450, span * 2)
    if scene.render.engine == "CYCLES":
        scene.cycles.samples = max(1, args.samples)
        scene.cycles.device = "CPU"
    scene.frame_start = 1
    return scene


def main():
    args = parse_args()
    if not args.input.is_dir():
        raise NotADirectoryError(args.input)
    frames = collect_frames(args.input, args.pattern)
    center, extent = read_bounds(frames)
    scene = configure_scene(args, center, extent)
    material = make_material(args.rgb)
    scene.frame_end = len(frames)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.render_dir.mkdir(parents=True, exist_ok=True)
    scene.render.filepath = str(args.render_dir / "frame_")

    current_objects = []

    def load_meshes_for_frame(scene, depsgraph=None):
        nonlocal current_objects
        remove_imported_objects(current_objects)
        current_objects = []
        frame_index = scene.frame_current - scene.frame_start
        if frame_index < 0 or frame_index >= len(frames):
            return
        for path in frames[frame_index]:
            imported = import_obj(path)
            for obj in imported:
                if obj.type == "MESH":
                    obj.data.materials.clear()
                    obj.data.materials.append(material)
                    current_objects.append(obj)

    scene.frame_set(scene.frame_start)
    bpy.app.handlers.frame_change_pre.append(load_meshes_for_frame)
    try:
        # Force first frame to load before Blender starts its animation render.
        load_meshes_for_frame(scene)
        bpy.ops.render.render(animation=True)
    finally:
        if load_meshes_for_frame in bpy.app.handlers.frame_change_pre:
            bpy.app.handlers.frame_change_pre.remove(load_meshes_for_frame)
        remove_imported_objects(current_objects)

    print("Rendered {} mesh frames to {}".format(len(frames), args.render_dir))


if __name__ == "__main__":
    main()

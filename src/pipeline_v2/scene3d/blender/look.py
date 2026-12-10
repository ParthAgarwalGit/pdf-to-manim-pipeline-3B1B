"""Studio look for 3D object shots (runs inside Blender's Python).

The look matches the 2D Manim scenes: the frame is rendered with a transparent
film and composited onto black, the subject sits on a soft floor that fades to
nothing, and colours come from the same palette the 2D scenes use.
"""

from __future__ import annotations

import math

import bpy

# Manim palette (hex) so 3D parts and 2D overlays agree.
PALETTE = {
    "blue": "#58C4DD",
    "teal": "#5CD0B3",
    "green": "#83C167",
    "yellow": "#FFFF00",
    "gold": "#F0AC5F",
    "red": "#FC6255",
    "maroon": "#C55F73",
    "purple": "#9A72AC",
    "pink": "#D147BD",
    "orange": "#FF862F",
    "grey": "#888888",
    "white": "#FFFFFF",
}

MATERIAL_PRESETS = {
    # name: (base hex, metallic, roughness, coat)
    "shell": ("#C9CED6", 0.0, 0.32, 0.3),
    "graphite": ("#3B414A", 0.0, 0.40, 0.15),
    "carbon": ("#2C323B", 0.15, 0.28, 0.45),
    "metal": ("#A7AFB8", 1.0, 0.24, 0.0),
    "dark_metal": ("#4A5058", 1.0, 0.32, 0.0),
    "prop": ("#30363E", 0.0, 0.34, 0.3),
    "battery": ("#E8B84A", 0.0, 0.40, 0.1),
    "battery_wrap": ("#2A2F36", 0.0, 0.55, 0.0),
    "pcb": ("#2F8F5B", 0.0, 0.45, 0.2),
    "chip": ("#15171A", 0.0, 0.35, 0.3),
    "esc": ("#D9634F", 0.0, 0.45, 0.1),
    "gps": ("#9A72AC", 0.0, 0.38, 0.2),
    "rubber": ("#262A30", 0.0, 0.7, 0.0),
}


def srgb_to_linear(channel: float) -> float:
    if channel <= 0.04045:
        return channel / 12.92
    return ((channel + 0.055) / 1.055) ** 2.4


def hex_rgba(value: str, alpha: float = 1.0) -> tuple[float, float, float, float]:
    value = value.lstrip("#")
    r, g, b = (int(value[i:i + 2], 16) / 255.0 for i in (0, 2, 4))
    return (srgb_to_linear(r), srgb_to_linear(g), srgb_to_linear(b), alpha)


def set_engine(scene: bpy.types.Scene) -> str:
    for engine in ("BLENDER_EEVEE_NEXT", "BLENDER_EEVEE"):
        try:
            scene.render.engine = engine
            return engine
        except TypeError:
            continue
    raise RuntimeError("EEVEE is not available in this Blender build")


def configure_render(scene: bpy.types.Scene, *, width: int, height: int, fps: int,
                     samples: int, motion_blur: bool) -> None:
    set_engine(scene)
    render = scene.render
    render.resolution_x = width
    render.resolution_y = height
    render.resolution_percentage = 100
    render.fps = fps
    render.fps_base = 1.0
    render.film_transparent = True
    render.use_motion_blur = motion_blur
    if hasattr(render, "motion_blur_shutter"):
        render.motion_blur_shutter = 0.45
    render.image_settings.file_format = "PNG"
    render.image_settings.color_mode = "RGBA"
    render.image_settings.color_depth = "8"
    render.image_settings.compression = 15
    eevee = scene.eevee
    eevee.taa_render_samples = samples
    for attr, value in (
        ("use_shadows", True),
        ("use_raytracing", True),
        ("shadow_ray_count", 1),
        ("shadow_step_count", 6),
        ("use_gtao", True),
        ("gtao_distance", 0.6),
        ("use_soft_shadows", True),
        ("fast_gi_method", "GLOBAL_ILLUMINATION"),
    ):
        if hasattr(eevee, attr):
            try:
                setattr(eevee, attr, value)
            except (TypeError, AttributeError):
                pass
    if hasattr(eevee, "ray_tracing_options"):
        try:
            eevee.ray_tracing_options.resolution_scale = "2"
            eevee.ray_tracing_options.use_denoise = True
        except (TypeError, AttributeError):
            pass
    view = scene.view_settings
    view.view_transform = "AgX"
    for look in ("AgX - Medium High Contrast", "Medium High Contrast", "None"):
        try:
            view.look = look
            break
        except TypeError:
            continue
    view.exposure = 0.0
    view.gamma = 1.0


def configure_world(scene: bpy.types.Scene, strength: float = 0.35) -> None:
    """Soft grey ambient light; the film is transparent so it never shows."""
    world = scene.world or bpy.data.worlds.new("Studio")
    scene.world = world
    world.use_nodes = True
    nodes = world.node_tree.nodes
    background = nodes.get("Background") or nodes.new("ShaderNodeBackground")
    background.inputs["Color"].default_value = hex_rgba("#8A93A3")
    background.inputs["Strength"].default_value = strength


def area_light(name: str, location, rotation_deg, *, power: float, size: float,
               color: str = "#FFFFFF") -> bpy.types.Object:
    data = bpy.data.lights.new(name, type="AREA")
    data.energy = power
    data.shape = "DISK"
    data.size = size
    data.color = hex_rgba(color)[:3]
    if hasattr(data, "use_shadow"):
        data.use_shadow = True
    obj = bpy.data.objects.new(name, data)
    obj.location = location
    obj.rotation_euler = tuple(math.radians(a) for a in rotation_deg)
    bpy.context.scene.collection.objects.link(obj)
    return obj


def studio_lights(scale: float = 1.0) -> list[bpy.types.Object]:
    """Key, fill and rim area lights aimed at the origin."""
    lights = [
        area_light("Key", (3.2 * scale, -3.0 * scale, 4.2 * scale), (42, 0, 47),
                   power=700 * scale * scale, size=3.2 * scale, color="#FFF4E6"),
        area_light("Fill", (-4.0 * scale, -2.0 * scale, 2.2 * scale), (65, 0, -63),
                   power=260 * scale * scale, size=4.0 * scale, color="#DDE8FF"),
        area_light("Rim", (-1.0 * scale, 4.2 * scale, 3.2 * scale), (-55, 0, 190),
                   power=1100 * scale * scale, size=2.4 * scale, color="#CFE6FF"),
    ]
    return lights


def floor(radius: float = 6.0, z: float = 0.0) -> bpy.types.Object:
    """A dark floor that catches soft shadows and fades to transparent."""
    import bmesh

    mesh = bpy.data.meshes.new("Floor")
    bm = bmesh.new()
    bmesh.ops.create_circle(bm, cap_ends=True, radius=radius, segments=96)
    bm.to_mesh(mesh)
    bm.free()
    obj = bpy.data.objects.new("Floor", mesh)
    obj.location = (0.0, 0.0, z)
    bpy.context.scene.collection.objects.link(obj)

    mat = bpy.data.materials.new("FloorFade")
    mat.use_nodes = True
    if hasattr(mat, "surface_render_method"):
        mat.surface_render_method = "DITHERED"
    nodes, links = mat.node_tree.nodes, mat.node_tree.links
    bsdf = nodes["Principled BSDF"]
    bsdf.inputs["Base Color"].default_value = hex_rgba("#0E1014")
    bsdf.inputs["Roughness"].default_value = 0.9
    if "Specular IOR Level" in bsdf.inputs:
        bsdf.inputs["Specular IOR Level"].default_value = 0.15
    coord = nodes.new("ShaderNodeTexCoord")
    mapping = nodes.new("ShaderNodeMapping")
    mapping.inputs["Scale"].default_value = (1.0 / radius, 1.0 / radius, 1.0)
    gradient = nodes.new("ShaderNodeTexGradient")
    gradient.gradient_type = "SPHERICAL"
    ramp = nodes.new("ShaderNodeValToRGB")
    ramp.color_ramp.interpolation = "EASE"
    ramp.color_ramp.elements[0].position = 0.08
    ramp.color_ramp.elements[0].color = (0, 0, 0, 1)
    ramp.color_ramp.elements[1].position = 0.78
    ramp.color_ramp.elements[1].color = (1, 1, 1, 1)
    links.new(coord.outputs["Object"], mapping.inputs["Vector"])
    links.new(mapping.outputs["Vector"], gradient.inputs["Vector"])
    links.new(gradient.outputs["Fac"], ramp.inputs["Fac"])
    links.new(ramp.outputs["Color"], bsdf.inputs["Alpha"])
    obj.data.materials.append(mat)
    return obj


def material(name: str, preset: str | None = None, *, color: str | None = None,
             metallic: float | None = None, roughness: float | None = None,
             alpha: float = 1.0, emission: str | None = None,
             emission_strength: float = 0.0, blended: bool = False) -> bpy.types.Material:
    base, metal, rough, coat = MATERIAL_PRESETS.get(preset or "", ("#CCCCCC", 0.0, 0.5, 0.0))
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    bsdf = mat.node_tree.nodes["Principled BSDF"]
    bsdf.inputs["Base Color"].default_value = hex_rgba(color or base)
    bsdf.inputs["Metallic"].default_value = metal if metallic is None else metallic
    bsdf.inputs["Roughness"].default_value = rough if roughness is None else roughness
    if "Coat Weight" in bsdf.inputs:
        bsdf.inputs["Coat Weight"].default_value = coat
        bsdf.inputs["Coat Roughness"].default_value = 0.15
    bsdf.inputs["Alpha"].default_value = alpha
    glow = emission or color or base
    emission_socket = "Emission Color" if "Emission Color" in bsdf.inputs else "Emission"
    bsdf.inputs[emission_socket].default_value = hex_rgba(glow)
    bsdf.inputs["Emission Strength"].default_value = emission_strength
    if blended or alpha < 1.0:
        if hasattr(mat, "surface_render_method"):
            mat.surface_render_method = "BLENDED"
        else:
            mat.blend_method = "BLEND"
        if hasattr(mat, "use_transparency_overlap"):
            mat.use_transparency_overlap = True
    return mat


def principled(mat: bpy.types.Material):
    return mat.node_tree.nodes["Principled BSDF"]

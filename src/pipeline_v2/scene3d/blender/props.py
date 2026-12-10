"""Procedural props built from the catalogue (runs inside Blender's Python).

Every part is an empty named ``P:<part>`` under the ``Body`` empty, with its
geometry as children and an ``A:<part>`` anchor empty for callouts. Hinged
parts sit under a ``J:<joint>`` empty at the hinge; rotors spin under
``R:<i>``. Each geometry object reads its own ``color`` property in its
material: red drives a highlight glow and alpha drives a fade, so the timeline
can light up, fade or x-ray any part by keyframing object colour.
"""

from __future__ import annotations

import math

import bmesh
import bpy

import catalog
import look

PART_OBJECTS: dict[str, list[bpy.types.Object]] = {}
_MATERIALS: dict[str, bpy.types.Material] = {}
HIGHLIGHT = "#FFD84A"
GHOST = "#9FD3FF"
ACCENT_CW = "#58C4DD"
ACCENT_CCW = "#F0AC5F"


# ── geometry helpers ────────────────────────────────────────────────────

def _link(obj: bpy.types.Object, parent: bpy.types.Object | None) -> bpy.types.Object:
    bpy.context.scene.collection.objects.link(obj)
    if parent is not None:
        obj.parent = parent
    obj.color = (0.0, 1.0, 1.0, 1.0)
    return obj


def empty(name: str, parent=None, location=(0, 0, 0), size: float = 0.1) -> bpy.types.Object:
    obj = bpy.data.objects.new(name, None)
    obj.empty_display_size = size
    obj.location = location
    return _link(obj, parent)


def _mesh_object(name: str, bm: bmesh.types.BMesh, material, parent, location, rotation,
                 bevel: float, smooth: bool = True) -> bpy.types.Object:
    mesh = bpy.data.meshes.new(name)
    bm.to_mesh(mesh)
    bm.free()
    if smooth:
        mesh.polygons.foreach_set("use_smooth", [True] * len(mesh.polygons))
    obj = bpy.data.objects.new(name, mesh)
    obj.location = location
    obj.rotation_euler = rotation
    if bevel > 0:
        mod = obj.modifiers.new("Bevel", "BEVEL")
        mod.width = bevel
        mod.segments = 3
        mod.limit_method = "ANGLE"
        mod.angle_limit = math.radians(40)
        if hasattr(mod, "harden_normals"):
            mod.harden_normals = True
    obj.data.materials.append(material)
    return _link(obj, parent)


def box(name, size, material, parent=None, location=(0, 0, 0), rotation=(0, 0, 0), bevel=0.012):
    bm = bmesh.new()
    bmesh.ops.create_cube(bm, size=1.0)
    bmesh.ops.scale(bm, vec=size, verts=bm.verts)
    bevel = min(bevel, min(size) * 0.45)
    return _mesh_object(name, bm, material, parent, location, rotation, bevel)


def cylinder(name, radius, depth, material, parent=None, location=(0, 0, 0), rotation=(0, 0, 0),
             segments=48, bevel=0.006, radius_top=None):
    bm = bmesh.new()
    bmesh.ops.create_cone(bm, cap_ends=True, cap_tris=False, segments=segments,
                          radius1=radius, radius2=radius if radius_top is None else radius_top,
                          depth=depth)
    bevel = min(bevel, depth * 0.4, radius * 0.4)
    return _mesh_object(name, bm, material, parent, location, rotation, bevel)


def ellipsoid(name, radii, material, parent=None, location=(0, 0, 0), rotation=(0, 0, 0)):
    bm = bmesh.new()
    bmesh.ops.create_uvsphere(bm, u_segments=64, v_segments=32, radius=1.0)
    bmesh.ops.scale(bm, vec=radii, verts=bm.verts)
    return _mesh_object(name, bm, material, parent, location, rotation, 0.0)


def rod(name, start, end, radius, material, parent=None, segments=16):
    """A cylinder from ``start`` to ``end``."""
    from mathutils import Vector

    a, b = Vector(start), Vector(end)
    direction = b - a
    obj = cylinder(name, radius, direction.length, material, parent, location=(a + b) / 2,
                   segments=segments, bevel=0.0)
    obj.rotation_mode = "QUATERNION"
    obj.rotation_quaternion = Vector((0, 0, 1)).rotation_difference(direction)
    return obj


def tube(name, points, radius, material, parent=None):
    curve = bpy.data.curves.new(name, type="CURVE")
    curve.dimensions = "3D"
    curve.bevel_depth = radius
    curve.bevel_resolution = 6
    curve.resolution_u = 12
    spline = curve.splines.new("POLY")
    spline.points.add(len(points) - 1)
    for point, co in zip(spline.points, points):
        point.co = (*co, 1.0)
    curve.use_fill_caps = True
    obj = bpy.data.objects.new(name, curve)
    obj.data.materials.append(material)
    return _link(obj, parent)


def loft(name, sections, material, parent=None, location=(0, 0, 0), sharp_first=False):
    """Skin closed loops (same point count) and cap both ends.

    With ``sharp_first`` the edge running through each loop's first point is
    marked sharp (an airfoil's trailing edge).
    """
    bm = bmesh.new()
    rings = [[bm.verts.new(p) for p in loop] for loop in sections]
    n = len(rings[0])
    sides = []
    for a, b in zip(rings, rings[1:]):
        for i in range(n):
            j = (i + 1) % n
            sides.append(bm.faces.new((a[i], a[j], b[j], b[i])))
    caps = [bm.faces.new(list(reversed(rings[0]))), bm.faces.new(rings[-1])]
    bm.normal_update()
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces[:])
    for face in sides:
        face.smooth = True
    for face in caps:
        face.smooth = False
    if sharp_first:
        for a, b in zip(rings, rings[1:]):
            edge = bm.edges.get((a[0], b[0]))
            if edge is not None:
                edge.smooth = False
    mesh = bpy.data.meshes.new(name)
    bm.to_mesh(mesh)
    bm.free()
    obj = bpy.data.objects.new(name, mesh)
    obj.location = location
    obj.data.materials.append(material)
    return _link(obj, parent)


def airfoil(chord: float, thickness: float, camber: float = 0.0, n: int = 22) -> list[tuple]:
    """NACA-style loop as (u, v): u aft from the leading edge, v up; starts at the TE."""
    xs = [(1 - math.cos(math.pi * k / (n - 1))) / 2 for k in range(n)]

    def thick(x):
        return 5 * thickness * (0.2969 * math.sqrt(x) - 0.1260 * x - 0.3516 * x * x
                                + 0.2843 * x ** 3 - 0.1036 * x ** 4)

    def mean(x, p=0.4):
        if camber == 0:
            return 0.0
        if x < p:
            return camber / p ** 2 * (2 * p * x - x * x)
        return camber / (1 - p) ** 2 * ((1 - 2 * p) + 2 * p * x - x * x)

    upper = [(x * chord, (mean(x) + thick(x)) * chord) for x in reversed(xs)]
    lower = [(x * chord, (mean(x) - thick(x)) * chord) for x in xs[1:-1]]
    return upper + lower


def flap(chord: float, thickness: float, n: int = 8) -> list[tuple]:
    """Control-surface loop as (u, v) about its hinge: rounded nose, sharp TE."""
    h = thickness / 2
    loop = [(chord, 0.0)]
    loop += [(chord - (chord) * k / n, h * k / n) for k in range(1, n)]
    loop += [(-h * math.sin(a), h * math.cos(a))
             for a in (math.pi * k / n for k in range(0, n + 1))]
    loop += [(chord * k / n, -h * (n - k) / n) for k in range(1, n)]
    return loop


# ── materials ───────────────────────────────────────────────────────────

def _wire_object_color(material: bpy.types.Material, glow: float, ghost: bool,
                       blended: bool) -> None:
    """Object colour R -> gold highlight glow, object alpha -> fade.

    Emission strength becomes ``base + R * glow`` so emissive materials keep
    their own glow. A ghost material keeps a pale fresnel rim as it fades,
    so an x-rayed shell still reads as a glass outline.
    """
    nodes, links = material.node_tree.nodes, material.node_tree.links
    bsdf = look.principled(material)
    socket = "Emission Color" if "Emission Color" in bsdf.inputs else "Emission"
    own = tuple(bsdf.inputs[socket].default_value)
    base = bsdf.inputs["Emission Strength"].default_value
    alpha_in = bsdf.inputs["Alpha"]
    alpha_link = alpha_in.links[0].from_socket if alpha_in.is_linked else None

    def math_node(op, a, b, c=None):
        node = nodes.new("ShaderNodeMath")
        node.operation = op
        for index, value in enumerate((a, b, c)):
            if value is None:
                continue
            if isinstance(value, (int, float)):
                node.inputs[index].default_value = value
            else:
                links.new(value, node.inputs[index])
        return node.outputs["Value"]

    info = nodes.new("ShaderNodeObjectInfo")
    split = nodes.new("ShaderNodeSeparateColor")
    links.new(info.outputs["Color"], split.inputs["Color"])
    red, obj_alpha = split.outputs["Red"], info.outputs["Alpha"]

    strength = math_node("MULTIPLY_ADD", red, glow, base)
    tint = nodes.new("ShaderNodeMix")
    tint.data_type = "RGBA"
    links.new(red, tint.inputs[0])
    tint.inputs[6].default_value = own
    tint.inputs[7].default_value = look.hex_rgba(HIGHLIGHT)
    color = tint.outputs[2]
    alpha = math_node("MULTIPLY", alpha_link if alpha_link else alpha_in.default_value, obj_alpha)

    if ghost:
        weight = nodes.new("ShaderNodeLayerWeight")
        weight.inputs["Blend"].default_value = 0.3
        fresnel = math_node("POWER", weight.outputs["Facing"], 1.6)
        faded = math_node("SUBTRACT", 1.0, obj_alpha)
        rim = math_node("MULTIPLY", fresnel, faded)
        alpha = math_node("MULTIPLY_ADD", rim, 0.7, alpha)
        alpha = math_node("MINIMUM", alpha, 1.0)
        strength = math_node("MULTIPLY_ADD", rim, 1.4, strength)
        ghost_mix = nodes.new("ShaderNodeMix")
        ghost_mix.data_type = "RGBA"
        links.new(faded, ghost_mix.inputs[0])
        links.new(color, ghost_mix.inputs[6])
        ghost_mix.inputs[7].default_value = look.hex_rgba(GHOST)
        color = ghost_mix.outputs[2]

    links.new(strength, bsdf.inputs["Emission Strength"])
    links.new(color, bsdf.inputs[socket])
    links.new(alpha, alpha_in)
    if hasattr(material, "surface_render_method"):
        material.surface_render_method = "BLENDED" if (blended or ghost) else "DITHERED"
        if blended or ghost:
            material.use_backface_culling = True
            if hasattr(material, "use_transparency_overlap"):
                material.use_transparency_overlap = False


def mat(key: str, preset: str | None = None, *, glow: float = 1.6, ghost: bool = False,
        blended: bool = False, **kwargs) -> bpy.types.Material:
    if key not in _MATERIALS:
        material = look.material(key, preset, **kwargs)
        _wire_object_color(material, glow, ghost, blended)
        _MATERIALS[key] = material
    return _MATERIALS[key]


def disc_mat(key: str, color: str, radius: float) -> bpy.types.Material:
    """Translucent rotor disc, clearer at the hub and brighter toward the tips."""
    if key in _MATERIALS:
        return _MATERIALS[key]
    material = look.material(key, color=color, roughness=0.3, emission=color,
                             emission_strength=0.35)
    nodes, links = material.node_tree.nodes, material.node_tree.links
    coord = nodes.new("ShaderNodeTexCoord")
    length = nodes.new("ShaderNodeVectorMath")
    length.operation = "LENGTH"
    links.new(coord.outputs["Object"], length.inputs[0])
    ramp = nodes.new("ShaderNodeMapRange")
    ramp.inputs["From Min"].default_value = 0.12 * radius
    ramp.inputs["From Max"].default_value = radius
    ramp.inputs["To Min"].default_value = 0.05
    ramp.inputs["To Max"].default_value = 0.42
    links.new(length.outputs["Value"], ramp.inputs["Value"])
    links.new(ramp.outputs["Result"], look.principled(material).inputs["Alpha"])
    _wire_object_color(material, 0.6, False, True)
    _MATERIALS[key] = material
    return material


# ── arrows ──────────────────────────────────────────────────────────────

def arrow(name: str, direction, length: float, radius: float, color: str, parent,
          origin=(0, 0, 0), emission: float = 0.6):
    """A fixed-length arrow from ``origin`` along ``direction`` (unit vector)."""
    from mathutils import Vector

    material = mat(f"arrow_{color}", color=color, roughness=0.35, emission=color,
                   emission_strength=emission, glow=1.0)
    holder = empty(name, parent, origin, size=0.05)
    holder.rotation_mode = "QUATERNION"
    holder.rotation_quaternion = Vector((0, 0, 1)).rotation_difference(Vector(direction))
    head = radius * 4.2
    cylinder(f"{name}.shaft", radius, length - head, material, holder,
             location=(0, 0, (length - head) / 2), segments=24, bevel=0.0)
    cylinder(f"{name}.head", radius * 2.6, head, material, holder,
             location=(0, 0, length - head / 2), segments=32, bevel=0.0, radius_top=0.0)
    return holder


def thrust_arrow(name: str, color: str, parent, origin=(0, 0, 0)):
    """Unit-length arrow along local +z whose holder z-scale sets its length."""
    material = mat(f"thrust_{color}", color=color, roughness=0.3, emission=color,
                   emission_strength=1.2, glow=1.0)
    holder = empty(name, parent, origin, size=0.05)
    cylinder(f"{name}.shaft", 0.022, 0.80, material, holder, location=(0, 0, 0.40),
             segments=24, bevel=0.0)
    cylinder(f"{name}.head", 0.058, 0.20, material, holder, location=(0, 0, 0.90),
             segments=32, bevel=0.0, radius_top=0.0)
    holder.scale = (1.0, 1.0, 0.0)
    return holder


# ── shared pieces ───────────────────────────────────────────────────────

class Builder:
    def __init__(self, prop: str, body: bpy.types.Object):
        self.prop = prop
        self.body = body
        self.parts = catalog.prop_parts(prop)
        self.handles: dict = {"rotors": {}, "discs": {}, "thrust": {}, "joints": {}}
        PART_OBJECTS.clear()

    def part(self, name: str, parent=None) -> bpy.types.Object:
        holder = empty(f"P:{name}", parent or self.body, (0, 0, 0), size=0.05)
        empty(f"A:{name}", holder, self.parts[name]["anchor"], size=0.03)
        PART_OBJECTS.setdefault(name, [])
        return holder

    def joint(self, name: str) -> bpy.types.Object:
        info = catalog.prop_joints(self.prop)[name]
        holder = self.part(info["part"])
        hinge = empty(f"J:{name}", holder, info["origin"], size=0.05)
        hinge.rotation_mode = "AXIS_ANGLE"
        hinge.rotation_axis_angle = (0.0, *info["axis"])
        # keep the anchor on the moving surface
        anchor = bpy.data.objects[f"A:{info['part']}"]
        ox, oy, oz = info["origin"]
        ax, ay, az = anchor.location
        anchor.parent = hinge
        anchor.location = (ax - ox, ay - oy, az - oz)
        self.handles["joints"][name] = hinge
        return hinge

    def add(self, name: str, obj: bpy.types.Object) -> bpy.types.Object:
        PART_OBJECTS[name].append(obj)
        return obj

    def rotor(self, index: int, part: str, *, metal, blade, accent_hex: str) -> None:
        info = catalog.prop_rotors(self.prop)[index]
        r = info["radius"]
        holder = bpy.data.objects[f"P:{part}"]
        orient = empty(f"O:{index}", holder, info["pos"], size=0.05)
        if info["axis"] == "x":
            orient.rotation_euler = (0.0, math.radians(90), 0.0)
        spin = empty(f"R:{index}", orient, (0, 0, 0), size=0.05)
        spin.rotation_euler = (0.0, 0.0, catalog.REST_ANGLE * index)
        accent = mat(f"accent_{accent_hex}", color=accent_hex, roughness=0.35,
                     emission=accent_hex)
        self.add(part, cylinder(f"rotor{index}.hub", 0.071 * r, 0.03, metal, spin,
                                segments=24, bevel=0.004))
        pitch = math.radians(11 if info["sign"] > 0 else -11)
        for side in (-1, 1):
            self.add(part, ellipsoid(f"rotor{index}.blade{side}", (0.5 * r, 0.081 * r, 0.0155 * r),
                                     blade, spin, (side * 0.488 * r, 0, 0.002),
                                     (side * pitch, 0, 0)))
            self.add(part, ellipsoid(f"rotor{index}.tip{side}", (0.071 * r, 0.083 * r, 0.0167 * r),
                                     accent, spin, (side * 0.917 * r, 0, 0.002),
                                     (side * pitch, 0, 0)))
        disc = cylinder(f"disc{index}", 1.02 * r, 0.002,
                        disc_mat(f"disc_{accent_hex}", accent_hex, 1.02 * r), orient,
                        segments=64, bevel=0.0)
        disc.color = (0.0, 1.0, 1.0, 0.0)
        self.handles["rotors"][index] = spin
        self.handles["discs"][index] = disc
        self.handles["thrust"][index] = thrust_arrow(f"T:{index}", "#FFE066", orient,
                                                     (0, 0, 0.03))


# ── quadcopter ──────────────────────────────────────────────────────────

def build_quadcopter(body: bpy.types.Object) -> dict:
    b = Builder("quadcopter", body)
    shell = mat("shell", "shell", ghost=True)
    graphite = mat("graphite", "graphite")
    carbon = mat("carbon", "carbon")
    metal = mat("metal", "metal")
    dark_metal = mat("dark_metal", "dark_metal")
    blade = mat("prop", "prop")
    rubber = mat("rubber", "rubber")

    p = b.part("frame")
    b.add("frame", box("frame.lower", (0.66, 0.44, 0.045), graphite, p, (0, 0, 0)))
    b.add("frame", box("frame.upper", (0.50, 0.34, 0.028), graphite, p, (0, 0, 0.145)))
    for sx in (-1, 1):
        for sy in (-1, 1):
            b.add("frame", cylinder(f"frame.post{sx}{sy}", 0.016, 0.12, dark_metal, p,
                                    (sx * 0.2, sy * 0.13, 0.083), segments=16, bevel=0.0))

    p = b.part("canopy")
    b.add("canopy", box("canopy.shell", (0.60, 0.40, 0.15), shell, p, (0.0, 0, 0.215),
                        bevel=0.065))
    b.add("canopy", box("canopy.top", (0.34, 0.24, 0.05), shell, p, (-0.03, 0, 0.29),
                        bevel=0.022))
    lens = mat("lens", color="#0B0D10", roughness=0.08, metallic=0.0)
    b.add("canopy", box("canopy.nose", (0.07, 0.20, 0.08), graphite, p, (0.31, 0, 0.205),
                        bevel=0.03))
    b.add("canopy", cylinder("canopy.lens", 0.03, 0.02, lens, p, (0.35, 0, 0.205),
                             rotation=(0, math.radians(90), 0), segments=32, bevel=0.004))

    p = b.part("gps")
    gps = mat("gps", "gps")
    b.add("gps", cylinder("gps.mast", 0.011, 0.17, dark_metal, p, (-0.05, 0, 0.405),
                          segments=16, bevel=0.0))
    b.add("gps", cylinder("gps.puck", 0.075, 0.028, gps, p, (-0.05, 0, 0.50), bevel=0.008))
    b.add("gps", cylinder("gps.top", 0.06, 0.006, graphite, p, (-0.05, 0, 0.517), bevel=0.0))

    # flight controller on the top plate, under the canopy
    p = b.part("flight_controller")
    pcb, chip = mat("pcb", "pcb"), mat("chip", "chip")
    b.add("flight_controller", box("fc.board", (0.17, 0.17, 0.012), pcb, p, (0, 0, 0.166),
                                   bevel=0.003))
    b.add("flight_controller", box("fc.chip", (0.055, 0.055, 0.01), chip, p,
                                   (0.02, 0.01, 0.177), bevel=0.002))
    b.add("flight_controller", box("fc.imu", (0.03, 0.03, 0.008), metal, p,
                                   (-0.045, -0.04, 0.176), bevel=0.002))

    p = b.part("battery")
    battery, wrap = mat("battery", "battery"), mat("battery_wrap", "battery_wrap")
    b.add("battery", box("battery.cell", (0.44, 0.21, 0.11), battery, p, (0, 0, -0.085),
                         bevel=0.02))
    for x in (0.08, -0.08):
        b.add("battery", box(f"battery.strap{x}", (0.05, 0.23, 0.125), wrap, p, (x, 0, -0.085),
                             bevel=0.008))

    p = b.part("landing_gear")
    for side in (-1, 1):
        y_top, y_bot = 0.15 * side, 0.27 * side
        for sx in (-1, 1):
            b.add("landing_gear", tube(f"gear.leg{side}{sx}", [
                (sx * 0.15, y_top, -0.02), (sx * 0.19, y_bot, -0.32)], 0.012, rubber, p))
        b.add("landing_gear", tube(f"gear.skid{side}", [
            (-0.36, y_bot, -0.27), (-0.30, y_bot, -0.32), (0.30, y_bot, -0.32),
            (0.36, y_bot, -0.27)], 0.014, rubber, p))

    esc = mat("esc", "esc")
    for index, rotor in catalog.prop_rotors("quadcopter").items():
        mx, my, _z = rotor["pos"]
        angle = math.atan2(my, mx)
        ux, uy = math.cos(angle), math.sin(angle)
        accent_hex = ACCENT_CW if rotor["spin"] == "CW" else ACCENT_CCW
        accent = mat(f"accent_{accent_hex}", color=accent_hex, roughness=0.35,
                     emission=accent_hex)

        p = b.part(f"arm_{index}")
        b.add(f"arm_{index}", box(f"arm{index}", (catalog.ARM, 0.072, 0.045), carbon, p,
                                  (mx * 0.5, my * 0.5, 0.0), (0, 0, angle), bevel=0.012))
        if index in (1, 4):  # navigation lights mark the nose: red left, green right
            nav = "#FC6255" if index == 4 else "#83C167"
            nav_mat = mat(f"nav_{nav}", color=nav, roughness=0.3, emission=nav,
                          emission_strength=4.0, glow=0.0)
            b.add(f"arm_{index}", ellipsoid(f"nav{index}", (0.02, 0.02, 0.014), nav_mat, p,
                                            (mx * 0.86, my * 0.86, -0.03)))

        p = b.part(f"esc_{index}")
        b.add(f"esc_{index}", box(f"esc{index}", (0.13, 0.055, 0.014), esc, p,
                                  (ux * 0.27, uy * 0.27, 0.031), (0, 0, angle), bevel=0.003))

        p = b.part(f"motor_{index}")
        for piece, radius, depth, z, material, bevel in (
                ("mount", 0.075, 0.02, 0.03, dark_metal, 0.004),
                ("stator", 0.082, 0.045, 0.062, dark_metal, 0.006),
                ("ring", 0.088, 0.014, 0.09, accent, 0.003),
                ("bell", 0.086, 0.05, 0.122, metal, 0.008)):
            b.add(f"motor_{index}", cylinder(f"motor{index}.{piece}", radius, depth, material, p,
                                             (mx, my, z), bevel=bevel))

        b.part(f"prop_{index}")
        b.rotor(index, f"prop_{index}", metal=metal, blade=blade, accent_hex=accent_hex)
    return b.handles


# ── fixed wing ──────────────────────────────────────────────────────────

def _fuselage_sections(nose: float, tail: float, width: float, height: float,
                       tail_radius: float, rings: int = 40, around: int = 36) -> list:
    sections = []
    for k in range(rings):
        u = 0.004 + 0.996 * k / (rings - 1)
        if u <= 0.3:
            s = u / 0.3
            f = math.sqrt(max(0.0, 1 - (1 - s) ** 2))
        else:
            s = (u - 0.3) / 0.7
            f = 1 - (1 - tail_radius / height) * (3 * s * s - 2 * s ** 3)
        x = nose + (tail - nose) * u
        loop = []
        for j in range(around):
            a = 2 * math.pi * j / around
            c, sn = math.cos(a), math.sin(a)
            e = 2.0 / 2.6  # superellipse exponent 2.6: slightly boxy
            loop.append((x, width * f * math.copysign(abs(c) ** e, c),
                         height * f * math.copysign(abs(sn) ** e, sn)))
        sections.append(loop)
    return sections


def _wing_sections(y0: float, y1: float, x_le: float, chord: float, z: float,
                   thickness: float = 0.12, camber: float = 0.025) -> list:
    loop = airfoil(chord, thickness, camber)
    return [[(x_le - u, y, z + v) for u, v in loop] for y in (y0, y1)]


def _surface_sections(y0: float, y1: float, chord: float, thickness: float) -> list:
    """A control surface in its hinge's frame: extends aft (-x) from the hinge."""
    loop = flap(chord, thickness)
    return [[(-u, y, v) for u, v in loop] for y in (y0, y1)]


def build_fixed_wing(body: bpy.types.Object) -> dict:
    b = Builder("fixed_wing", body)
    shell = mat("shell", "shell", ghost=True)
    wing_mat = mat("wing", "shell", color="#E4E7EB")
    surface = mat("control", color=ACCENT_CW, roughness=0.38, emission=ACCENT_CW)
    metal, dark_metal = mat("metal", "metal"), mat("dark_metal", "dark_metal")
    graphite, blade = mat("graphite", "graphite"), mat("prop", "prop")
    servo = mat("servo", color="#2F6FB0", roughness=0.4)

    # fuselage pod and tail boom (the x-ray shell)
    p = b.part("fuselage")
    b.add("fuselage", loft("fuselage.pod", _fuselage_sections(0.70, -0.50, 0.105, 0.125, 0.03),
                           shell, p))
    b.add("fuselage", rod("fuselage.boom", (-0.42, 0, 0.0), (-1.10, 0, 0.0), 0.03, shell, p,
                          segments=32))
    b.add("fuselage", ellipsoid("fuselage.boom_end", (0.02, 0.03, 0.03), shell, p,
                                (-1.10, 0, 0)))

    # wing: inner panel at full chord, outer panel ahead of the aileron
    for side, sign in (("right", -1), ("left", 1)):
        name = f"wing_{side}"
        p = b.part(name)
        y_root, y_mid, y_tip = 0.09 * sign, 0.55 * sign, 1.10 * sign
        inner = _wing_sections(y_root, y_mid, catalog.WING_LE, catalog.WING_LE - catalog.WING_TE,
                               catalog.WING_Z)
        outer = _wing_sections(y_mid, y_tip, catalog.WING_LE,
                               catalog.WING_LE - catalog.AILERON_HINGE - 0.007, catalog.WING_Z)
        b.add(name, loft(f"{name}.inner", inner if sign > 0 else inner[::-1], wing_mat, p,
                         sharp_first=True))
        b.add(name, loft(f"{name}.outer", outer if sign > 0 else outer[::-1], wing_mat, p,
                         sharp_first=True))
        nav = "#FC6255" if sign > 0 else "#83C167"
        nav_mat = mat(f"nav_{nav}", color=nav, roughness=0.3, emission=nav,
                      emission_strength=4.0, glow=0.0)
        b.add(name, ellipsoid(f"{name}.nav", (0.03, 0.012, 0.01), nav_mat, p,
                              (0.0, y_tip + 0.008 * sign, catalog.WING_Z + 0.002)))

        hinge = b.joint(f"aileron_{side}")
        sections = _surface_sections(0.57 * sign, 1.08 * sign, 0.07, 0.008)
        b.add(f"aileron_{side}", loft(f"aileron_{side}", sections if sign > 0 else sections[::-1],
                                      surface, hinge, sharp_first=True))

        sp = b.part(f"servo_{side}")
        sy = 0.62 * sign
        b.add(f"servo_{side}", box(f"servo_{side}.body", (0.045, 0.024, 0.022), servo, sp,
                                   (-0.06, sy, catalog.WING_Z - 0.008), bevel=0.003))
        b.add(f"servo_{side}", rod(f"servo_{side}.rod", (-0.07, sy + 0.01 * sign,
                                                          catalog.WING_Z - 0.016),
                                   (-0.15, sy + 0.01 * sign, catalog.WING_Z - 0.012), 0.0025,
                                   metal, sp))

    # tailplane and elevator (split around the rudder)
    p = b.part("h_stab")
    chord = catalog.TAIL_LE - catalog.ELEVATOR_HINGE - 0.006
    for sign in (-1, 1):
        sections = _wing_sections(0.015 * sign, 0.36 * sign, catalog.TAIL_LE, chord, 0.022,
                                  thickness=0.09, camber=0.0)
        b.add("h_stab", loft(f"h_stab{sign}", sections if sign > 0 else sections[::-1],
                             wing_mat, p, sharp_first=True))
    hinge = b.joint("elevator")
    for sign in (-1, 1):
        sections = _surface_sections(0.022 * sign, 0.34 * sign, 0.06, 0.007)
        b.add("elevator", loft(f"elevator{sign}", sections if sign > 0 else sections[::-1],
                               surface, hinge, sharp_first=True))

    # fin and rudder: sections stacked in z, profile in the x-y plane
    p = b.part("v_stab")
    fin = []
    for z, x_le in ((0.02, -0.925), (0.30, -0.985)):
        c = x_le - catalog.RUDDER_HINGE - 0.006
        fin.append([(x_le - u, v, z) for u, v in airfoil(c, 0.09, 0.0)])
    b.add("v_stab", loft("v_stab", fin, wing_mat, p, sharp_first=True))
    hinge = b.joint("rudder")
    rudder = [[(-u, v, z) for u, v in flap(0.06, 0.007)] for z in (0.036, 0.29)]
    b.add("rudder", loft("rudder", rudder, surface, hinge, sharp_first=True))

    # nose motor, spinner and propeller
    p = b.part("motor")
    b.add("motor", rod("motor.can", (0.692, 0, 0), (0.765, 0, 0), 0.05, dark_metal, p,
                       segments=48))
    b.add("motor", rod("motor.ring", (0.73, 0, 0), (0.742, 0, 0), 0.052,
                       mat(f"accent_{ACCENT_CW}", color=ACCENT_CW, roughness=0.35,
                           emission=ACCENT_CW), p, segments=48))
    p = b.part("prop")
    spinner = cylinder("prop.spinner", 0.034, 0.075, metal, p, (0.81, 0, 0),
                       rotation=(0, math.radians(90), 0), segments=48, bevel=0.0, radius_top=0.004)
    b.add("prop", spinner)
    b.rotor(1, "prop", metal=metal, blade=blade, accent_hex=ACCENT_CW)

    # electronics inside the pod
    p = b.part("battery")
    b.add("battery", box("battery.cell", (0.20, 0.085, 0.065), mat("battery", "battery"), p,
                         (0.32, 0, -0.005), bevel=0.012))
    b.add("battery", box("battery.strap", (0.03, 0.09, 0.07), mat("battery_wrap", "battery_wrap"),
                         p, (0.32, 0, -0.005), bevel=0.006))
    p = b.part("esc")
    b.add("esc", box("esc.board", (0.07, 0.042, 0.012), mat("esc", "esc"), p,
                     (0.53, 0, -0.018), bevel=0.003))
    p = b.part("flight_controller")
    b.add("flight_controller", box("fc.board", (0.09, 0.09, 0.008), mat("pcb", "pcb"), p,
                                   (0.0, 0, 0.004), bevel=0.002))
    b.add("flight_controller", box("fc.chip", (0.032, 0.032, 0.006), mat("chip", "chip"), p,
                                   (0.0, 0, 0.011), bevel=0.0015))
    p = b.part("gps")
    b.add("gps", cylinder("gps.mast", 0.008, 0.075, dark_metal, p, (-0.30, 0, 0.08),
                          segments=16, bevel=0.0))
    b.add("gps", cylinder("gps.puck", 0.045, 0.02, mat("gps", "gps"), p, (-0.30, 0, 0.121),
                          bevel=0.006))
    p = b.part("servo_tail")
    for sy in (-0.026, 0.026):
        b.add("servo_tail", box(f"servo_tail{sy}", (0.04, 0.022, 0.034), servo, p,
                                (-0.22, sy, 0.0), bevel=0.003))
    p = b.part("pushrods")
    b.add("pushrods", rod("pushrod.elevator", (-0.24, 0.012, -0.004), (-1.07, 0.012, 0.012),
                          0.003, metal, p))
    b.add("pushrods", rod("pushrod.rudder", (-0.24, -0.012, 0.006), (-1.08, -0.012, 0.03),
                          0.003, metal, p))
    return b.handles


BUILDERS = {"quadcopter": build_quadcopter, "fixed_wing": build_fixed_wing}


def body_axes(body, length: float = 0.95) -> bpy.types.Object:
    """Body frame in the slides' FRD convention: x forward, y right, z down."""
    holder = empty("Axes:body", body, (0, 0, 0), size=0.05)
    arrow("axis.bx", (1, 0, 0), length, 0.016, look.PALETTE["red"], holder)
    arrow("axis.by", (0, -1, 0), length, 0.016, look.PALETTE["green"], holder)
    arrow("axis.bz", (0, 0, -1), length * 0.8, 0.016, look.PALETTE["blue"], holder)
    holder.scale = (0.0, 0.0, 0.0)
    return holder


def world_axes(origin=(-2.0, -0.2, 0.8), length: float = 0.7) -> bpy.types.Object:
    """Inertial NED frame beside the craft: north, east, down (to the floor)."""
    holder = empty("Axes:world", None, origin, size=0.05)
    material = mat("world_origin", color="#DDDDDD", roughness=0.4)
    cylinder("axis.w0", 0.03, 0.03, material, holder, segments=24, bevel=0.0)
    arrow("axis.wn", (1, 0, 0), length, 0.014, look.PALETTE["red"], holder, emission=0.3)
    arrow("axis.we", (0, -1, 0), length, 0.014, look.PALETTE["green"], holder, emission=0.3)
    arrow("axis.wd", (0, 0, -1), length * 0.9, 0.014, look.PALETTE["blue"], holder, emission=0.3)
    holder.scale = (0.0, 0.0, 0.0)
    return holder

"""Shared Manim engine contract for schema validation and prompt authoring.

This module keeps our storyboard schema, LLM prompts, and code generator
aligned around the same engine-aware vocabulary.

The structure is inspired by the 3Blue1Brown `manimlib` codebase:
- `Scene.construct()` is the unit of execution
- visuals are concrete `Mobject` families
- changes happen through animation primitives plus `self.wait(...)`

Our runtime still targets Manim Community, so these hints describe the engine
shape without importing `manimlib` at runtime.
"""

from __future__ import annotations

from typing import Optional


CANONICAL_OBJECT_TYPES = (
    "equation",
    "text",
    "axes",
    "graph",
    "geometric_shape",
    "pi_creature",
)

CANONICAL_COORDINATE_SYSTEM_KINDS = (
    "axes",
    "number_plane",
    "complex_plane",
    "number_line",
    "three_d_axes",
)

PREFERRED_HELPER_PATTERNS = (
    "create_coordinate_system(kind=...) for reusable axes, planes, and number lines",
    "attach_axis_labels(system, x_label=..., y_label=...) for deterministic axis labelling",
    "plot_function_on_system(system, fn, color=...) when graphing on a reusable coordinate frame",
)

CANONICAL_CONTINUITY_ACTIONS = (
    "create",
    "reuse",
    "transform",
    "remove",
    "highlight",
)

CANONICAL_CHARACTER_ROLES = (
    "teacher",
    "student_left",
    "student_center",
    "student_right",
    "narrator_proxy",
)

CANONICAL_CAMERA_ACTIONS = (
    "static",
    "focus",
    "zoom_to_region",
    "pan_to_object",
    "follow_object",
    "restore",
)

OBJECT_TYPE_ALIASES = {
    "mathtex": "equation",
    "tex": "equation",
    "formula": "equation",
    "equations": "equation",
    "label": "text",
    "labels": "text",
    "caption": "text",
    "subtitle": "text",
    "speech_bubble": "text",
    "number_plane": "axes",
    "coordinate_plane": "axes",
    "plane": "axes",
    "coordinate_axes": "axes",
    "plot": "graph",
    "curve": "graph",
    "vector": "geometric_shape",
    "line": "geometric_shape",
    "arrow": "geometric_shape",
    "circle": "geometric_shape",
    "polygon": "geometric_shape",
    "triangle": "geometric_shape",
    "rectangle": "geometric_shape",
    "square": "geometric_shape",
    "arc": "geometric_shape",
    "brace": "geometric_shape",
    "pi_character": "pi_creature",
    "pi_characters": "pi_creature",
    "character": "pi_creature",
}

CANONICAL_RENDER_HINTS = (
    "MathTex",
    "Tex",
    "Text",
    "DecimalNumber",
    "Integer",
    "Axes",
    "ThreeDAxes",
    "NumberPlane",
    "ComplexPlane",
    "NumberLine",
    "Line",
    "DashedLine",
    "Arrow",
    "Vector",
    "DoubleArrow",
    "Polygon",
    "Circle",
    "Ellipse",
    "Arc",
    "Rectangle",
    "RoundedRectangle",
    "Square",
    "Triangle",
    "Dot",
    "Brace",
    "ParametricCurve",
    "Graph",
    "DiGraph",
    "VGroup",
    "Group",
    "PiCreatureTeacher",
    "PiCreatureStudents",
    "SpeechBubble",
)

RENDER_HINT_ALIASES = {
    "mathtex": "MathTex",
    "tex": "Tex",
    "text": "Text",
    "decimalnumber": "DecimalNumber",
    "decimal_number": "DecimalNumber",
    "integer": "Integer",
    "axes": "Axes",
    "threedaxes": "ThreeDAxes",
    "three_d_axes": "ThreeDAxes",
    "numberplane": "NumberPlane",
    "number_plane": "NumberPlane",
    "complexplane": "ComplexPlane",
    "complex_plane": "ComplexPlane",
    "numberline": "NumberLine",
    "number_line": "NumberLine",
    "line": "Line",
    "dashedline": "DashedLine",
    "dashed_line": "DashedLine",
    "arrow": "Arrow",
    "vector": "Vector",
    "doublearrow": "DoubleArrow",
    "double_arrow": "DoubleArrow",
    "polygon": "Polygon",
    "triangle": "Polygon",
    "circle": "Circle",
    "ellipse": "Ellipse",
    "arc": "Arc",
    "rectangle": "Rectangle",
    "roundedrectangle": "RoundedRectangle",
    "rounded_rectangle": "RoundedRectangle",
    "square": "Square",
    "dot": "Dot",
    "brace": "Brace",
    "parametriccurve": "ParametricCurve",
    "parametric_curve": "ParametricCurve",
    "graph": "Graph",
    "digraph": "DiGraph",
    "di_graph": "DiGraph",
    "vgroup": "VGroup",
    "group": "Group",
    "pi_creature_teacher": "PiCreatureTeacher",
    "picreatureteacher": "PiCreatureTeacher",
    "pi_creature_students": "PiCreatureStudents",
    "picreaturestudents": "PiCreatureStudents",
    "speech_bubble": "SpeechBubble",
    "speechbubble": "SpeechBubble",
}

CANONICAL_TRANSFORMATION_TYPES = (
    "fade_in",
    "fade_out",
    "morph",
    "highlight",
    "move",
    "scale",
)

CANONICAL_ANIMATION_HINTS = (
    "Create",
    "Write",
    "ShowCreation",
    "DrawBorderThenFill",
    "GrowFromCenter",
    "GrowArrow",
    "FadeIn",
    "Transform",
    "ReplacementTransform",
    "TransformFromCopy",
    "MoveToTarget",
    "Indicate",
    "Flash",
    "Circumscribe",
    "FocusOn",
    "Wiggle",
    "MoveAlongPath",
    "Rotate",
    "ApplyWave",
    "FadeOut",
    "FadeTransform",
    "FadeTransformPieces",
)


def normalize_object_type(value: str) -> str:
    """Normalize an LLM-provided object type to the canonical schema value."""
    normalized = value.strip().lower().replace("-", "_").replace(" ", "_")
    return OBJECT_TYPE_ALIASES.get(normalized, normalized)


def normalize_render_hint(value: Optional[str]) -> Optional[str]:
    """Normalize a render hint to a canonical Manim primitive/helper name."""
    if value is None:
        return None
    normalized = value.strip().replace("-", "_").replace(" ", "_")
    if not normalized:
        return None
    lookup_key = normalized.lower()
    return RENDER_HINT_ALIASES.get(lookup_key, normalized)


def build_visual_intent_contract_prompt() -> str:
    """Prompt block shared by visual-planning agents."""
    render_hints = ", ".join(CANONICAL_RENDER_HINTS)
    continuity_actions = ", ".join(CANONICAL_CONTINUITY_ACTIONS)
    character_roles = ", ".join(CANONICAL_CHARACTER_ROLES)
    coordinate_kinds = ", ".join(CANONICAL_COORDINATE_SYSTEM_KINDS)
    camera_actions = ", ".join(CANONICAL_CAMERA_ACTIONS)
    animation_hints = ", ".join(CANONICAL_ANIMATION_HINTS)
    return """
ENGINE CONTRACT (inspired by 3Blue1Brown's manimlib):
- Think in Scene -> Mobject -> Animation terms, not generic media assets.
- A scene is a timed sequence inside construct() built from concrete visual primitives.
- Prefer explicit visual primitives over vague labels like "diagram" or "graphic".

CANONICAL OBJECT TYPES:
- equation        -> MathTex / Tex style mathematical expressions
- text            -> Text / short explanatory labels
- axes            -> Axes or NumberPlane
- graph           -> a plotted curve or function anchored to axes
- geometric_shape -> Line, Arrow, Circle, Arc, Polygon, Rectangle, Triangle
- pi_creature     -> use repo helpers for the 3Blue1Brown-style teacher/students beat

OPTIONAL render_hint VALUES:
- {render_hints}

SEMANTIC CONTINUITY ENUMS:
- continuity_action: {continuity_actions}
- character_role: {character_roles}
- coordinate_system_kind: {coordinate_kinds}
- camera_action: {camera_actions}

PREFERRED HELPERS:
- {preferred_helper_1}
- {preferred_helper_2}
- {preferred_helper_3}

RULES:
- Do not invent new object types.
- Do not output pi_character; use pi_creature instead.
- Use render_hint only when it materially clarifies the intended Manim primitive.
- For abstract narration beats, use pi_creature with a render_hint rather than inventing a fake object family.
- Every object should use a stable object_id and object_role when continuity matters.
- Prefer reusing a named coordinate system or notation key instead of redrawing it from scratch.

CANONICAL TRANSFORMATION TYPES:
- fade_in
- fade_out
- morph
- highlight
- move
- scale

If you want to reference a concrete Manim animation class, put it in
`animation_hint`, but `type` must still be one of the canonical values above.
Allowed animation_hint values include: {animation_hints}
""".format(
        render_hints=render_hints,
        continuity_actions=continuity_actions,
        character_roles=character_roles,
        coordinate_kinds=coordinate_kinds,
        camera_actions=camera_actions,
        preferred_helper_1=PREFERRED_HELPER_PATTERNS[0],
        preferred_helper_2=PREFERRED_HELPER_PATTERNS[1],
        preferred_helper_3=PREFERRED_HELPER_PATTERNS[2],
        animation_hints=animation_hints,
    )


def build_animation_codegen_contract_prompt() -> str:
    """Prompt block shared by code-generation agents."""
    render_hints = ", ".join(CANONICAL_RENDER_HINTS)
    animation_hints = ", ".join(CANONICAL_ANIMATION_HINTS)
    preferred_helper_1 = PREFERRED_HELPER_PATTERNS[0]
    preferred_helper_2 = PREFERRED_HELPER_PATTERNS[1]
    preferred_helper_3 = PREFERRED_HELPER_PATTERNS[2]
    return """
ENGINE MODEL (inspired by 3Blue1Brown's manimlib Scene/Mobject/Animation design):
- All logic lives inside Scene.construct().
- Create explicit Mobjects first, then animate them with self.play(...).
- Use self.wait(...) to hold the frame while narration continues.
- Manage object lifecycle deliberately: create -> animate -> transform -> fade out / remove.

PREFERRED MOBJECT FAMILIES:
- equation        -> MathTex (or Tex when plain TeX text is clearer)
- text            -> Text
- axes            -> Axes or NumberPlane
- graph           -> plot attached to Axes/NumberPlane
- geometric_shape -> Line, Arrow, Polygon, Circle, Arc, Rectangle, Triangle
- pi_creature     -> create_pi_teacher(), create_pi_students(), create_speech_bubble()

PREFERRED HELPERS:
- {preferred_helper_1}
- {preferred_helper_2}
- {preferred_helper_3}

PREFERRED ANIMATION FAMILIES:
- fade_in         -> FadeIn / Write / Create
- fade_out        -> FadeOut / Uncreate
- morph           -> Transform / ReplacementTransform
- highlight       -> Indicate / Circumscribe / Flash
- move            -> .animate.shift(...), .animate.move_to(...), Rotate when motion is the goal
- scale           -> .animate.scale(...)

COMMUNITY-MANIM TARGET:
- Generate code for `from manim import *`, not `manimlib` imports.
- Use the repo helpers already imported for Pi creatures and layout tracking.
- If visual intent includes `render_hint`, treat it as the preferred primitive unless the scene content makes it invalid.
- Allowed render_hint values: {render_hints}
- Allowed animation_hint values: {animation_hints}
""".format(
        render_hints=render_hints,
        animation_hints=animation_hints,
        preferred_helper_1=preferred_helper_1,
        preferred_helper_2=preferred_helper_2,
        preferred_helper_3=preferred_helper_3,
    )

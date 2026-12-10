"""Shot description for 3D object scenes.

The planner fills a ``ShotSpec``; it never writes Blender code. Every event is
a time window in seconds on the scene's narration clock. State applies inside
the window with short eased ramps at both ends, except the camera, which keeps
its last pose until the next camera event, and a held yaw heading.
"""

from __future__ import annotations

from typing import Annotated, Literal, Optional, Union

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from .blender import catalog

PropName = Literal["quadcopter", "fixed_wing"]


class _Window(BaseModel):
    # A misnamed field must fail (the shot writer retries with the error), not
    # fall back to a default that contradicts the caption.
    model_config = ConfigDict(extra="forbid")

    start: float = Field(ge=0.0)
    end: float = Field(gt=0.0)

    @model_validator(mode="after")
    def _ordered(self):
        if self.end <= self.start:
            raise ValueError(f"event ends at {self.end} before it starts at {self.start}")
        return self


class CameraEvent(_Window):
    action: Literal["camera"] = "camera"
    view: Literal["hero", "front", "side", "top", "rear_quarter", "low", "high"] = "hero"
    focus: Optional[str] = None
    zoom: float = Field(default=1.0, ge=0.5, le=3.0)
    orbit_degrees: float = Field(default=0.0, ge=-180.0, le=180.0)


class CalloutEvent(_Window):
    action: Literal["callout"] = "callout"
    parts: list[str] = Field(min_length=1, max_length=6)
    labels: dict[str, str] = Field(default_factory=dict)


class HighlightEvent(_Window):
    action: Literal["highlight"] = "highlight"
    parts: list[str] = Field(min_length=1)


class ExplodeEvent(_Window):
    action: Literal["explode"] = "explode"
    amount: float = Field(default=1.0, ge=0.0, le=1.0)


class XrayEvent(_Window):
    action: Literal["xray"] = "xray"
    parts: list[str] = Field(default_factory=list)  # empty: the prop's default shell
    opacity: float = Field(default=0.12, ge=0.0, le=1.0)


class ManeuverEvent(_Window):
    action: Literal["maneuver"] = "maneuver"
    kind: str = "hover"
    magnitude: float = Field(default=0.6, ge=0.0, le=1.0)
    direction: Literal["positive", "negative"] = "positive"
    thrust_arrows: bool = True


class JointEvent(_Window):
    action: Literal["joint"] = "joint"
    joint: str
    angle: float = Field(ge=-45.0, le=45.0)  # degrees; + is trailing edge up / right


class AttitudeEvent(_Window):
    action: Literal["attitude"] = "attitude"
    roll: float = Field(default=0.0, ge=-60.0, le=60.0)
    pitch: float = Field(default=0.0, ge=-60.0, le=60.0)
    yaw: float = Field(default=0.0, ge=-180.0, le=180.0)
    sequence: Literal["together", "yaw_pitch_roll"] = "together"


class AxesEvent(_Window):
    action: Literal["axes"] = "axes"
    frame: Literal["body", "world"] = "body"


class CaptionEvent(_Window):
    action: Literal["caption"] = "caption"
    text: str = Field(min_length=1, max_length=72)


class TitleEvent(_Window):
    action: Literal["title"] = "title"
    text: str = Field(min_length=1, max_length=48)


class EquationEvent(_Window):
    """One LaTeX line (MathTex) in a panel at the top right, such as a thrust law."""

    action: Literal["equation"] = "equation"
    latex: str = Field(min_length=1, max_length=140)

    @field_validator("latex")
    @classmethod
    def _no_eaten_backslash(cls, value: str) -> str:
        # Under-escaped JSON reads the backslash of theta as a tab and of frac as
        # a form feed: both compile and show the wrong formula.
        if any(ord(ch) < 32 for ch in value):
            raise ValueError("latex holds a control character: a backslash was read as a JSON "
                             "escape; write every LaTeX backslash doubled in JSON")
        return value


Event = Annotated[
    Union[CameraEvent, CalloutEvent, HighlightEvent, ExplodeEvent, XrayEvent, ManeuverEvent,
          JointEvent, AttitudeEvent, AxesEvent, CaptionEvent, TitleEvent, EquationEvent],
    Field(discriminator="action"),
]


class ShotSpec(BaseModel):
    prop: PropName = "quadcopter"
    duration: float = Field(gt=0.0, le=240.0)
    fps: int = Field(default=30, ge=12, le=60)
    events: list[Event] = Field(min_length=1)

    @model_validator(mode="after")
    def _known_names(self):
        known = set(catalog.prop_parts(self.prop))
        joints = catalog.prop_joints(self.prop)
        manoeuvres = catalog.prop_manoeuvres(self.prop)
        for event in self.events:
            names = list(getattr(event, "parts", []) or [])
            focus = getattr(event, "focus", None)
            if focus:
                names.append(focus)
            unknown = [name for name in names if name not in known]
            if unknown:
                raise ValueError(f"{event.action} names unknown parts {unknown}; "
                                 f"known parts: {sorted(known)}")
            if isinstance(event, ManeuverEvent) and event.kind not in manoeuvres:
                raise ValueError(f"{self.prop} has no manoeuvre {event.kind!r}; "
                                 f"known: {sorted(manoeuvres)}")
            if isinstance(event, JointEvent):
                if event.joint not in joints:
                    raise ValueError(f"{self.prop} has no joint {event.joint!r}; "
                                     f"known: {sorted(joints)}")
                limit = joints[event.joint]["limit"]
                if abs(event.angle) > limit:
                    raise ValueError(f"{event.joint} travels at most {limit} degrees")
            if event.start >= self.duration:
                raise ValueError(f"{event.action} starts at {event.start}s, after the shot ends")
        self._no_clashes()
        return self

    def _no_clashes(self) -> None:
        """Reject what the overlay cannot lay out or the viewer cannot follow."""

        def overlapping(kind: type, what: str) -> None:
            windows = sorted((e.start, e.end) for e in self.events if isinstance(e, kind))
            for (_s0, e0), (s1, _e1) in zip(windows, windows[1:]):
                if s1 < e0 - 1e-6:
                    raise ValueError(f"two {what} overlap at {s1}s; show one at a time")

        overlapping(CaptionEvent, "captions")
        overlapping(CalloutEvent, "callouts")
        overlapping(EquationEvent, "equations")
        overlapping(TitleEvent, "titles")
        steady = {"hover", "cruise"}
        moves = [e for e in self.events
                 if isinstance(e, ManeuverEvent) and e.kind not in steady]
        for explode in (e for e in self.events if isinstance(e, ExplodeEvent)):
            for move in moves:
                if explode.start < move.end and move.start < explode.end:
                    raise ValueError(f"the explode at {explode.start}s overlaps the {move.kind} "
                                     f"manoeuvre at {move.start}s; explode only while steady")

    def frame_count(self) -> int:
        return max(1, round(self.duration * self.fps))

from __future__ import annotations

import json
import math
import re
import time
import tomllib
from abc import ABC, abstractmethod
from collections import deque
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Any, Callable, Iterable

from protocol import (
    GESTURE_CATEGORIES,
    GESTURE_STATES,
    GESTURES,
    HANDEDNESS,
    MAX_HANDS,
    validate_message,
)

MAX_PROFILE_BYTES = 64 * 1024
MAX_PROFILES = 16
MAX_BINDINGS_PER_PROFILE = 64
MAX_NESTING_DEPTH = 16
MAX_DESCRIPTION_LEN = 128
MAX_REASON_LEN = 128
MAX_DETAIL_LEN = 200
MAX_SOURCE_LEN = 32
MAX_COOLDOWN_US = 10_000_000
MAX_COOLDOWN_ENTRIES = 4096

SLUG_RE = re.compile(r"^[a-z][a-z0-9_-]{0,31}$")
BINDING_ID_RE = re.compile(r"^[A-Za-z0-9_.-]{1,64}$")
CONTEXT_RE = re.compile(r"^[a-z0-9_-]{1,32}$")

STATIC_GESTURES = frozenset(
    {"OpenPalm", "ClosedFist", "Pinch", "IndexPointing", "ThumbsUp"}
)
DYNAMIC_GESTURES = frozenset({"SwipeLeft", "SwipeRight", "SwipeUp", "SwipeDown"})
if STATIC_GESTURES | DYNAMIC_GESTURES != GESTURES:
    raise RuntimeError("gesture category table does not match protocol.GESTURES")

TRIGGER_GESTURES = frozenset(GESTURES | {"UNKNOWN"})
TRIGGER_STATES_BY_CATEGORY = {
    "Static": frozenset({"Recognized"}),
    "Dynamic": frozenset({"Completed"}),
}

BINDING_HANDEDNESS = frozenset({"Any", "Left", "Right"})
HAND_SETS = {
    "Any": frozenset({"Left", "Right"}),
    "Left": frozenset({"Left"}),
    "Right": frozenset({"Right"}),
}

MODIFIER_KEYS = ("ctrl", "shift", "alt", "super")
MODIFIER_SET = frozenset(MODIFIER_KEYS)
NAMED_KEYS = frozenset(
    {
        "enter",
        "escape",
        "tab",
        "space",
        "backspace",
        "delete",
        "up",
        "down",
        "left",
        "right",
        "home",
        "end",
        "pageup",
        "pagedown",
        "volumeup",
        "volumedown",
        "mute",
    }
    | {f"f{i}" for i in range(1, 13)}
)
ALLOWED_KEY_NAMES = frozenset(
    {chr(c) for c in range(ord("a"), ord("z") + 1)}
    | {chr(c) for c in range(ord("0"), ord("9") + 1)}
) | MODIFIER_SET | NAMED_KEYS

MOUSE_BUTTONS = frozenset({"left", "right", "middle"})
MEDIA_COMMANDS = frozenset(
    {"play_pause", "next", "previous", "volume_up", "volume_down", "mute"}
)
EXTERNAL_ACTION_VALUES = frozenset({"key.combo", "mouse.click", "media.command"})
OUTCOME_VALUES = frozenset({"executed", "simulated", "rejected", "ignored", "queued", "cancelled"})

DEFAULT_PACKET_TIMESTAMP_NOW_US: Callable[[], int] = lambda: time.monotonic_ns() // 1000


class ContractValidationError(ValueError):
    pass


class ProfileValidationError(ValueError):
    def __init__(
        self, message: str = "invalid profile", *, reason: str = "invalid_profile"
    ) -> None:
        super().__init__(message)
        self.reason = reason


def _is_int(value: Any) -> bool:
    return type(value) is int


def _is_number(value: Any) -> bool:
    return type(value) in (int, float) and math.isfinite(value)


def _clean_str(
    value: Any,
    label: str,
    max_len: int,
    *,
    min_len: int = 0,
    exc_type: type[ValueError] = ContractValidationError,
) -> str:
    if type(value) is not str:
        raise exc_type(f"{label} must be a string")
    if not (min_len <= len(value) <= max_len):
        raise exc_type(f"{label} length out of range")
    for ch in value:
        code = ord(ch)
        if code < 32 or code == 127:
            raise exc_type(f"{label} contains control characters")
    return value


def _check_depth(value: Any, max_depth: int = MAX_NESTING_DEPTH) -> None:
    stack: list[tuple[Any, int]] = [(value, 0)]
    while stack:
        current, depth = stack.pop()
        if depth > max_depth:
            raise ProfileValidationError("profile nesting depth exceeded")
        if type(current) is dict:
            for child in current.values():
                stack.append((child, depth + 1))
        elif type(current) in (list, tuple):
            for child in current:
                stack.append((child, depth + 1))


def _check_json_bracket_depth(text: str) -> None:
    depth = 0
    in_str = False
    escaped = False
    for ch in text:
        if in_str:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
        elif ch in "[{":
            depth += 1
            if depth > MAX_NESTING_DEPTH:
                raise ProfileValidationError("profile nesting depth exceeded")
        elif ch in "]}":
            depth -= 1


def _no_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key, val in pairs:
        if key in out:
            raise ProfileValidationError(f"duplicate JSON key: {key}")
        out[key] = val
    return out


def _reject_constant(value: str) -> Any:
    raise ProfileValidationError(f"non-finite number not allowed: {value}")


def category_for_gesture(gesture: str) -> str:
    if gesture in DYNAMIC_GESTURES:
        return "Dynamic"
    if gesture in STATIC_GESTURES:
        return "Static"
    raise ContractValidationError(f"unsupported gesture: {gesture!r}")


def canonicalize_keys(keys: Any) -> tuple[str, ...]:
    if type(keys) not in (tuple, list):
        raise ContractValidationError("keys must be a list or tuple")
    if not (1 <= len(keys) <= 4):
        raise ContractValidationError("keys must have 1 to 4 entries")
    for key in keys:
        if type(key) is not str or key not in ALLOWED_KEY_NAMES:
            raise ContractValidationError(f"key not in allowlist: {key!r}")
    if len(set(keys)) != len(keys):
        raise ContractValidationError("keys must not contain duplicates")
    non_mod = [k for k in keys if k not in MODIFIER_SET]
    if len(non_mod) != 1:
        raise ContractValidationError("keys must contain exactly one non-modifier")
    mods = tuple(m for m in MODIFIER_KEYS if m in keys)
    return mods + (non_mod[0],)


@dataclass(frozen=True)
class GestureTrigger:
    gesture: str
    category: str
    state: str
    hand_id: int
    handedness: str
    hand_count: int
    confidence: float
    timestamp_us: int
    duration_us: int
    reason: str = ""
    source: str = ""

    def __post_init__(self) -> None:
        if type(self.gesture) is not str or self.gesture not in TRIGGER_GESTURES:
            raise ContractValidationError(f"invalid trigger gesture: {self.gesture!r}")
        if type(self.category) is not str or self.category not in GESTURE_CATEGORIES:
            raise ContractValidationError(f"invalid trigger category: {self.category!r}")
        if self.gesture != "UNKNOWN":
            expected = category_for_gesture(self.gesture)
            if self.category != expected:
                raise ContractValidationError("trigger category does not match gesture")
        if type(self.state) is not str or self.state not in GESTURE_STATES:
            raise ContractValidationError(f"invalid trigger state: {self.state!r}")
        if not _is_int(self.hand_id) or not (0 <= self.hand_id < 2**32):
            raise ContractValidationError("invalid hand_id")
        if type(self.handedness) is not str or self.handedness not in HANDEDNESS:
            raise ContractValidationError(f"invalid handedness: {self.handedness!r}")
        if not _is_int(self.hand_count) or not (0 <= self.hand_count <= MAX_HANDS):
            raise ContractValidationError("invalid hand_count")
        if not _is_number(self.confidence) or not (0.0 <= self.confidence <= 1.0):
            raise ContractValidationError("invalid confidence")
        object.__setattr__(self, "confidence", float(self.confidence))
        if not _is_int(self.timestamp_us) or self.timestamp_us < 0:
            raise ContractValidationError("invalid timestamp_us")
        if not _is_int(self.duration_us) or self.duration_us < 0:
            raise ContractValidationError("invalid duration_us")
        _clean_str(self.reason, "reason", MAX_REASON_LEN)
        _clean_str(self.source, "source", MAX_SOURCE_LEN)

    @classmethod
    def from_static(cls, ev: Any, source: str = "python_static") -> GestureTrigger:
        return cls(
            gesture=ev.gesture,
            category="Static",
            state=ev.state,
            hand_id=ev.hand_id,
            handedness=ev.handedness,
            hand_count=ev.hand_count,
            confidence=ev.confidence,
            timestamp_us=ev.timestamp_us,
            duration_us=ev.duration_us,
            reason=getattr(ev, "reason", "") or "",
            source=source,
        )

    @classmethod
    def from_dynamic(cls, ev: Any, source: str = "python_dynamic") -> GestureTrigger:
        cat = getattr(ev, "category", "Dynamic") or "Dynamic"
        return cls(
            gesture=ev.gesture,
            category=cat,
            state=ev.state,
            hand_id=ev.hand_id,
            handedness=ev.handedness,
            hand_count=ev.hand_count,
            confidence=ev.confidence,
            timestamp_us=ev.timestamp_us,
            duration_us=ev.duration_us,
            reason=getattr(ev, "reason", "") or "",
            source=source,
        )

    @classmethod
    def from_wire_dict(cls, msg: dict[str, Any]) -> GestureTrigger:
        validated = validate_message(msg, frozenset({"GestureEvent"}))
        return cls(
            gesture=validated["gesture"],
            category=validated["category"],
            state=validated["state"],
            hand_id=validated["hand_id"],
            handedness=validated["handedness"],
            hand_count=validated["hand_count"],
            confidence=validated["confidence"],
            timestamp_us=validated["timestamp_us"],
            duration_us=validated["duration_us"],
            reason="",
            source="wire",
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "gesture": self.gesture,
            "category": self.category,
            "state": self.state,
            "hand_id": self.hand_id,
            "handedness": self.handedness,
            "hand_count": self.hand_count,
            "confidence": self.confidence,
            "timestamp_us": self.timestamp_us,
            "duration_us": self.duration_us,
            "reason": self.reason,
            "source": self.source,
        }


class ActionType(str, Enum):
    CONTROL_PAUSE = "control.pause"
    PROFILE_ACTIVATE = "profile.activate"
    KEY_COMBO = "key.combo"
    MOUSE_CLICK = "mouse.click"
    MEDIA_COMMAND = "media.command"


@dataclass(frozen=True)
class ActionSpec:
    action_type: ActionType
    keys: tuple[str, ...] = ()
    button: str = ""
    media: str = ""
    profile_id: str = ""

    def __post_init__(self) -> None:
        if type(self.action_type) not in (ActionType, str):
            raise ContractValidationError("action_type must be an ActionType or string")
        try:
            action_type = ActionType(self.action_type)
        except ValueError as exc:
            raise ContractValidationError(f"unknown action_type: {self.action_type!r}") from exc
        object.__setattr__(self, "action_type", action_type)
        if type(self.keys) not in (tuple, list):
            raise ContractValidationError("ActionSpec.keys must be a tuple or list")
        for field_val, name in (
            (self.button, "button"),
            (self.media, "media"),
            (self.profile_id, "profile_id"),
        ):
            if type(field_val) is not str:
                raise ContractValidationError(f"ActionSpec.{name} must be a string")

        if action_type is ActionType.KEY_COMBO:
            if self.button or self.media or self.profile_id:
                raise ContractValidationError("key.combo does not accept button, media, or profile")
            object.__setattr__(self, "keys", canonicalize_keys(self.keys))
        elif action_type is ActionType.MOUSE_CLICK:
            if self.keys or self.media or self.profile_id:
                raise ContractValidationError("mouse.click accepts only button")
            if self.button not in MOUSE_BUTTONS:
                raise ContractValidationError(f"button not allowed: {self.button!r}")
        elif action_type is ActionType.MEDIA_COMMAND:
            if self.keys or self.button or self.profile_id:
                raise ContractValidationError("media.command accepts only media")
            if self.media not in MEDIA_COMMANDS:
                raise ContractValidationError(f"media command not allowed: {self.media!r}")
        elif action_type is ActionType.PROFILE_ACTIVATE:
            if self.keys or self.button or self.media:
                raise ContractValidationError("profile.activate accepts only profile_id")
            if not SLUG_RE.fullmatch(self.profile_id):
                raise ContractValidationError("invalid profile_id slug")
        elif action_type is ActionType.CONTROL_PAUSE:
            if self.keys or self.button or self.media or self.profile_id:
                raise ContractValidationError("control.pause accepts no payload fields")

    @staticmethod
    def pause() -> ActionSpec:
        return ActionSpec(ActionType.CONTROL_PAUSE)

    @staticmethod
    def key_combo(keys: Iterable[str]) -> ActionSpec:
        return ActionSpec(ActionType.KEY_COMBO, keys=tuple(keys))

    @staticmethod
    def click(button: str) -> ActionSpec:
        return ActionSpec(ActionType.MOUSE_CLICK, button=button)

    @staticmethod
    def media_command(media: str) -> ActionSpec:
        return ActionSpec(ActionType.MEDIA_COMMAND, media=media)

    @staticmethod
    def profile(profile_id: str) -> ActionSpec:
        return ActionSpec(ActionType.PROFILE_ACTIVATE, profile_id=profile_id)

    def signature(self) -> tuple[Any, ...]:
        return (
            self.action_type.value,
            tuple(self.keys),
            self.button,
            self.media,
            self.profile_id,
        )

    def to_dict(self) -> dict[str, Any]:
        if self.action_type is ActionType.KEY_COMBO:
            return {"type": self.action_type.value, "keys": list(self.keys)}
        if self.action_type is ActionType.MOUSE_CLICK:
            return {"type": self.action_type.value, "button": self.button}
        if self.action_type is ActionType.MEDIA_COMMAND:
            return {"type": self.action_type.value, "media": self.media}
        if self.action_type is ActionType.PROFILE_ACTIVATE:
            return {"type": self.action_type.value, "profile": self.profile_id}
        return {"type": self.action_type.value}

    @classmethod
    def from_dict(cls, data: Any) -> ActionSpec:
        if type(data) is not dict:
            raise ProfileValidationError("action must be an object")
        action_type_raw = data.get("type")
        if type(action_type_raw) is not str:
            raise ProfileValidationError("action.type is required and must be a string")

        if action_type_raw == "key.combo":
            expected = {"type", "keys"}
        elif action_type_raw == "mouse.click":
            expected = {"type", "button"}
        elif action_type_raw == "media.command":
            expected = {"type", "media"}
        elif action_type_raw == "profile.activate":
            expected = {"type", "profile"}
        elif action_type_raw == "control.pause":
            expected = {"type"}
        else:
            raise ProfileValidationError(f"unsupported action type: {action_type_raw!r}")

        if set(data.keys()) != expected:
            raise ProfileValidationError(
                f"action keys mismatch for {action_type_raw}: extra={sorted(set(data) - expected)} "
                f"missing={sorted(expected - set(data))}"
            )

        try:
            if action_type_raw == "key.combo":
                keys = data["keys"]
                if type(keys) not in (list, tuple):
                    raise ProfileValidationError("action.keys must be an array")
                return cls(ActionType.KEY_COMBO, keys=tuple(keys))
            if action_type_raw == "mouse.click":
                return cls(ActionType.MOUSE_CLICK, button=data["button"])
            if action_type_raw == "media.command":
                return cls(ActionType.MEDIA_COMMAND, media=data["media"])
            if action_type_raw == "profile.activate":
                return cls(ActionType.PROFILE_ACTIVATE, profile_id=data["profile"])
            return cls(ActionType.CONTROL_PAUSE)
        except ContractValidationError as exc:
            raise ProfileValidationError(str(exc)) from exc


_BINDING_OPTIONAL_KEYS = (
    "category",
    "handedness",
    "enabled",
    "min_confidence",
    "cooldown_us",
    "context",
)


@dataclass(frozen=True)
class GestureBinding:
    binding_id: str
    gesture: str
    action: ActionSpec
    category: str = ""
    handedness: str = "Any"
    enabled: bool = True
    min_confidence: float = 0.6
    cooldown_us: int = 1_000_000
    context: str = "default"

    def __post_init__(self) -> None:
        if type(self.binding_id) is not str or not BINDING_ID_RE.fullmatch(self.binding_id):
            raise ProfileValidationError(f"invalid binding_id: {self.binding_id!r}")
        if type(self.gesture) is not str or self.gesture not in GESTURES:
            raise ProfileValidationError(f"invalid binding gesture: {self.gesture!r}")
        expected_cat = category_for_gesture(self.gesture)
        if type(self.category) is not str:
            raise ProfileValidationError("binding category must be a string")
        if self.category and self.category != expected_cat:
            raise ProfileValidationError("binding category does not match gesture")
        object.__setattr__(self, "category", expected_cat)
        if type(self.handedness) is not str or self.handedness not in BINDING_HANDEDNESS:
            raise ProfileValidationError(f"invalid binding handedness: {self.handedness!r}")
        if type(self.action) is not ActionSpec:
            raise ProfileValidationError("binding action must be an ActionSpec")
        if type(self.enabled) is not bool:
            raise ProfileValidationError("binding enabled must be a bool")
        if not _is_number(self.min_confidence) or not (0.0 <= self.min_confidence <= 1.0):
            raise ProfileValidationError("binding min_confidence out of range")
        object.__setattr__(self, "min_confidence", float(self.min_confidence))
        if not _is_int(self.cooldown_us) or not (0 <= self.cooldown_us <= MAX_COOLDOWN_US):
            raise ProfileValidationError("binding cooldown_us out of range")
        if type(self.context) is not str or not CONTEXT_RE.fullmatch(self.context):
            raise ProfileValidationError(f"invalid binding context: {self.context!r}")

    def hand_set(self) -> frozenset[str]:
        return HAND_SETS[self.handedness]

    def matches_handedness(self, event_handedness: str) -> bool:
        return self.handedness == "Any" or self.handedness == event_handedness

    def to_dict(self) -> dict[str, Any]:
        return {
            "binding_id": self.binding_id,
            "gesture": self.gesture,
            "category": self.category,
            "handedness": self.handedness,
            "action": self.action.to_dict(),
            "enabled": self.enabled,
            "min_confidence": self.min_confidence,
            "cooldown_us": self.cooldown_us,
            "context": self.context,
        }

    @classmethod
    def from_dict(cls, data: Any) -> GestureBinding:
        if type(data) is not dict:
            raise ProfileValidationError("binding must be an object")
        required = {"binding_id", "gesture", "action"}
        allowed = required | set(_BINDING_OPTIONAL_KEYS)
        missing = required - set(data.keys())
        extra = set(data.keys()) - allowed
        if missing or extra:
            raise ProfileValidationError(
                f"binding keys invalid: missing={sorted(missing)} extra={sorted(extra)}"
            )
        action = ActionSpec.from_dict(data["action"])
        kwargs: dict[str, Any] = {}
        if "category" in data:
            kwargs["category"] = data["category"]
        if "handedness" in data:
            kwargs["handedness"] = data["handedness"]
        if "enabled" in data:
            kwargs["enabled"] = data["enabled"]
        if "min_confidence" in data:
            kwargs["min_confidence"] = data["min_confidence"]
        if "cooldown_us" in data:
            kwargs["cooldown_us"] = data["cooldown_us"]
        if "context" in data:
            kwargs["context"] = data["context"]
        return cls(
            binding_id=data["binding_id"],
            gesture=data["gesture"],
            action=action,
            **kwargs,
        )


@dataclass(frozen=True)
class ActionProfile:
    name: str
    bindings: tuple[GestureBinding, ...] = ()
    description: str = ""
    schema_version: int = 1

    def __post_init__(self) -> None:
        if not _is_int(self.schema_version) or self.schema_version != 1:
            raise ProfileValidationError(
                "unsupported profile schema_version",
                reason="unsupported_schema_version",
            )
        if type(self.name) is not str or not SLUG_RE.fullmatch(self.name):
            raise ProfileValidationError(f"invalid profile name: {self.name!r}")
        _clean_str(
            self.description,
            "description",
            MAX_DESCRIPTION_LEN,
            exc_type=ProfileValidationError,
        )
        if type(self.bindings) not in (tuple, list):
            raise ProfileValidationError("profile bindings must be a list or tuple")
        if len(self.bindings) > MAX_BINDINGS_PER_PROFILE:
            raise ProfileValidationError("too many bindings in profile")
        normalized: list[GestureBinding] = []
        for item in self.bindings:
            if type(item) is not GestureBinding:
                raise ProfileValidationError("profile bindings must be GestureBinding")
            normalized.append(item)
        object.__setattr__(self, "bindings", tuple(normalized))

        ids = [b.binding_id for b in self.bindings]
        if len(set(ids)) != len(ids):
            raise ProfileValidationError("duplicate binding_id in profile")

        enabled = [b for b in self.bindings if b.enabled]
        for i, first in enumerate(enabled):
            for second in enabled[i + 1:]:
                if (
                    first.gesture == second.gesture
                    and first.context == second.context
                    and (first.hand_set() & second.hand_set())
                ):
                    raise ProfileValidationError(
                        f"conflicting bindings: {first.binding_id} and {second.binding_id}"
                    )

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "name": self.name,
            "description": self.description,
            "bindings": [b.to_dict() for b in self.bindings],
        }

    @classmethod
    def from_dict(cls, data: Any) -> ActionProfile:
        if type(data) is not dict:
            raise ProfileValidationError("profile must be an object")
        required = {"name"}
        optional = {"schema_version", "description", "bindings"}
        missing = required - set(data.keys())
        extra = set(data.keys()) - (required | optional)
        if missing or extra:
            raise ProfileValidationError(
                f"profile keys invalid: missing={sorted(missing)} extra={sorted(extra)}"
            )
        raw_bindings = data.get("bindings", [])
        if type(raw_bindings) not in (list, tuple):
            raise ProfileValidationError("profile bindings must be an array")
        bindings = tuple(GestureBinding.from_dict(b) for b in raw_bindings)
        return cls(
            name=data["name"],
            bindings=bindings,
            description=data.get("description", ""),
            schema_version=data.get("schema_version", 1),
        )


@dataclass(frozen=True)
class ProfileSet:
    active_profile: str
    profiles: tuple[ActionProfile, ...]
    schema_version: int = 1

    def __post_init__(self) -> None:
        if not _is_int(self.schema_version) or self.schema_version != 1:
            raise ProfileValidationError(
                "unsupported schema_version",
                reason="unsupported_schema_version",
            )
        if type(self.active_profile) is not str or not self.active_profile:
            raise ProfileValidationError("active_profile must be a non-empty string")
        if type(self.profiles) not in (tuple, list):
            raise ProfileValidationError("profiles must be a list or tuple")
        if not (1 <= len(self.profiles) <= MAX_PROFILES):
            raise ProfileValidationError("profiles count out of range")
        normalized: list[ActionProfile] = []
        for item in self.profiles:
            if type(item) is not ActionProfile:
                raise ProfileValidationError("profiles must contain ActionProfile items")
            normalized.append(item)
        object.__setattr__(self, "profiles", tuple(normalized))

        names = [p.name for p in self.profiles]
        if len(set(names)) != len(names):
            raise ProfileValidationError("duplicate profile names in ProfileSet")
        name_set = set(names)
        if self.active_profile not in name_set:
            raise ProfileValidationError("active_profile not found in profiles")
        for profile in self.profiles:
            for binding in profile.bindings:
                if binding.action.action_type is ActionType.PROFILE_ACTIVATE:
                    if binding.action.profile_id not in name_set:
                        raise ProfileValidationError(
                            f"profile.activate target {binding.action.profile_id!r} "
                            "not in ProfileSet"
                        )

    def get(self, name: str) -> ActionProfile:
        for profile in self.profiles:
            if profile.name == name:
                return profile
        raise ProfileValidationError(f"unknown profile: {name!r}")

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "active_profile": self.active_profile,
            "profiles": [p.to_dict() for p in self.profiles],
        }

    @classmethod
    def from_dict(cls, data: Any) -> ProfileSet:
        if type(data) is not dict:
            raise ProfileValidationError("profile set must be an object")
        expected = {"schema_version", "active_profile", "profiles"}
        if set(data.keys()) != expected:
            raise ProfileValidationError(
                f"profile set keys mismatch: extra={sorted(set(data) - expected)} "
                f"missing={sorted(expected - set(data))}"
            )
        raw_profiles = data["profiles"]
        if type(raw_profiles) not in (list, tuple):
            raise ProfileValidationError("profiles must be an array")
        return cls(
            active_profile=data["active_profile"],
            profiles=tuple(ActionProfile.from_dict(p) for p in raw_profiles),
            schema_version=data["schema_version"],
        )


def starter_profiles() -> ProfileSet:
    default = ActionProfile(
        name="default",
        description="Fail-safe profile with no bindings",
        bindings=(),
    )
    presentation = ActionProfile(
        name="presentation",
        description="Simulated slide navigation and pause",
        bindings=(
            GestureBinding(
                binding_id="pres_next",
                gesture="SwipeRight",
                action=ActionSpec.key_combo(("right",)),
                cooldown_us=600_000,
            ),
            GestureBinding(
                binding_id="pres_prev",
                gesture="SwipeLeft",
                action=ActionSpec.key_combo(("left",)),
                cooldown_us=600_000,
            ),
            GestureBinding(
                binding_id="pres_pause",
                gesture="OpenPalm",
                action=ActionSpec.pause(),
            ),
        ),
    )
    media = ActionProfile(
        name="media",
        description="Simulated media controls",
        bindings=(
            GestureBinding(
                binding_id="media_next",
                gesture="SwipeRight",
                action=ActionSpec.media_command("next"),
            ),
            GestureBinding(
                binding_id="media_prev",
                gesture="SwipeLeft",
                action=ActionSpec.media_command("previous"),
            ),
            GestureBinding(
                binding_id="media_vol_up",
                gesture="SwipeUp",
                action=ActionSpec.media_command("volume_up"),
            ),
            GestureBinding(
                binding_id="media_vol_down",
                gesture="SwipeDown",
                action=ActionSpec.media_command("volume_down"),
            ),
            GestureBinding(
                binding_id="media_play_pause",
                gesture="ClosedFist",
                action=ActionSpec.media_command("play_pause"),
            ),
        ),
    )
    return ProfileSet(
        active_profile="default",
        profiles=(default, presentation, media),
    )


def migrate_profile_dict(raw: dict[str, Any]) -> dict[str, Any]:
    if type(raw) is not dict:
        raise ProfileValidationError("profile document must be an object")
    _check_depth(raw)
    version = raw.get("schema_version", 1)
    if not _is_int(version) or version != 1:
        raise ProfileValidationError(
            f"unsupported schema_version: {version!r}",
            reason="unsupported_schema_version",
        )
    migrated = dict(raw)
    migrated["schema_version"] = 1
    return migrated


def load_profiles_data(data: dict[str, Any]) -> ProfileSet:
    try:
        migrated = migrate_profile_dict(data)
        return ProfileSet.from_dict(migrated)
    except ProfileValidationError:
        raise
    except RecursionError as exc:
        raise ProfileValidationError("profile nesting too deep") from exc
    except ValueError as exc:
        raise ProfileValidationError(str(exc)) from exc


def _check_text_size(text: Any) -> str:
    if type(text) is not str:
        raise ProfileValidationError("profile input must be text")
    try:
        encoded = text.encode("utf-8")
    except UnicodeEncodeError as exc:
        raise ProfileValidationError("profile input is not valid UTF-8") from exc
    if len(encoded) > MAX_PROFILE_BYTES:
        raise ProfileValidationError("profile exceeds maximum size")
    return text


def load_profiles_json(text: str) -> ProfileSet:
    _check_text_size(text)
    _check_json_bracket_depth(text)
    try:
        data = json.loads(
            text,
            object_pairs_hook=_no_duplicate_keys,
            parse_constant=_reject_constant,
        )
    except ProfileValidationError:
        raise
    except RecursionError as exc:
        raise ProfileValidationError("JSON nesting too deep") from exc
    except (json.JSONDecodeError, ValueError) as exc:
        raise ProfileValidationError(f"invalid JSON profile: {exc}") from exc
    _check_depth(data)
    return load_profiles_data(data)


def load_profiles_toml(text: str) -> ProfileSet:
    _check_text_size(text)
    try:
        data = tomllib.loads(text)
    except RecursionError as exc:
        raise ProfileValidationError("TOML nesting too deep") from exc
    except (tomllib.TOMLDecodeError, ValueError) as exc:
        raise ProfileValidationError(f"invalid TOML profile: {exc}") from exc
    _check_depth(data)
    return load_profiles_data(data)


def load_profiles_file(path: str | Path) -> ProfileSet:
    if not isinstance(path, (str, Path)):
        raise ProfileValidationError("profile path must be str or Path")
    path_str = str(path)
    if "\x00" in path_str or not path_str:
        raise ProfileValidationError("invalid profile path")
    p = Path(path_str)
    suffix = p.suffix.lower()
    if suffix not in (".json", ".toml"):
        raise ProfileValidationError("profile file must have .json or .toml extension")
    try:
        if not p.is_file():
            raise ProfileValidationError("profile file does not exist or is not a file")
        size = p.stat().st_size
        if size > MAX_PROFILE_BYTES:
            raise ProfileValidationError("profile file exceeds maximum size")
        raw_bytes = p.read_bytes()
    except ProfileValidationError:
        raise
    except OSError as exc:
        raise ProfileValidationError(f"cannot read profile file: {exc.strerror}") from exc
    if len(raw_bytes) > MAX_PROFILE_BYTES:
        raise ProfileValidationError("profile file exceeds maximum size")
    try:
        text = raw_bytes.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise ProfileValidationError("profile file is not valid UTF-8") from exc
    if suffix == ".json":
        return load_profiles_json(text)
    return load_profiles_toml(text)


@dataclass(frozen=True)
class ActionIntent:
    profile: str
    binding_id: str
    action: ActionSpec
    trigger: GestureTrigger

    def to_dict(self) -> dict[str, Any]:
        return {
            "profile": self.profile,
            "binding_id": self.binding_id,
            "action": self.action.to_dict(),
            "trigger": self.trigger.to_dict(),
        }


class DispatchCancelled(Exception):
    pass


@dataclass(frozen=True)
class ActionResult:
    ok: bool
    simulated: bool
    detail: str = ""
    dispatch_id: str = ""

    def __post_init__(self) -> None:
        if type(self.ok) is not bool or type(self.simulated) is not bool:
            raise ValueError("ActionResult ok and simulated must be bool")
        if type(self.detail) is not str or len(self.detail) > MAX_DETAIL_LEN:
            raise ValueError("ActionResult detail invalid")
        if type(self.dispatch_id) is not str or len(self.dispatch_id) > 64:
            raise ValueError("ActionResult dispatch_id invalid")


@dataclass(frozen=True)
class ActionDecision:
    timestamp_us: int
    monotonic_us: int
    profile: str
    state: str
    binding_id: str
    gesture: str
    category: str
    event_state: str
    handedness: str
    hand_id: int
    confidence: float
    action_type: str
    outcome: str
    reason: str
    simulated: bool
    detail: str = ""
    dispatch_id: str = ""

    def __post_init__(self) -> None:
        if type(self.outcome) is not str or self.outcome not in OUTCOME_VALUES:
            raise ValueError(f"invalid audit outcome: {self.outcome!r}")
        if type(self.dispatch_id) is not str or len(self.dispatch_id) > 64:
            raise ValueError("ActionDecision dispatch_id invalid")

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "timestamp_us": self.timestamp_us,
            "monotonic_us": self.monotonic_us,
            "profile": self.profile,
            "state": self.state,
            "binding_id": self.binding_id,
            "gesture": self.gesture,
            "category": self.category,
            "event_state": self.event_state,
            "handedness": self.handedness,
            "hand_id": self.hand_id,
            "confidence": round(self.confidence, 6),
            "action_type": self.action_type,
            "outcome": self.outcome,
            "reason": self.reason,
            "simulated": self.simulated,
            "detail": self.detail,
        }
        if self.dispatch_id:
            payload["dispatch_id"] = self.dispatch_id
        return payload


@dataclass(frozen=True)
class _PendingDispatch:
    dispatch_id: str
    epoch: int
    profile: str
    trigger: GestureTrigger | None
    binding: GestureBinding | None

    @property
    def intent(self) -> ActionIntent | None:
        if self.trigger is None or self.binding is None:
            return None
        return ActionIntent(
            profile=self.profile,
            binding_id=self.binding.binding_id,
            action=self.binding.action,
            trigger=self.trigger,
        )


class ActionExecutor(ABC):
    is_async: bool = False

    @abstractmethod
    def capabilities(self) -> frozenset[str]:
        raise NotImplementedError

    @abstractmethod
    def execute(self, intent: ActionIntent) -> ActionResult:
        raise NotImplementedError

    def close(self) -> None:
        return None


class RecordingActionExecutor(ActionExecutor):
    def __init__(self, max_records: int = 256) -> None:
        if not _is_int(max_records) or max_records < 1:
            raise ValueError("max_records must be a positive integer")
        self._records: deque[ActionIntent] = deque(maxlen=max_records)
        self._closed = False
        self.total_count = 0

    @property
    def records(self) -> tuple[ActionIntent, ...]:
        return tuple(self._records)

    def capabilities(self) -> frozenset[str]:
        return frozenset(EXTERNAL_ACTION_VALUES)

    def execute(self, intent: ActionIntent) -> ActionResult:
        if self._closed:
            return ActionResult(ok=False, simulated=True, detail="executor_closed")
        if type(intent) is not ActionIntent:
            return ActionResult(ok=False, simulated=True, detail="invalid_intent")
        self._records.append(intent)
        self.total_count += 1
        return ActionResult(ok=True, simulated=True, detail="recorded")

    def close(self) -> None:
        self._closed = True


class ActionEngineState(str, Enum):
    STOPPED = "STOPPED"
    INITIALIZING = "INITIALIZING"
    PERMISSION_REQUIRED = "PERMISSION_REQUIRED"
    ARMED = "ARMED"
    ACTIVE = "ACTIVE"
    PAUSED = "PAUSED"
    TRACKING_LOST = "TRACKING_LOST"
    ERROR = "ERROR"


_ARM_ALLOWED_STATES = frozenset(
    {
        ActionEngineState.INITIALIZING,
        ActionEngineState.PERMISSION_REQUIRED,
        ActionEngineState.PAUSED,
        ActionEngineState.ARMED,
    }
)


@dataclass(frozen=True)
class SafetyGateConfig:
    global_min_interval_us: int = 150_000
    resume_guard_us: int = 500_000
    max_event_age_us: int = 250_000
    max_future_skew_us: int = 250_000
    max_actions_per_batch: int = 2
    audit_capacity: int = 256

    def __post_init__(self) -> None:
        bounds = (
            ("global_min_interval_us", self.global_min_interval_us, 0, 10_000_000),
            ("resume_guard_us", self.resume_guard_us, 0, 10_000_000),
            ("max_event_age_us", self.max_event_age_us, 0, 10_000_000),
            ("max_future_skew_us", self.max_future_skew_us, 0, 10_000_000),
            ("max_actions_per_batch", self.max_actions_per_batch, 1, 8),
            ("audit_capacity", self.audit_capacity, 16, 100_000),
        )
        for label, value, low, high in bounds:
            if not _is_int(value) or not (low <= value <= high):
                raise ValueError(f"SafetyGateConfig.{label} out of range")


class GestureActionEngine:
    def __init__(
        self,
        profile_set: ProfileSet | None = None,
        *,
        executor: ActionExecutor | None = None,
        gate_config: SafetyGateConfig | None = None,
        now: Callable[[], float] | None = None,
        timestamp_now_us: Callable[[], int] | None = None,
        on_audit: Callable[[ActionDecision], None] | None = None,
        on_dispatch_invalidation: Callable[[str], None] | None = None,
    ) -> None:
        ps = profile_set if profile_set is not None else starter_profiles()
        if type(ps) is not ProfileSet:
            raise ProfileValidationError("profile_set must be a ProfileSet")
        self._gate = gate_config if gate_config is not None else SafetyGateConfig()
        if type(self._gate) is not SafetyGateConfig:
            raise ValueError("gate_config must be a SafetyGateConfig")
        self._executor = executor if executor is not None else RecordingActionExecutor()
        self._now = now if now is not None else time.monotonic
        if timestamp_now_us is not None:
            self._timestamp_now_us = timestamp_now_us
        elif now is None or now is time.monotonic:
            self._timestamp_now_us = DEFAULT_PACKET_TIMESTAMP_NOW_US
        else:
            self._timestamp_now_us = lambda: int(self._now() * 1_000_000)
        self._on_audit = on_audit
        self._on_dispatch_invalidation = on_dispatch_invalidation
        self._profiles: dict[str, ActionProfile] = {p.name: p for p in ps.profiles}
        self._active_name: str = ps.active_profile
        self._state = ActionEngineState.INITIALIZING
        self._dispatch_epoch = 0
        self._pending_dispatches: dict[str, _PendingDispatch] = {}
        self._executor_backend_invalidated = False
        self._emergency_latched = False
        self._cooldowns: dict[tuple[Any, ...], float] = {}
        self._last_external_dispatch_mono: float | None = None
        self._active_since_mono: float | None = None
        self._audit: deque[ActionDecision] = deque(maxlen=self._gate.audit_capacity)
        self._closed = False

    @property
    def state(self) -> ActionEngineState:
        return self._state

    @property
    def emergency_latched(self) -> bool:
        return self._emergency_latched

    @property
    def active_profile(self) -> ActionProfile:
        return self._profiles[self._active_name]

    @property
    def profile_names(self) -> tuple[str, ...]:
        return tuple(self._profiles.keys())

    @property
    def audit_log(self) -> tuple[ActionDecision, ...]:
        return tuple(self._audit)

    @property
    def executor(self) -> ActionExecutor:
        return self._executor

    @property
    def dispatch_epoch(self) -> int:
        return self._dispatch_epoch

    @property
    def executor_backend_invalidated(self) -> bool:
        return self._executor_backend_invalidated

    @property
    def pending_dispatch_count(self) -> int:
        return len(self._pending_dispatches)

    def set_executor(self, executor: ActionExecutor) -> None:
        if not isinstance(executor, ActionExecutor):
            raise ValueError("executor must be an ActionExecutor")
        self._executor = executor
        self._pending_dispatches.clear()

    def _set_state(self, state: ActionEngineState) -> None:
        self._state = state
        self._dispatch_epoch += 1
        if self._on_dispatch_invalidation is not None:
            try:
                self._on_dispatch_invalidation(f"state:{state.value}")
            except Exception:
                pass

    def _record(
        self,
        outcome: str,
        reason: str,
        *,
        trigger: GestureTrigger | None = None,
        binding: GestureBinding | None = None,
        action_type: str = "",
        simulated: bool = False,
        detail: str = "",
        dispatch_id: str = "",
        decisions: list[ActionDecision] | None = None,
    ) -> ActionDecision:
        raw_detail = detail if type(detail) is str else ""
        clean_detail = "".join(
            ch for ch in raw_detail if 32 <= ord(ch) < 127 or ord(ch) > 127
        )[:MAX_DETAIL_LEN]
        clean_reason = "".join(
            ch for ch in reason if 32 <= ord(ch) < 127 or ord(ch) > 127
        )[:MAX_REASON_LEN]
        clean_id = dispatch_id if type(dispatch_id) is str else ""
        clean_id = "".join(ch for ch in clean_id if 32 <= ord(ch) < 127)[:64]
        decision = ActionDecision(
            timestamp_us=trigger.timestamp_us if trigger is not None else self._timestamp_now_us(),
            monotonic_us=int(self._now() * 1_000_000),
            profile=self._active_name,
            state=self._state.value,
            binding_id=binding.binding_id if binding is not None else "",
            gesture=trigger.gesture if trigger is not None else "",
            category=trigger.category if trigger is not None else "",
            event_state=trigger.state if trigger is not None else "",
            handedness=trigger.handedness if trigger is not None else "",
            hand_id=trigger.hand_id if trigger is not None else 0,
            confidence=trigger.confidence if trigger is not None else 0.0,
            action_type=binding.action.action_type.value if binding is not None else action_type,
            outcome=outcome,
            reason=clean_reason,
            simulated=simulated,
            detail=clean_detail,
            dispatch_id=clean_id,
        )
        self._audit.append(decision)
        if self._on_audit is not None:
            try:
                self._on_audit(decision)
            except Exception:
                pass
        if decisions is not None:
            decisions.append(decision)
        return decision

    def mark_permission_required(self) -> bool:
        if self._emergency_latched:
            return False
        if self._state not in (
            ActionEngineState.INITIALIZING,
            ActionEngineState.PERMISSION_REQUIRED,
        ):
            return False
        self._set_state(ActionEngineState.PERMISSION_REQUIRED)
        return True

    def arm(self) -> bool:
        if self._emergency_latched:
            return False
        if self._state not in _ARM_ALLOWED_STATES:
            return False
        self._set_state(ActionEngineState.ARMED)
        return True

    def activate(self) -> bool:
        if self._emergency_latched:
            return False
        if self._state is not ActionEngineState.ARMED:
            return False
        self._set_state(ActionEngineState.ACTIVE)
        self._active_since_mono = self._now()
        return True

    def pause(self) -> bool:
        if self._state is ActionEngineState.STOPPED:
            return False
        self._set_state(ActionEngineState.PAUSED)
        return True

    def stop(self) -> bool:
        self._set_state(ActionEngineState.STOPPED)
        return True

    def emergency_stop(self, reason: str = "emergency_stop") -> None:
        self._emergency_latched = True
        self._set_state(ActionEngineState.PAUSED)
        self._record("executed", reason, simulated=False)

    def clear_emergency(self) -> bool:
        if self._state is not ActionEngineState.PAUSED:
            return False
        self._emergency_latched = False
        self._set_state(ActionEngineState.PAUSED)
        return True

    def mark_tracking_lost(self) -> bool:
        if self._state in (ActionEngineState.ACTIVE, ActionEngineState.ARMED):
            self._set_state(ActionEngineState.TRACKING_LOST)
            return True
        return False

    def notify_tracking_recovered(self) -> bool:
        if self._emergency_latched:
            return False
        if self._state is not ActionEngineState.TRACKING_LOST:
            return False
        self._set_state(ActionEngineState.ARMED)
        return True

    def mark_error(self) -> bool:
        self._set_state(ActionEngineState.ERROR)
        return True

    def select_profile(self, name: str) -> bool:
        if type(name) is not str or name not in self._profiles:
            return False
        self._active_name = name
        self._record("executed", "profile_selected", simulated=False)
        return True

    def apply_profiles(self, profile_set: ProfileSet, activate_name: str | None = None) -> None:
        if type(profile_set) is not ProfileSet:
            raise ProfileValidationError("profile_set must be a ProfileSet")
        new_mapping = {p.name: p for p in profile_set.profiles}
        target = activate_name if activate_name is not None else profile_set.active_profile
        if type(target) is not str or target not in new_mapping:
            raise ProfileValidationError("target profile not found in profile_set")
        self._profiles = new_mapping
        self._active_name = target
        self._record("executed", "profile_loaded", simulated=False, detail=target)

    def reset(self) -> None:
        return None

    def _check_freshness(self, trig: GestureTrigger, now_us: int) -> str | None:
        if trig.timestamp_us > now_us + self._gate.max_future_skew_us:
            return "future_event"
        if now_us - trig.timestamp_us > self._gate.max_event_age_us:
            return "stale_event"
        return None

    def _in_resume_guard(self, now_mono: float) -> bool:
        if self._active_since_mono is None:
            return True
        return (now_mono - self._active_since_mono) * 1_000_000 < self._gate.resume_guard_us

    def _prune_cooldowns(self) -> None:
        if len(self._cooldowns) <= MAX_COOLDOWN_ENTRIES:
            return
        cutoff = self._now() - (MAX_COOLDOWN_US / 1_000_000)
        expired = [key for key, ts in self._cooldowns.items() if ts < cutoff]
        for key in expired:
            del self._cooldowns[key]
        if len(self._cooldowns) > MAX_COOLDOWN_ENTRIES:
            items = sorted(self._cooldowns.items(), key=lambda kv: kv[1])
            for key, _ in items[: len(self._cooldowns) - MAX_COOLDOWN_ENTRIES]:
                del self._cooldowns[key]

    def mark_executor_unavailable(
        self,
        reason: str = "backend_invalidated",
        *,
        decisions: list[ActionDecision] | None = None,
    ) -> None:
        self._executor_backend_invalidated = True
        self._set_state(ActionEngineState.PAUSED)
        self._record(
            "rejected", "executor_error", simulated=False, detail=reason, decisions=decisions
        )

    def complete_async_action(
        self,
        dispatch_id: str,
        intent: ActionIntent | None,
        result_or_exc: Any,
        epoch: int,
        *,
        backend_invalidated: bool = False,
        decisions: list[ActionDecision] | None = None,
    ) -> bool:
        pending = self._pending_dispatches.get(dispatch_id) if type(dispatch_id) is str else None
        if pending is None:
            return False
        if intent is None and pending.intent is not None:
            intent = pending.intent
        self._pending_dispatches.pop(dispatch_id, None)
        trigger = pending.trigger
        binding = pending.binding
        stale = epoch != self._dispatch_epoch
        fatal = backend_invalidated or self._executor_backend_invalidated
        detail = ""
        if isinstance(result_or_exc, BaseException):
            detail = type(result_or_exc).__name__
        elif isinstance(result_or_exc, ActionResult):
            detail = result_or_exc.detail
        if fatal:
            self._executor_backend_invalidated = True
            self._record(
                "rejected",
                "executor_error",
                trigger=trigger,
                binding=binding,
                simulated=False,
                detail=detail or "backend_invalidated",
                dispatch_id=dispatch_id,
                decisions=decisions,
            )
            self._set_state(ActionEngineState.PAUSED)
            return True
        if isinstance(result_or_exc, DispatchCancelled):
            self._record(
                "cancelled",
                "stale_completion" if stale else "dispatch_cancelled",
                trigger=trigger,
                binding=binding,
                simulated=False,
                detail=detail or "dispatch_cancelled",
                dispatch_id=dispatch_id,
                decisions=decisions,
            )
            return True
        if stale:
            self._record(
                "cancelled",
                "stale_completion",
                trigger=trigger,
                binding=binding,
                simulated=False,
                detail=detail or "stale_completion",
                dispatch_id=dispatch_id,
                decisions=decisions,
            )
            return True
        if isinstance(result_or_exc, BaseException):
            self._record(
                "rejected",
                "executor_error",
                trigger=trigger,
                binding=binding,
                simulated=False,
                detail=detail,
                dispatch_id=dispatch_id,
                decisions=decisions,
            )
            self._set_state(ActionEngineState.PAUSED)
            return True
        if not isinstance(result_or_exc, ActionResult):
            self._record(
                "rejected",
                "executor_error",
                trigger=trigger,
                binding=binding,
                simulated=False,
                detail="InvalidResultType",
                dispatch_id=dispatch_id,
                decisions=decisions,
            )
            self._set_state(ActionEngineState.PAUSED)
            return True
        if not result_or_exc.ok:
            self._record(
                "rejected",
                "dispatch_refused",
                trigger=trigger,
                binding=binding,
                simulated=False,
                detail=result_or_exc.detail,
                dispatch_id=dispatch_id,
                decisions=decisions,
            )
            return True
        self._record(
            "simulated" if result_or_exc.simulated else "executed",
            "dispatch_completed",
            trigger=trigger,
            binding=binding,
            simulated=result_or_exc.simulated,
            detail=result_or_exc.detail,
            dispatch_id=dispatch_id,
            decisions=decisions,
        )
        return True

    def process_events(self, events: Iterable[GestureTrigger]) -> list[ActionDecision]:
        decisions: list[ActionDecision] = []
        if self._closed:
            return decisions
        try:
            items = list(events)
        except TypeError:
            self._record("rejected", "invalid_event", decisions=decisions)
            return decisions

        valid: list[GestureTrigger] = []
        for item in items:
            if type(item) is not GestureTrigger:
                self._record("rejected", "invalid_event", decisions=decisions)
            else:
                valid.append(item)
        valid.sort(key=lambda t: -round(t.confidence, 6))

        lookup: dict[tuple[str, str], list[GestureBinding]] = {}
        for binding in self._profiles[self._active_name].bindings:
            if binding.context == "default":
                lookup.setdefault((binding.gesture, binding.context), []).append(binding)

        batch_external_dispatched = 0
        deferred_switch: tuple[GestureBinding, GestureTrigger] | None = None

        for trig in valid:
            if trig.state not in TRIGGER_STATES_BY_CATEGORY[trig.category]:
                self._record(
                    "ignored", "not_trigger_state", trigger=trig, decisions=decisions
                )
                continue

            candidates = lookup.get((trig.gesture, "default"), [])
            if not candidates:
                self._record("ignored", "no_binding", trigger=trig, decisions=decisions)
                continue
            enabled = [b for b in candidates if b.enabled]
            if not enabled:
                self._record("ignored", "binding_disabled", trigger=trig, decisions=decisions)
                continue
            matched = [b for b in enabled if b.matches_handedness(trig.handedness)]
            if not matched:
                self._record("ignored", "handedness_mismatch", trigger=trig, decisions=decisions)
                continue
            binding = matched[0]

            if trig.confidence < binding.min_confidence:
                self._record(
                    "rejected", "low_confidence", trigger=trig, binding=binding, decisions=decisions
                )
                continue

            if binding.action.action_type is ActionType.CONTROL_PAUSE:
                self._set_state(ActionEngineState.PAUSED)
                self._record(
                    "executed",
                    "control_pause",
                    trigger=trig,
                    binding=binding,
                    simulated=False,
                    decisions=decisions,
                )
                continue

            now_mono = self._now()

            if binding.action.action_type is ActionType.PROFILE_ACTIVATE:
                if self._state is not ActionEngineState.ACTIVE or self._emergency_latched:
                    self._record(
                        "ignored",
                        "profile_switch_not_allowed",
                        trigger=trig,
                        binding=binding,
                        decisions=decisions,
                    )
                    continue
                fresh_reason = self._check_freshness(trig, self._timestamp_now_us())
                if fresh_reason is not None:
                    self._record(
                        "rejected",
                        fresh_reason,
                        trigger=trig,
                        binding=binding,
                        decisions=decisions,
                    )
                    continue
                if self._in_resume_guard(now_mono):
                    self._record(
                        "rejected",
                        "resume_guard",
                        trigger=trig,
                        binding=binding,
                        decisions=decisions,
                    )
                    continue
                if deferred_switch is not None:
                    self._record(
                        "ignored",
                        "profile_switch_busy",
                        trigger=trig,
                        binding=binding,
                        decisions=decisions,
                    )
                    continue
                deferred_switch = (binding, trig)
                continue

            fresh_reason = self._check_freshness(trig, self._timestamp_now_us())
            if fresh_reason is not None:
                self._record(
                    "rejected",
                    fresh_reason,
                    trigger=trig,
                    binding=binding,
                    decisions=decisions,
                )
                continue

            if self._emergency_latched:
                self._record(
                    "rejected",
                    "emergency_latched",
                    trigger=trig,
                    binding=binding,
                    decisions=decisions,
                )
                continue
            if self._state is not ActionEngineState.ACTIVE:
                self._record(
                    "rejected",
                    "not_active",
                    trigger=trig,
                    binding=binding,
                    decisions=decisions,
                )
                continue
            if self._in_resume_guard(now_mono):
                self._record(
                    "rejected",
                    "resume_guard",
                    trigger=trig,
                    binding=binding,
                    decisions=decisions,
                )
                continue

            cd_key = (trig.gesture, binding.action.signature())
            last_cd = self._cooldowns.get(cd_key)
            if last_cd is not None and (now_mono - last_cd) * 1_000_000 < binding.cooldown_us:
                self._record(
                    "rejected",
                    "cooldown_active",
                    trigger=trig,
                    binding=binding,
                    decisions=decisions,
                )
                continue

            if batch_external_dispatched >= self._gate.max_actions_per_batch:
                self._record(
                    "rejected",
                    "batch_limit",
                    trigger=trig,
                    binding=binding,
                    decisions=decisions,
                )
                continue
            if self._last_external_dispatch_mono is not None and (
                (now_mono - self._last_external_dispatch_mono) * 1_000_000
                < self._gate.global_min_interval_us
            ):
                self._record(
                    "rejected",
                    "rate_limited",
                    trigger=trig,
                    binding=binding,
                    decisions=decisions,
                )
                continue

            try:
                caps = self._executor.capabilities()
            except Exception as exc:
                self._record(
                    "rejected",
                    "executor_error",
                    trigger=trig,
                    binding=binding,
                    detail=type(exc).__name__,
                    decisions=decisions,
                )
                self._set_state(ActionEngineState.PAUSED)
                continue

            if binding.action.action_type.value not in caps:
                self._record(
                    "rejected",
                    "capability_unavailable",
                    trigger=trig,
                    binding=binding,
                    decisions=decisions,
                )
                continue

            intent = ActionIntent(
                profile=self._active_name,
                binding_id=binding.binding_id,
                action=binding.action,
                trigger=trig,
            )
            async_executor = bool(getattr(self._executor, "is_async", False))
            try:
                if async_executor:
                    result = self._executor.execute(intent, engine_epoch=self._dispatch_epoch)
                else:
                    result = self._executor.execute(intent)
            except Exception as exc:
                self._record(
                    "rejected",
                    "executor_error",
                    trigger=trig,
                    binding=binding,
                    detail=type(exc).__name__,
                    decisions=decisions,
                )
                self._set_state(ActionEngineState.PAUSED)
                continue

            if (
                type(result) is not ActionResult
                or type(result.ok) is not bool
                or type(result.simulated) is not bool
            ):
                self._record(
                    "rejected",
                    "executor_error",
                    trigger=trig,
                    binding=binding,
                    detail="InvalidResultType",
                    decisions=decisions,
                )
                self._set_state(ActionEngineState.PAUSED)
                continue

            if not result.ok:
                self._record(
                    "rejected",
                    "executor_refused",
                    trigger=trig,
                    binding=binding,
                    detail=result.detail,
                    decisions=decisions,
                )
                continue

            self._cooldowns[cd_key] = now_mono
            self._last_external_dispatch_mono = now_mono
            self._prune_cooldowns()
            batch_external_dispatched += 1
            async_dispatch = async_executor and bool(result.dispatch_id)
            if async_dispatch:
                self._pending_dispatches[result.dispatch_id] = _PendingDispatch(
                    dispatch_id=result.dispatch_id,
                    epoch=self._dispatch_epoch,
                    profile=self._active_name,
                    trigger=trig,
                    binding=binding,
                )
            self._record(
                "queued" if async_dispatch else ("simulated" if result.simulated else "executed"),
                "queued" if async_dispatch else "dispatched",
                trigger=trig,
                binding=binding,
                simulated=result.simulated,
                detail=result.detail,
                dispatch_id=result.dispatch_id,
                decisions=decisions,
            )

        if deferred_switch is not None:
            binding, trig = deferred_switch
            target = binding.action.profile_id
            can_switch = (
                self._state is ActionEngineState.ACTIVE
                and not self._emergency_latched
                and target in self._profiles
            )
            if can_switch:
                self._active_name = target
                self._record(
                    "executed",
                    "profile_activated",
                    trigger=trig,
                    binding=binding,
                    simulated=False,
                    detail=f"target:{target}",
                    decisions=decisions,
                )
            else:
                self._record(
                    "ignored",
                    "profile_switch_cancelled",
                    trigger=trig,
                    binding=binding,
                    decisions=decisions,
                )

        return decisions

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self._pending_dispatches.clear()
        try:
            self._executor.close()
        except Exception:
            pass

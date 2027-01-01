from __future__ import annotations

import ast
import json
import math
import os
import sys
import tempfile
import time
import unittest
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from dynamic_gesture_recognition import DynamicGestureEvent
from gesture_action_engine import (
    MAX_PROFILE_BYTES,
    ActionDecision,
    ActionEngineState,
    ActionExecutor,
    ActionIntent,
    ActionProfile,
    ActionResult,
    ActionSpec,
    ActionType,
    ContractValidationError,
    DispatchCancelled,
    GestureActionEngine,
    GestureBinding,
    GestureTrigger,
    ProfileSet,
    ProfileValidationError,
    RecordingActionExecutor,
    SafetyGateConfig,
    canonicalize_keys,
    load_profiles_data,
    load_profiles_file,
    load_profiles_json,
    load_profiles_toml,
    migrate_profile_dict,
    starter_profiles,
)
from gesture_recognition import RecognitionEvent
from protocol import GESTURES, ProtocolError


class FakeClock:
    def __init__(self, start_s: float = 10_000.0) -> None:
        self.t = start_s

    def now(self) -> float:
        return self.t

    def us(self) -> int:
        return int(round(self.t * 1_000_000))

    def advance(self, seconds: float) -> None:
        self.t += seconds


def make_trigger(
    gesture: str = "OpenPalm",
    category: str | None = None,
    state: str | None = None,
    confidence: float = 0.95,
    timestamp_us: int = 10_000_000_000,
    handedness: str = "Right",
    hand_id: int = 0,
) -> GestureTrigger:
    if category is None:
        category = "Dynamic" if gesture.startswith("Swipe") else "Static"
    if state is None:
        state = "Completed" if category == "Dynamic" else "Recognized"
    return GestureTrigger(
        gesture=gesture,
        category=category,
        state=state,
        hand_id=hand_id,
        handedness=handedness,
        hand_count=1,
        confidence=confidence,
        timestamp_us=timestamp_us,
        duration_us=50_000,
        reason="",
        source="test",
    )


def binding(
    binding_id: str = "b1",
    gesture: str = "OpenPalm",
    action: ActionSpec | None = None,
    **kwargs,
) -> GestureBinding:
    return GestureBinding(
        binding_id=binding_id,
        gesture=gesture,
        action=action if action is not None else ActionSpec.key_combo(("a",)),
        **kwargs,
    )


def profile(
    name: str = "default",
    bindings: tuple[GestureBinding, ...] = (),
    **kwargs,
) -> ActionProfile:
    return ActionProfile(name=name, bindings=bindings, **kwargs)


def make_engine(
    bindings: tuple[GestureBinding, ...] = (),
    *,
    extra_profiles: tuple[ActionProfile, ...] = (),
    active_profile: str = "default",
    base_profile_name: str = "default",
    executor: ActionExecutor | None = None,
    gate: SafetyGateConfig | None = None,
    clock: FakeClock | None = None,
    on_audit=None,
    on_dispatch_invalidation=None,
) -> tuple[GestureActionEngine, FakeClock, RecordingActionExecutor]:
    clk = clock if clock is not None else FakeClock()
    rec = RecordingActionExecutor()
    ps = ProfileSet(
        active_profile=active_profile,
        profiles=(profile(base_profile_name, bindings),) + extra_profiles,
    )
    cfg = gate if gate is not None else SafetyGateConfig(
        global_min_interval_us=0,
        resume_guard_us=0,
    )
    engine = GestureActionEngine(
        ps,
        executor=executor if executor is not None else rec,
        gate_config=cfg,
        now=clk.now,
        timestamp_now_us=clk.us,
        on_audit=on_audit,
        on_dispatch_invalidation=on_dispatch_invalidation,
    )
    assert engine.arm() or engine.state is not ActionEngineState.INITIALIZING
    if engine.state is ActionEngineState.ARMED:
        engine.activate()
    return engine, clk, rec


def activated_engine(
    bindings: tuple[GestureBinding, ...],
    **kwargs,
) -> tuple[GestureActionEngine, FakeClock, RecordingActionExecutor]:
    engine, clk, rec = make_engine(bindings, **kwargs)
    assert engine.state is ActionEngineState.ACTIVE
    return engine, clk, rec


class TriggerTests(unittest.TestCase):
    def test_valid_static_and_dynamic(self) -> None:
        t1 = make_trigger("OpenPalm")
        self.assertEqual(t1.category, "Static")
        self.assertEqual(t1.state, "Recognized")
        t2 = make_trigger("SwipeRight")
        self.assertEqual(t2.category, "Dynamic")
        self.assertEqual(t2.state, "Completed")

    def test_unknown_gesture_allowed_for_invalidations(self) -> None:
        for cat in ("Static", "Dynamic"):
            t = make_trigger("UNKNOWN", category=cat, state="Invalidated")
            self.assertEqual(t.gesture, "UNKNOWN")

    def test_invalid_trigger_fields_rejected(self) -> None:
        base = dict(
            gesture="OpenPalm",
            category="Static",
            state="Recognized",
            hand_id=0,
            handedness="Right",
            hand_count=1,
            confidence=0.9,
            timestamp_us=100,
            duration_us=10,
        )
        cases = [
            {"gesture": "Wave"},
            {"gesture": "UNKNOWN", "category": "Other"},
            {"category": "Gesture"},
            {"category": "Dynamic"},
            {"gesture": "SwipeRight", "category": "Static"},
            {"state": "Fired"},
            {"hand_id": -1},
            {"hand_id": True},
            {"hand_id": 1.5},
            {"handedness": "Both"},
            {"hand_count": 3},
            {"hand_count": True},
            {"confidence": True},
            {"confidence": float("nan")},
            {"confidence": float("inf")},
            {"confidence": -0.01},
            {"confidence": 1.01},
            {"timestamp_us": -1},
            {"timestamp_us": True},
            {"duration_us": -1},
            {"reason": "x" * 129},
            {"reason": "bad\x00"},
            {"source": "s" * 33},
            {"source": "x\n"},
        ]
        for override in cases:
            with self.subTest(override=override):
                data = dict(base)
                data.update(override)
                with self.assertRaises(ContractValidationError):
                    GestureTrigger(**data)

    def test_from_static_and_dynamic_real_events(self) -> None:
        static_ev = RecognitionEvent(
            gesture="Pinch",
            state="Recognized",
            hand_id=0,
            handedness="Left",
            hand_count=1,
            confidence=0.88,
            timestamp_us=5_000,
            duration_us=60_000,
            reason="",
        )
        t1 = GestureTrigger.from_static(static_ev)
        self.assertEqual(t1.category, "Static")
        self.assertEqual(t1.source, "python_static")

        dyn_ev = DynamicGestureEvent(
            gesture="SwipeUp",
            state="Completed",
            hand_id=1,
            handedness="Right",
            hand_count=1,
            confidence=0.91,
            timestamp_us=9_000,
            duration_us=180_000,
            direction="up",
            displacement_x=0.0,
            displacement_y=-0.2,
            displacement_palm=1.4,
            velocity_palm_s=7.0,
            straightness=0.95,
            reason="",
        )
        t2 = GestureTrigger.from_dynamic(dyn_ev)
        self.assertEqual(t2.category, "Dynamic")
        self.assertEqual(t2.gesture, "SwipeUp")
        self.assertEqual(t2.source, "python_dynamic")

    def test_from_wire_dict_strict(self) -> None:
        msg = {
            "type": "GestureEvent",
            "seq": 3,
            "timestamp_us": 123_456,
            "gesture": "ThumbsUp",
            "category": "Static",
            "state": "Recognized",
            "hand_id": 0,
            "handedness": "Right",
            "hand_count": 1,
            "confidence": 0.77,
            "duration_us": 90_000,
        }
        t = GestureTrigger.from_wire_dict(msg)
        self.assertEqual(t.gesture, "ThumbsUp")
        self.assertEqual(t.source, "wire")
        with_extra = dict(msg, reason="extra")
        with self.assertRaises(ProtocolError):
            GestureTrigger.from_wire_dict(with_extra)
        missing_seq = {k: v for k, v in msg.items() if k != "seq"}
        with self.assertRaises(ProtocolError):
            GestureTrigger.from_wire_dict(missing_seq)
        mismatch = dict(msg, category="Dynamic")
        with self.assertRaises(ContractValidationError):
            GestureTrigger.from_wire_dict(mismatch)


class ActionSpecTests(unittest.TestCase):
    def test_all_types_round_trip_and_media_key(self) -> None:
        specs = [
            (ActionSpec.pause(), {"type": "control.pause"}),
            (
                ActionSpec.key_combo(("ctrl", "c")),
                {"type": "key.combo", "keys": ["ctrl", "c"]},
            ),
            (
                ActionSpec.click("middle"),
                {"type": "mouse.click", "button": "middle"},
            ),
            (
                ActionSpec.media_command("play_pause"),
                {"type": "media.command", "media": "play_pause"},
            ),
            (
                ActionSpec.profile("media"),
                {"type": "profile.activate", "profile": "media"},
            ),
        ]
        for spec, expected in specs:
            with self.subTest(spec=spec):
                self.assertEqual(spec.to_dict(), expected)
                self.assertEqual(ActionSpec.from_dict(expected), spec)
                self.assertIsInstance(spec.action_type, ActionType)
        media_dict = ActionSpec.media_command("next").to_dict()
        self.assertIn("media", media_dict)
        self.assertNotIn("command", media_dict)
        self.assertNotIn("media_command", media_dict)
        self.assertEqual(ActionSpec.media_command("next").media, "next")

    def test_key_canonicalization_and_allowlist(self) -> None:
        self.assertEqual(
            canonicalize_keys(["super", "x", "alt", "ctrl"]),
            ("ctrl", "alt", "super", "x"),
        )
        self.assertEqual(
            ActionSpec.key_combo(["shift", "tab"]).keys,
            ("shift", "tab"),
        )
        bad = [
            (),
            ("a", "b"),
            ("ctrl",),
            ("ctrl", "shift"),
            ("ctrl", "ctrl", "a"),
            ("ctrl", "shift", "alt", "super"),
            ("ctrl", "a", "b", "c", "d"),
            ("f13",),
            ("A",),
            ("ctrl+x",),
            ("rm -rf",),
            ("a\x00",),
            (1,),
        ]
        for keys in bad:
            with self.subTest(keys=keys):
                with self.assertRaises(ContractValidationError):
                    ActionSpec.key_combo(keys)

    def test_cross_field_validation(self) -> None:
        with self.assertRaises(ContractValidationError):
            ActionSpec(ActionType.KEY_COMBO, keys=("a",), button="left")
        with self.assertRaises(ContractValidationError):
            ActionSpec(ActionType.MOUSE_CLICK, keys=("a",), button="left")
        with self.assertRaises(ContractValidationError):
            ActionSpec(ActionType.MOUSE_CLICK, button="side")
        with self.assertRaises(ContractValidationError):
            ActionSpec(ActionType.MOUSE_CLICK, button="")
        with self.assertRaises(ContractValidationError):
            ActionSpec(ActionType.MEDIA_COMMAND, button="left", media="next")
        with self.assertRaises(ContractValidationError):
            ActionSpec(ActionType.MEDIA_COMMAND, media="volume_max")
        with self.assertRaises(ContractValidationError):
            ActionSpec(ActionType.MEDIA_COMMAND, media="")
        with self.assertRaises(ContractValidationError):
            ActionSpec(ActionType.PROFILE_ACTIVATE, profile_id="Bad Name")
        with self.assertRaises(ContractValidationError):
            ActionSpec(ActionType.PROFILE_ACTIVATE, profile_id="")
        with self.assertRaises(ContractValidationError):
            ActionSpec(ActionType.CONTROL_PAUSE, media="mute")
        with self.assertRaises(ContractValidationError):
            ActionSpec("shell.exec")
        with self.assertRaises(ContractValidationError):
            ActionSpec(123)

    def test_forbidden_and_excluded_action_types_rejected(self) -> None:
        for action_type in (
            "shell",
            "shell.exec",
            "exec",
            "command",
            "script",
            "app.launch",
            "macro.sequence",
            "control.arm",
            "control.activate",
            "control.resume",
            "control.clear_emergency",
            "",
        ):
            with self.subTest(action_type=action_type):
                with self.assertRaises(ProfileValidationError):
                    ActionSpec.from_dict({"type": action_type})

        forbidden_keys = (
            "shell",
            "command",
            "exec",
            "script",
            "code",
            "path",
            "media_command",
            "args",
        )
        for key in forbidden_keys:
            with self.subTest(key=key):
                with self.assertRaises(ProfileValidationError):
                    ActionSpec.from_dict(
                        {"type": "media.command", "media": "next", key: "x"}
                    )
                with self.assertRaises(ProfileValidationError):
                    ActionSpec.from_dict({"type": "control.pause", key: "x"})

        missing_key_cases = [
            {"type": "key.combo"},
            {"type": "mouse.click"},
            {"type": "media.command"},
            {"type": "profile.activate"},
            {"type": "media.command", "command": "next"},
            {"type": "key.combo", "keys": "abc"},
        ]
        for data in missing_key_cases:
            with self.subTest(data=data):
                with self.assertRaises(ProfileValidationError):
                    ActionSpec.from_dict(data)


class BindingProfileTests(unittest.TestCase):
    def test_binding_defaults_and_derived_category(self) -> None:
        b = binding(gesture="SwipeDown")
        self.assertEqual(b.category, "Dynamic")
        self.assertEqual(b.handedness, "Any")
        self.assertTrue(b.enabled)
        self.assertEqual(b.min_confidence, 0.6)
        self.assertEqual(b.cooldown_us, 1_000_000)
        self.assertEqual(b.context, "default")
        b2 = GestureBinding.from_dict(b.to_dict())
        self.assertEqual(b2, b)

    def test_binding_invalid_fields(self) -> None:
        bad_kwargs = [
            {"binding_id": ""},
            {"binding_id": "x" * 65},
            {"binding_id": "has space"},
            {"gesture": "UNKNOWN"},
            {"gesture": "Wave"},
            {"category": "Dynamic"},
            {"category": 123},
            {"handedness": "Both"},
            {"handedness": ["Left"]},
            {"enabled": 1},
            {"enabled": "yes"},
            {"min_confidence": float("nan")},
            {"min_confidence": -0.1},
            {"min_confidence": 1.1},
            {"min_confidence": True},
            {"cooldown_us": -1},
            {"cooldown_us": 10_000_001},
            {"cooldown_us": True},
            {"context": "Bad Context"},
        ]
        for kwargs in bad_kwargs:
            with self.subTest(kwargs=kwargs):
                data = binding().to_dict()
                data.update(kwargs)
                with self.assertRaises(ProfileValidationError):
                    GestureBinding.from_dict(data)

    def test_binding_dict_key_checks(self) -> None:
        with self.assertRaises(ProfileValidationError):
            GestureBinding.from_dict({"binding_id": "b", "gesture": "OpenPalm"})
        data = binding().to_dict()
        data["extra"] = 1
        with self.assertRaises(ProfileValidationError):
            GestureBinding.from_dict(data)

    def test_conflict_matrix(self) -> None:
        conflicting_pairs = [
            ("Any", "Any"),
            ("Any", "Left"),
            ("Left", "Any"),
            ("Any", "Right"),
            ("Right", "Any"),
        ]
        for h1, h2 in conflicting_pairs:
            with self.subTest(pair=(h1, h2)):
                with self.assertRaises(ProfileValidationError):
                    profile(
                        bindings=(
                            binding("b1", handedness=h1),
                            binding("b2", handedness=h2, action=ActionSpec.click("left")),
                        )
                    )

        allowed_sets = [
            (binding("b1", handedness="Left"), binding("b2", handedness="Right")),
            (
                binding("b1", gesture="OpenPalm"),
                binding("b2", gesture="ClosedFist", action=ActionSpec.click("left")),
            ),
            (
                binding("b1", context="default"),
                binding("b2", context="other", action=ActionSpec.click("left")),
            ),
            (binding("b1", enabled=False), binding("b2", enabled=True)),
            (binding("b1", enabled=False), binding("b2", enabled=False)),
        ]
        for pair in allowed_sets:
            with self.subTest(pair=(pair[0].binding_id, pair[1].handedness)):
                p = profile(bindings=pair)
                self.assertEqual(len(p.bindings), 2)

    def test_duplicate_binding_ids_and_limits(self) -> None:
        with self.assertRaises(ProfileValidationError):
            profile(
                bindings=(
                    binding("same", gesture="OpenPalm"),
                    binding("same", gesture="ClosedFist"),
                )
            )
        many = tuple(
            binding(f"b{i}", gesture="OpenPalm", context=f"c{i}").to_dict()
            for i in range(65)
        )
        with self.assertRaises(ProfileValidationError):
            ActionProfile.from_dict({"name": "p", "bindings": list(many)})

    def test_profile_and_profileset_validation(self) -> None:
        for name in ("", "Default", "1abc", "a" * 33, "bad name"):
            with self.subTest(name=name):
                with self.assertRaises(ProfileValidationError):
                    profile(name)
        with self.assertRaises(ProfileValidationError):
            profile(description="d" * 129)
        with self.assertRaises(ProfileValidationError):
            profile(description="line1\nline2")
        for version in (2, 0, True, "1"):
            with self.subTest(version=version):
                with self.assertRaises(ProfileValidationError) as ctx:
                    profile(schema_version=version)
                self.assertEqual(ctx.exception.reason, "unsupported_schema_version")

        p1 = profile("p1")
        p2 = profile("p2")
        with self.assertRaises(ProfileValidationError):
            ProfileSet(active_profile="p1", profiles=())
        with self.assertRaises(ProfileValidationError):
            ProfileSet(active_profile="p1", profiles=tuple(profile(f"p{i}") for i in range(17)))
        with self.assertRaises(ProfileValidationError):
            ProfileSet(active_profile="p1", profiles=(p1, profile("p1")))
        with self.assertRaises(ProfileValidationError):
            ProfileSet(active_profile="missing", profiles=(p1, p2))

        dangling = profile(
            "p1",
            (binding("go", action=ActionSpec.profile("ghost")),),
        )
        with self.assertRaises(ProfileValidationError):
            ProfileSet(active_profile="p1", profiles=(dangling, p2))

        good = ProfileSet(
            active_profile="p2",
            profiles=(
                profile("p1", (binding("go", action=ActionSpec.profile("p2")),)),
                p2,
            ),
        )
        self.assertEqual(good.get("p2"), p2)
        with self.assertRaises(ProfileValidationError):
            good.get("nope")


class LoaderSecurityTests(unittest.TestCase):
    def test_json_and_toml_equivalence(self) -> None:
        source = starter_profiles()
        json_text = json.dumps(source.to_dict())
        from_json = load_profiles_json(json_text)
        self.assertEqual(from_json, source)

        toml_text = """
schema_version = 1
active_profile = "default"

[[profiles]]
name = "default"
description = "Fail-safe profile with no bindings"

[[profiles]]
name = "presentation"
description = "Simulated slide navigation and pause"
[[profiles.bindings]]
binding_id = "pres_next"
gesture = "SwipeRight"
category = "Dynamic"
handedness = "Any"
enabled = true
min_confidence = 0.6
cooldown_us = 600000
context = "default"
action = { type = "key.combo", keys = ["right"] }
[[profiles.bindings]]
binding_id = "pres_prev"
gesture = "SwipeLeft"
action = { type = "key.combo", keys = ["left"] }
cooldown_us = 600000
[[profiles.bindings]]
binding_id = "pres_pause"
gesture = "OpenPalm"
action = { type = "control.pause" }

[[profiles]]
name = "media"
description = "Simulated media controls"
[[profiles.bindings]]
binding_id = "media_next"
gesture = "SwipeRight"
action = { type = "media.command", media = "next" }
[[profiles.bindings]]
binding_id = "media_prev"
gesture = "SwipeLeft"
action = { type = "media.command", media = "previous" }
[[profiles.bindings]]
binding_id = "media_vol_up"
gesture = "SwipeUp"
action = { type = "media.command", media = "volume_up" }
[[profiles.bindings]]
binding_id = "media_vol_down"
gesture = "SwipeDown"
action = { type = "media.command", media = "volume_down" }
[[profiles.bindings]]
binding_id = "media_play_pause"
gesture = "ClosedFist"
action = { type = "media.command", media = "play_pause" }
"""
        from_toml = load_profiles_toml(toml_text)
        self.assertEqual(from_toml, from_json)
        self.assertEqual(from_toml, source)

    def test_size_limit_enforced(self) -> None:
        huge = " " * (MAX_PROFILE_BYTES + 1)
        with self.assertRaises(ProfileValidationError):
            load_profiles_json(huge)
        with self.assertRaises(ProfileValidationError):
            load_profiles_toml(huge)
        valid_padded = json.dumps(starter_profiles().to_dict())
        valid_padded += " " * (MAX_PROFILE_BYTES + 1 - len(valid_padded))
        with self.assertRaises(ProfileValidationError):
            load_profiles_json(valid_padded)

    def test_duplicate_keys_and_nonfinite_rejected(self) -> None:
        dup_top = (
            '{"schema_version": 1, "schema_version": 1, '
            '"active_profile": "a", "profiles": []}'
        )
        with self.assertRaises(ProfileValidationError):
            load_profiles_json(dup_top)
        dup_nested = (
            '{"schema_version": 1, "active_profile": "a", "profiles": ['
            '{"name": "a", "bindings": [{"binding_id": "b", "gesture": "OpenPalm", '
            '"action": {"type": "mouse.click", "button": "left", "button": "right"}}]}]}'
        )
        with self.assertRaises(ProfileValidationError):
            load_profiles_json(dup_nested)
        for token in ("NaN", "Infinity", "-Infinity"):
            doc = (
                '{"schema_version": 1, "active_profile": "a", "profiles": ['
                '{"name": "a", "bindings": [{"binding_id": "b", "gesture": "OpenPalm", '
                f'"min_confidence": {token}, '
                '"action": {"type": "control.pause"}}]}]}'
            )
            with self.subTest(token=token):
                with self.assertRaises(ProfileValidationError):
                    load_profiles_json(doc)

    def test_nesting_limits_and_recursion_bombs(self) -> None:
        with self.assertRaises(ProfileValidationError):
            load_profiles_json("[" * 5000 + "]" * 5000)
        deep_obj = '{"a":' * 200 + "1" + "}" * 200
        with self.assertRaises(ProfileValidationError):
            load_profiles_json(deep_obj)
        nested: object = {"v": 1}
        for _ in range(50):
            nested = {"n": nested}
        with self.assertRaises(ProfileValidationError):
            load_profiles_data({"schema_version": 1, "active_profile": "a", "profiles": nested})
        bomb: object = 1
        for _ in range(30_000):
            bomb = {"k": bomb}
        with self.assertRaises(ProfileValidationError):
            migrate_profile_dict({"schema_version": 1, "profiles": bomb})

    def test_bad_syntax_and_versions_wrapped(self) -> None:
        with self.assertRaises(ProfileValidationError):
            load_profiles_json("{not valid json")
        with self.assertRaises(ProfileValidationError):
            load_profiles_toml("schema_version = = 1")
        with self.assertRaises(ProfileValidationError) as ctx:
            migrate_profile_dict({"schema_version": 2})
        self.assertEqual(ctx.exception.reason, "unsupported_schema_version")
        with self.assertRaises(ProfileValidationError) as ctx2:
            load_profiles_data(
                {"schema_version": 99, "active_profile": "a", "profiles": []}
            )
        self.assertEqual(ctx2.exception.reason, "unsupported_schema_version")

    def test_load_profiles_file_rules_and_no_writes(self) -> None:
        ps = starter_profiles()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            jpath = root / "profiles.json"
            tpath = root / "profiles.toml"
            jpath.write_text(json.dumps(ps.to_dict()), encoding="utf-8")
            self.assertEqual(load_profiles_file(jpath), ps)
            self.assertEqual(load_profiles_file(str(jpath)), ps)

            tpath.write_text('schema_version = 1\nactive_profile = "default"\n', encoding="utf-8")
            with self.assertRaises(ProfileValidationError):
                load_profiles_file(tpath)

            bad_ext = root / "profiles.txt"
            bad_ext.write_text(json.dumps(ps.to_dict()), encoding="utf-8")
            with self.assertRaises(ProfileValidationError):
                load_profiles_file(bad_ext)
            with self.assertRaises(ProfileValidationError):
                load_profiles_file(root / "missing.json")
            with self.assertRaises(ProfileValidationError):
                load_profiles_file(root)
            with self.assertRaises(ProfileValidationError):
                load_profiles_file("bad\x00.json")

            big = root / "big.json"
            big.write_bytes(b" " * (MAX_PROFILE_BYTES + 10))
            from unittest import mock

            with mock.patch.object(
                Path, "read_bytes", side_effect=AssertionError("must not read")
            ):
                with self.assertRaises(ProfileValidationError):
                    load_profiles_file(big)

            raw_bad_utf8 = root / "badutf.json"
            raw_bad_utf8.write_bytes(b'{"schema_version": "\xff"}')
            with self.assertRaises(ProfileValidationError):
                load_profiles_file(raw_bad_utf8)

            before = sorted(p.name for p in root.iterdir())
            load_profiles_file(jpath)
            after = sorted(p.name for p in root.iterdir())
            self.assertEqual(before, after)


class StarterProfileTests(unittest.TestCase):
    def test_starter_profiles_shape(self) -> None:
        ps = starter_profiles()
        self.assertEqual(ps.active_profile, "default")
        names = [p.name for p in ps.profiles]
        self.assertEqual(names, ["default", "presentation", "media"])
        self.assertEqual(ps.get("default").bindings, ())
        self.assertEqual(len(ps.get("presentation").bindings), 3)
        self.assertEqual(len(ps.get("media").bindings), 5)
        self.assertEqual(load_profiles_json(json.dumps(ps.to_dict())), ps)


class TriggerStateTests(unittest.TestCase):
    def test_only_static_recognized_triggers(self) -> None:
        engine, clk, rec = activated_engine(
            (binding("open", gesture="OpenPalm", action=ActionSpec.click("left")),)
        )
        ts = clk.us()
        for state in ("Started", "Held", "Released", "Completed", "Invalidated"):
            with self.subTest(state=state):
                out = engine.process_events(
                    [make_trigger("OpenPalm", state=state, timestamp_us=ts)]
                )
                self.assertEqual(len(out), 1)
                self.assertEqual(out[0].outcome, "ignored")
                self.assertEqual(out[0].reason, "not_trigger_state")
                self.assertEqual(rec.records, ())

        out = engine.process_events([make_trigger("OpenPalm", state="Recognized", timestamp_us=ts)])
        self.assertEqual([d.outcome for d in out], ["simulated"])
        self.assertEqual(len(rec.records), 1)
        self.assertEqual(rec.records[0].action, ActionSpec.click("left"))

    def test_only_dynamic_completed_triggers(self) -> None:
        engine, clk, rec = activated_engine(
            (binding("sw", gesture="SwipeRight", action=ActionSpec.click("right")),)
        )
        ts = clk.us()
        for state in ("Started", "Recognized", "Held", "Released", "Invalidated"):
            out = engine.process_events([make_trigger("SwipeRight", state=state, timestamp_us=ts)])
            self.assertEqual(out[0].reason, "not_trigger_state")
        self.assertEqual(rec.records, ())

        out = engine.process_events(
            [make_trigger("SwipeRight", state="Completed", timestamp_us=ts)]
        )
        self.assertEqual(out[0].outcome, "simulated")
        self.assertEqual(len(rec.records), 1)

    def test_static_release_pair_no_double_or_premature_fire(self) -> None:
        engine, clk, rec = activated_engine(
            (binding("fist", gesture="ClosedFist", action=ActionSpec.key_combo(("enter",))),)
        )
        ts = clk.us()
        events = [
            make_trigger("ClosedFist", state="Started", timestamp_us=ts),
            make_trigger("ClosedFist", state="Recognized", timestamp_us=ts + 33_000),
            make_trigger("ClosedFist", state="Held", timestamp_us=ts + 66_000),
            make_trigger("ClosedFist", state="Released", timestamp_us=ts + 100_000),
            make_trigger("ClosedFist", state="Completed", timestamp_us=ts + 100_000),
        ]
        engine.process_events(events)
        self.assertEqual(len(rec.records), 1)

    def test_thumbs_up_contract_supported(self) -> None:
        engine, _, rec = activated_engine(
            (binding("th", gesture="ThumbsUp", action=ActionSpec.media_command("volume_up")),)
        )
        out = engine.process_events([make_trigger("ThumbsUp", timestamp_us=10_000_000_000)])
        self.assertEqual(out[0].outcome, "simulated")
        self.assertEqual(len(rec.records), 1)


class SafetyStateMachineTests(unittest.TestCase):
    def test_arm_and_activate_transitions(self) -> None:
        engine = GestureActionEngine(starter_profiles())
        self.assertEqual(engine.state, ActionEngineState.INITIALIZING)
        self.assertFalse(engine.activate())
        self.assertTrue(engine.arm())
        self.assertEqual(engine.state, ActionEngineState.ARMED)
        self.assertTrue(engine.activate())
        self.assertEqual(engine.state, ActionEngineState.ACTIVE)

        self.assertFalse(engine.arm())
        self.assertTrue(engine.pause())
        self.assertEqual(engine.state, ActionEngineState.PAUSED)
        self.assertFalse(engine.activate())
        self.assertTrue(engine.arm())
        self.assertEqual(engine.state, ActionEngineState.ARMED)
        self.assertTrue(engine.activate())

    def test_permission_required_flow(self) -> None:
        engine = GestureActionEngine()
        self.assertTrue(engine.mark_permission_required())
        self.assertEqual(engine.state, ActionEngineState.PERMISSION_REQUIRED)
        self.assertTrue(engine.arm())
        self.assertEqual(engine.state, ActionEngineState.ARMED)

    def test_arm_disallowed_from_tracking_lost_correction1(self) -> None:
        engine, clk, _ = activated_engine(())
        self.assertTrue(engine.mark_tracking_lost())
        self.assertEqual(engine.state, ActionEngineState.TRACKING_LOST)
        clk.advance(30.0)
        self.assertFalse(engine.arm())
        self.assertEqual(engine.state, ActionEngineState.TRACKING_LOST)
        self.assertFalse(engine.activate())
        self.assertEqual(engine.state, ActionEngineState.TRACKING_LOST)

        self.assertFalse(engine.emergency_latched)
        self.assertTrue(engine.notify_tracking_recovered())
        self.assertEqual(engine.state, ActionEngineState.ARMED)
        self.assertNotEqual(engine.state, ActionEngineState.ACTIVE)
        self.assertTrue(engine.arm())
        self.assertEqual(engine.state, ActionEngineState.ARMED)

    def test_notify_tracking_recovered_rules(self) -> None:
        engine, _, _ = activated_engine(())
        self.assertFalse(engine.notify_tracking_recovered())
        self.assertEqual(engine.state, ActionEngineState.ACTIVE)
        engine.pause()
        self.assertFalse(engine.notify_tracking_recovered())
        self.assertEqual(engine.state, ActionEngineState.PAUSED)
        self.assertFalse(engine.mark_tracking_lost())
        self.assertEqual(engine.state, ActionEngineState.PAUSED)
        self.assertTrue(engine.arm())
        self.assertTrue(engine.mark_tracking_lost())
        self.assertEqual(engine.state, ActionEngineState.TRACKING_LOST)
        self.assertTrue(engine.notify_tracking_recovered())
        self.assertEqual(engine.state, ActionEngineState.ARMED)

    def test_emergency_stop_from_every_state_and_latch_persistence(self) -> None:
        for target in ActionEngineState:
            with self.subTest(target=target):
                engine = GestureActionEngine()
                if target is ActionEngineState.PERMISSION_REQUIRED:
                    engine.mark_permission_required()
                elif target is ActionEngineState.ARMED:
                    engine.arm()
                elif target is ActionEngineState.ACTIVE:
                    engine.arm()
                    engine.activate()
                elif target is ActionEngineState.PAUSED:
                    engine.pause()
                elif target is ActionEngineState.TRACKING_LOST:
                    engine.arm()
                    engine.mark_tracking_lost()
                elif target is ActionEngineState.STOPPED:
                    engine.stop()
                elif target is ActionEngineState.ERROR:
                    engine.mark_error()
                self.assertEqual(engine.state, target)

                engine.emergency_stop("test_emergency")
                self.assertEqual(engine.state, ActionEngineState.PAUSED)
                self.assertTrue(engine.emergency_latched)
                self.assertFalse(engine.arm())
                self.assertFalse(engine.activate())
                self.assertFalse(engine.notify_tracking_recovered())

                engine.stop()
                self.assertEqual(engine.state, ActionEngineState.STOPPED)
                self.assertTrue(engine.emergency_latched, "STOPPED must not clear latch")
                self.assertFalse(engine.arm())

                self.assertFalse(engine.clear_emergency())
                engine.emergency_stop("re_pause")
                self.assertTrue(engine.clear_emergency())
                self.assertFalse(engine.emergency_latched)
                self.assertEqual(engine.state, ActionEngineState.PAUSED)
                self.assertTrue(engine.arm())
                self.assertTrue(engine.activate())

    def test_clear_emergency_only_from_paused_and_never_resumes(self) -> None:
        engine, _, _ = activated_engine((binding("b"),))
        self.assertFalse(engine.clear_emergency())
        self.assertEqual(engine.state, ActionEngineState.ACTIVE)
        engine.emergency_stop()
        self.assertTrue(engine.emergency_latched)
        self.assertTrue(engine.clear_emergency())
        self.assertEqual(engine.state, ActionEngineState.PAUSED)
        self.assertFalse(engine.emergency_latched)
        out = engine.process_events([make_trigger(timestamp_us=10_000_000_000)])
        self.assertEqual(out[0].reason, "not_active")

    def test_stop_and_mark_error(self) -> None:
        engine, clk, _ = activated_engine(
            (binding("b", action=ActionSpec.key_combo(("a",))),)
        )
        engine.stop()
        self.assertEqual(engine.state, ActionEngineState.STOPPED)
        self.assertFalse(engine.arm())
        self.assertFalse(engine.pause())
        out = engine.process_events([make_trigger(timestamp_us=clk.us())])
        self.assertEqual(out[0].reason, "not_active")

        engine2, clk2, _ = activated_engine(
            (binding("b", action=ActionSpec.key_combo(("a",))),)
        )
        self.assertTrue(engine2.mark_error())
        self.assertEqual(engine2.state, ActionEngineState.ERROR)
        out2 = engine2.process_events([make_trigger(timestamp_us=clk2.us())])
        self.assertEqual(out2[0].reason, "not_active")

    def test_select_profile_contract_correction3(self) -> None:
        extra = profile("media", (binding("m1", gesture="ClosedFist"),))
        engine, clk, _ = activated_engine((), extra_profiles=(extra,))
        self.assertTrue(hasattr(GestureActionEngine, "select_profile"))

        for prep in ("initializing", "paused", "armed", "active"):
            ps = ProfileSet(active_profile="default", profiles=(profile(), extra))
            eng = GestureActionEngine(ps)
            if prep == "paused":
                eng.arm()
                eng.pause()
            elif prep == "armed":
                eng.arm()
            elif prep == "active":
                eng.arm()
                eng.activate()
            self.assertEqual(
                eng.state.value,
                {"initializing": "INITIALIZING", "paused": "PAUSED",
                 "armed": "ARMED", "active": "ACTIVE"}[prep],
            )
            before_state = eng.state
            self.assertTrue(eng.select_profile("media"))
            self.assertEqual(eng.active_profile.name, "media")
            self.assertIs(eng.state, before_state)
            self.assertFalse(eng.select_profile("unknown"))
            self.assertFalse(eng.select_profile(None))
            self.assertEqual(eng.active_profile.name, "media")

        engine.emergency_stop()
        self.assertTrue(engine.select_profile("media"))
        self.assertTrue(engine.emergency_latched)
        self.assertEqual(engine.state, ActionEngineState.PAUSED)
        reasons = [d.reason for d in engine.audit_log]
        self.assertIn("profile_selected", reasons)

    def test_select_profile_preserves_cooldown_and_resume_guard(self) -> None:
        extra = profile("other", ())
        engine, clk, rec = activated_engine(
            (binding("b1", gesture="OpenPalm", action=ActionSpec.key_combo(("a",))),),
            extra_profiles=(extra,),
            gate=SafetyGateConfig(global_min_interval_us=0, resume_guard_us=250_000),
        )
        clk.advance(0.25)
        ts = clk.us()
        first = engine.process_events([make_trigger("OpenPalm", timestamp_us=ts)])
        self.assertEqual(first[0].outcome, "simulated")
        self.assertTrue(engine.select_profile("other"))
        self.assertTrue(engine.select_profile("default"))
        out = engine.process_events([make_trigger("OpenPalm", timestamp_us=ts + 1000)])
        self.assertEqual(out[0].reason, "cooldown_active")
        self.assertEqual(len(rec.records), 1)

    def test_apply_profiles_transactional(self) -> None:
        engine, clk, _ = activated_engine(
            (binding("b1", gesture="OpenPalm", action=ActionSpec.key_combo(("a",))),)
        )
        ts = clk.us()
        engine.process_events([make_trigger("OpenPalm", timestamp_us=ts)])
        engine.emergency_stop("keep_latch")
        prev_profiles = engine.profile_names
        prev_active = engine.active_profile.name
        prev_cooldowns = dict(engine._cooldowns)

        new_ps = ProfileSet(
            active_profile="fresh",
            profiles=(profile("fresh", ()), profile("second", ())),
        )
        with self.assertRaises(ProfileValidationError):
            engine.apply_profiles(new_ps, activate_name="not_there")
        with self.assertRaises(ProfileValidationError):
            engine.apply_profiles("not a profile set")
        self.assertEqual(engine.profile_names, prev_profiles)
        self.assertEqual(engine.active_profile.name, prev_active)
        self.assertTrue(engine.emergency_latched)
        self.assertEqual(engine._cooldowns, prev_cooldowns)

        engine.apply_profiles(new_ps)
        self.assertEqual(engine.profile_names, ("fresh", "second"))
        self.assertEqual(engine.active_profile.name, "fresh")
        self.assertEqual(engine.state, ActionEngineState.PAUSED)
        self.assertTrue(engine.emergency_latched)
        self.assertEqual(engine._cooldowns, prev_cooldowns)

    def test_reset_never_clears_latch_or_cooldowns(self) -> None:
        engine, clk, rec = activated_engine(
            (binding("b1", gesture="OpenPalm", action=ActionSpec.key_combo(("a",))),)
        )
        ts = clk.us()
        engine.process_events([make_trigger("OpenPalm", timestamp_us=ts)])
        self.assertEqual(len(rec.records), 1)
        engine.reset()
        engine.emergency_stop("latched")
        engine.reset()
        self.assertTrue(engine.emergency_latched)
        self.assertEqual(engine.state, ActionEngineState.PAUSED)
        self.assertTrue(engine.clear_emergency())
        self.assertTrue(engine.arm())
        self.assertTrue(engine.activate())
        out = engine.process_events([make_trigger("OpenPalm", timestamp_us=ts + 1000)])
        self.assertEqual(out[0].reason, "cooldown_active")


class CooldownRateFreshnessTests(unittest.TestCase):
    def test_cooldown_boundary_and_no_extension_on_reject(self) -> None:
        engine, clk, rec = activated_engine(
            (
                binding(
                    "b1",
                    gesture="OpenPalm",
                    action=ActionSpec.key_combo(("a",)),
                    cooldown_us=250_000,
                ),
            )
        )
        ts = clk.us()
        first = engine.process_events([make_trigger(timestamp_us=ts)])
        self.assertEqual(first[0].outcome, "simulated")
        clk.advance(0.0625)
        out = engine.process_events([make_trigger(timestamp_us=clk.us())])
        self.assertEqual(out[0].reason, "cooldown_active")
        clk.advance(0.0625)
        out2 = engine.process_events([make_trigger(timestamp_us=clk.us())])
        self.assertEqual(out2[0].reason, "cooldown_active")
        clk.advance(0.125)
        out3 = engine.process_events([make_trigger(timestamp_us=clk.us())])
        self.assertEqual(out3[0].outcome, "simulated")
        self.assertEqual(len(rec.records), 2)

    def test_cooldown_keyed_by_gesture_and_action_not_binding_id(self) -> None:
        alt = profile(
            "alt",
            (
                binding(
                    "different_id",
                    gesture="OpenPalm",
                    action=ActionSpec.key_combo(("a",)),
                    cooldown_us=250_000,
                ),
            ),
        )
        engine, clk, _ = activated_engine(
            (
                binding(
                    "orig_id",
                    gesture="OpenPalm",
                    action=ActionSpec.key_combo(("a",)),
                    cooldown_us=250_000,
                ),
            ),
            extra_profiles=(alt,),
        )
        ts = clk.us()
        engine.process_events([make_trigger("OpenPalm", timestamp_us=ts)])
        engine.select_profile("alt")
        out = engine.process_events([make_trigger("OpenPalm", timestamp_us=clk.us())])
        self.assertEqual(out[0].reason, "cooldown_active")

    def test_global_interval_across_different_gestures(self) -> None:
        engine, clk, rec = activated_engine(
            (
                binding("b1", gesture="OpenPalm", action=ActionSpec.key_combo(("a",))),
                binding("b2", gesture="ClosedFist", action=ActionSpec.key_combo(("b",))),
            ),
            gate=SafetyGateConfig(global_min_interval_us=125_000, resume_guard_us=0),
        )
        out1 = engine.process_events([make_trigger("OpenPalm", timestamp_us=clk.us())])
        out2 = engine.process_events([make_trigger("ClosedFist", timestamp_us=clk.us() + 1000)])
        self.assertEqual(out1[0].outcome, "simulated")
        self.assertEqual(out2[0].reason, "rate_limited")
        clk.advance(0.125)
        out3 = engine.process_events([make_trigger("ClosedFist", timestamp_us=clk.us())])
        self.assertEqual(out3[0].outcome, "simulated")
        self.assertEqual(len(rec.records), 2)

    def test_resume_guard_applied_on_every_activation(self) -> None:
        engine, clk, rec = activated_engine(
            (binding("b1", gesture="OpenPalm", action=ActionSpec.key_combo(("a",))),),
            gate=SafetyGateConfig(global_min_interval_us=0, resume_guard_us=500_000),
        )
        self.assertEqual(
            engine.process_events([make_trigger(timestamp_us=clk.us())])[0].reason,
            "resume_guard",
        )
        clk.advance(0.25)
        self.assertEqual(
            engine.process_events([make_trigger(timestamp_us=clk.us())])[0].reason,
            "resume_guard",
        )
        clk.advance(0.25)
        self.assertEqual(
            engine.process_events([make_trigger(timestamp_us=clk.us())])[0].outcome,
            "simulated",
        )
        engine.pause()
        engine.arm()
        clk.advance(10.0)
        engine.activate()
        self.assertEqual(
            engine.process_events([make_trigger(timestamp_us=clk.us())])[0].reason,
            "resume_guard",
        )
        self.assertEqual(len(rec.records), 1)

    def test_batch_limit_orders_by_confidence_and_allows_max(self) -> None:
        bindings = tuple(
            binding(f"b{i}", gesture=g, action=ActionSpec.key_combo((k,)), min_confidence=0.5)
            for i, (g, k) in enumerate(
                [
                    ("OpenPalm", "a"),
                    ("ClosedFist", "b"),
                    ("Pinch", "c"),
                    ("IndexPointing", "d"),
                ]
            )
        )
        engine, clk, rec = activated_engine(
            bindings,
            gate=SafetyGateConfig(
                global_min_interval_us=0, resume_guard_us=0, max_actions_per_batch=2
            ),
        )
        ts = clk.us()
        events = [
            make_trigger("OpenPalm", confidence=0.7, timestamp_us=ts),
            make_trigger("ClosedFist", confidence=0.95, timestamp_us=ts),
            make_trigger("Pinch", confidence=0.8, timestamp_us=ts),
            make_trigger("IndexPointing", confidence=0.9, timestamp_us=ts),
        ]
        out = engine.process_events(events)
        simulated = [d for d in out if d.outcome == "simulated"]
        batch_limited = [d for d in out if d.reason == "batch_limit"]
        self.assertEqual(len(simulated), 2)
        self.assertEqual(len(batch_limited), 2)
        self.assertEqual([i.trigger.gesture for i in rec.records], ["ClosedFist", "IndexPointing"])

    def test_same_packet_timestamp_two_categories_both_dispatch(self) -> None:
        engine, clk, rec = activated_engine(
            (
                binding("s", gesture="OpenPalm", action=ActionSpec.key_combo(("a",))),
                binding("d", gesture="SwipeRight", action=ActionSpec.click("left")),
            ),
            gate=SafetyGateConfig(
                global_min_interval_us=0, resume_guard_us=0, max_actions_per_batch=2
            ),
        )
        ts = clk.us()
        out = engine.process_events(
            [
                make_trigger("OpenPalm", timestamp_us=ts),
                make_trigger("SwipeRight", timestamp_us=ts),
            ]
        )
        self.assertEqual([d.outcome for d in out], ["simulated", "simulated"])
        self.assertEqual(len(rec.records), 2)

    def test_event_freshness_boundaries(self) -> None:
        engine, clk, _ = activated_engine(
            (binding("b1", gesture="OpenPalm", action=ActionSpec.key_combo(("a",))),)
        )
        now_us = clk.us()
        ok_old = now_us - 250_000
        self.assertEqual(
            engine.process_events([make_trigger(timestamp_us=ok_old)])[0].outcome, "simulated"
        )
        ok_future = now_us + 250_000
        out_future = engine.process_events([make_trigger(timestamp_us=ok_future)])
        self.assertEqual(out_future[0].reason, "cooldown_active")

        engine2, clk2, _ = activated_engine(
            (binding("b1", gesture="OpenPalm", action=ActionSpec.key_combo(("a",))),)
        )
        now2 = clk2.us()
        stale = engine2.process_events([make_trigger(timestamp_us=now2 - 250_001)])
        self.assertEqual(stale[0].reason, "stale_event")
        fut = engine2.process_events([make_trigger(timestamp_us=now2 + 250_001)])
        self.assertEqual(fut[0].reason, "future_event")
        still_ok = engine2.process_events([make_trigger(timestamp_us=now2)])
        self.assertEqual(still_ok[0].outcome, "simulated")

    def test_correction4_default_clock_matches_worker_monotonic_ns(self) -> None:
        cfg = SafetyGateConfig(global_min_interval_us=0, resume_guard_us=0)
        ps = ProfileSet(
            active_profile="default",
            profiles=(
                profile(
                    "default",
                    (binding("b", action=ActionSpec.key_combo(("a",))),),
                ),
            ),
        )
        engine = GestureActionEngine(ps, gate_config=cfg)
        engine.arm()
        engine.activate()
        mono_us = time.monotonic_ns() // 1000
        out = engine.process_events([make_trigger(timestamp_us=mono_us)])
        self.assertEqual(out[0].outcome, "simulated")

        wall_us = int(time.time() * 1_000_000)
        out_wall = engine.process_events([make_trigger(timestamp_us=wall_us)])
        self.assertEqual(out_wall[0].reason, "future_event")

        clk = FakeClock(50.0)
        engine2 = GestureActionEngine(ps, gate_config=cfg, now=clk.now)
        engine2.arm()
        engine2.activate()
        out2 = engine2.process_events([make_trigger(timestamp_us=clk.us())])
        self.assertEqual(out2[0].outcome, "simulated")


class ExecutionAndAuditTests(unittest.TestCase):
    def test_default_executor_is_recording_and_intent_shape(self) -> None:
        ps = ProfileSet(
            active_profile="default",
            profiles=(profile("default", (binding("b1", action=ActionSpec.click("right")),)),),
        )
        engine = GestureActionEngine(
            ps,
            gate_config=SafetyGateConfig(resume_guard_us=0),
            timestamp_now_us=lambda: 10_000_000_000,
        )
        self.assertIsInstance(engine.executor, RecordingActionExecutor)
        engine.arm()
        engine.activate()
        trig = make_trigger()
        engine.process_events([trig])
        ex = engine.executor
        self.assertIsInstance(ex, RecordingActionExecutor)
        self.assertEqual(len(ex.records), 1)
        intent = ex.records[0]
        self.assertEqual(intent.profile, "default")
        self.assertEqual(intent.binding_id, "b1")
        self.assertEqual(intent.trigger, trig)
        json.dumps(intent.to_dict())
        self.assertTrue(engine.audit_log[-1].simulated)
        self.assertEqual(engine.audit_log[-1].outcome, "simulated")

    def test_recording_executor_bounded_and_close(self) -> None:
        ex = RecordingActionExecutor(max_records=3)
        self.assertEqual(ex.capabilities(), {"key.combo", "mouse.click", "media.command"})
        trig = make_trigger()
        intent = ActionIntent("default", "b", ActionSpec.click("left"), trig)
        for _ in range(5):
            res = ex.execute(intent)
            self.assertTrue(res.ok and res.simulated)
        self.assertEqual(len(ex.records), 3)
        self.assertEqual(ex.total_count, 5)
        ex.close()
        self.assertFalse(ex.execute(intent).ok)

    def test_capability_unavailable_never_falls_back(self) -> None:
        class LimitedExecutor(ActionExecutor):
            def __init__(self) -> None:
                self.called = []

            def capabilities(self) -> frozenset[str]:
                return frozenset({"key.combo"})

            def execute(self, intent: ActionIntent) -> ActionResult:
                self.called.append(intent)
                return ActionResult(ok=True, simulated=True, detail="ok")

        ex = LimitedExecutor()
        engine, clk, _ = activated_engine(
            (binding("b", gesture="OpenPalm", action=ActionSpec.click("left")),),
            executor=ex,
        )
        out = engine.process_events([make_trigger(timestamp_us=clk.us())])
        self.assertEqual(out[0].outcome, "rejected")
        self.assertEqual(out[0].reason, "capability_unavailable")
        self.assertEqual(ex.called, [])

    def test_executor_refused_does_not_record_cooldown(self) -> None:
        class FlakyOnceExecutor(ActionExecutor):
            def __init__(self) -> None:
                self.calls = 0

            def capabilities(self) -> frozenset[str]:
                return frozenset({"key.combo"})

            def execute(self, intent: ActionIntent) -> ActionResult:
                self.calls += 1
                if self.calls == 1:
                    return ActionResult(ok=False, simulated=True, detail="temporary")
                return ActionResult(ok=True, simulated=True, detail="ok")

        ex = FlakyOnceExecutor()
        engine, clk, _ = activated_engine(
            (binding("b", action=ActionSpec.key_combo(("a",))),),
            executor=ex,
        )
        ts = clk.us()
        out1 = engine.process_events([make_trigger(timestamp_us=ts)])
        out2 = engine.process_events([make_trigger(timestamp_us=ts)])
        self.assertEqual(out1[0].reason, "executor_refused")
        self.assertEqual(out2[0].outcome, "simulated")
        self.assertEqual(ex.calls, 2)

    def test_executor_exception_fails_closed_to_paused(self) -> None:
        class BoomExecutor(ActionExecutor):
            def __init__(self) -> None:
                self.calls = 0

            def capabilities(self) -> frozenset[str]:
                return frozenset({"key.combo"})

            def execute(self, intent: ActionIntent) -> ActionResult:
                self.calls += 1
                raise RuntimeError("secret detail should not leak")

        ex = BoomExecutor()
        engine, clk, _ = activated_engine(
            (binding("b", action=ActionSpec.key_combo(("a",))),),
            executor=ex,
        )
        out1 = engine.process_events([make_trigger(timestamp_us=clk.us())])
        self.assertEqual(out1[0].outcome, "rejected")
        self.assertEqual(out1[0].reason, "executor_error")
        self.assertEqual(out1[0].detail, "RuntimeError")
        self.assertNotIn("secret", out1[0].detail)
        self.assertEqual(engine.state, ActionEngineState.PAUSED)
        self.assertFalse(engine.emergency_latched)

        out2 = engine.process_events([make_trigger(timestamp_us=clk.us() + 1000)])
        self.assertEqual(out2[0].reason, "not_active")
        self.assertEqual(ex.calls, 1)

    def test_capabilities_exception_and_bad_result_fail_closed(self) -> None:
        class BadCapExecutor(ActionExecutor):
            def capabilities(self) -> frozenset[str]:
                raise RuntimeError("cap fail")

            def execute(self, intent: ActionIntent) -> ActionResult:
                raise AssertionError("should not be called")

        engine, clk, _ = activated_engine(
            (binding("b", action=ActionSpec.key_combo(("a",))),),
            executor=BadCapExecutor(),
        )
        out = engine.process_events([make_trigger(timestamp_us=clk.us())])
        self.assertEqual(out[0].reason, "executor_error")
        self.assertEqual(engine.state, ActionEngineState.PAUSED)

        class BadReturnExecutor(ActionExecutor):
            def capabilities(self) -> frozenset[str]:
                return frozenset({"key.combo"})

            def execute(self, intent: ActionIntent) -> ActionResult:
                return "not a result"

        engine2, clk2, _ = activated_engine(
            (binding("b", action=ActionSpec.key_combo(("a",))),),
            executor=BadReturnExecutor(),
        )
        out2 = engine2.process_events([make_trigger(timestamp_us=clk2.us())])
        self.assertEqual(out2[0].reason, "executor_error")
        self.assertEqual(engine2.state, ActionEngineState.PAUSED)

    def test_control_pause_fast_path(self) -> None:
        engine, clk, rec = activated_engine(
            (
                binding(
                    "pause_b",
                    gesture="OpenPalm",
                    action=ActionSpec.pause(),
                    min_confidence=0.8,
                ),
                binding("act_b", gesture="SwipeRight", action=ActionSpec.click("left")),
            ),
            gate=SafetyGateConfig(global_min_interval_us=10_000_000, resume_guard_us=5_000_000),
        )
        ts = clk.us()
        low = engine.process_events(
            [make_trigger("OpenPalm", state="Recognized", confidence=0.7, timestamp_us=ts)]
        )
        self.assertEqual(low[0].reason, "low_confidence")
        self.assertEqual(engine.state, ActionEngineState.ACTIVE)

        started = engine.process_events(
            [make_trigger("OpenPalm", state="Started", confidence=0.99, timestamp_us=ts)]
        )
        self.assertEqual(started[0].reason, "not_trigger_state")
        self.assertEqual(engine.state, ActionEngineState.ACTIVE)

        engine.pause()
        engine.arm()
        engine.activate()
        paused = engine.process_events(
            [make_trigger("OpenPalm", state="Recognized", confidence=0.95, timestamp_us=ts)]
        )
        self.assertEqual(paused[0].outcome, "executed")
        self.assertEqual(paused[0].reason, "control_pause")
        self.assertFalse(paused[0].simulated)
        self.assertEqual(engine.state, ActionEngineState.PAUSED)
        self.assertEqual(rec.records, ())

        engine.emergency_stop("latched")
        again = engine.process_events(
            [make_trigger("OpenPalm", state="Recognized", confidence=0.95, timestamp_us=ts)]
        )
        self.assertEqual(again[0].reason, "control_pause")
        self.assertTrue(engine.emergency_latched)
        self.assertEqual(engine.state, ActionEngineState.PAUSED)

    def test_control_pause_bypasses_cooldown_and_cancels_batch_limit(self) -> None:
        engine, clk, _ = activated_engine(
            (binding("pause_b", gesture="OpenPalm", action=ActionSpec.pause()),),
            gate=SafetyGateConfig(
                global_min_interval_us=0, resume_guard_us=0, max_actions_per_batch=1
            ),
        )
        ts = clk.us()
        engine.arm()
        engine.activate()
        for _ in range(3):
            out = engine.process_events([make_trigger("OpenPalm", timestamp_us=ts)])
            self.assertEqual(out[0].reason, "control_pause")
            engine.arm()
            engine.activate()

    def test_profile_activate_non_reentrant_and_post_batch(self) -> None:
        pa = profile(
            "pa",
            (
                binding("sw_a", gesture="ClosedFist", action=ActionSpec.profile("pb")),
                binding("key_a", gesture="OpenPalm", action=ActionSpec.key_combo(("a",))),
            ),
        )
        pb = profile(
            "pb",
            (binding("key_b", gesture="OpenPalm", action=ActionSpec.key_combo(("b",))),),
        )
        engine, clk, rec = activated_engine(
            pa.bindings,
            extra_profiles=(pb,),
            active_profile="pa",
            base_profile_name="pa",
        )
        ts = clk.us()
        out = engine.process_events(
            [
                make_trigger("ClosedFist", confidence=0.99, timestamp_us=ts),
                make_trigger("OpenPalm", confidence=0.90, timestamp_us=ts),
            ]
        )
        self.assertEqual(len(rec.records), 1)
        self.assertEqual(rec.records[0].action, ActionSpec.key_combo(("a",)))
        self.assertEqual(engine.active_profile.name, "pb")
        self.assertIn("profile_activated", [d.reason for d in out])
        activated_rec = [d for d in out if d.reason == "profile_activated"][0]
        self.assertEqual(activated_rec.outcome, "executed")
        self.assertFalse(activated_rec.simulated)

        clk.advance(1.0)
        engine.process_events([make_trigger("OpenPalm", timestamp_us=clk.us())])
        self.assertEqual(rec.records[-1].action, ActionSpec.key_combo(("b",)))

    def test_profile_activate_gates_and_cancellation(self) -> None:
        pa = profile(
            "pa",
            (
                binding("sw_a", gesture="ClosedFist", action=ActionSpec.profile("pb")),
                binding("sw_c", gesture="Pinch", action=ActionSpec.profile("pc")),
                binding("p_b", gesture="OpenPalm", action=ActionSpec.pause()),
            ),
        )
        pb = profile("pb", ())
        pc = profile("pc", ())
        engine, clk, _ = activated_engine(
            pa.bindings,
            extra_profiles=(pb, pc),
            active_profile="pa",
            base_profile_name="pa",
        )
        ts = clk.us()

        engine.pause()
        out_not_active = engine.process_events([make_trigger("ClosedFist", timestamp_us=ts)])
        self.assertEqual(out_not_active[0].outcome, "ignored")
        self.assertEqual(out_not_active[0].reason, "profile_switch_not_allowed")
        self.assertEqual(engine.active_profile.name, "pa")

        engine.arm()
        engine.activate()
        out_cancel = engine.process_events(
            [
                make_trigger("ClosedFist", confidence=0.99, timestamp_us=ts),
                make_trigger("OpenPalm", confidence=0.80, timestamp_us=ts),
            ]
        )
        self.assertEqual(engine.active_profile.name, "pa")
        self.assertEqual(engine.state, ActionEngineState.PAUSED)
        self.assertIn("profile_switch_cancelled", [d.reason for d in out_cancel])

        engine.arm()
        engine.activate()
        out_busy = engine.process_events(
            [
                make_trigger("ClosedFist", confidence=0.99, timestamp_us=ts),
                make_trigger("Pinch", confidence=0.88, timestamp_us=ts),
            ]
        )
        self.assertEqual(engine.active_profile.name, "pb")
        self.assertIn("profile_switch_busy", [d.reason for d in out_busy])
        self.assertNotEqual(engine.active_profile.name, "pc")

    def test_profile_activate_resume_guard_and_latch(self) -> None:
        pa = profile(
            "pa",
            (binding("sw_a", gesture="ClosedFist", action=ActionSpec.profile("pb")),),
        )
        engine, clk, _ = activated_engine(
            pa.bindings,
            extra_profiles=(profile("pb", ()),),
            active_profile="pa",
            base_profile_name="pa",
            gate=SafetyGateConfig(global_min_interval_us=0, resume_guard_us=500_000),
        )
        out = engine.process_events([make_trigger("ClosedFist", timestamp_us=clk.us())])
        self.assertEqual(out[0].reason, "resume_guard")
        self.assertEqual(engine.active_profile.name, "pa")

        clk.advance(1.0)
        engine.emergency_stop("latched")
        out2 = engine.process_events([make_trigger("ClosedFist", timestamp_us=clk.us())])
        self.assertEqual(out2[0].reason, "profile_switch_not_allowed")
        self.assertEqual(engine.active_profile.name, "pa")

    def test_handedness_enabled_and_context_filters(self) -> None:
        engine, clk, rec = activated_engine(
            (
                binding("left_only", gesture="OpenPalm", handedness="Left"),
                binding("off_b", gesture="ClosedFist", enabled=False),
                binding("ctx_b", gesture="Pinch", context="other"),
            )
        )
        ts = clk.us()
        r_out = engine.process_events(
            [make_trigger("OpenPalm", handedness="Right", timestamp_us=ts)]
        )
        self.assertEqual(r_out[0].reason, "handedness_mismatch")
        u_out = engine.process_events(
            [make_trigger("OpenPalm", handedness="Unknown", timestamp_us=ts)]
        )
        self.assertEqual(u_out[0].reason, "handedness_mismatch")
        l_out = engine.process_events(
            [make_trigger("OpenPalm", handedness="Left", timestamp_us=ts)]
        )
        self.assertEqual(l_out[0].outcome, "simulated")

        off_out = engine.process_events([make_trigger("ClosedFist", timestamp_us=ts)])
        self.assertEqual(off_out[0].reason, "binding_disabled")
        ctx_out = engine.process_events([make_trigger("Pinch", timestamp_us=ts)])
        self.assertEqual(ctx_out[0].reason, "no_binding")
        self.assertEqual(len(rec.records), 1)

    def test_disabled_binding_does_not_shadow_enabled_binding(self) -> None:
        engine, clk, rec = activated_engine(
            (
                binding("off", gesture="OpenPalm", enabled=False, action=ActionSpec.click("left")),
                binding(
                    "on",
                    gesture="OpenPalm",
                    handedness="Right",
                    action=ActionSpec.click("right"),
                ),
            )
        )
        out = engine.process_events(
            [make_trigger("OpenPalm", handedness="Right", timestamp_us=clk.us())]
        )
        self.assertEqual(out[0].outcome, "simulated")
        self.assertEqual(rec.records[0].binding_id, "on")

    def test_any_handedness_matches_unknown(self) -> None:
        engine, clk, _ = activated_engine(
            (binding("any", gesture="OpenPalm", handedness="Any"),)
        )
        out = engine.process_events(
            [make_trigger("OpenPalm", handedness="Unknown", timestamp_us=clk.us())]
        )
        self.assertEqual(out[0].outcome, "simulated")

    def test_audit_bounded_callback_and_no_landmarks(self) -> None:
        received = []

        def listener(d: ActionDecision) -> None:
            received.append(d)

        engine, clk, _ = activated_engine(
            (binding("b", action=ActionSpec.key_combo(("a",))),),
            gate=SafetyGateConfig(
                global_min_interval_us=0, resume_guard_us=0, audit_capacity=16
            ),
            on_audit=listener,
        )
        for i in range(40):
            engine.process_events([make_trigger(timestamp_us=clk.us() + i)])
        self.assertEqual(len(engine.audit_log), 16)
        self.assertEqual(len(received), 40)
        last = engine.audit_log[-1].to_dict()
        self.assertNotIn("landmarks", last)
        self.assertNotIn("hands", last)
        json.dumps(last)

        def bad_listener(_d: ActionDecision) -> None:
            raise RuntimeError("listener crash")

        engine2, clk2, rec2 = activated_engine(
            (binding("b", action=ActionSpec.key_combo(("a",))),),
            on_audit=bad_listener,
        )
        out = engine2.process_events([make_trigger(timestamp_us=clk2.us())])
        self.assertEqual(out[0].outcome, "simulated")
        self.assertEqual(len(rec2.records), 1)

    def test_invalid_and_non_iterable_inputs_handled(self) -> None:
        engine, _, _ = activated_engine(())
        out = engine.process_events([{"gesture": "OpenPalm"}, None, 42])
        self.assertEqual([d.reason for d in out], ["invalid_event"] * 3)
        self.assertEqual(out[0].outcome, "rejected")
        out2 = engine.process_events(None)
        self.assertEqual(len(out2), 1)
        self.assertEqual(out2[0].reason, "invalid_event")

    def test_close_idempotent_and_closes_executor(self) -> None:
        engine, clk, rec = activated_engine(
            (binding("b", action=ActionSpec.key_combo(("a",))),)
        )
        engine.close()
        engine.close()
        out = engine.process_events([make_trigger(timestamp_us=clk.us())])
        self.assertEqual(out, [])
        self.assertEqual(rec.records, ())


class DeferredActionExecutor(ActionExecutor):
    is_async = True

    def __init__(self, dispatch_id: str = "d00000001") -> None:
        self.dispatch_id = dispatch_id
        self.calls: list[tuple[ActionIntent, int | None]] = []

    def capabilities(self) -> frozenset[str]:
        return frozenset({"media.command"})

    def execute(
        self, intent: ActionIntent, *, engine_epoch: int | None = None
    ) -> ActionResult:
        self.calls.append((intent, engine_epoch))
        return ActionResult(
            ok=True, simulated=False, detail="queued", dispatch_id=self.dispatch_id
        )

    def refresh_capabilities(self) -> BaseException | None:
        return None

    def close(self) -> None:
        return None


class AsyncDispatchIntegrationTests(unittest.TestCase):
    def test_queued_decision_and_completion_emit_valid_dispatch_id(self) -> None:
        ex = DeferredActionExecutor()
        bindings = (binding("m1", "SwipeRight", ActionSpec.media_command("play_pause")),)
        engine, clk, _ = make_engine(bindings, executor=ex)
        decisions = engine.process_events([make_trigger("SwipeRight", timestamp_us=clk.us())])
        self.assertEqual(len(decisions), 1)
        queued = decisions[0]
        self.assertEqual(queued.outcome, "queued")
        self.assertEqual(queued.dispatch_id, "d00000001")
        self.assertEqual(queued.to_dict()["dispatch_id"], "d00000001")
        self.assertEqual(engine.pending_dispatch_count, 1)
        self.assertEqual(ex.calls[0][1], engine.dispatch_epoch)

        epoch = engine.dispatch_epoch
        out: list[ActionDecision] = []
        accepted = engine.complete_async_action(
            "d00000001",
            None,
            ActionResult(ok=True, simulated=False, detail="played"),
            epoch,
            decisions=out,
        )
        self.assertTrue(accepted)
        self.assertEqual(engine.pending_dispatch_count, 0)
        self.assertEqual(len(out), 1)
        self.assertEqual(out[0].outcome, "executed")
        self.assertEqual(out[0].dispatch_id, "d00000001")
        self.assertEqual(out[0].to_dict()["dispatch_id"], "d00000001")

    def test_duplicate_and_unknown_completions_do_not_mutate_state(self) -> None:
        audit: list[ActionDecision] = []
        ex = DeferredActionExecutor()
        bindings = (binding("m1", "SwipeRight", ActionSpec.media_command("play_pause")),)
        engine, clk, _ = make_engine(bindings, executor=ex, on_audit=audit.append)
        engine.process_events([make_trigger("SwipeRight", timestamp_us=clk.us())])
        epoch = engine.dispatch_epoch
        before = len(audit)
        out: list[ActionDecision] = []
        self.assertTrue(
            engine.complete_async_action(
                "d00000001", None, DispatchCancelled("stale_dispatch"), epoch, decisions=out
            )
        )
        self.assertEqual(out[0].outcome, "cancelled")
        self.assertEqual(engine.pending_dispatch_count, 0)
        self.assertFalse(
            engine.complete_async_action(
                "d00000001", None, ActionResult(ok=True, simulated=False), epoch
            )
        )
        self.assertFalse(
            engine.complete_async_action(
                "missing", None, ActionResult(ok=True, simulated=False), epoch
            )
        )
        self.assertFalse(
            engine.complete_async_action("bad", None, ActionResult(ok=True, simulated=False), 0)
        )
        self.assertEqual(len(audit), before + 1)
        self.assertEqual(engine.state, ActionEngineState.ACTIVE)

    def test_state_invalidation_cancels_ordinary_stale_without_pause(self) -> None:
        ex = DeferredActionExecutor()
        invalidations: list[str] = []
        bindings = (binding("m1", "SwipeRight", ActionSpec.media_command("play_pause")),)
        engine, clk, _ = make_engine(
            bindings,
            executor=ex,
            on_dispatch_invalidation=invalidations.append,
        )
        engine.process_events([make_trigger("SwipeRight", timestamp_us=clk.us())])
        queued_epoch = engine.dispatch_epoch
        self.assertTrue(engine.pause())
        self.assertEqual(invalidations[-1], "state:PAUSED")
        out: list[ActionDecision] = []
        accepted = engine.complete_async_action(
            "d00000001", None, ActionResult(ok=True, simulated=False), queued_epoch,
            decisions=out,
        )
        self.assertTrue(accepted)
        self.assertEqual(out[0].outcome, "cancelled")
        self.assertEqual(out[0].reason, "stale_completion")
        self.assertEqual(engine.state, ActionEngineState.PAUSED)
        self.assertFalse(engine.executor_backend_invalidated)

    def test_stale_fatal_completion_still_invalidates_backend(self) -> None:
        ex = DeferredActionExecutor()
        bindings = (binding("m1", "SwipeRight", ActionSpec.media_command("play_pause")),)
        engine, clk, _ = make_engine(bindings, executor=ex)
        engine.process_events([make_trigger("SwipeRight", timestamp_us=clk.us())])
        queued_epoch = engine.dispatch_epoch
        engine._set_state(ActionEngineState.ACTIVE)
        self.assertEqual(engine.state, ActionEngineState.ACTIVE)
        out: list[ActionDecision] = []
        accepted = engine.complete_async_action(
            "d00000001",
            None,
            RuntimeError("backend_lost"),
            queued_epoch,
            backend_invalidated=True,
            decisions=out,
        )
        self.assertTrue(accepted)
        self.assertEqual(out[0].outcome, "rejected")
        self.assertEqual(out[0].reason, "executor_error")
        self.assertEqual(out[0].detail, "RuntimeError")
        self.assertTrue(engine.executor_backend_invalidated)
        self.assertEqual(engine.state, ActionEngineState.PAUSED)

    def test_sync_decision_schema_has_no_dispatch_id(self) -> None:
        bindings = (binding("m1", "SwipeRight", ActionSpec.media_command("play_pause")),)
        engine, clk, _ = make_engine(bindings)
        decisions = engine.process_events([make_trigger("SwipeRight", timestamp_us=clk.us())])
        self.assertTrue(any(d.outcome == "simulated" for d in decisions))
        for decision in decisions:
            self.assertNotIn("dispatch_id", decision.to_dict())


class EngineHygieneTests(unittest.TestCase):
    def test_engine_source_ast_decoupling_and_format(self) -> None:
        src_path = Path(__file__).resolve().parent.parent / "gesture_action_engine.py"
        text = src_path.read_text(encoding="utf-8")
        self.assertTrue(text.endswith("\n"))
        for lineno, line in enumerate(text.splitlines(), 1):
            self.assertLessEqual(len(line), 100, f"line {lineno} exceeds 100 chars")
            self.assertNotIn(chr(35), line, f"comment on line {lineno}")
            self.assertNotIn("\t", line)
            self.assertEqual(line, line.rstrip())

        tree = ast.parse(text)
        allowed_modules = {
            "__future__",
            "json",
            "math",
            "re",
            "time",
            "tomllib",
            "abc",
            "collections",
            "dataclasses",
            "enum",
            "pathlib",
            "typing",
            "protocol",
        }
        forbidden_calls = {"eval", "exec", "open", "__import__"}
        forbidden_attrs = {"system", "popen", "write_text", "write_bytes"}
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    root = alias.name.split(".")[0]
                    self.assertIn(root, allowed_modules, f"forbidden import {alias.name}")
            elif isinstance(node, ast.ImportFrom):
                root = (node.module or "").split(".")[0]
                self.assertIn(root, allowed_modules, f"forbidden import from {node.module}")
            elif isinstance(node, ast.Call):
                if isinstance(node.func, ast.Name):
                    self.assertNotIn(node.func.id, forbidden_calls)
                    if node.func.id == "getattr":
                        self.assertGreaterEqual(len(node.args), 2)
                        self.assertIsInstance(node.args[1], ast.Constant)
                elif isinstance(node.func, ast.Attribute):
                    self.assertNotIn(node.func.attr, forbidden_attrs)


if __name__ == "__main__":
    unittest.main()

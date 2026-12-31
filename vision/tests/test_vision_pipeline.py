from __future__ import annotations

import ctypes
import math
import sys
import unittest
from pathlib import Path

VISION_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(VISION_DIR))

from gesture_core import CHandFrame, GestureCore, StaticCoreConfig, SwipeCoreConfig
from parsing import parse_hand_result
from protocol import (
    MAX_HANDS,
    WORKER_TYPES,
    MessageStream,
    ProtocolError,
    encode_message,
    validate_message,
)
from sandbox import FORWARDED_ENV, build_command

CORE_LIB = VISION_DIR.parent / "crates" / "aervyn-core" / "target" / "release" / "libaervyn_core.so"


class Result:
    def __init__(self, landmarks: list, handedness: list) -> None:
        self.hand_landmarks = landmarks
        self.handedness = handedness


class Category:
    def __init__(self, name: str, score: float) -> None:
        self.category_name = name
        self.score = score


class Point:
    def __init__(self, x: float, y: float, z: float = 0.0) -> None:
        self.x = x
        self.y = y
        self.z = z


def_landmarks = [Point(0.5, 0.5, 0.0)] * 21


def make_result(hand_count: int, names: list[str] | None = None, scores: list[float] | None = None) -> Result:
    names = names or ["Right", "Left", "Unknown"][:hand_count]
    scores = scores or [0.95] * hand_count
    return Result(
        [[Point(0.5 + i * 0.001, 0.5, 0.0) for i in range(21)] for _ in range(hand_count)],
        [[Category(names[i], scores[i])] for i in range(hand_count)],
    )


class ParsingTests(unittest.TestCase):
    def test_zero_one_two_hands_and_histogram(self) -> None:
        for count in (0, 1, 2, 3):
            parsed = parse_hand_result(make_result(count), 1000, 640, 480)
            self.assertEqual(parsed["hand_count"], min(count, MAX_HANDS))
            self.assertEqual(parsed["packet"]["state"], "Tracked" if count else "TrackingLost")
            self.assertEqual(parsed["packet"]["type"], "LandmarkPacket")
            self.assertEqual(len(parsed["packet"]["hands"]), min(count, MAX_HANDS))
            self.assertEqual(len(parsed["handedness"]), min(count, MAX_HANDS))
            self.assertEqual(parsed["skipped_hands"], max(0, count - MAX_HANDS))
            if count:
                self.assertEqual(len(parsed["packet"]["hands"][0]["landmarks"]), 21)

    def test_handedness_and_normalization_clamping(self) -> None:
        result = Result(
            [[Point(-0.2, 1.4, -30.0)] + [Point(0.5, 0.5, 0.0)] * 20],
            [[Category("Left", 1.4)]],
        )
        parsed = parse_hand_result(result, 1000, 640, 480)
        hand = parsed["packet"]["hands"][0]
        self.assertEqual(hand["handedness"], "Left")
        self.assertEqual(hand["handedness_score"], 1.0)
        self.assertEqual(hand["landmarks"][0], {"x": 0.0, "y": 1.0, "z": -10.0})
        self.assertEqual(parsed["clamped_coordinates"], 3)

    def test_missing_landmarks_and_invalid_coordinates(self) -> None:
        short = Result([[Point(0.5, 0.5)] * 20], [[Category("Right", 0.9)]])
        parsed = parse_hand_result(short, 1000, 640, 480)
        self.assertEqual(parsed["hand_count"], 0)
        self.assertEqual(parsed["skipped_hands"], 1)

        nan_result = Result([[Point(float("nan"), 0.5)] + [Point(0.5, 0.5)] * 20], [[Category("Right", 0.9)]])
        parsed = parse_hand_result(nan_result, 1000, 640, 480)
        self.assertEqual(parsed["hand_count"], 1)
        self.assertEqual(parsed["packet"]["hands"][0]["landmarks"][0]["x"], 0.0)

        bad_score = Result([def_landmarks], [[Category("Right", float("nan"))]])
        parsed = parse_hand_result(bad_score, 1000, 640, 480)
        self.assertEqual(parsed["hand_count"], 0)
        self.assertEqual(parsed["skipped_hands"], 1)


class ProtocolTests(unittest.TestCase):
    def test_worker_to_parent_and_shutdown(self) -> None:
        packet = {
            "type": "LandmarkPacket",
            "seq": 1,
            "timestamp_us": 100,
            "frame_width": 640,
            "frame_height": 480,
            "state": "NoHand",
            "hands": [],
        }
        raw = encode_message(packet, WORKER_TYPES)
        import socket

        a, b = socket.socketpair()
        a.sendall(raw)
        stream = MessageStream(b, WORKER_TYPES, "worker")
        self.assertEqual(stream.recv()["type"], "LandmarkPacket")
        a.close()
        b.close()

        shutdown = {"type": "Shutdown", "seq": 1}
        self.assertEqual(validate_message(shutdown, frozenset({"Shutdown"}))["type"], "Shutdown")
        with self.assertRaises(ProtocolError):
            validate_message(shutdown, WORKER_TYPES)

    def test_duplicate_keys_non_finite_and_bad_ranges(self) -> None:
        import socket

        a, b = socket.socketpair()
        a.sendall(b'{"type":"Shutdown","seq":1,"seq":2}\n')
        stream = MessageStream(b, frozenset({"Shutdown"}), "parent")
        with self.assertRaises(ProtocolError):
            stream.recv()
        a.close()
        b.close()
        packet = {
            "type": "LandmarkPacket",
            "seq": 1,
            "timestamp_us": 100,
            "frame_width": 640,
            "frame_height": 480,
            "state": "Tracked",
            "hands": [
                {
                    "hand_id": 0,
                    "handedness": "Right",
                    "handedness_score": 0.9,
                    "landmarks": [{"x": 1.5, "y": 0.0, "z": 0.0}] * 21,
                }
            ],
        }
        with self.assertRaises(ProtocolError):
            validate_message(packet, WORKER_TYPES)
        packet["hands"][0]["landmarks"][0]["x"] = float("nan")
        with self.assertRaises(ProtocolError):
            validate_message(packet, WORKER_TYPES)

    def test_two_hand_diagnostic_record_validation(self) -> None:
        record = {
            "type": "DiagnosticRecord",
            "seq": 1,
            "timestamp_us": 100,
            "frame_timestamp_us": 90,
            "frame_width": 640,
            "frame_height": 480,
            "hand_count": 2,
            "handedness": ["Left", "Right"],
            "confidences": [0.9, 0.8],
            "tracking_state": "Tracked",
            "inference_duration_ms": 25.0,
            "callback_delay_ms": 27.0,
            "end_to_end_ms": 40.0,
        }
        self.assertEqual(validate_message(record, WORKER_TYPES)["hand_count"], 2)
        record["handedness"] = ["Unknown"]
        with self.assertRaises(ProtocolError):
            validate_message(record, WORKER_TYPES)


class FfiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.assertTrue(CORE_LIB.is_file(), "release cdylib missing")
        cls.core = GestureCore(CORE_LIB)

    @classmethod
    def tearDownClass(cls) -> None:
        cls.core.close()

    def test_ffi_input_validation(self) -> None:
        self.assertEqual(self.core.counters()["packets_received"], 0)
        bad = {
            "type": "LandmarkPacket",
            "timestamp_us": 100,
            "frame_width": 0,
            "frame_height": 480,
            "state": "Tracked",
            "hands": [],
        }
        self.assertEqual(self.core.process(bad), [])

    def test_synthetic_event_generation_is_separate(self) -> None:
        coords = [
            (0.50, 0.80), (0.42, 0.75), (0.36, 0.70), (0.32, 0.65), (0.28, 0.60),
            (0.45, 0.62), (0.45, 0.52), (0.45, 0.44), (0.45, 0.36),
            (0.50, 0.60), (0.50, 0.48), (0.50, 0.40), (0.50, 0.32),
            (0.55, 0.62), (0.55, 0.52), (0.55, 0.44), (0.55, 0.36),
            (0.60, 0.65), (0.60, 0.57), (0.60, 0.50), (0.60, 0.43),
        ]
        core = GestureCore(
            CORE_LIB,
            static_config=StaticCoreConfig(confirm_frames=3),
            swipe_config=SwipeCoreConfig(min_samples=3),
            tracking_lost_grace_us=250_000,
        )
        for state in ("CameraReady", "Armed", "Active"):
            self.assertTrue(core.transition(state))
        events = []
        for step in range(5):
            packet = {
                "type": "LandmarkPacket",
                "timestamp_us": 100_000 + step * 33_000,
                "frame_width": 640,
                "frame_height": 480,
                "state": "Tracked",
                "hands": [
                    {
                        "hand_id": 1,
                        "handedness": "Right",
                        "handedness_score": 0.95,
                        "landmarks": [{"x": x, "y": y, "z": 0.0} for x, y in coords],
                    }
                ],
            }
            events.extend(core.process(packet))
        states = {event["state"] for event in events}
        self.assertIn("Recognized", states)
        self.assertIn("Held", states)
        self.assertTrue(any(event["handedness"] == "Right" for event in events))
        self.assertGreater(core.counters()["events_emitted"], 0)
        core.close()


class SandboxTests(unittest.TestCase):
    def test_env_whitelist(self) -> None:
        import tempfile

        with tempfile.TemporaryDirectory(prefix="aervyn-unit-ipc-") as directory:
            cmd = build_command(Path(directory), env_overrides={"AERVYN_MODE": "Performance"})
            self.assertIn("AERVYN_MODE=Performance", cmd)
            self.assertIn("--unshare-net", cmd)
            self.assertIn("--dev-bind", cmd)
            with self.assertRaises(ValueError):
                build_command(Path(directory), video_device="/dev/video1")
            with self.assertRaises(ValueError):
                build_command(Path(directory), env_overrides={"LD_PRELOAD": "/tmp/x.so"})
            self.assertIn("AERVYN_MODE", FORWARDED_ENV)


if __name__ == "__main__":
    unittest.main()

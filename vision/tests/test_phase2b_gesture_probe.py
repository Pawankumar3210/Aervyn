from __future__ import annotations

import ast
import copy
import math
import os
import sys
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from dynamic_gesture_recognition import (
    SWIPE_GESTURES,
    DynamicGestureRecognizer,
    DynamicSwipeConfig,
)
from phase2b_gesture_probe import (
    DynamicGestureProbe,
    candidate_payload,
    format_result,
    process_worker_message,
)
from protocol import MessageStream
from tests.test_gesture_recognition import make_hand as base_make_hand

FW = 640
FH = 480


def make_hand(pose: str = "OpenPalm", handedness: str = "Right", hand_id: int = 0) -> dict:
    return base_make_hand(pose, handedness=handedness, hand_id=hand_id, confidence=0.95)


def shifted(template: dict, dx: float, dy: float) -> dict:
    hand = copy.deepcopy(template)
    for point in hand["landmarks"]:
        point["x"] += dx
        point["y"] += dy
    return hand


def packet(ts: int, hands, state: str = "Tracked") -> dict:
    return {
        "type": "LandmarkPacket",
        "seq": ts // 1000,
        "timestamp_us": ts,
        "frame_width": FW,
        "frame_height": FH,
        "state": state,
        "hands": hands,
    }


def drive_swipe(
    recognizer: DynamicGestureRecognizer,
    gesture: str,
    emit,
    signatures: dict | None = None,
) -> dict:
    template = make_hand()
    steps = 12
    result = None
    sigs = dict(signatures) if signatures is not None else {}
    for i in range(steps):
        t = i * 20_000
        frac = (i / (steps - 1)) * 0.22
        dx = frac if gesture == "SwipeRight" else (-frac if gesture == "SwipeLeft" else 0.0)
        dy = frac if gesture == "SwipeDown" else (-frac if gesture == "SwipeUp" else 0.0)
        msg = packet(t, [shifted(template, dx, dy)])
        if signatures is not None:
            result, sigs = process_worker_message(
                msg,
                recognizer,
                emit=emit,
                last_signatures=sigs,
                return_signature=True,
            )
        else:
            result = process_worker_message(msg, recognizer, emit=emit)
    if signatures is not None:
        signatures.clear()
        signatures.update(sigs)
    return result


class ProcessWorkerMessageTests(unittest.TestCase):
    def test_all_four_directions_logged_with_measurements(self) -> None:
        expected_dir = {
            "SwipeLeft": "left",
            "SwipeRight": "right",
            "SwipeUp": "up",
            "SwipeDown": "down",
        }
        for gesture in SWIPE_GESTURES:
            with self.subTest(gesture=gesture):
                recognizer = DynamicGestureRecognizer()
                logs: list[tuple[str, dict]] = []
                result = drive_swipe(
                    recognizer, gesture, lambda status, **f: logs.append((status, f))
                )
                self.assertIsNotNone(result)
                self.assertEqual(result["hand_count"], 1)
                done = [
                    f for _, f in logs
                    if f.get("step") == "dynamic_gesture_event" and f.get("state") == "Completed"
                ]
                self.assertEqual(len(done), 1)
                event = done[0]
                self.assertEqual(event["gesture"], gesture)
                self.assertEqual(event["category"], "Dynamic")
                self.assertEqual(event["direction"], expected_dir[gesture])
                self.assertGreaterEqual(event["confidence"], recognizer.config.min_confidence)
                self.assertTrue(math.isfinite(event["confidence"]))
                self.assertGreaterEqual(event["duration_us"], 60_000)
                self.assertLessEqual(event["duration_us"], 400_000)
                for key in (
                    "displacement_x", "displacement_y", "displacement_palm",
                    "velocity_palm_s", "straightness",
                ):
                    self.assertIn(key, event)
                    self.assertTrue(math.isfinite(event[key]))
                if expected_dir[gesture] in ("left", "right"):
                    sign = 1.0 if expected_dir[gesture] == "right" else -1.0
                    self.assertGreater(event["displacement_x"] * sign, 0.0)
                else:
                    sign = 1.0 if expected_dir[gesture] == "down" else -1.0
                    self.assertGreater(event["displacement_y"] * sign, 0.0)
                candidate_steps = [f for _, f in logs if f.get("step") == "dynamic_candidate"]
                self.assertTrue(candidate_steps)
                self.assertTrue(any(f["state"] == "Completed" for f in candidate_steps))

    def test_candidate_measurements_logged_and_deduped(self) -> None:
        recognizer = DynamicGestureRecognizer()
        hand = make_hand()
        logs = []
        sigs: dict = {}
        for i in range(40):
            _, sigs = process_worker_message(
                packet(i * 33_000, [hand]),
                recognizer,
                emit=lambda status, **f: logs.append(f),
                last_signatures=sigs,
                return_signature=True,
            )
        candidates = [f for f in logs if f.get("step") == "dynamic_candidate"]
        self.assertLessEqual(len(candidates), 3)
        if candidates:
            c = candidates[0]
            for key in (
                "candidate_gesture", "direction", "progress", "primary_distance_palm",
                "displacement_palm", "velocity_palm_s", "straightness", "palm_size_px",
            ):
                self.assertIn(key, c)

    def test_tracking_status_reported_and_not_sent_to_recognizer(self) -> None:
        recognizer = DynamicGestureRecognizer()
        template = make_hand()
        logs = []
        for i in range(4):
            process_worker_message(
                packet(i * 20_000, [shifted(template, i * 0.02, 0.0)]),
                recognizer,
                emit=lambda *a, **k: None,
            )
        out = process_worker_message(
            {"type": "TrackingStatus", "status": "CameraReady", "detail": ""},
            recognizer,
            emit=lambda status, **f: logs.append((status, f)),
        )
        self.assertIsNone(out)
        self.assertEqual(logs[0][1]["step"], "worker_tracking_status")
        self.assertEqual(logs[0][1]["worker_status"], "CameraReady")
        done = []
        for i in range(4, 14):
            r = process_worker_message(
                packet(i * 20_000, [shifted(template, i * 0.025, 0.0)]),
                recognizer,
                emit=lambda *a, **k: None,
            )
            self.assertEqual(r["reason"], "")
        self.assertEqual(recognizer._last_ts, 13 * 20_000)

    def test_non_landmark_worker_messages_ignored(self) -> None:
        recognizer = DynamicGestureRecognizer()
        logs = []
        for mtype in (
            "DiagnosticRecord",
            "DiagnosticSummary",
            "PerformanceStats",
            "GestureEvent",
            "UnknownType",
        ):
            out = process_worker_message(
                {"type": mtype, "timestamp_us": 1_000},
                recognizer,
                emit=lambda status, **f: logs.append(f),
            )
            self.assertIsNone(out)
        self.assertIsNone(process_worker_message(None, recognizer, emit=lambda *a, **k: None))
        self.assertEqual(logs, [])

    def test_tracking_loss_emits_invalidation_and_reason(self) -> None:
        recognizer = DynamicGestureRecognizer()
        template = make_hand()
        logs = []
        for i in range(4):
            process_worker_message(
                packet(i * 20_000, [shifted(template, i * 0.022, 0.0)]),
                recognizer,
                emit=lambda status, **f: logs.append(f),
            )
        result = process_worker_message(
            packet(100_000, [], state="TrackingLost"),
            recognizer,
            emit=lambda status, **f: logs.append(f),
        )
        self.assertEqual(result["reason"], "tracking_lost")
        self.assertEqual(result["state"], "Invalidated")
        self.assertTrue(
            any(
                f.get("step") == "dynamic_state" and f.get("reason") == "tracking_lost"
                for f in logs
            )
        )
        self.assertTrue(
            any(
                f.get("step") == "dynamic_gesture_event" and f.get("state") == "Invalidated"
                and f.get("reason") == "tracking_lost"
                for f in logs
            )
        )

    def test_return_signature_and_format_result_fields(self) -> None:
        recognizer = DynamicGestureRecognizer()
        out = process_worker_message(
            packet(0, [make_hand()]),
            recognizer,
            emit=lambda *a, **k: None,
            return_signature=True,
        )
        payload, signatures = out
        self.assertEqual(
            set(payload),
            {"state", "reason", "hand_count", "timestamp_us", "event_count", "hands"},
        )
        self.assertIsInstance(signatures, dict)
        self.assertTrue(signatures)

    def test_payload_helpers_fields(self) -> None:
        recognizer = DynamicGestureRecognizer()
        r = recognizer.recognize(packet(0, [make_hand()]))
        payload = format_result(r)
        self.assertEqual(len(payload["hands"]), 1)
        hand = candidate_payload(r.hands[0])
        for key in (
            "hand_id", "handedness", "valid", "candidate_gesture", "direction", "state",
            "reason", "confidence", "duration_us", "displacement_x", "displacement_y",
            "displacement_palm", "primary_distance_palm", "velocity_palm_s", "straightness",
            "axis_ratio", "progress", "palm_size_px", "rearmed",
        ):
            self.assertIn(key, hand)


class ProbeHygieneTests(unittest.TestCase):
    def test_probe_has_no_pointer_or_portal_or_static_imports(self) -> None:
        path = Path(__file__).resolve().parent.parent / "phase2b_gesture_probe.py"
        text = path.read_text(encoding="utf-8")
        tree = ast.parse(text)
        imported = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imported.update(alias.name for alias in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module:
                imported.add(node.module)
        forbidden = {
            "pointer_control",
            "portal_backend",
            "phase12_pointer_parent",
            "phase12_pointer_probe",
            "gesture_core",
            "gesture_recognition",
            "gesture_diagnostics",
        }
        self.assertFalse(imported & forbidden)
        for token in ("imwrite", "VideoWriter", "pyautogui"):
            self.assertNotIn(token, text)

    def test_probe_recognizer_config_injection(self) -> None:
        probe = DynamicGestureProbe()
        self.assertIsInstance(probe.recognizer, DynamicGestureRecognizer)
        custom = DynamicSwipeConfig(min_distance_palm=1.1)
        probe2 = DynamicGestureProbe(config=custom)
        self.assertEqual(probe2.recognizer.config.min_distance_palm, 1.1)
        with self.assertRaises(ValueError):
            DynamicGestureProbe(config=DynamicSwipeConfig(min_samples=1))


class DynamicGestureProbeLifecycleTests(unittest.TestCase):
    def test_shutdown_sends_worker_shutdown_and_closes(self) -> None:
        probe = DynamicGestureProbe()
        fake_sock = mock.Mock()
        fake_listener = mock.Mock()
        fake_worker = mock.Mock()
        fake_worker.wait.return_value = 0
        fake_dir = mock.Mock()
        fake_dir.__truediv__ = lambda self, name: mock.Mock(exists=lambda: False)
        fake_dir.rmdir = mock.Mock()
        probe.sock = fake_sock
        probe.listener = fake_listener
        probe.worker = fake_worker
        probe.ipc_dir = fake_dir

        probe.cleanup()

        fake_sock.sendall.assert_called_once()
        sent = fake_sock.sendall.call_args.args[0]
        self.assertIn(b'"type":"Shutdown"', sent)
        fake_sock.close.assert_called_once()
        fake_listener.close.assert_called_once()
        fake_worker.terminate.assert_called_once()
        fake_worker.wait.assert_called_once()
        self.assertIsNone(probe.sock)
        self.assertIsNone(probe.worker)
        self.assertIsNone(probe.ipc_dir)

    def test_handle_none_marks_worker_eof(self) -> None:
        probe = DynamicGestureProbe()
        logs = []
        with mock.patch(
            "phase2b_gesture_probe.log",
            side_effect=lambda s, **f: logs.append((s, f)),
        ):
            ok = probe.handle_message(None)
        self.assertFalse(ok)
        self.assertEqual(probe.exit_code, 1)
        self.assertTrue(any(f.get("step") == "worker_eof" for _, f in logs))

    def test_handle_message_updates_status_snapshot(self) -> None:
        probe = DynamicGestureProbe()
        with mock.patch("phase2b_gesture_probe.log"):
            self.assertTrue(probe.handle_message(packet(0, [make_hand()])))
            snapshot = probe.status_snapshot()
            self.assertIsNotNone(snapshot["last_result"])
            self.assertEqual(snapshot["last_result"]["hand_count"], 1)
            self.assertIn("thresholds", snapshot)
            self.assertNotIn("status", snapshot)
            self.assertTrue(
                probe.handle_message({"type": "DiagnosticRecord", "timestamp_us": 1000})
            )
            self.assertEqual(probe.status_snapshot()["last_result"]["timestamp_us"], 0)

    def test_run_loop_handles_status_reset_and_quit(self) -> None:
        probe = DynamicGestureProbe()
        fake_sock = object()
        fake_stream = mock.Mock()
        probe.sock = fake_sock
        probe.stream = fake_stream
        probe.cleanup = mock.Mock()
        logs = []

        lines = iter(["status\n", "reset\n", "bogus\n", "quit\n"])
        with mock.patch("phase2b_gesture_probe.log", side_effect=lambda s, **f: logs.append(f)):
            with mock.patch("phase2b_gesture_probe.select.select", side_effect=[
                ([sys.stdin], [], []),
                ([sys.stdin], [], []),
                ([sys.stdin], [], []),
                ([sys.stdin], [], []),
            ]):
                with mock.patch(
                    "phase2b_gesture_probe.sys.stdin.readline",
                    side_effect=lambda: next(lines),
                ):
                    with mock.patch.object(probe, "start_worker", return_value=None):
                        probe.handle_message(packet(500_000, [make_hand()]))
                        code = probe.run()
        self.assertEqual(code, 0)
        self.assertFalse(probe.running)
        probe.cleanup.assert_called_once()
        self.assertIsNone(probe.recognizer._last_ts)
        steps = [f.get("step") for f in logs]
        for expected in ("status", "reset", "unknown_command", "quit_command", "summary"):
            self.assertIn(expected, steps)
        status_logs = [f for f in logs if f.get("step") == "status"]
        self.assertTrue(all("thresholds" in f and "supported_gestures" in f for f in status_logs))

    def test_run_loop_quits_on_stdin_eof(self) -> None:
        probe = DynamicGestureProbe()
        probe.sock = object()
        probe.stream = mock.Mock()
        probe.cleanup = mock.Mock()
        with mock.patch("phase2b_gesture_probe.log"):
            with mock.patch(
                "phase2b_gesture_probe.select.select",
                side_effect=[([sys.stdin], [], [])],
            ):
                with mock.patch("phase2b_gesture_probe.sys.stdin.readline", return_value=""):
                    with mock.patch.object(probe, "start_worker", return_value=None):
                        code = probe.run()
        self.assertEqual(code, 0)
        probe.cleanup.assert_called_once()

    def test_run_loop_worker_eof_exit_code_one(self) -> None:
        probe = DynamicGestureProbe()
        fake_sock = object()
        fake_stream = mock.Mock()
        fake_stream.recv.return_value = None
        probe.sock = fake_sock
        probe.stream = fake_stream
        probe.cleanup = mock.Mock()
        with mock.patch("phase2b_gesture_probe.log"):
            with mock.patch(
                "phase2b_gesture_probe.select.select",
                side_effect=[([fake_sock], [], [])],
            ):
                with mock.patch.object(probe, "start_worker", return_value=None):
                    code = probe.run()
        self.assertEqual(code, 1)
        probe.cleanup.assert_called_once()

    def test_start_worker_uses_existing_sandbox_builder(self) -> None:
        probe = DynamicGestureProbe()
        fake_listener = mock.Mock()
        fake_conn = mock.Mock()
        fake_listener.accept.return_value = (fake_conn, None)
        fake_proc = mock.Mock()
        fake_proc.pid = 4321
        with (
            mock.patch(
                "phase2b_gesture_probe.tempfile.mkdtemp",
                return_value="/tmp/aervyn-dyn-test",
            ),
            mock.patch("phase2b_gesture_probe.socket.socket", return_value=fake_listener),
            mock.patch(
                "phase2b_gesture_probe.build_command", return_value=["bwrap"]
            ) as build,
            mock.patch(
                "phase2b_gesture_probe.subprocess.Popen", return_value=fake_proc
            ),
            mock.patch("phase2b_gesture_probe.log"),
        ):
            probe.start_worker({"AERVYN_MAX_FRAMES": "12"})
        build.assert_called_once()
        self.assertEqual(str(build.call_args.args[0]), "/tmp/aervyn-dyn-test")
        env = build.call_args.kwargs["env_overrides"]
        self.assertEqual(env["AERVYN_MAX_FRAMES"], "12")
        self.assertEqual(env["AERVYN_DIAGNOSTIC"], "0")
        self.assertIs(probe.worker, fake_proc)
        self.assertIs(probe.sock, fake_conn)
        self.assertIsInstance(probe.stream, MessageStream)


if __name__ == "__main__":
    unittest.main()

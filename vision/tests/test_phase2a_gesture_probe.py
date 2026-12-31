from __future__ import annotations

import os
import sys
import unittest
from unittest import mock

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from gesture_recognition import GESTURE_NAMES, UNKNOWN, StaticGestureRecognizer
from phase2a_gesture_probe import GestureProbe, format_result, process_worker_message
from protocol import MessageStream


def make_hand(gesture: str, *, handedness: str = "Right", hand_id: int = 0, confidence: float = 0.95):
    from tests.test_gesture_recognition import make_hand as _make_hand

    return _make_hand(gesture, handedness=handedness, hand_id=hand_id, confidence=confidence)


def packet(ts: int, hands, state: str = "Tracked"):
    return {
        "type": "LandmarkPacket",
        "timestamp_us": ts,
        "frame_width": 640,
        "frame_height": 480,
        "state": state,
        "hands": hands,
    }


class ProcessWorkerMessageTests(unittest.TestCase):
    def test_landmark_packet_produces_gesture_state(self) -> None:
        recognizer = StaticGestureRecognizer()
        logs = []
        for i in range(3):
            result = process_worker_message(
                packet(i * 20_000, [make_hand("OpenPalm")]),
                recognizer,
                emit=lambda status, **fields: logs.append((status, fields)),
            )
        self.assertIsNotNone(result)
        assert result is not None
        self.assertEqual(result["gesture"], "OpenPalm")
        self.assertEqual(result["state"], "Recognized")
        self.assertEqual(result["handedness"], "Right")
        self.assertTrue(any(f.get("step") == "gesture_event" and f.get("state") == "Started" for _, f in logs))
        self.assertTrue(any(f.get("step") == "gesture_event" and f.get("state") == "Recognized" for _, f in logs))

    def test_left_and_right_handedness_reported(self) -> None:
        recognizer = StaticGestureRecognizer()
        for i in range(3):
            process_worker_message(packet(i * 20_000, [make_hand("OpenPalm", handedness="Left", hand_id=1)]), recognizer, emit=lambda *a, **k: None)
        result = process_worker_message(
            packet(100_000, [make_hand("OpenPalm", handedness="Right", hand_id=2)]),
            StaticGestureRecognizer(),
            emit=lambda *a, **k: None,
        )
        recognizer2 = StaticGestureRecognizer()
        left = None
        for i in range(3):
            left = process_worker_message(packet(i * 20_000, [make_hand("OpenPalm", handedness="Left", hand_id=1)]), recognizer2, emit=lambda *a, **k: None)
        assert left is not None
        self.assertEqual(left["handedness"], "Left")

    def test_multiple_hands_reported_independently(self) -> None:
        recognizer = StaticGestureRecognizer()
        logs = []
        for i in range(3):
            result = process_worker_message(
                packet(
                    i * 20_000,
                    [
                        make_hand("OpenPalm", handedness="Left", hand_id=1),
                        make_hand("ClosedFist", handedness="Right", hand_id=2),
                    ],
                ),
                recognizer,
                emit=lambda status, **fields: logs.append(fields),
            )
        assert result is not None
        self.assertEqual(result["hand_count"], 2)
        self.assertEqual(result["gesture"], "OpenPalm")
        recognized = [f for f in logs if f.get("step") == "gesture_event" and f.get("state") == "Recognized"]
        self.assertTrue(any(e.get("hand_id") == 1 and e.get("gesture") == "OpenPalm" for e in recognized))
        self.assertTrue(any(e.get("hand_id") == 2 and e.get("gesture") == "ClosedFist" for e in recognized))

    def test_tracking_loss_clears_stale_gesture(self) -> None:
        recognizer = StaticGestureRecognizer()
        logs = []
        for i in range(3):
            process_worker_message(packet(i * 20_000, [make_hand("Pinch")]), recognizer, emit=lambda *a, **k: None)
        result = process_worker_message(packet(80_000, None, state="TrackingLost"), recognizer, emit=lambda status, **fields: logs.append(fields))
        assert result is not None
        self.assertEqual(result["gesture"], UNKNOWN)
        self.assertEqual(result["reason"], "tracking_lost")
        self.assertTrue(any(f.get("step") == "gesture_event" and f.get("state") == "Invalidated" for f in logs))

    def test_missing_hand_packet_returns_unknown(self) -> None:
        recognizer = StaticGestureRecognizer()
        logs = []
        for i in range(3):
            process_worker_message(packet(i * 20_000, [make_hand("IndexPointing")]), recognizer, emit=lambda *a, **k: None)
        result = process_worker_message(packet(80_000, []), recognizer, emit=lambda status, **fields: logs.append(fields))
        assert result is not None
        self.assertEqual(result["gesture"], UNKNOWN)
        self.assertTrue(any(f.get("state") == "Released" for f in logs if f.get("step") == "gesture_event"))

    def test_low_confidence_is_transient_then_rejected(self) -> None:
        recognizer = StaticGestureRecognizer()
        for i in range(3):
            process_worker_message(packet(i * 20_000, [make_hand("OpenPalm")]), recognizer, emit=lambda *a, **k: None)
        first = process_worker_message(
            packet(60_000, [make_hand("OpenPalm", confidence=0.2)]),
            recognizer,
            emit=lambda *a, **k: None,
        )
        second = process_worker_message(
            packet(80_000, [make_hand("OpenPalm", confidence=0.2)]),
            recognizer,
            emit=lambda *a, **k: None,
        )
        assert first is not None and second is not None
        self.assertEqual(first["gesture"], "OpenPalm")
        self.assertEqual(second["gesture"], UNKNOWN)
        self.assertEqual(second["reason"], "low_confidence")

    def test_invalid_packet_does_not_crash(self) -> None:
        recognizer = StaticGestureRecognizer()
        result = process_worker_message({"type": "LandmarkPacket", "timestamp_us": 1}, recognizer, emit=lambda *a, **k: None)
        assert result is not None
        self.assertEqual(result["gesture"], UNKNOWN)
        self.assertEqual(result["reason"], "invalid_packet")

    def test_tracking_status_message_is_reported(self) -> None:
        recognizer = StaticGestureRecognizer()
        logs = []
        result = process_worker_message(
            {"type": "TrackingStatus", "status": "CameraReady", "detail": ""},
            recognizer,
            emit=lambda status, **fields: logs.append((status, fields)),
        )
        self.assertIsNone(result)
        self.assertEqual(logs[0][1]["step"], "worker_tracking_status")
        self.assertEqual(logs[0][1]["worker_status"], "CameraReady")

    def test_format_result_contains_expected_fields(self) -> None:
        recognizer = StaticGestureRecognizer()
        result = None
        for i in range(3):
            result = recognizer.recognize(packet(i * 20_000, [make_hand("OpenPalm")]))
        payload = format_result(result)
        self.assertEqual(set(payload), {"gesture", "state", "confidence", "reason", "hand_id", "handedness", "hand_count", "timestamp_us"})
        self.assertEqual(payload["gesture"], "OpenPalm")


class GestureProbeLifecycleTests(unittest.TestCase):
    def test_shutdown_sends_worker_shutdown_and_closes(self) -> None:
        probe = GestureProbe()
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

    def test_handle_none_marks_worker_eof(self) -> None:
        probe = GestureProbe()
        logs = []
        with mock.patch("phase2a_gesture_probe.log", side_effect=lambda status, **fields: logs.append((status, fields))):
            ok = probe.handle_message(None)
        self.assertFalse(ok)
        self.assertEqual(probe.exit_code, 1)
        self.assertTrue(any(f.get("step") == "worker_eof" for _, f in logs))

    def test_diagnostics_optional_and_only_on_changes(self) -> None:
        self.assertIsNone(GestureProbe(diagnostics=False).diagnostic_tracker)
        probe = GestureProbe(diagnostics=True)
        logs = []
        with mock.patch("phase2a_gesture_probe.log", side_effect=lambda status, **fields: logs.append(fields)):
            for index in range(3):
                self.assertTrue(probe.handle_message(packet(index * 20_000, [make_hand("OpenPalm")])))
        diagnostics = [f for f in logs if f.get("step") == "gesture_diagnostics"]
        self.assertEqual(len(diagnostics), 1)
        self.assertEqual(diagnostics[0]["candidate_gesture"], "OpenPalm")
        self.assertEqual(diagnostics[0]["thumb"]["state"], "extended")
        self.assertIn("extension_ratio", diagnostics[0]["index"])
        self.assertIn("thumb_index_distance", diagnostics[0])

    def test_non_landmark_worker_messages_emit_no_diagnostics(self) -> None:
        probe = GestureProbe(diagnostics=True)
        logs = []
        with mock.patch("phase2a_gesture_probe.log", side_effect=lambda status, **fields: logs.append(fields)):
            self.assertTrue(probe.handle_message(packet(0, [make_hand("OpenPalm")])))
            for message in (
                {"type": "TrackingStatus", "timestamp_us": 20_000, "status": "TrackingOk", "detail": ""},
                {"type": "DiagnosticRecord", "timestamp_us": 40_000, "frame_width": 640},
                {"type": "DiagnosticSummary", "timestamp_us": 60_000},
                {"type": "PerformanceStats", "timestamp_us": 80_000},
            ):
                self.assertTrue(probe.handle_message(message))
        diagnostics = [f for f in logs if f.get("step") == "gesture_diagnostics"]
        self.assertEqual(len(diagnostics), 1)
        self.assertFalse(any("invalid_packet" == f.get("reason") for f in diagnostics))

    def test_run_loop_quits_on_quit_command(self) -> None:
        probe = GestureProbe()
        fake_sock = object()
        fake_stream = mock.Mock()
        fake_stream.recv.side_effect = [packet(0, [make_hand("OpenPalm")]), packet(20_000, [make_hand("OpenPalm")]), packet(40_000, [make_hand("OpenPalm")])]
        probe.sock = fake_sock
        probe.stream = fake_stream
        probe.shutdown_worker = mock.Mock()  # type: ignore[method-assign]
        probe.cleanup = mock.Mock()  # type: ignore[method-assign]

        lines = iter(["status\n", "reset\n", "quit\n"])
        with mock.patch("phase2a_gesture_probe.select.select", side_effect=[
            ([sys.stdin], [], []),
            ([fake_sock], [], []),
            ([sys.stdin], [], []),
            ([fake_sock], [], []),
            ([sys.stdin], [], []),
        ]):
            with mock.patch("phase2a_gesture_probe.sys.stdin.readline", side_effect=lambda: next(lines)):
                with mock.patch.object(probe, "start_worker", side_effect=lambda env_overrides=None: None):
                    code = probe.run()
        self.assertEqual(code, 0)
        self.assertFalse(probe.running)
        probe.cleanup.assert_called_once()

    def test_start_worker_uses_existing_sandbox_builder(self) -> None:
        probe = GestureProbe()
        fake_listener = mock.Mock()
        fake_conn = mock.Mock()
        fake_listener.accept.return_value = (fake_conn, None)
        fake_proc = mock.Mock()
        fake_proc.pid = 123
        with mock.patch("phase2a_gesture_probe.tempfile.mkdtemp", return_value="/tmp/aervyn-gesture-ipc-test"):
            with mock.patch("phase2a_gesture_probe.socket.socket", return_value=fake_listener):
                with mock.patch("phase2a_gesture_probe.build_command", return_value=["bwrap", "fake"]) as build:
                    with mock.patch("phase2a_gesture_probe.subprocess.Popen", return_value=fake_proc) as popen:
                        probe.start_worker({"AERVYN_MAX_FRAMES": "5"})
        build.assert_called_once()
        args = build.call_args.args
        self.assertEqual(str(args[0]), "/tmp/aervyn-gesture-ipc-test")
        env = build.call_args.kwargs["env_overrides"]
        self.assertEqual(env["AERVYN_MAX_FRAMES"], "5")
        self.assertEqual(env["AERVYN_DIAGNOSTIC"], "0")
        popen.assert_called_once()
        self.assertIs(probe.worker, fake_proc)
        self.assertIs(probe.sock, fake_conn)


if __name__ == "__main__":
    unittest.main()

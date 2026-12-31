from __future__ import annotations

import os
import random
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from gesture_diagnostics import DiagnosticTracker, diagnose_hand
from gesture_recognition import (
    FINGER_CHAINS,
    INDEX_MCP,
    INDEX_PIP,
    INDEX_TIP,
    MIDDLE_MCP,
    MIDDLE_PIP,
    MIDDLE_TIP,
    RING_MCP,
    RING_PIP,
    RING_TIP,
    UNKNOWN,
    RecognizerConfig,
    StaticGestureRecognizer,
    build_geometry,
    classify_geometry,
    measure_finger,
    measure_thumb,
    pinch_proximity_confidence,
)
from parsing import parse_hand_result
from protocol import WORKER_TYPES, ProtocolError, validate_message
from tests.test_gesture_recognition import make_hand


def packet(ts: int, hands, state: str = "Tracked"):
    return {
        "type": "LandmarkPacket",
        "timestamp_us": ts,
        "frame_width": 640,
        "frame_height": 480,
        "state": state,
        "hands": hands,
    }


def set_finger_ambiguous(
    points: list[dict], mcp: int, pip: int, tip: int, span: float = 0.04
) -> None:
    mx, my = points[mcp]["x"], points[mcp]["y"]
    points[pip] = {"x": mx, "y": my - span, "z": 0.0}
    points[tip] = {"x": mx, "y": my - span * 1.15, "z": 0.0}


class ClosedFistStabilityTests(unittest.TestCase):
    def test_folded_pinky_resolved_and_two_ambiguous_fingers_reject_fist(self) -> None:
        cfg = RecognizerConfig()
        hand = make_hand("ClosedFist")
        baseline = build_geometry(hand, cfg)
        self.assertEqual(baseline.fingers, (False, False, False, False, False))
        self.assertEqual(StaticGestureRecognizer().classify_hand(hand).gesture, "ClosedFist")

        set_finger_ambiguous(hand["landmarks"], MIDDLE_MCP, MIDDLE_PIP, MIDDLE_TIP)
        self.assertEqual(build_geometry(hand, cfg).fingers[2], None)
        self.assertEqual(StaticGestureRecognizer().classify_hand(hand).gesture, "ClosedFist")

        set_finger_ambiguous(hand["landmarks"], RING_MCP, RING_PIP, RING_TIP)
        fingers = build_geometry(hand, cfg).fingers
        self.assertEqual(sum(v is None for v in fingers[2:]), 2)
        result = StaticGestureRecognizer().classify_hand(hand)
        self.assertEqual(result.gesture, UNKNOWN)
        self.assertEqual(result.reason, "uncertain_geometry")
        gesture, _, reason = classify_geometry(build_geometry(hand, cfg), cfg)
        self.assertEqual((gesture, reason), (UNKNOWN, "uncertain_geometry"))

    def test_fist_with_folded_pinky_tolerates_one_ambiguous_finger(self) -> None:
        cfg = RecognizerConfig()
        hand = make_hand("ClosedFist")
        set_finger_ambiguous(hand["landmarks"], MIDDLE_MCP, MIDDLE_PIP, MIDDLE_TIP)
        hand["landmarks"][18] = {"x": 0.60, "y": 0.64, "z": 0.0}
        hand["landmarks"][20] = {"x": 0.58, "y": 0.67, "z": 0.0}
        self.assertEqual(build_geometry(hand, cfg).fingers, (False, False, None, False, False))
        self.assertEqual(StaticGestureRecognizer().classify_hand(hand).gesture, "ClosedFist")

    def test_thumb_extended_invalidates_fist(self) -> None:
        cfg = RecognizerConfig()
        hand = make_hand("ClosedFist")
        open_thumb = make_hand("OpenPalm")["landmarks"]
        for index in (1, 2, 3, 4):
            hand["landmarks"][index] = dict(open_thumb[index])
        self.assertEqual(build_geometry(hand, cfg).fingers[0], True)
        result = StaticGestureRecognizer().classify_hand(hand)
        self.assertEqual(result.gesture, UNKNOWN)
        self.assertEqual(result.reason, "uncertain_geometry")

    def test_wrapped_thumb_not_extended_while_open_thumb_stays_extended(self) -> None:
        cfg = RecognizerConfig()
        open_thumb = build_geometry(make_hand("OpenPalm"), cfg)
        self.assertEqual(open_thumb.fingers[0], True)
        self.assertGreaterEqual(measure_thumb(open_thumb.points)[1], cfg.finger_extended_opposition)

        wrapped = make_hand("ClosedFist")
        wrapped["landmarks"][4] = {"x": 0.38, "y": 0.56, "z": 0.0}
        geometry = build_geometry(wrapped, cfg)
        ratio, opposition, alignment = measure_thumb(geometry.points)
        self.assertGreater(alignment, 1.03)
        self.assertGreaterEqual(ratio, cfg.thumb_extended_ratio)
        self.assertLess(opposition, cfg.finger_extended_opposition)
        self.assertEqual(geometry.fingers[0], None)
        self.assertEqual(StaticGestureRecognizer().classify_hand(wrapped).gesture, "ClosedFist")

    def test_closed_fist_rejects_extended_non_index_finger(self) -> None:
        hand = make_hand("ClosedFist")
        open_points = make_hand("OpenPalm")["landmarks"]
        for index in (10, 11, 12):
            hand["landmarks"][index] = dict(open_points[index])
        diagnostic = diagnose_hand(hand)
        self.assertEqual(diagnostic.middle.state, "extended")
        self.assertEqual(diagnostic.candidate_gesture, UNKNOWN)
        self.assertEqual(diagnostic.reason, "uncertain_geometry")

    def test_fist_released_after_two_transient_frames(self) -> None:
        recognizer = StaticGestureRecognizer()
        stable = make_hand("ClosedFist")
        for ts in (0, 20_000, 40_000):
            recognizer.recognize(packet(ts, [stable]))
        self.assertEqual(recognizer.recognize(packet(60_000, [stable])).gesture, "ClosedFist")

        ambiguous = make_hand("ClosedFist")
        set_finger_ambiguous(ambiguous["landmarks"], MIDDLE_MCP, MIDDLE_PIP, MIDDLE_TIP)
        set_finger_ambiguous(ambiguous["landmarks"], RING_MCP, RING_PIP, RING_TIP)
        recognizer.recognize(packet(80_000, [ambiguous]))
        invalidated = recognizer.recognize(packet(100_000, [ambiguous]))
        self.assertEqual(invalidated.gesture, UNKNOWN)
        self.assertEqual(invalidated.reason, "uncertain_geometry")
        self.assertTrue(
            any(
                e.state == "Invalidated" and e.reason == "uncertain_geometry"
                for e in invalidated.events
            )
        )


class PinchStabilityTests(unittest.TestCase):
    def test_pinch_proximity_saturation_avoids_014_boundary_cliff(self) -> None:
        cfg = RecognizerConfig()
        for distance, score in ((0.09, 0.95), (0.14, 0.95), (0.14, 1.0), (0.20, 0.95)):
            with self.subTest(distance=distance, score=score):
                hand = make_hand("Pinch", confidence=score)
                hand["landmarks"][4] = {"x": 0.45 - distance * 0.2, "y": 0.45, "z": 0.0}
                diagnostic = diagnose_hand(hand, cfg)
                self.assertAlmostEqual(diagnostic.thumb_index_distance, distance, places=3)
                self.assertGreaterEqual(diagnostic.pinch_confidence, cfg.min_confidence)
                self.assertEqual(diagnostic.candidate_gesture, "Pinch")

        rejected = make_hand("Pinch", confidence=1.0)
        rejected["landmarks"][4] = {"x": 0.45 - 0.25 * 0.2, "y": 0.45, "z": 0.0}
        diagnostic = diagnose_hand(rejected, cfg)
        self.assertAlmostEqual(diagnostic.thumb_index_distance, 0.25, places=3)
        self.assertLess(diagnostic.pinch_confidence, cfg.min_confidence)
        self.assertEqual(diagnostic.candidate_gesture, UNKNOWN)
        self.assertEqual(diagnostic.reason, "ambiguous_pinch_or_point")

    def test_pinch_proximity_confidence_matches_diagnostics(self) -> None:
        cfg = RecognizerConfig()
        for distance in (0.05, 0.14, 0.175, 0.20, 0.245, 0.25, 0.35):
            with self.subTest(distance=distance):
                hand = make_hand("Pinch", confidence=1.0)
                hand["landmarks"][4] = {"x": 0.45 - distance * 0.2, "y": 0.45, "z": 0.0}
                diagnostic = diagnose_hand(hand, cfg)
                self.assertAlmostEqual(
                    diagnostic.pinch_confidence,
                    pinch_proximity_confidence(diagnostic.thumb_index_distance, cfg),
                    places=6,
                )

    def test_pinch_tolerates_one_invalid_frame_but_invalidates_sustained(self) -> None:
        recognizer = StaticGestureRecognizer()
        for ts in (0, 20_000, 40_000):
            recognizer.recognize(packet(ts, [make_hand("Pinch", confidence=0.95)]))
        weak = make_hand("Pinch", confidence=1.0)
        weak["landmarks"][4] = {"x": 0.45 - 0.25 * 0.2, "y": 0.45, "z": 0.0}
        first = recognizer.recognize(packet(60_000, [weak]))
        self.assertEqual(first.gesture, "Pinch")
        self.assertEqual(first.events, ())
        second = recognizer.recognize(packet(80_000, [weak]))
        self.assertEqual(second.gesture, UNKNOWN)
        self.assertTrue(any(e.state == "Invalidated" for e in second.events))

    def test_pinch_rejected_when_thumb_near_index_mcp(self) -> None:
        hand = make_hand("Pinch", confidence=1.0)
        hand["landmarks"][8] = {"x": 0.45, "y": 0.588, "z": 0.0}
        hand["landmarks"][4] = {"x": 0.45, "y": 0.604, "z": 0.0}
        diagnostic = diagnose_hand(hand)
        self.assertLess(diagnostic.thumb_index_distance, diagnostic.pinch_threshold)
        self.assertGreater(diagnostic.index_tip_to_mcp, 0.15)
        self.assertGreaterEqual(
            diagnostic.thumb_index_distance, diagnostic.thumb_to_index_mcp * 0.85
        )
        self.assertNotEqual(diagnostic.candidate_gesture, "Pinch")

    def test_pinch_rejected_when_index_too_close_to_mcp(self) -> None:
        hand = make_hand("Pinch", confidence=1.0)
        hand["landmarks"][8] = {"x": 0.45, "y": 0.60, "z": 0.0}
        hand["landmarks"][4] = {"x": 0.45, "y": 0.60, "z": 0.0}
        diagnostic = diagnose_hand(hand)
        self.assertLessEqual(diagnostic.index_tip_to_mcp, 0.15)
        self.assertNotEqual(diagnostic.candidate_gesture, "Pinch")


class IndexPointingStabilityTests(unittest.TestCase):
    def test_pinch_to_pointing_boundary(self) -> None:
        cfg = RecognizerConfig()
        self.assertAlmostEqual(cfg.pinch_threshold * 0.85, 0.2975)
        ambiguous = make_hand("IndexPointing")
        ambiguous["landmarks"][4] = {"x": 0.45, "y": 0.414, "z": 0.0}
        near = diagnose_hand(ambiguous, cfg)
        self.assertAlmostEqual(near.thumb_index_distance, 0.27, places=3)
        self.assertLess(near.pinch_confidence, cfg.min_confidence)
        self.assertLess(near.thumb_index_distance, cfg.pinch_threshold * 0.85)
        self.assertEqual(near.candidate_gesture, UNKNOWN)
        self.assertEqual(near.reason, "ambiguous_pinch_or_point")

        pointing = make_hand("IndexPointing")
        pointing["landmarks"][4] = {"x": 0.45, "y": 0.42, "z": 0.0}
        far = diagnose_hand(pointing, cfg)
        self.assertAlmostEqual(far.thumb_index_distance, 0.30, places=3)
        self.assertGreaterEqual(far.thumb_index_distance, cfg.pinch_threshold * 0.85)
        self.assertEqual(far.candidate_gesture, "IndexPointing")
        self.assertEqual(far.reason, "")

    def test_index_in_extended_ambiguous_band_rejects_pointing(self) -> None:
        hand = make_hand("IndexPointing")
        set_finger_ambiguous(hand["landmarks"], INDEX_MCP, INDEX_PIP, INDEX_TIP)
        diagnostic = diagnose_hand(hand)
        self.assertEqual(diagnostic.index.state, "ambiguous")
        self.assertEqual(diagnostic.candidate_gesture, UNKNOWN)
        self.assertEqual(diagnostic.reason, "uncertain_geometry")

    def test_middle_or_ring_ambiguous_rejects_pointing(self) -> None:
        hand = make_hand("IndexPointing")
        set_finger_ambiguous(hand["landmarks"], MIDDLE_MCP, MIDDLE_PIP, MIDDLE_TIP)
        diagnostic = diagnose_hand(hand)
        self.assertEqual(diagnostic.middle.state, "ambiguous")
        self.assertEqual(diagnostic.candidate_gesture, UNKNOWN)
        self.assertEqual(diagnostic.reason, "uncertain_geometry")

        hand = make_hand("IndexPointing")
        set_finger_ambiguous(hand["landmarks"], RING_MCP, RING_PIP, RING_TIP)
        diagnostic = diagnose_hand(hand)
        self.assertEqual(diagnostic.ring.state, "ambiguous")
        self.assertEqual(diagnostic.candidate_gesture, UNKNOWN)
        self.assertEqual(diagnostic.reason, "uncertain_geometry")

    def test_pointing_handedness_confidence_floor(self) -> None:
        hand = make_hand("IndexPointing", confidence=0.66)
        diagnostic = diagnose_hand(hand)
        self.assertEqual(diagnostic.candidate_gesture, UNKNOWN)
        self.assertEqual(diagnostic.reason, "low_confidence")


class DiagnosticPacketSeparationTests(unittest.TestCase):
    def test_non_landmark_messages_do_not_emit_invalid_packet(self) -> None:
        tracker = DiagnosticTracker()
        baseline = tracker.update_packet(packet(0, [make_hand("OpenPalm")]))
        self.assertEqual(len(baseline), 1)
        non_packets = [
            {"type": "TrackingStatus", "timestamp_us": 1000, "status": "TrackingOk", "detail": ""},
            {"type": "PerformanceStats", "timestamp_us": 2000, "camera_fps": 30.0},
            {"type": "DiagnosticRecord", "timestamp_us": 3000, "frame_width": 640},
            {"type": "DiagnosticSummary", "timestamp_us": 4000},
        ]
        for message in non_packets:
            self.assertEqual(tracker.update_packet(message), [])
        self.assertEqual(tracker.update_packet(packet(5000, [make_hand("OpenPalm")])), [])

    def test_genuine_tracking_loss_distinct_from_malformed_packet(self) -> None:
        tracker = DiagnosticTracker()
        tracker.update_packet(packet(0, [make_hand("OpenPalm")]))
        lost = tracker.update_packet(packet(20_000, [], state="TrackingLost"))
        self.assertEqual(len(lost), 1)
        self.assertEqual(lost[0]["reason"], "tracking_lost")
        self.assertEqual(tracker.update_packet(packet(40_000, None, state="TrackingLost")), [])

        tracker.update_packet(packet(60_000, [make_hand("OpenPalm")]))
        malformed = tracker.update_packet({"type": "LandmarkPacket", "timestamp_us": 80_000})
        self.assertEqual(len(malformed), 1)
        self.assertEqual(malformed[0]["reason"], "invalid_packet")
        self.assertEqual(malformed[0]["valid"], False)
        self.assertEqual(malformed[0]["palm_size"], 0.0)
        self.assertEqual(malformed[0]["thumb"]["state"], "ambiguous")

    def test_zero_diagnostic_measurements_are_placeholders(self) -> None:
        for hand in (
            make_hand("OpenPalm", confidence=0.2),
            dict(make_hand("OpenPalm"), landmarks=[]),
        ):
            diagnostic = diagnose_hand(hand)
            self.assertFalse(diagnostic.valid)
            self.assertEqual(diagnostic.candidate_gesture, UNKNOWN)
            for value in (
                diagnostic.palm_size,
                diagnostic.thumb_index_distance,
                diagnostic.thumb_to_index_mcp,
                diagnostic.index_tip_to_mcp,
                diagnostic.pinch_confidence,
                diagnostic.confidence,
            ):
                self.assertEqual(value, 0.0)
            fingers = (
                diagnostic.thumb,
                diagnostic.index,
                diagnostic.middle,
                diagnostic.ring,
                diagnostic.pinky,
            )
            for finger in fingers:
                self.assertEqual(finger.state, "ambiguous")
                self.assertEqual(
                    (finger.extension_ratio, finger.opposition, finger.alignment),
                    (0.0, 0.0, 0.0),
                )


class FingerSpanDiscriminationTests(unittest.TestCase):
    def _straight_ray_index(self, fraction: float) -> dict:
        hand = make_hand("ClosedFist")
        mcp = hand["landmarks"][INDEX_MCP]
        dx, dy = mcp["x"] - 0.52, mcp["y"] - 0.65
        length = (dx * dx + dy * dy) ** 0.5
        ux, uy = dx / length, dy / length
        span = fraction * 0.2
        hand["landmarks"][INDEX_TIP] = {
            "x": mcp["x"] + ux * span,
            "y": mcp["y"] + uy * span,
            "z": 0.0,
        }
        hand["landmarks"][INDEX_PIP] = {
            "x": mcp["x"] + ux * span * 0.25,
            "y": mcp["y"] + uy * span * 0.25,
            "z": 0.0,
        }
        return hand

    def test_span_config_bounds_validated(self) -> None:
        cfg = RecognizerConfig()
        self.assertLess(cfg.finger_folded_span, cfg.finger_extended_span)
        for overrides in (
            {"finger_extended_span": float("nan")},
            {"finger_folded_span": 0.0},
            {"finger_folded_span": 0.8, "finger_extended_span": 0.8},
        ):
            with self.subTest(overrides=overrides), self.assertRaises(ValueError):
                RecognizerConfig(**overrides).validate()

    def test_curled_short_span_finger_not_extended_despite_straight_angle(self) -> None:
        cfg = RecognizerConfig()
        hand = self._straight_ray_index(0.30)
        geometry = build_geometry(hand, cfg)
        m, pi, t = FINGER_CHAINS[0]
        ratio, opposition, alignment = measure_finger(geometry.points, m, pi, t)
        self.assertGreaterEqual(ratio, cfg.finger_extended_ratio)
        self.assertGreaterEqual(opposition, cfg.finger_extended_opposition)
        self.assertGreater(alignment, 0.0)
        self.assertEqual(geometry.fingers[1], False)
        self.assertEqual(diagnose_hand(hand).index.state, "folded")

    def test_mid_span_finger_remains_ambiguous_between_thresholds(self) -> None:
        cfg = RecognizerConfig()
        hand = self._straight_ray_index(0.55)
        geometry = build_geometry(hand, cfg)
        self.assertIsNone(geometry.fingers[1])
        self.assertEqual(diagnose_hand(hand).index.state, "ambiguous")

    def test_foreshortened_low_ratio_straight_finger_stays_ambiguous(self) -> None:
        hand = make_hand("ClosedFist")
        set_finger_ambiguous(hand["landmarks"], INDEX_MCP, INDEX_PIP, INDEX_TIP)
        geometry = build_geometry(hand, RecognizerConfig())
        self.assertIsNone(geometry.fingers[1])


class SyntheticJitterStabilityTests(unittest.TestCase):
    def test_all_gestures_stay_recognized_and_held_under_jitter_both_hands(self) -> None:
        rng = random.Random(99)
        for handedness in ("Right", "Left"):
            for gesture in ("OpenPalm", "ClosedFist", "Pinch", "IndexPointing"):
                with self.subTest(gesture=gesture, handedness=handedness):
                    recognizer = StaticGestureRecognizer()
                    candidates = []
                    results = []
                    for frame in range(180):
                        hand = make_hand(
                            gesture,
                            handedness=handedness,
                            confidence=0.95,
                            mirror_x=(handedness == "Left"),
                        )
                        for point in hand["landmarks"]:
                            point["x"] = min(
                                1.0, max(0.0, point["x"] + rng.gauss(0.0, 0.006))
                            )
                            point["y"] = min(
                                1.0, max(0.0, point["y"] + rng.gauss(0.0, 0.006))
                            )
                        candidates.append(recognizer.classify_hand(hand).gesture)
                        results.append(
                            recognizer.recognize(packet(frame * 33_000, [hand]))
                        )
                    self.assertTrue(all(value == gesture for value in candidates))
                    self.assertTrue(all(r.gesture == gesture for r in results[2:]))
                    self.assertFalse(
                        any(e.state == "Invalidated" for r in results for e in r.events)
                    )


class TrackingLossOriginTests(unittest.TestCase):
    def test_missing_hands_container_on_tracked_is_invalid_packet(self) -> None:
        for state, hands, expected in (
            ("Tracked", None, "invalid_packet"),
            ("TrackingLost", None, "tracking_lost"),
            ("NoHand", [], "tracking_lost"),
            ("Tracked", [], "tracking_lost"),
        ):
            with self.subTest(state=state, hands=hands):
                recognizer = StaticGestureRecognizer()
                tracker = DiagnosticTracker()
                base = packet(0, [make_hand("OpenPalm")])
                recognizer.recognize(base)
                tracker.update_packet(base)
                target = packet(20_000, hands, state=state)
                result = recognizer.recognize(target)
                self.assertEqual(result.reason, expected)
                diagnostics = tracker.update_packet(target)
                self.assertTrue(diagnostics)
                self.assertEqual(diagnostics[0]["reason"], expected)
                self.assertFalse(diagnostics[0]["valid"])

    def test_non_monotonic_timestamp_matches_in_recognizer_and_diagnostics(self) -> None:
        recognizer = StaticGestureRecognizer()
        tracker = DiagnosticTracker()
        base = packet(50_000, [make_hand("OpenPalm")])
        recognizer.recognize(base)
        tracker.update_packet(base)
        self.assertEqual(
            tracker.update_packet(
                {
                    "type": "TrackingStatus",
                    "timestamp_us": 10_000,
                    "status": "TrackingLost",
                    "detail": "",
                }
            ),
            [],
        )
        stale = packet(40_000, [make_hand("OpenPalm")])
        self.assertEqual(recognizer.recognize(stale).reason, "non_monotonic")
        diagnostics = tracker.update_packet(stale)
        self.assertTrue(diagnostics)
        self.assertEqual(diagnostics[0]["reason"], "non_monotonic")
        recovered = recognizer.recognize(packet(60_000, [make_hand("OpenPalm")]))
        self.assertEqual(recovered.state, "Started")

    def test_worker_zero_hand_parse_causes_tracking_loss_and_ipc_rejects_none_hands(self) -> None:
        class EmptyResult:
            hand_landmarks = []
            handedness = []

        parsed = parse_hand_result(EmptyResult(), 10_000, 640, 480)
        self.assertEqual(parsed["packet"]["state"], "TrackingLost")
        self.assertEqual(parsed["packet"]["hands"], [])
        recognizer = StaticGestureRecognizer()
        for ts in (1_000, 2_000, 3_000):
            recognizer.recognize(packet(ts, [make_hand("Pinch")]))
        result = recognizer.recognize(parsed["packet"])
        self.assertEqual(result.reason, "tracking_lost")
        self.assertTrue(any(e.state == "Invalidated" for e in result.events))

        malformed = dict(packet(20_000, [], state="TrackingLost"))
        malformed["seq"] = 1
        malformed["hands"] = None
        with self.assertRaises(ProtocolError):
            validate_message(malformed, WORKER_TYPES)


class OpenPalmPreservationTests(unittest.TestCase):
    def test_open_palm_still_recognizes_and_holds(self) -> None:
        recognizer = StaticGestureRecognizer()
        hand = make_hand("OpenPalm")
        results = [recognizer.recognize(packet(ts, [hand])) for ts in (0, 20_000, 40_000, 60_000)]
        self.assertEqual([r.state for r in results], ["Started", "UNKNOWN", "Recognized", "Held"])
        self.assertTrue(all(e.state != "Invalidated" for r in results for e in r.events))
        self.assertEqual(recognizer.recognize(packet(80_000, [hand])).gesture, "OpenPalm")


if __name__ == "__main__":
    unittest.main()

from __future__ import annotations

import math
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from gesture_recognition import (
    GESTURE_NAMES,
    TRANSITION_STATES,
    UNKNOWN,
    Classification,
    RecognizerConfig,
    StaticGestureRecognizer,
)

OPEN_PALM = [
    (0.50, 0.80),
    (0.42, 0.75),
    (0.36, 0.70),
    (0.32, 0.65),
    (0.28, 0.60),
    (0.45, 0.62),
    (0.45, 0.52),
    (0.45, 0.44),
    (0.45, 0.36),
    (0.50, 0.60),
    (0.50, 0.48),
    (0.50, 0.40),
    (0.50, 0.32),
    (0.55, 0.62),
    (0.55, 0.52),
    (0.55, 0.44),
    (0.55, 0.36),
    (0.60, 0.65),
    (0.60, 0.57),
    (0.60, 0.50),
    (0.60, 0.43),
]

FINGER_CHAINS = ((5, 6, 7, 8), (9, 10, 11, 12), (13, 14, 15, 16), (17, 18, 19, 20))
CENTER = (0.5, 0.6)


def fold_finger(points: list[dict[str, float]], mcp: int, pip: int, dip: int, tip: int) -> None:
    mx, my = points[mcp]["x"], points[mcp]["y"]
    points[pip] = {"x": mx, "y": my - 0.01, "z": 0.0}
    points[dip] = {"x": mx, "y": my + 0.02, "z": 0.0}
    points[tip] = {"x": mx, "y": my + 0.05, "z": 0.0}


def fold_thumb(points: list[dict[str, float]]) -> None:
    points[3] = {"x": 0.38, "y": 0.66, "z": 0.0}
    points[4] = {"x": 0.45, "y": 0.62, "z": 0.0}


def make_landmarks(
    gesture: str,
    scale: float = 1.0,
    offset: tuple[float, float] = (0.0, 0.0),
    mirror_x: bool = False,
) -> list[dict[str, float]]:
    points = [{"x": x, "y": y, "z": 0.0} for x, y in OPEN_PALM]
    if gesture in ("ClosedFist", "Pinch"):
        fold_thumb(points)
        for chain in FINGER_CHAINS:
            fold_finger(points, *chain)
    if gesture == "IndexPointing":
        fold_thumb(points)
        for chain in FINGER_CHAINS[1:]:
            fold_finger(points, *chain)
    if gesture == "Pinch":
        points[6] = {"x": 0.45, "y": 0.54, "z": 0.0}
        points[7] = {"x": 0.45, "y": 0.50, "z": 0.0}
        points[8] = {"x": 0.45, "y": 0.45, "z": 0.0}
        points[3] = {"x": 0.41, "y": 0.49, "z": 0.0}
        points[4] = {"x": 0.44, "y": 0.455, "z": 0.0}
    for point in points:
        point["x"] = CENTER[0] + (point["x"] - CENTER[0]) * scale + offset[0]
        point["y"] = CENTER[1] + (point["y"] - CENTER[1]) * scale + offset[1]
        if mirror_x:
            point["x"] = 1.0 - point["x"]
    return points


def make_hand(
    gesture: str,
    handedness: str = "Right",
    hand_id: int = 0,
    confidence: float = 0.95,
    **shape: object,
) -> dict:
    return {
        "hand_id": hand_id,
        "handedness": handedness,
        "handedness_score": confidence,
        "landmarks": make_landmarks(gesture, **shape),
    }


def packet(ts: int, hands: list[dict] | None = None, state: str = "Tracked") -> dict:
    return {
        "type": "LandmarkPacket",
        "timestamp_us": ts,
        "frame_width": 640,
        "frame_height": 480,
        "state": state if hands else "NoHand",
        "hands": hands or [],
    }


class GestureRecognizerConfigTests(unittest.TestCase):
    def test_config_defaults_and_validation(self) -> None:
        cfg = RecognizerConfig()
        cfg.validate()
        self.assertEqual(cfg.min_confidence, 0.6)
        self.assertEqual(cfg.confirm_frames, 3)
        self.assertEqual(cfg.release_frames, 2)
        self.assertEqual(cfg.pinch_threshold, 0.35)
        for kwargs in (
            {"min_confidence": 0.0},
            {"min_confidence": 1.1},
            {"pinch_threshold": 0.0},
            {"min_palm_size": 0.0},
            {"confirm_frames": 0},
            {"release_frames": 0},
            {"cooldown_us": -1},
            {"max_hands": 3},
        ):
            with self.subTest(**kwargs), self.assertRaises(ValueError):
                RecognizerConfig(**kwargs).validate()


class StaticClassificationTests(unittest.TestCase):
    def setUp(self) -> None:
        self.recognizer = StaticGestureRecognizer()

    def test_all_four_initial_gestures(self) -> None:
        for gesture in GESTURE_NAMES:
            with self.subTest(gesture=gesture):
                result = self.recognizer.classify_hand(make_hand(gesture))
                self.assertEqual(result.gesture, gesture)
                self.assertEqual(result.reason, "")
                self.assertGreaterEqual(result.confidence, 0.6)
                self.assertEqual(len(result.fingers), 5)
                self.assertGreater(result.palm_size, 0.01)

    def test_different_hand_sizes_and_positions(self) -> None:
        for gesture in GESTURE_NAMES:
            for scale, offset in ((0.5, (-0.05, -0.05)), (1.0, (0.0, 0.0)), (1.4, (0.04, 0.03))):
                with self.subTest(gesture=gesture, scale=scale, offset=offset):
                    hand = make_hand(gesture, scale=scale, offset=offset)
                    self.assertTrue(
                        all(
                            0.0 <= p["x"] <= 1.0 and 0.0 <= p["y"] <= 1.0
                            for p in hand["landmarks"]
                        )
                    )
                    result = self.recognizer.classify_hand(hand)
                    self.assertEqual(result.gesture, gesture, result.reason)

    def test_left_and_right_hand_symmetry(self) -> None:
        for gesture in GESTURE_NAMES:
            for handedness in ("Left", "Right"):
                with self.subTest(gesture=gesture, handedness=handedness):
                    hand = make_hand(
                        gesture,
                        handedness=handedness,
                        mirror_x=(handedness == "Left"),
                    )
                    result = self.recognizer.classify_hand(hand)
                    self.assertEqual(result.gesture, gesture, result.reason)
                    self.assertEqual(result.handedness, handedness)

    def test_borderline_finger_configurations_return_unknown(self) -> None:
        thumb_only = make_hand("ClosedFist")
        thumb_only["landmarks"][3] = {"x": 0.38, "y": 0.66, "z": 0.0}
        thumb_only["landmarks"][4] = {"x": 0.32, "y": 0.56, "z": 0.0}
        peace = make_hand("OpenPalm")
        fold_thumb(peace["landmarks"])
        fold_finger(peace["landmarks"], *FINGER_CHAINS[2])
        fold_finger(peace["landmarks"], *FINGER_CHAINS[3])
        two_fingers = make_hand("ClosedFist")
        open_points = make_landmarks("OpenPalm")
        for idx in (6, 7, 8, 10, 11, 12):
            two_fingers["landmarks"][idx] = dict(open_points[idx])
        for label, hand in (
            ("thumb_only", thumb_only),
            ("index_middle", peace),
            ("loose_fist", two_fingers),
        ):
            with self.subTest(case=label):
                result = self.recognizer.classify_hand(hand)
                self.assertEqual(result.gesture, UNKNOWN)
                self.assertEqual(result.reason, "uncertain_geometry")
        borderline_pinch = make_hand("Pinch")
        borderline_pinch["landmarks"][4] = {"x": 0.40, "y": 0.47, "z": 0.0}
        self.assertEqual(self.recognizer.classify_hand(borderline_pinch).gesture, UNKNOWN)

    def test_low_confidence_is_rejected(self) -> None:
        for score in (0.0, 0.3, 0.599, math.nan, "0.9"):
            with self.subTest(score=score):
                result = self.recognizer.classify_hand(make_hand("OpenPalm", confidence=score))
                self.assertEqual(result.gesture, UNKNOWN)
                self.assertEqual(result.reason, "low_confidence")

    def test_missing_invalid_and_degenerate_landmarks(self) -> None:
        hand = make_hand("OpenPalm")
        short = dict(hand, landmarks=hand["landmarks"][:20])
        self.assertEqual(self.recognizer.classify_hand(short).reason, "missing_landmarks")
        none_point = dict(hand, landmarks=[None] + hand["landmarks"][1:])
        self.assertEqual(self.recognizer.classify_hand(none_point).reason, "missing_landmarks")
        nan_hand = make_hand("OpenPalm")
        nan_hand["landmarks"][8]["x"] = math.nan
        self.assertEqual(self.recognizer.classify_hand(nan_hand).reason, "invalid_landmarks")
        outside = make_hand("OpenPalm")
        outside["landmarks"][8]["x"] = 1.4
        self.assertEqual(self.recognizer.classify_hand(outside).reason, "invalid_landmarks")
        collapsed = make_hand("OpenPalm")
        collapsed["landmarks"][9] = dict(collapsed["landmarks"][0])
        self.assertEqual(self.recognizer.classify_hand(collapsed).reason, "occluded_or_degenerate")
        bad_handedness = dict(hand, handedness="Front")
        self.assertEqual(self.recognizer.classify_hand(bad_handedness).reason, "invalid_handedness")
        self.assertEqual(self.recognizer.classify_hand(None).reason, "invalid_hand")


class TemporalRecognitionTests(unittest.TestCase):
    def setUp(self) -> None:
        self.recognizer = StaticGestureRecognizer()

    def feed(self, gesture: str, frames: int, start_ts: int = 0, step_us: int = 20_000) -> list:
        results = []
        for index in range(frames):
            hand = make_hand(gesture) if gesture != UNKNOWN else None
            pkt = packet(start_ts + index * step_us, [hand] if hand else None)
            results.append(self.recognizer.recognize(pkt))
        return results

    def test_consecutive_frame_confirmation_and_stability(self) -> None:
        results = self.feed("OpenPalm", 6)
        self.assertEqual(results[0].gesture, UNKNOWN)
        self.assertEqual(results[0].state, "Started")
        self.assertEqual(results[1].gesture, UNKNOWN)
        self.assertEqual(results[2].gesture, "OpenPalm")
        self.assertEqual(results[2].state, "Recognized")
        self.assertEqual(results[3].state, "Held")
        self.assertEqual(results[5].state, "Held")
        self.assertTrue(all(r.reason == "" for r in results[2:]))

    def test_single_frame_noise_does_not_change_active_gesture(self) -> None:
        self.feed("ClosedFist", 4)
        flicker = self.recognizer.recognize(packet(80_000, [make_hand("ClosedFist", confidence=0.2)]))
        self.assertEqual(flicker.gesture, "ClosedFist")
        self.assertEqual(flicker.events, ())
        recovered = self.recognizer.recognize(packet(100_000, [make_hand("ClosedFist")]))
        self.assertEqual(recovered.gesture, "ClosedFist")
        self.assertEqual(recovered.state, "Held")
        self.assertEqual(recovered.events, ())

    def test_gesture_transition_and_release(self) -> None:
        self.feed("OpenPalm", 3)
        events = []
        for index in range(6):
            pkt = packet(60_000 + index * 20_000, [make_hand("ClosedFist")])
            events.extend(self.recognizer.recognize(pkt).events)
        states = [(event.gesture, event.state) for event in events]
        self.assertIn(("OpenPalm", "Released"), states)
        self.assertIn(("OpenPalm", "Completed"), states)
        self.assertIn(("ClosedFist", "Started"), states)
        self.assertIn(("ClosedFist", "Recognized"), states)

        release_events = []
        for index in range(2):
            pkt = packet(240_000 + index * 20_000, None)
            release_events.extend(self.recognizer.recognize(pkt).events)
        release_states = [(event.gesture, event.state) for event in release_events]
        self.assertIn(("ClosedFist", "Released"), release_states)
        self.assertIn(("ClosedFist", "Invalidated"), release_states)

    def test_hysteresis_release_after_consecutive_transient_unknown_frames(self) -> None:
        self.feed("Pinch", 3)
        first = self.recognizer.recognize(packet(60_000, [make_hand("Pinch", confidence=0.2)]))
        self.assertEqual(first.gesture, "Pinch")
        self.assertEqual(first.events, ())
        second = self.recognizer.recognize(packet(80_000, [make_hand("Pinch", confidence=0.2)]))
        self.assertEqual(second.gesture, UNKNOWN)
        self.assertTrue(any(e.state == "Released" and e.gesture == "Pinch" for e in second.events))
        self.assertTrue(any(e.state == "Invalidated" and e.gesture == "Pinch" for e in second.events))

    def test_cooldown_suppresses_immediate_repeat(self) -> None:
        cfg = RecognizerConfig(cooldown_us=200_000)
        recognizer = StaticGestureRecognizer(cfg)
        for index in range(3):
            recognizer.recognize(packet(index * 20_000, [make_hand("OpenPalm")]))
        recognizer.recognize(packet(60_000, None))
        repeat = recognizer.recognize(packet(80_000, [make_hand("OpenPalm")]))
        self.assertEqual(repeat.gesture, UNKNOWN)
        self.assertEqual(repeat.events, ())
        later = [
            recognizer.recognize(packet(300_000 + i * 20_000, [make_hand("OpenPalm")]))
            for i in range(3)
        ]
        self.assertEqual(later[-1].gesture, "OpenPalm")

    def test_tracking_loss_missing_and_invalid_packets_invalidate(self) -> None:
        partial = make_hand("IndexPointing")
        partial["landmarks"] = partial["landmarks"][:10]
        for label, pkt in (
            ("tracking_lost", packet(60_000, None)),
            ("status_lost", packet(60_000, [make_hand("IndexPointing")], state="TrackingLost")),
            ("missing_hands", packet(60_000, [])),
            ("occluded", packet(60_000, [partial])),
            (
                "invalid_packet",
                {
                    "timestamp_us": 60_000,
                    "state": "Tracked",
                    "hands": [],
                    "frame_width": 0,
                    "frame_height": 480,
                },
            ),
        ):
            with self.subTest(case=label):
                recognizer = StaticGestureRecognizer()
                for i in range(3):
                    recognizer.recognize(packet(i * 20_000, [make_hand("IndexPointing")]))
                result = recognizer.recognize(pkt)
                self.assertEqual(result.gesture, UNKNOWN)
                self.assertTrue(any(e.state == "Invalidated" for e in result.events))
                self.assertTrue(any(e.state == "Released" for e in result.events))

    def test_low_confidence_is_transient_then_invalidates_after_hysteresis(self) -> None:
        recognizer = StaticGestureRecognizer()
        for i in range(3):
            recognizer.recognize(packet(i * 20_000, [make_hand("IndexPointing")]))
        first = recognizer.recognize(packet(60_000, [make_hand("IndexPointing", confidence=0.2)]))
        self.assertEqual(first.gesture, "IndexPointing")
        self.assertEqual(first.events, ())
        second = recognizer.recognize(packet(80_000, [make_hand("IndexPointing", confidence=0.2)]))
        self.assertEqual(second.gesture, UNKNOWN)
        self.assertTrue(any(e.state == "Invalidated" for e in second.events))
        self.assertTrue(any(e.state == "Released" for e in second.events))

    def test_non_monotonic_timestamp_invalidates(self) -> None:
        self.feed("OpenPalm", 3)
        result = self.recognizer.recognize(packet(10_000, [make_hand("OpenPalm")]))
        self.assertEqual(result.gesture, UNKNOWN)
        self.assertEqual(result.reason, "non_monotonic")
        self.assertTrue(any(e.state == "Invalidated" for e in result.events))
        recovered = self.recognizer.recognize(packet(400_000, [make_hand("OpenPalm")]))
        self.assertEqual(recovered.state, "Started")
        self.assertEqual(
            [
                recognizer_result.gesture
                for recognizer_result in [
                    self.recognizer.recognize(packet(420_000, [make_hand("OpenPalm")])),
                    self.recognizer.recognize(packet(440_000, [make_hand("OpenPalm")])),
                ]
            ],
            [UNKNOWN, "OpenPalm"],
        )

    def test_too_many_hands_is_rejected(self) -> None:
        self.feed("OpenPalm", 3)
        result = self.recognizer.recognize(
            packet(
                60_000,
                [
                    make_hand("OpenPalm", hand_id=0),
                    make_hand("ClosedFist", hand_id=1),
                    make_hand("Pinch", hand_id=2),
                ],
            )
        )
        self.assertEqual(result.gesture, UNKNOWN)
        self.assertEqual(result.reason, "too_many_hands")
        self.assertTrue(any(e.state == "Invalidated" for e in result.events))

    def test_two_hands_recognized_independently(self) -> None:
        recognizer = StaticGestureRecognizer()
        left = make_hand("OpenPalm", handedness="Left", hand_id=1, mirror_x=True)
        right = make_hand("ClosedFist", handedness="Right", hand_id=2)
        result = None
        for step in range(4):
            result = recognizer.recognize(packet(step * 20_000, [left, right]))
        assert result is not None
        self.assertEqual(result.hand_count, 2)
        self.assertEqual(result.gesture, "OpenPalm")
        gestures = {(e.hand_id, e.gesture) for e in result.events}
        self.assertIn((2, "ClosedFist"), gestures)

    def test_reordered_hands_keep_stable_identities(self) -> None:
        recognizer = StaticGestureRecognizer()
        left = make_hand("OpenPalm", handedness="Left", hand_id=1, mirror_x=True)
        right = make_hand("ClosedFist", handedness="Right", hand_id=2)
        for step in range(3):
            recognizer.recognize(packet(step * 20_000, [left, right]))
        # Swap list order and simulate MediaPipe hand_id churn.
        left2 = dict(make_hand("OpenPalm", handedness="Left", hand_id=99, mirror_x=True))
        right2 = dict(make_hand("ClosedFist", handedness="Right", hand_id=77))
        result = recognizer.recognize(packet(80_000, [right2, left2]))
        self.assertEqual(result.gesture, "OpenPalm")
        self.assertFalse(
            any(
                e.state in {"Released", "Completed", "Invalidated"}
                and e.gesture in {"OpenPalm", "ClosedFist"}
                for e in result.events
            )
        )

    def test_reset_clears_recognition_state(self) -> None:
        self.feed("OpenPalm", 3)
        self.recognizer.reset()
        result = self.recognizer.recognize(packet(0, [make_hand("OpenPalm")]))
        self.assertEqual(result.gesture, UNKNOWN)
        self.assertEqual(result.state, "Started")

    def test_noisy_open_palm_sequence_stabilizes(self) -> None:
        recognizer = StaticGestureRecognizer()
        result = None
        for index in range(5):
            hand = make_hand("OpenPalm")
            if index in (1, 3):
                hand["landmarks"][20] = {"x": 0.56, "y": 0.62, "z": 0.0}
            result = recognizer.recognize(packet(index * 20_000, [hand]))
        assert result is not None
        self.assertEqual(result.gesture, "OpenPalm")
        self.assertEqual(result.state, "Recognized")

    def test_index_pointing_noise_does_not_flip_to_unknown(self) -> None:
        recognizer = StaticGestureRecognizer()
        for index in range(3):
            recognizer.recognize(packet(index * 20_000, [make_hand("IndexPointing")]))
        noisy = make_hand("IndexPointing")
        noisy["landmarks"][4] = {"x": noisy["landmarks"][3]["x"], "y": noisy["landmarks"][3]["y"], "z": 0.0}
        noisy["landmarks"][20] = {"x": 0.62, "y": 0.60, "z": 0.0}
        result = recognizer.recognize(packet(60_000, [noisy]))
        self.assertEqual(result.gesture, "IndexPointing")
        self.assertEqual(result.state, "Held")
        self.assertTrue(
            all(e.gesture == "IndexPointing" and e.state == "Held" for e in result.events)
        )
        again = recognizer.recognize(packet(80_000, [make_hand("IndexPointing")]))
        self.assertEqual(again.gesture, "IndexPointing")
        self.assertEqual(again.events, ())

    def test_transition_open_palm_to_pinch_without_stale_state(self) -> None:
        recognizer = StaticGestureRecognizer()
        for index in range(3):
            recognizer.recognize(packet(index * 20_000, [make_hand("OpenPalm")]))
        events = []
        result = None
        for index in range(4):
            result = recognizer.recognize(packet(60_000 + index * 20_000, [make_hand("Pinch")]))
            events.extend(result.events)
        assert result is not None
        self.assertEqual(result.gesture, "Pinch")
        states = [(e.gesture, e.state) for e in events]
        self.assertIn(("OpenPalm", "Released"), states)
        self.assertIn(("Pinch", "Recognized"), states)

    def test_events_use_protocol_states_and_supported_gestures(self) -> None:
        results = self.feed("OpenPalm", 3)
        results += [
            self.recognizer.recognize(packet(60_000 + i * 20_000, [make_hand("ClosedFist")]))
            for i in range(3)
        ]
        results.append(self.recognizer.recognize(packet(200_000, None)))
        events = [event for result in results for event in result.events]
        self.assertTrue(events)
        for event in events:
            self.assertIn(event.gesture, GESTURE_NAMES)
            self.assertIn(event.state, TRANSITION_STATES)
            self.assertGreaterEqual(event.duration_us, 0)


if __name__ == "__main__":
    unittest.main()

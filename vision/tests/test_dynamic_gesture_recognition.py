from __future__ import annotations

import ast
import copy
import json
import math
import os
import random
import sys
import unittest
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from dynamic_gesture_recognition import (
    SWIPE_GESTURES,
    UNKNOWN,
    DynamicGestureRecognizer,
    DynamicSwipeConfig,
    config_from_env,
)
from protocol import GESTURE_CATEGORIES, GESTURE_STATES, GESTURES
from tests.test_gesture_recognition import make_hand

FW = 640
FH = 480
PALM_PX = 96.0
NORM_X_PER_PALM = PALM_PX / FW
NORM_Y_PER_PALM = PALM_PX / FH

DIRECTION_DELTAS = {
    "SwipeLeft": (-1.0, 0.0),
    "SwipeRight": (1.0, 0.0),
    "SwipeUp": (0.0, -1.0),
    "SwipeDown": (0.0, 1.0),
}

DIRECTION_WORDS = {
    "SwipeLeft": "left",
    "SwipeRight": "right",
    "SwipeUp": "up",
    "SwipeDown": "down",
}


def raw_packet(ts: int, hands, state: str = "Tracked") -> dict:
    return {
        "type": "LandmarkPacket",
        "timestamp_us": ts,
        "frame_width": FW,
        "frame_height": FH,
        "state": state,
        "hands": hands,
    }


def shifted_hand(
    template: dict,
    dx_norm: float,
    dy_norm: float,
    *,
    hand_id: int | None = None,
    handedness: str | None = None,
    confidence: float | None = None,
    scale: float = 1.0,
) -> dict:
    hand = copy.deepcopy(template)
    if hand_id is not None:
        hand["hand_id"] = hand_id
    if handedness is not None:
        hand["handedness"] = handedness
    if confidence is not None:
        hand["handedness_score"] = confidence
    for point in hand["landmarks"]:
        px = point["x"]
        py = point["y"]
        point["x"] = 0.5 + (px - 0.5) * scale + dx_norm
        point["y"] = 0.6 + (py - 0.6) * scale + dy_norm
    return hand


def make_template(pose: str = "OpenPalm", handedness: str = "Right", hand_id: int = 0) -> dict:
    return make_hand(pose, handedness=handedness, hand_id=hand_id, confidence=0.95)


def palm_delta(dx_palm: float, dy_palm: float) -> tuple[float, float]:
    return dx_palm * NORM_X_PER_PALM, dy_palm * NORM_Y_PER_PALM


def feed_linear_swipe(
    recognizer: DynamicGestureRecognizer,
    gesture: str,
    *,
    distance_palm: float = 1.3,
    duration_us: int = 200_000,
    step_us: int = 20_000,
    start_ts: int = 0,
    origin_palm: tuple[float, float] = (0.0, 0.0),
    handedness: str = "Right",
    hand_id: int = 0,
    pose: str = "OpenPalm",
    confidence: float = 0.95,
) -> tuple[list, dict, int]:
    template = make_template(pose, handedness, hand_id)
    ux, uy = DIRECTION_DELTAS[gesture]
    ox, oy = palm_delta(*origin_palm)
    results = []
    steps = max(1, round(duration_us / step_us))
    last_hand = None
    ts = start_ts
    for i in range(steps + 1):
        frac = i / steps
        dx_palm = ux * distance_palm * frac
        dy_palm = uy * distance_palm * frac
        dx, dy = palm_delta(dx_palm, dy_palm)
        ts = start_ts + round(duration_us * frac)
        hand = shifted_hand(
            template, ox + dx, oy + dy, hand_id=hand_id, confidence=confidence
        )
        last_hand = hand
        results.append(recognizer.recognize(raw_packet(ts, [hand])))
    return results, last_hand, ts


def all_events(results) -> list:
    return [event for result in results for event in result.events]


def completed(results) -> list:
    return [e for e in all_events(results) if e.state == "Completed"]


class DynamicConfigTests(unittest.TestCase):
    def test_defaults_valid(self) -> None:
        cfg = DynamicSwipeConfig()
        cfg.validate()
        self.assertEqual(cfg.min_distance_palm, 0.85)
        self.assertEqual(cfg.min_duration_us, 60_000)
        self.assertEqual(cfg.max_duration_us, 400_000)
        self.assertEqual(cfg.min_samples, 3)
        self.assertEqual(cfg.cooldown_us, 350_000)
        self.assertEqual(cfg.min_confidence, 0.6)

    def test_invalid_configs_raise(self) -> None:
        bad_kwargs = [
            {"window_us": 10_000},
            {"min_samples": 2},
            {"min_samples": 100},
            {"min_distance_palm": 0.0},
            {"min_distance_palm": float("nan")},
            {"min_distance_palm": float("inf")},
            {"min_duration_us": 0},
            {"min_duration_us": 450_000, "max_duration_us": 300_000},
            {"max_duration_us": 500_000},
            {"max_frame_gap_us": 5_000},
            {"axis_ratio": 0.5},
            {"min_straightness": 1.2},
            {"max_perpendicular_palm": 0.0},
            {"min_velocity_palm_s": 35.0},
            {"max_step_velocity_palm_s": 0.0},
            {"min_confidence": 0.0},
            {"min_confidence": 1.1},
            {"cooldown_us": -1},
            {"rearm_window_us": 5_000},
            {"rearm_window_us": 600_000},
            {"rearm_max_motion_palm": 0.0},
            {"candidate_min_palm": 1.0},
            {"reversal_ratio": 0.0},
            {"reversal_ratio": 1.0},
            {"max_identity_jump_palm": 0.0},
            {"max_palm_scale_change": 0.0},
            {"min_palm_size_px": 0.0},
            {"max_hands": 0},
            {"max_hands": 3},
            {"max_hands": True},
        ]
        for kwargs in bad_kwargs:
            with self.subTest(kwargs=kwargs):
                with self.assertRaises(ValueError):
                    DynamicSwipeConfig(**kwargs).validate()
                with self.assertRaises(ValueError):
                    DynamicGestureRecognizer(DynamicSwipeConfig(**kwargs))

    def test_config_from_env(self) -> None:
        cfg = config_from_env(
            {
                "AERVYN_DYNAMIC_SWIPE_MIN_DISTANCE_PALM": "1.1",
                "AERVYN_DYNAMIC_SWIPE_COOLDOWN_US": "400000",
            }
        )
        self.assertEqual(cfg.min_distance_palm, 1.1)
        self.assertEqual(cfg.cooldown_us, 400_000)
        with self.assertRaises(ValueError):
            config_from_env({"AERVYN_DYNAMIC_SWIPE_MIN_SAMPLES": "abc"})
        with self.assertRaises(ValueError):
            config_from_env({"AERVYN_DYNAMIC_SWIPE_MIN_SAMPLES": "1"})


class DirectionalSwipeTests(unittest.TestCase):
    def test_all_four_directions_complete_once(self) -> None:
        for gesture in SWIPE_GESTURES:
            with self.subTest(gesture=gesture):
                rec = DynamicGestureRecognizer()
                results, _, _ = feed_linear_swipe(rec, gesture)
                done = completed(results)
                self.assertEqual(len(done), 1)
                event = done[0]
                self.assertEqual(event.gesture, gesture)
                self.assertEqual(event.direction, DIRECTION_WORDS[gesture])
                self.assertEqual(event.category, "Dynamic")
                self.assertEqual(event.state, "Completed")
                self.assertEqual(event.reason, "")
                self.assertGreaterEqual(event.confidence, rec.config.min_confidence)
                self.assertLessEqual(event.confidence, 1.0)
                self.assertGreaterEqual(event.duration_us, rec.config.min_duration_us)
                self.assertLessEqual(event.duration_us, rec.config.max_duration_us)
                self.assertGreaterEqual(event.displacement_palm, rec.config.min_distance_palm)
                self.assertGreaterEqual(event.straightness, rec.config.min_straightness)
                self.assertIn(event.gesture, GESTURES)
                self.assertIn(event.category, GESTURE_CATEGORIES)
                self.assertIn(event.state, GESTURE_STATES)
                ux, uy = DIRECTION_DELTAS[gesture]
                if ux:
                    self.assertGreater(event.displacement_x * ux, 0.0)
                    self.assertAlmostEqual(event.displacement_y, 0.0, places=5)
                if uy:
                    self.assertGreater(event.displacement_y * uy, 0.0)
                    self.assertAlmostEqual(event.displacement_x, 0.0, places=5)

    def test_horizontal_vertical_palm_equivalence(self) -> None:
        disps = {}
        for gesture in ("SwipeRight", "SwipeDown"):
            rec = DynamicGestureRecognizer()
            results, _, _ = feed_linear_swipe(
                rec, gesture, distance_palm=1.0, duration_us=200_000, step_us=20_000
            )
            event = completed(results)[0]
            disps[gesture] = event.displacement_palm
            self.assertAlmostEqual(event.displacement_palm, 1.0, delta=0.2)
        self.assertAlmostEqual(disps["SwipeRight"], disps["SwipeDown"], delta=0.15)

    def test_varied_durations_and_speeds(self) -> None:
        cases = [
            (90_000, 1.5),
            (160_000, 1.2),
            (350_000, 1.6),
        ]
        for duration_us, dist in cases:
            with self.subTest(duration_us=duration_us, dist=dist):
                rec = DynamicGestureRecognizer()
                results, _, _ = feed_linear_swipe(
                    rec, "SwipeRight", distance_palm=dist, duration_us=duration_us
                )
                done = completed(results)
                self.assertEqual(len(done), 1)
                self.assertGreaterEqual(done[0].velocity_palm_s, rec.config.min_velocity_palm_s)
                self.assertLessEqual(done[0].velocity_palm_s, rec.config.max_velocity_palm_s)


class NegativeMotionTests(unittest.TestCase):
    def test_stationary_hand_no_events(self) -> None:
        rec = DynamicGestureRecognizer()
        template = make_template()
        results = [
            rec.recognize(raw_packet(i * 33_000, [shifted_hand(template, 0.0, 0.0)]))
            for i in range(300)
        ]
        self.assertEqual(all_events(results), [])
        self.assertTrue(all(r.hands[0].state == "Tracking" for r in results))

    def test_random_landmark_jitter_no_completed(self) -> None:
        for sigma in (0.002, 0.004):
            with self.subTest(sigma=sigma):
                rng = random.Random(1234)
                rec = DynamicGestureRecognizer()
                template = make_template()
                results = []
                for i in range(600):
                    hand = shifted_hand(template, 0.0, 0.0)
                    for point in hand["landmarks"]:
                        point["x"] = min(0.99, max(0.01, point["x"] + rng.gauss(0.0, sigma)))
                        point["y"] = min(0.99, max(0.01, point["y"] + rng.gauss(0.0, sigma)))
                    results.append(rec.recognize(raw_packet(i * 33_000, [hand])))
                self.assertEqual(completed(results), [])
                self.assertEqual(
                    [e for e in all_events(results) if e.state == "Started"], []
                )

    def test_static_finger_pose_changes_do_not_swipe(self) -> None:
        rec = DynamicGestureRecognizer()
        poses = ("OpenPalm", "ClosedFist", "IndexPointing", "Pinch")
        templates = [make_template(pose) for pose in poses]
        results = []
        for i in range(200):
            hand = copy.deepcopy(templates[(i // 5) % len(templates)])
            results.append(rec.recognize(raw_packet(i * 50_000, [hand])))
        self.assertEqual(completed(results), [])
        self.assertEqual(all_events(results), [])

    def test_slow_natural_drift_rejected(self) -> None:
        for speed_palm_s, total_palm in ((1.5, 3.0), (2.5, 2.0)):
            with self.subTest(speed=speed_palm_s):
                rec = DynamicGestureRecognizer()
                template = make_template()
                results = []
                steps = 100
                duration_us = int(total_palm / speed_palm_s * 1_000_000)
                for i in range(steps + 1):
                    t = i * (duration_us // steps)
                    frac = i / steps
                    dx, _ = palm_delta(total_palm * frac, 0.0)
                    results.append(
                        rec.recognize(raw_packet(t, [shifted_hand(template, dx - 0.2, 0.0)]))
                    )
                self.assertEqual(completed(results), [])

    def test_diagonal_motion_rejected(self) -> None:
        rec = DynamicGestureRecognizer()
        template = make_template()
        results = []
        for i in range(16):
            t = i * 20_000
            dx, dy = palm_delta(0.09 * i, 0.09 * i)
            hand = shifted_hand(template, dx - 0.2, dy - 0.2)
            results.append(rec.recognize(raw_packet(t, [hand])))
        self.assertEqual(completed(results), [])

    def test_curved_l_path_rejected(self) -> None:
        rec = DynamicGestureRecognizer()
        template = make_template()
        results = []
        for i in range(21):
            t = i * 10_000
            if i <= 10:
                dx_palm, dy_palm = i * (0.8 / 10), 0.0
            else:
                dx_palm, dy_palm = 0.8, (i - 10) * (0.8 / 10)
            dx, dy = palm_delta(dx_palm, dy_palm)
            hand = shifted_hand(template, dx - 0.2, dy - 0.1)
            results.append(rec.recognize(raw_packet(t, [hand])))
        self.assertEqual(completed(results), [])

    def test_single_frame_teleport_rejected(self) -> None:
        rec = DynamicGestureRecognizer()
        template = make_template()
        jump_dx, _ = palm_delta(1.6, 0.0)
        results = []
        for i in range(40):
            t = i * 33_000
            d = 0.0 if i < 3 else jump_dx
            results.append(rec.recognize(raw_packet(t, [shifted_hand(template, d, 0.0)])))
        self.assertEqual(completed(results), [])

    def test_low_confidence_never_completes_and_breaks_continuity(self) -> None:
        rec = DynamicGestureRecognizer()
        template = make_template()
        results = []
        for i in range(10):
            t = i * 20_000
            dx, _ = palm_delta(i * 0.05, 0.0)
            results.append(rec.recognize(raw_packet(t, [shifted_hand(template, dx, 0.0)])))
        for i in range(10, 20):
            t = i * 20_000
            dx, _ = palm_delta(i * 0.07, 0.0)
            results.append(
                rec.recognize(raw_packet(t, [shifted_hand(template, dx, 0.0, confidence=0.2)]))
            )
        low_end = shifted_hand(template, *palm_delta(20 * 0.07, 0.0), confidence=0.2)
        self.assertTrue(any(e.reason == "low_confidence" for e in all_events(results)))
        for i in range(20, 40):
            t = i * 20_000
            results.append(rec.recognize(raw_packet(t, [low_end])))
        self.assertEqual(completed(results), [])
        self.assertTrue(
            all(r.hands[0].reason == "low_confidence" for r in results[10:20])
        )
        self.assertTrue(all(not r.hands[0].valid for r in results[10:20]))

    def test_always_low_confidence_zero_events(self) -> None:
        rec = DynamicGestureRecognizer()
        results, _, _ = feed_linear_swipe(rec, "SwipeRight", confidence=0.3)
        self.assertEqual(completed(results), [])
        self.assertEqual(all_events(results), [])

    def test_malformed_landmarks_and_hands_safe(self) -> None:
        rec = DynamicGestureRecognizer()
        base = make_template()
        bad_nan = shifted_hand(base, 0.0, 0.0)
        bad_nan["landmarks"][0]["x"] = float("nan")
        bad_short = shifted_hand(base, 0.0, 0.0)
        bad_short["landmarks"] = bad_short["landmarks"][:20]
        bad_range = shifted_hand(base, 0.0, 0.0)
        bad_range["landmarks"][9]["x"] = 1.5
        for bad in (bad_nan, bad_short, bad_range, None, "not_a_hand"):
            with self.subTest(bad=type(bad)):
                r = rec.recognize(raw_packet(100_000 + 33_000 * id(bad) % 1000, [bad]))
                self.assertEqual([e for e in r.events if e.state == "Completed"], [])
        tiny = make_hand("OpenPalm", scale=0.05)
        r = rec.recognize(raw_packet(1_000_000, [tiny]))
        self.assertEqual(r.hands[0].reason, "occluded_or_degenerate")
        self.assertEqual(completed([r]), [])


class IncompleteTrackingAndReversalTests(unittest.TestCase):
    def test_incomplete_short_movement_invalidated_not_completed(self) -> None:
        rec = DynamicGestureRecognizer()
        template = make_template()
        results = []
        for i in range(45):
            t = i * 30_000
            travel_palm = min(0.5, i * 0.05)
            dx, _ = palm_delta(travel_palm, 0.0)
            results.append(rec.recognize(raw_packet(t, [shifted_hand(template, dx, 0.0)])))
        events = all_events(results)
        self.assertEqual(completed(results), [])
        self.assertTrue(any(e.state == "Started" for e in events))
        invalidated = [e for e in events if e.state == "Invalidated"]
        self.assertTrue(any(e.reason == "incomplete_movement" for e in invalidated))
        self.assertTrue(all(e.gesture in GESTURES for e in invalidated))

    def test_direction_reversal_invalidated(self) -> None:
        rec = DynamicGestureRecognizer()
        template = make_template()
        results = []
        for i in range(50):
            t = i * 20_000
            travel = i * 0.07 if i <= 8 else max(0.0, 8 * 0.07 - (i - 8) * 0.07)
            dx, _ = palm_delta(travel, 0.0)
            results.append(rec.recognize(raw_packet(t, [shifted_hand(template, dx, 0.0)])))
        self.assertEqual(completed(results), [])
        invalidated = [e for e in all_events(results) if e.state == "Invalidated"]
        self.assertTrue(invalidated)
        self.assertEqual(invalidated[0].reason, "direction_reversed")
        self.assertEqual(invalidated[0].category, "Dynamic")
        self.assertIn(invalidated[0].gesture, SWIPE_GESTURES)

    def test_tracking_loss_and_reacquisition(self) -> None:
        rec = DynamicGestureRecognizer()
        template = make_template()
        results = []
        for i in range(5):
            dx, _ = palm_delta(i * 0.08, 0.0)
            results.append(rec.recognize(raw_packet(i * 20_000, [shifted_hand(template, dx, 0.0)])))
        lost = rec.recognize(raw_packet(110_000, [], state="TrackingLost"))
        self.assertEqual(lost.reason, "tracking_lost")
        self.assertEqual(lost.state, "Invalidated")
        self.assertTrue(
            any(e.state == "Invalidated" and e.reason == "tracking_lost" for e in lost.events)
        )
        reacquire = rec.recognize(
            raw_packet(150_000, [shifted_hand(template, *palm_delta(5.0, 0.0))])
        )
        self.assertEqual(completed([reacquire]), [])
        for i in range(1, 6):
            t = 150_000 + i * 33_000
            results.append(
                rec.recognize(raw_packet(t, [shifted_hand(template, *palm_delta(5.0, 0.0))]))
            )
        self.assertEqual(completed(results + [reacquire]), [])
        post, _, _ = feed_linear_swipe(rec, "SwipeRight", start_ts=400_000)
        self.assertEqual(len(completed(post)), 1)

    def test_tracked_empty_hands_treated_as_loss(self) -> None:
        rec = DynamicGestureRecognizer()
        r = rec.recognize(raw_packet(10_000, [], state="Tracked"))
        self.assertEqual(r.reason, "tracking_lost")
        r_none = rec.recognize(raw_packet(20_000, None, state="NoHand"))
        self.assertEqual(r_none.reason, "tracking_lost")
        r_none_tracked = rec.recognize(raw_packet(30_000, None, state="Tracked"))
        self.assertEqual(r_none_tracked.reason, "invalid_packet")

    def test_one_hand_lost_while_other_continues(self) -> None:
        rec = DynamicGestureRecognizer()
        left_t = make_template("OpenPalm", "Left", 0)
        right_t = make_template("OpenPalm", "Right", 1)
        results = []
        for i in range(4):
            t = i * 20_000
            lx, _ = palm_delta(-i * 0.12, 0.0)
            results.append(
                rec.recognize(
                    raw_packet(
                        t,
                        [
                            shifted_hand(left_t, lx + 0.15, 0.0, hand_id=0),
                            shifted_hand(right_t, 0.0, 0.0, hand_id=1),
                        ],
                    )
                )
            )
        for i in range(4, 14):
            t = i * 20_000
            rx, _ = palm_delta((i - 3) * 0.16, 0.0)
            r = rec.recognize(raw_packet(t, [shifted_hand(right_t, rx - 0.1, 0.0, hand_id=1)]))
            results.append(r)
            if i == 4:
                self.assertTrue(
                    any(e.reason == "tracking_lost" for e in r.events),
                    "expected immediate invalidation when one hand disappears",
                )
        done = completed(results)
        self.assertEqual(len(done), 1)
        self.assertEqual(done[0].gesture, "SwipeRight")
        self.assertEqual(done[0].handedness, "Right")

    def test_non_monotonic_timestamp_invalidates_and_recovers(self) -> None:
        rec = DynamicGestureRecognizer()
        template = make_template()
        for i in range(4):
            dx, _ = palm_delta(i * 0.12, 0.0)
            rec.recognize(raw_packet(i * 20_000, [shifted_hand(template, dx, 0.0)]))
        stale = rec.recognize(raw_packet(40_000, [shifted_hand(template, 0.05, 0.0)]))
        self.assertEqual(stale.reason, "non_monotonic")
        self.assertEqual(stale.state, "Invalidated")
        self.assertTrue(
            any(e.state == "Invalidated" and e.reason == "non_monotonic" for e in stale.events)
        )
        still_stale = rec.recognize(raw_packet(55_000, [shifted_hand(template, 0.1, 0.0)]))
        self.assertEqual(still_stale.reason, "non_monotonic")
        self.assertEqual(completed([stale, still_stale]), [])
        post, _, _ = feed_linear_swipe(rec, "SwipeLeft", start_ts=200_000)
        self.assertEqual(len(completed(post)), 1)
        self.assertEqual(completed(post)[0].gesture, "SwipeLeft")

    def test_equal_timestamps_safe(self) -> None:
        rec = DynamicGestureRecognizer()
        template = make_template()
        results = []
        for i in range(10):
            t = 100_000 if i < 5 else 100_000 + (i - 4) * 30_000
            dx, _ = palm_delta(i * 0.15, 0.0)
            results.append(rec.recognize(raw_packet(t, [shifted_hand(template, dx, 0.0)])))
        self.assertLessEqual(len(completed(results)), 1)
        self.assertTrue(all(math.isfinite(e.confidence) for e in all_events(results)))

    def test_frame_gap_breaks_trajectory(self) -> None:
        rec = DynamicGestureRecognizer()
        template = make_template()
        results = []
        for i in range(3):
            dx, _ = palm_delta(i * 0.15, 0.0)
            results.append(rec.recognize(raw_packet(i * 20_000, [shifted_hand(template, dx, 0.0)])))
        dx, _ = palm_delta(1.2, 0.0)
        jumped = rec.recognize(raw_packet(400_000, [shifted_hand(template, dx, 0.0)]))
        self.assertEqual(completed([jumped]), [])


class IdentityAndMultiHandTests(unittest.TestCase):
    def test_hand_id_changes_mid_swipe(self) -> None:
        rec = DynamicGestureRecognizer()
        template = make_template()
        results = []
        for i in range(11):
            t = i * 20_000
            hid = 0 if i < 5 else 7
            dx, _ = palm_delta(i * 0.13, 0.0)
            results.append(
                rec.recognize(raw_packet(t, [shifted_hand(template, dx, 0.0, hand_id=hid)]))
            )
        self.assertEqual(len(completed(results)), 1)

    def test_two_hands_hand_id_and_order_swaps_preserve_identity(self) -> None:
        rec = DynamicGestureRecognizer()
        left_t = make_template("OpenPalm", "Left", 0)
        right_t = make_template("OpenPalm", "Right", 1)
        results = []
        for i in range(14):
            t = i * 20_000
            travel = i * 0.12
            lx, _ = palm_delta(-travel, 0.0)
            rx, _ = palm_delta(travel, 0.0)
            hl = shifted_hand(left_t, lx + 0.08, 0.0, hand_id=0 if i % 2 == 0 else 1)
            hr = shifted_hand(right_t, rx - 0.08, 0.0, hand_id=1 if i % 2 == 0 else 0)
            hands = [hl, hr] if i % 2 == 0 else [hr, hl]
            results.append(rec.recognize(raw_packet(t, hands)))
        done = completed(results)
        self.assertEqual(len(done), 2)
        by_gesture = {e.gesture: e for e in done}
        self.assertIn("SwipeLeft", by_gesture)
        self.assertIn("SwipeRight", by_gesture)
        self.assertEqual(by_gesture["SwipeLeft"].handedness, "Left")
        self.assertEqual(by_gesture["SwipeRight"].handedness, "Right")

    def test_two_hands_independent_same_direction(self) -> None:
        rec = DynamicGestureRecognizer()
        left_t = make_template("OpenPalm", "Left", 0)
        right_t = make_template("OpenPalm", "Right", 1)
        results = []
        for i in range(12):
            t = i * 20_000
            dx1, _ = palm_delta(i * 0.14, 0.0)
            dx2, _ = palm_delta(max(0, i - 3) * 0.14, 0.0)
            results.append(
                rec.recognize(
                    raw_packet(
                        t,
                        [
                            shifted_hand(left_t, dx1, 0.0, hand_id=0),
                            shifted_hand(right_t, dx2 - 0.2, 0.0, hand_id=1),
                        ],
                    )
                )
            )
        done = completed(results)
        self.assertEqual(len(done), 2)
        self.assertEqual({e.handedness for e in done}, {"Left", "Right"})

    def test_cooldown_on_one_hand_does_not_block_other(self) -> None:
        rec = DynamicGestureRecognizer()
        left_t = make_template("OpenPalm", "Left", 0)
        right_t = make_template("OpenPalm", "Right", 1)
        left_first, left_end, left_end_ts = feed_linear_swipe(
            rec, "SwipeLeft", handedness="Left", hand_id=0, origin_palm=(2.0, 0.0)
        )
        self.assertEqual(len(completed(left_first)), 1)
        results = list(left_first)
        for i in range(1, 11):
            t = left_end_ts + i * 20_000
            lx, _ = palm_delta(2.0 - 1.3, 0.0)
            rx, _ = palm_delta(i * 0.15, 0.0)
            hl = shifted_hand(left_t, lx + 0.15, 0.0, hand_id=0)
            hr = shifted_hand(right_t, rx - 0.1, 0.0, hand_id=1)
            results.append(rec.recognize(raw_packet(t, [hl, hr])))
        done = completed(results)
        self.assertEqual(len(done), 2)
        self.assertEqual({e.gesture for e in done}, {"SwipeLeft", "SwipeRight"})


class CooldownRearmAndDedupeTests(unittest.TestCase):
    def test_cooldown_blocks_immediate_second_swipe(self) -> None:
        rec = DynamicGestureRecognizer()
        template = make_template()
        first, _, end_ts = feed_linear_swipe(rec, "SwipeRight", distance_palm=1.3)
        self.assertEqual(len(completed(first)), 1)
        results = []
        for i in range(1, 12):
            t = end_ts + i * 15_000
            dx, _ = palm_delta(1.3 - i * 0.14, 0.0)
            results.append(rec.recognize(raw_packet(t, [shifted_hand(template, dx, 0.0)])))
        self.assertEqual(completed(results), [])
        self.assertTrue(any(r.hands[0].state == "Cooldown" for r in results))

    def test_stationary_hold_at_destination_no_duplicate_events(self) -> None:
        rec = DynamicGestureRecognizer()
        template = make_template()
        first, end_hand, end_ts = feed_linear_swipe(rec, "SwipeRight", distance_palm=1.3)
        self.assertEqual(len(completed(first)), 1)
        hold_results = []
        for i in range(1, 160):
            t = end_ts + i * 33_000
            hold_results.append(rec.recognize(raw_packet(t, [end_hand])))
        self.assertEqual(completed(hold_results), [])
        self.assertEqual(all_events(hold_results), [])
        self.assertEqual(len(completed(first + hold_results)), 1)

    def test_continuous_motion_blocks_rearm_until_settled(self) -> None:
        rec = DynamicGestureRecognizer()
        template = make_template()
        _, end_hand, end_ts = feed_linear_swipe(rec, "SwipeRight", distance_palm=1.3)
        template = make_template()
        results = []
        base_offset = end_hand["landmarks"][0]["x"] - template["landmarks"][0]["x"]
        for i in range(1, 60):
            t = end_ts + i * 20_000
            phase = i % 20
            travel = (phase if phase <= 10 else 20 - phase) * 0.02
            hand = shifted_hand(template, base_offset - 0.2 + travel, 0.0)
            results.append(rec.recognize(raw_packet(t, [hand])))
        self.assertEqual(completed(results), [])
        self.assertTrue(any(r.hands[0].reason == "rearm_wait" for r in results))
        self.assertTrue(all(r.hands[0].reason in ("cooldown", "rearm_wait") for r in results))

    def test_full_second_swipe_after_cooldown_and_settle(self) -> None:
        rec = DynamicGestureRecognizer()
        first, end_hand, end_ts = feed_linear_swipe(rec, "SwipeRight", distance_palm=1.3)
        self.assertEqual(len(completed(first)), 1)
        settle = [
            rec.recognize(raw_packet(end_ts + i * 33_000, [end_hand])) for i in range(1, 20)
        ]
        self.assertTrue(any(r.hands[0].rearmed for r in settle))
        template = make_template()
        end_dx = end_hand["landmarks"][0]["x"] - template["landmarks"][0]["x"]
        second, _, _ = feed_linear_swipe(
            rec,
            "SwipeLeft",
            distance_palm=1.3,
            start_ts=end_ts + 20 * 33_000,
            origin_palm=(end_dx / NORM_X_PER_PALM, 0.0),
        )
        self.assertEqual(len(completed(second)), 1)
        self.assertEqual(completed(second)[0].gesture, "SwipeLeft")

    def test_reset_clears_cooldown_and_timestamps(self) -> None:
        rec = DynamicGestureRecognizer()
        first, _, _ = feed_linear_swipe(rec, "SwipeRight")
        self.assertEqual(len(completed(first)), 1)
        rec.reset()
        second, _, _ = feed_linear_swipe(rec, "SwipeRight", start_ts=0)
        self.assertEqual(len(completed(second)), 1)


class BoundaryTests(unittest.TestCase):
    def test_displacement_below_threshold_no_completed(self) -> None:
        for dist in (0.80, 0.84):
            with self.subTest(dist=dist):
                rec = DynamicGestureRecognizer()
                results, _, _ = feed_linear_swipe(rec, "SwipeRight", distance_palm=dist)
                self.assertEqual(completed(results), [])

    def test_displacement_custom_threshold_exact_boundary(self) -> None:
        cfg = DynamicSwipeConfig(min_distance_palm=0.5)
        low, _, _ = feed_linear_swipe(
            DynamicGestureRecognizer(cfg),
            "SwipeRight",
            distance_palm=0.49,
            duration_us=140_000,
            step_us=20_000,
        )
        high, _, _ = feed_linear_swipe(
            DynamicGestureRecognizer(cfg),
            "SwipeRight",
            distance_palm=0.51,
            duration_us=140_000,
            step_us=20_000,
        )
        self.assertEqual(completed(low), [])
        self.assertEqual(len(completed(high)), 1)

    def test_duration_max_boundary_sparse_samples(self) -> None:
        template = make_template()
        points = ((0, 0.0), (110_000, 0.55), (210_000, 1.05))

        def run(max_dur: int, min_dur: int = 150_000) -> list:
            rec = DynamicGestureRecognizer(
                DynamicSwipeConfig(min_duration_us=min_dur, max_duration_us=max_dur)
            )
            out = []
            for t, dist_palm in points:
                dx, _ = palm_delta(dist_palm, 0.0)
                out.append(rec.recognize(raw_packet(t, [shifted_hand(template, dx, 0.0)])))
            return completed(out)

        self.assertEqual(run(200_000), [])
        self.assertEqual(len(run(220_000)), 1)
        self.assertEqual(run(250_000, min_dur=220_000), [])

    def test_min_duration_boundary_blocks_early_geometrically_valid_burst(self) -> None:
        rec = DynamicGestureRecognizer()
        template = make_template()
        rec.recognize(raw_packet(0, [shifted_hand(template, 0.0, 0.0)]))
        rec.recognize(raw_packet(20_000, [shifted_hand(template, *palm_delta(0.45, 0.0))]))
        early = rec.recognize(
            raw_packet(40_000, [shifted_hand(template, *palm_delta(0.9, 0.0))])
        )
        self.assertEqual(completed([early]), [])
        at_boundary = rec.recognize(
            raw_packet(60_000, [shifted_hand(template, *palm_delta(0.95, 0.0))])
        )
        self.assertEqual(len(completed([at_boundary])), 1)
        self.assertEqual(completed([at_boundary])[0].duration_us, 60_000)

    def test_min_samples_boundary(self) -> None:
        template = make_template()
        times_dists = ((0, 0.0), (75_000, 0.6), (150_000, 1.3))
        default_out = []
        rec_default = DynamicGestureRecognizer()
        for t, d in times_dists:
            dx, _ = palm_delta(d, 0.0)
            hand = shifted_hand(template, dx, 0.0)
            default_out.append(rec_default.recognize(raw_packet(t, [hand])))
        self.assertEqual(len(completed(default_out)), 1)

        rec_five = DynamicGestureRecognizer(DynamicSwipeConfig(min_samples=5))
        five_out = []
        for t, d in times_dists:
            dx, _ = palm_delta(d, 0.0)
            five_out.append(rec_five.recognize(raw_packet(t, [shifted_hand(template, dx, 0.0)])))
        self.assertEqual(completed(five_out), [])

    def test_palm_scale_change_guard(self) -> None:
        rec = DynamicGestureRecognizer()
        template = make_template()
        results = []
        for i in range(10):
            t = i * 20_000
            scale = 1.0 + i * 0.05
            dx, _ = palm_delta(i * 0.12, 0.0)
            results.append(
                rec.recognize(raw_packet(t, [shifted_hand(template, dx, 0.0, scale=scale)]))
            )
        self.assertEqual(completed(results), [])


class SafetyAndProtocolTests(unittest.TestCase):
    def test_non_landmark_and_non_dict_messages_ignored(self) -> None:
        rec = DynamicGestureRecognizer()
        template = make_template()
        for i in range(4):
            dx, _ = palm_delta(i * 0.08, 0.0)
            rec.recognize(raw_packet(i * 20_000, [shifted_hand(template, dx, 0.0)]))
        for msg in (
            {"type": "TrackingStatus", "timestamp_us": 75_000, "status": "Ok"},
            {"type": "DiagnosticRecord", "timestamp_us": 76_000},
            {"type": "PerformanceStats", "timestamp_us": 77_000},
            {"type": "GestureEvent", "timestamp_us": 78_000},
            None,
            "LandmarkPacket",
            42,
        ):
            r = rec.recognize(msg)
            self.assertEqual(r.events, ())
            self.assertEqual(r.reason, "ignored_message")
        results = []
        for i in range(4, 14):
            t = 80_000 + (i - 4) * 20_000
            dx, _ = palm_delta(i * 0.12, 0.0)
            results.append(rec.recognize(raw_packet(t, [shifted_hand(template, dx, 0.0)])))
        self.assertEqual(len(completed(results)), 1)

    def test_invalid_packets_reasons(self) -> None:
        rec = DynamicGestureRecognizer()
        base = make_template()
        cases = [
            ({"type": "LandmarkPacket", "timestamp_us": 10_000}, "invalid_packet"),
            (raw_packet(-5, [base]), "invalid_packet"),
            (raw_packet(10_000, [base, base, base]), "too_many_hands"),
            (raw_packet(10_000, None, state="Tracked"), "invalid_packet"),
        ]
        for pkt_data, expected_reason in cases:
            with self.subTest(expected_reason=expected_reason):
                r = rec.recognize(pkt_data)
                self.assertEqual(r.reason, expected_reason)
                self.assertEqual(r.state, "Invalidated")

    def test_events_json_serializable_and_finite(self) -> None:
        rec = DynamicGestureRecognizer()
        results = []
        for idx, gesture in enumerate(SWIPE_GESTURES):
            out, _, _ = feed_linear_swipe(rec, gesture, start_ts=idx * 2_000_000)
            results.extend(out)
            rec.reset()
        template = make_template()
        for i in range(20):
            t = i * 30_000
            d = min(0.6, i * 0.1)
            dx, _ = palm_delta(d if i < 8 else 0.6 - (i - 8) * 0.1, 0.0)
            hand = shifted_hand(template, dx, 0.0)
            results.append(rec.recognize(raw_packet(10_000_000 + t, [hand])))
        events = all_events(results)
        self.assertTrue(events)
        for event in events:
            self.assertIn(event.gesture, GESTURES)
            self.assertIn(event.category, GESTURE_CATEGORIES)
            self.assertIn(event.state, GESTURE_STATES)
            payload = json.dumps(event.to_dict(), allow_nan=False)
            self.assertTrue(payload)

    def test_module_has_no_phase2a_or_pointer_or_portal_imports(self) -> None:
        source_path = Path(__file__).resolve().parent.parent / "dynamic_gesture_recognition.py"
        tree = ast.parse(source_path.read_text(encoding="utf-8"))
        imported = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imported.update(alias.name for alias in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module:
                imported.add(node.module)
        forbidden = {
            "gesture_recognition",
            "gesture_diagnostics",
            "gesture_core",
            "phase2a_gesture_probe",
            "pointer_control",
            "portal_backend",
            "phase12_pointer_parent",
            "phase12_pointer_probe",
        }
        self.assertFalse(imported & forbidden)
        self.assertEqual(UNKNOWN, "UNKNOWN")


if __name__ == "__main__":
    unittest.main()

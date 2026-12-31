from __future__ import annotations

import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from gesture_diagnostics import (
    STATE_AMBIGUOUS,
    STATE_EXTENDED,
    STATE_FOLDED,
    DiagnosticTracker,
    diagnose_hand,
)
from gesture_recognition import UNKNOWN, RecognizerConfig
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


class DiagnoseHandTests(unittest.TestCase):
    def test_open_palm_diagnostics(self) -> None:
        hand = make_hand("OpenPalm", handedness="Left", hand_id=3)
        d = diagnose_hand(hand)
        self.assertTrue(d.valid)
        self.assertEqual(d.candidate_gesture, "OpenPalm")
        self.assertEqual(d.reason, "")
        self.assertEqual(d.handedness, "Left")
        self.assertEqual(d.hand_id, 3)
        self.assertGreater(d.confidence, 0.6)
        for finger in (d.thumb, d.index, d.middle, d.ring, d.pinky):
            self.assertEqual(finger.state, STATE_EXTENDED)
        for finger in (d.index, d.middle, d.ring, d.pinky):
            self.assertGreater(finger.extension_ratio, 1.25)
            self.assertGreater(finger.opposition, 0.55)
            self.assertGreater(finger.alignment, 0.0)
        self.assertGreater(d.palm_size, 0.01)
        self.assertGreater(d.thumb_index_distance, 0.0)
        self.assertGreater(d.thumb_to_index_mcp, 0.0)
        self.assertGreater(d.index_tip_to_mcp, 0.0)
        self.assertEqual(d.pinch_threshold, RecognizerConfig().pinch_threshold)
        self.assertEqual(d.min_confidence, RecognizerConfig().min_confidence)
        self.assertAlmostEqual(
            d.pinch_confidence,
            min(1.0, max(0.0, 1.0 - d.thumb_index_distance / d.pinch_threshold)),
        )

    def test_closed_fist_diagnostics(self) -> None:
        hand = make_hand("ClosedFist")
        d = diagnose_hand(hand)
        self.assertEqual(d.candidate_gesture, "ClosedFist")
        self.assertEqual(d.reason, "")
        self.assertEqual(d.thumb.state, STATE_FOLDED)
        for finger in (d.index, d.middle, d.ring, d.pinky):
            self.assertEqual(finger.state, STATE_FOLDED)
            self.assertTrue(
                finger.extension_ratio <= RecognizerConfig().finger_folded_ratio
                or finger.opposition < 0.15
                or finger.alignment <= 0.0
            )
        self.assertGreaterEqual(
            sum(1 for f in (d.index, d.middle, d.ring, d.pinky) if f.state == STATE_FOLDED), 3
        )
        self.assertGreater(d.thumb_index_distance, 0.0)

    def test_pinch_diagnostics(self) -> None:
        hand = make_hand("Pinch")
        d = diagnose_hand(hand)
        self.assertEqual(d.candidate_gesture, "Pinch")
        self.assertEqual(d.reason, "")
        self.assertLess(d.thumb_index_distance, d.pinch_threshold)
        self.assertLess(d.thumb_index_distance, d.thumb_to_index_mcp * 0.85)
        self.assertGreater(d.index_tip_to_mcp, 0.15)
        self.assertGreater(d.confidence, 0.6)

    def test_index_pointing_diagnostics(self) -> None:
        hand = make_hand("IndexPointing")
        d = diagnose_hand(hand)
        self.assertEqual(d.candidate_gesture, "IndexPointing")
        self.assertEqual(d.reason, "")
        self.assertEqual(d.index.state, STATE_EXTENDED)
        self.assertEqual(d.middle.state, STATE_FOLDED)
        self.assertEqual(d.ring.state, STATE_FOLDED)
        self.assertIn(d.pinky.state, {STATE_FOLDED, STATE_AMBIGUOUS})
        self.assertGreaterEqual(d.thumb_index_distance, d.pinch_threshold * 1.15)

    def test_ambiguous_pinch_or_point_reason(self) -> None:
        hand = make_hand("Pinch")
        hand["landmarks"][4] = {"x": 0.40, "y": 0.47, "z": 0.0}
        d = diagnose_hand(hand)
        self.assertEqual(d.candidate_gesture, UNKNOWN)
        self.assertEqual(d.reason, "ambiguous_pinch_or_point")
        self.assertEqual(d.index.state, STATE_EXTENDED)
        self.assertIn(d.pinky.state, {STATE_FOLDED, STATE_AMBIGUOUS})

    def test_borderline_uncertain_geometry_reason(self) -> None:
        hand = make_hand("OpenPalm")
        hand["landmarks"][8] = {"x": 0.50, "y": 0.56, "z": 0.0}
        hand["landmarks"][7] = {"x": 0.50, "y": 0.60, "z": 0.0}
        hand["landmarks"][6] = {"x": 0.50, "y": 0.64, "z": 0.0}
        d = diagnose_hand(hand)
        self.assertEqual(d.candidate_gesture, UNKNOWN)
        self.assertEqual(d.reason, "uncertain_geometry")
        self.assertIn(d.index.state, {STATE_AMBIGUOUS, STATE_FOLDED})

    def test_low_confidence_reason_and_empty_finger_states(self) -> None:
        hand = make_hand("OpenPalm", confidence=0.2)
        d = diagnose_hand(hand)
        self.assertFalse(d.valid)
        self.assertEqual(d.candidate_gesture, UNKNOWN)
        self.assertEqual(d.reason, "low_confidence")
        self.assertEqual(d.thumb.state, STATE_AMBIGUOUS)
        self.assertEqual(d.index.state, STATE_AMBIGUOUS)

    def test_missing_landmarks_reason(self) -> None:
        hand = make_hand("OpenPalm")
        hand["landmarks"] = hand["landmarks"][:10]
        d = diagnose_hand(hand)
        self.assertFalse(d.valid)
        self.assertEqual(d.reason, "missing_landmarks")
        self.assertEqual(d.palm_size, 0.0)

    def test_degenerate_palm_reason(self) -> None:
        hand = make_hand("OpenPalm")
        for point in hand["landmarks"]:
            point["x"] = 0.5
            point["y"] = 0.5
        d = diagnose_hand(hand)
        self.assertFalse(d.valid)
        self.assertEqual(d.candidate_gesture, UNKNOWN)
        self.assertEqual(d.reason, "occluded_or_degenerate")

    def test_to_dict_contains_all_required_fields(self) -> None:
        d = diagnose_hand(make_hand("IndexPointing"))
        payload = d.to_dict()
        for key in (
            "hand_id",
            "handedness",
            "confidence",
            "valid",
            "candidate_gesture",
            "reason",
            "palm_size",
            "thumb_index_distance",
            "thumb_to_index_mcp",
            "index_tip_to_mcp",
            "pinch_threshold",
            "pinch_confidence",
            "min_confidence",
            "thumb",
            "index",
            "middle",
            "ring",
            "pinky",
        ):
            self.assertIn(key, payload)
        for finger in ("thumb", "index", "middle", "ring", "pinky"):
            self.assertEqual(
                set(payload[finger]), {"state", "extension_ratio", "opposition", "alignment"}
            )


class DiagnosticTrackerTests(unittest.TestCase):
    def test_emits_only_on_candidate_and_ambiguity_changes(self) -> None:
        tracker = DiagnosticTracker()
        hand = make_hand("OpenPalm")
        first = tracker.update_packet(packet(0, [hand]))
        self.assertEqual(len(first), 1)
        self.assertEqual(first[0]["candidate_gesture"], "OpenPalm")
        self.assertEqual(tracker.update_packet(packet(20_000, [hand])), [])

        ambiguous = make_hand("Pinch")
        ambiguous["landmarks"][4] = {"x": 0.40, "y": 0.47, "z": 0.0}
        second = tracker.update_packet(packet(40_000, [ambiguous]))
        self.assertEqual(len(second), 1)
        self.assertEqual(second[0]["candidate_gesture"], UNKNOWN)
        self.assertEqual(second[0]["reason"], "ambiguous_pinch_or_point")
        self.assertEqual(tracker.update_packet(packet(60_000, [ambiguous])), [])

    def test_emits_invalidation_once_on_tracking_loss(self) -> None:
        tracker = DiagnosticTracker()
        tracker.update_packet(packet(0, [make_hand("ClosedFist")]))
        lost = tracker.update_packet(packet(20_000, None, state="TrackingLost"))
        self.assertEqual(len(lost), 1)
        self.assertEqual(lost[0]["candidate_gesture"], UNKNOWN)
        self.assertEqual(lost[0]["reason"], "tracking_lost")
        self.assertEqual(tracker.update_packet(packet(40_000, None, state="TrackingLost")), [])

        recovered = tracker.update_packet(packet(60_000, [make_hand("ClosedFist")]))
        self.assertEqual(len(recovered), 1)
        self.assertEqual(recovered[0]["candidate_gesture"], "ClosedFist")

    def test_per_hand_diagnostics_are_independent(self) -> None:
        tracker = DiagnosticTracker()
        left = make_hand("OpenPalm", handedness="Left", hand_id=1, mirror_x=True)
        right = make_hand("ClosedFist", handedness="Right", hand_id=2)
        first = tracker.update_packet(packet(0, [left, right]))
        self.assertEqual(len(first), 2)
        self.assertEqual({d["handedness"] for d in first}, {"Left", "Right"})

        changed_right = make_hand("Pinch", handedness="Right", hand_id=2)
        second = tracker.update_packet(packet(20_000, [left, changed_right]))
        self.assertEqual(len(second), 1)
        self.assertEqual(second[0]["handedness"], "Right")
        self.assertEqual(second[0]["candidate_gesture"], "Pinch")

    def test_invalid_packet_emits_invalidation_reason(self) -> None:
        tracker = DiagnosticTracker()
        tracker.update_packet(packet(0, [make_hand("IndexPointing")]))
        invalid = tracker.update_packet({"type": "LandmarkPacket", "timestamp_us": 1})
        self.assertEqual(len(invalid), 1)
        self.assertEqual(invalid[0]["reason"], "invalid_packet")
        self.assertEqual(tracker.update_packet({"type": "LandmarkPacket", "timestamp_us": 2}), [])

    def test_too_many_hands_emits_reason(self) -> None:
        tracker = DiagnosticTracker()
        hands = [
            make_hand("OpenPalm", handedness="Left", hand_id=1),
            make_hand("ClosedFist", handedness="Right", hand_id=2),
            make_hand("Pinch", handedness="Right", hand_id=3),
        ]
        result = tracker.update_packet(packet(0, hands))
        self.assertEqual(len(result), 1)
        self.assertEqual(result[0]["reason"], "too_many_hands")


if __name__ == "__main__":
    unittest.main()

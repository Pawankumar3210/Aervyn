from __future__ import annotations

import math

from protocol import HANDEDNESS, LANDMARK_COUNT, MAX_HANDS


def _clamp(value: float, low: float, high: float) -> tuple[float, bool]:
    if not math.isfinite(value):
        return 0.0, True
    clamped = min(high, max(low, value))
    return clamped, clamped != value


def parse_hand_result(
    result: object,
    timestamp_us: int,
    frame_width: int,
    frame_height: int,
) -> dict:
    raw_landmarks = list(getattr(result, "hand_landmarks", []) or [])
    raw_handedness = list(getattr(result, "handedness", []) or [])
    hands: list[dict] = []
    handedness: list[str] = []
    confidences: list[float] = []
    skipped_hands = 0
    clamped_coordinates = 0
    invalid_hand = False

    for index, (points, categories) in enumerate(zip(raw_landmarks, raw_handedness)):
        if len(hands) >= MAX_HANDS:
            skipped_hands += 1
            continue
        if len(points) != LANDMARK_COUNT or not categories:
            skipped_hands += 1
            continue
        category = categories[0]
        name = category.category_name if category.category_name in HANDEDNESS else "Unknown"
        raw_score = float(category.score)
        if not math.isfinite(raw_score):
            skipped_hands += 1
            continue
        score = min(1.0, max(0.0, raw_score))
        normalized = []
        for point in points:
            x, x_clamped = _clamp(float(point.x), 0.0, 1.0)
            y, y_clamped = _clamp(float(point.y), 0.0, 1.0)
            z, z_clamped = _clamp(float(point.z), -10.0, 10.0)
            clamped_coordinates += int(x_clamped) + int(y_clamped) + int(z_clamped)
            normalized.append({"x": x, "y": y, "z": z})
        hands.append(
            {
                "hand_id": index,
                "handedness": name,
                "handedness_score": score,
                "landmarks": normalized,
            }
        )
        handedness.append(name)
        confidences.append(score)

    if raw_landmarks and not hands and not skipped_hands:
        invalid_hand = True
    state = "Tracked" if hands else "TrackingLost"
    packet = {
        "type": "LandmarkPacket",
        "timestamp_us": timestamp_us,
        "frame_width": frame_width,
        "frame_height": frame_height,
        "state": state,
        "hands": hands,
    }
    return {
        "packet": packet,
        "handedness": handedness,
        "confidences": confidences,
        "hand_count": len(hands),
        "skipped_hands": skipped_hands,
        "clamped_coordinates": clamped_coordinates,
        "invalid_hand": invalid_hand,
    }

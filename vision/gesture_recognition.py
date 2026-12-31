from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

from protocol import HANDEDNESS, LANDMARK_COUNT, TRACKING_STATES

UNKNOWN = "UNKNOWN"
GESTURE_NAMES = ("OpenPalm", "ClosedFist", "Pinch", "IndexPointing")
SUPPORTED_GESTURES = frozenset(GESTURE_NAMES)
TRANSITION_STATES = frozenset(
    {"Started", "Recognized", "Held", "Released", "Completed", "Invalidated"}
)
SAFETY_REASONS = frozenset(
    {
        "invalid_hand",
        "invalid_handedness",
        "missing_landmarks",
        "invalid_landmarks",
        "occluded_or_degenerate",
    }
)
TRANSIENT_REASONS = frozenset(
    {"low_confidence", "uncertain_geometry", "ambiguous_pinch_or_point"}
)

WRIST = 0
THUMB_CMC = 1
THUMB_MCP = 2
THUMB_IP = 3
THUMB_TIP = 4
INDEX_MCP = 5
INDEX_PIP = 6
INDEX_DIP = 7
INDEX_TIP = 8
MIDDLE_MCP = 9
MIDDLE_PIP = 10
MIDDLE_DIP = 11
MIDDLE_TIP = 12
RING_MCP = 13
RING_PIP = 14
RING_DIP = 15
RING_TIP = 16
PINKY_MCP = 17
PINKY_PIP = 18
PINKY_DIP = 19
PINKY_TIP = 20

PALM_IDS = (WRIST, INDEX_MCP, MIDDLE_MCP, RING_MCP, PINKY_MCP)
FINGER_CHAINS = (
    (INDEX_MCP, INDEX_PIP, INDEX_TIP),
    (MIDDLE_MCP, MIDDLE_PIP, MIDDLE_TIP),
    (RING_MCP, RING_PIP, RING_TIP),
    (PINKY_MCP, PINKY_PIP, PINKY_TIP),
)
EPS = 1e-9
FOLDED_SPAN_RATIO = 1.5


@dataclass(frozen=True)
class RecognizerConfig:
    min_confidence: float = 0.6
    pinch_threshold: float = 0.35
    min_palm_size: float = 0.01
    confirm_frames: int = 3
    release_frames: int = 2
    cooldown_us: int = 250_000
    max_hands: int = 2
    finger_extended_ratio: float = 1.25
    finger_extended_opposition: float = 0.55
    finger_folded_ratio: float = 1.05
    thumb_extended_ratio: float = 1.05
    finger_extended_span: float = 0.80
    finger_folded_span: float = 0.45

    def validate(self) -> None:
        if not math.isfinite(self.min_confidence) or not 0.0 < self.min_confidence <= 1.0:
            raise ValueError("min_confidence out of range")
        if not math.isfinite(self.pinch_threshold) or not 0.01 <= self.pinch_threshold <= 2.0:
            raise ValueError("pinch_threshold out of range")
        if not math.isfinite(self.min_palm_size) or not 0.0 < self.min_palm_size < 1.0:
            raise ValueError("min_palm_size out of range")
        if not 1 <= self.confirm_frames <= 60:
            raise ValueError("confirm_frames out of range")
        if not 1 <= self.release_frames <= 60:
            raise ValueError("release_frames out of range")
        if self.cooldown_us < 0 or self.cooldown_us > 10_000_000:
            raise ValueError("cooldown_us out of range")
        if not 1 <= self.max_hands <= 2:
            raise ValueError("max_hands out of range")
        for name in (
            "finger_extended_ratio",
            "finger_extended_opposition",
            "finger_folded_ratio",
            "thumb_extended_ratio",
        ):
            value = getattr(self, name)
            if not math.isfinite(value) or value <= 0.0 or value > 10.0:
                raise ValueError(f"{name} out of range")
        for name in ("finger_extended_span", "finger_folded_span"):
            value = getattr(self, name)
            if not math.isfinite(value) or not 0.05 <= value <= 10.0:
                raise ValueError(f"{name} out of range")
        if self.finger_folded_span >= self.finger_extended_span:
            raise ValueError("finger spans must have folded < extended")


@dataclass(frozen=True)
class Classification:
    gesture: str
    confidence: float
    reason: str
    hand_id: int
    handedness: str
    fingers: tuple[bool, ...] | None = None
    pinch_ratio: float = 0.0
    palm_size: float = 0.0


@dataclass(frozen=True)
class RecognitionEvent:
    gesture: str
    state: str
    hand_id: int
    handedness: str
    hand_count: int
    confidence: float
    timestamp_us: int
    duration_us: int
    reason: str = ""


@dataclass(frozen=True)
class RecognitionResult:
    gesture: str
    state: str
    confidence: float
    reason: str
    hand_id: int
    handedness: str
    hand_count: int
    timestamp_us: int
    events: tuple[RecognitionEvent, ...] = ()


@dataclass(frozen=True)
class _Geometry:
    points: tuple[tuple[float, float], ...]
    palm_size: float
    pinch_ratio: float
    fingers: tuple[bool | None, ...]


@dataclass
class _HandState:
    candidate: tuple[str, int, int] | None = None
    active: tuple[str, int] | None = None
    last_fired: tuple[str, int] | None = None
    last_classification: Classification | None = None
    misses: int = 0
    last_emitted: tuple[str, str] | None = None
    identity: tuple[str, int] | None = None


def _distance(a: tuple[float, float], b: tuple[float, float]) -> float:
    return math.hypot(a[0] - b[0], a[1] - b[1])


def _opposition(
    a: tuple[float, float],
    joint: tuple[float, float],
    b: tuple[float, float],
) -> float:
    v1x, v1y = a[0] - joint[0], a[1] - joint[1]
    v2x, v2y = b[0] - joint[0], b[1] - joint[1]
    n1 = math.hypot(v1x, v1y)
    n2 = math.hypot(v2x, v2y)
    if n1 <= EPS or n2 <= EPS:
        return 0.0
    return -((v1x * v2x + v1y * v2y) / (n1 * n2))


def _valid_hand(hand: Any, config: RecognizerConfig) -> tuple[bool, str]:
    if not isinstance(hand, dict):
        return False, "invalid_hand"
    if hand.get("handedness") not in HANDEDNESS:
        return False, "invalid_handedness"
    score = hand.get("handedness_score")
    if type(score) not in (int, float) or isinstance(score, bool) or not math.isfinite(score):
        return False, "low_confidence"
    if not 0.0 <= score <= 1.0:
        return False, "low_confidence"
    if score < config.min_confidence:
        return False, "low_confidence"
    landmarks = hand.get("landmarks")
    if not isinstance(landmarks, (list, tuple)) or len(landmarks) != LANDMARK_COUNT:
        return False, "missing_landmarks"
    for point in landmarks:
        if not isinstance(point, dict):
            return False, "missing_landmarks"
        x, y, z = point.get("x"), point.get("y"), point.get("z")
        if any(
            type(v) not in (int, float) or isinstance(v, bool) or not math.isfinite(v)
            for v in (x, y, z)
        ):
            return False, "invalid_landmarks"
        if not 0.0 <= x <= 1.0 or not 0.0 <= y <= 1.0 or not -10.0 <= z <= 10.0:
            return False, "invalid_landmarks"
    return True, ""


def measure_finger(
    points: tuple[tuple[float, float], ...],
    mcp: int,
    pip: int,
    tip: int,
) -> tuple[float, float, float]:
    ratio = _distance(points[mcp], points[tip]) / max(_distance(points[mcp], points[pip]), EPS)
    opposition = _opposition(points[mcp], points[pip], points[tip])
    alignment = _distance(points[tip], (0.0, 0.0)) - _distance(points[pip], (0.0, 0.0))
    return ratio, opposition, alignment


def measure_thumb(points: tuple[tuple[float, float], ...]) -> tuple[float, float, float]:
    anchor = points[INDEX_MCP]
    ratio = _distance(points[THUMB_MCP], points[THUMB_TIP]) / max(
        _distance(points[THUMB_CMC], points[THUMB_MCP]), EPS
    )
    opposition = _opposition(points[THUMB_CMC], points[THUMB_MCP], points[THUMB_TIP])
    alignment = _distance(anchor, points[THUMB_TIP]) / max(
        _distance(anchor, points[THUMB_IP]), EPS
    )
    return ratio, opposition, alignment


def _finger_state(
    points: tuple[tuple[float, float], ...],
    mcp: int,
    pip: int,
    tip: int,
    config: RecognizerConfig,
) -> bool | None:
    ratio, opposition, alignment = measure_finger(points, mcp, pip, tip)
    tip_span = _distance(points[mcp], points[tip])
    reach = alignment > 0.0
    extended = (
        ratio >= config.finger_extended_ratio
        and opposition >= config.finger_extended_opposition
        and reach
        and tip_span >= config.finger_extended_span
    )
    folded = (
        ratio <= config.finger_folded_ratio
        or opposition < 0.15
        or (tip_span <= config.finger_folded_span and ratio >= FOLDED_SPAN_RATIO)
    )
    if extended:
        return True
    if folded:
        return False
    return None


def _thumb_state(points: tuple[tuple[float, float], ...], config: RecognizerConfig) -> bool | None:
    ratio, opposition, alignment = measure_thumb(points)
    extended = (
        alignment > 1.03
        and ratio >= config.thumb_extended_ratio
        and opposition >= config.finger_extended_opposition
    )
    folded = ratio <= 0.95 or (
        _distance(points[THUMB_TIP], points[INDEX_MCP]) < 0.45 and opposition < 0.2
    )
    if extended:
        return True
    if folded:
        return False
    return None


def build_geometry(hand: dict, config: RecognizerConfig) -> _Geometry | None:
    raw = [(float(p["x"]), float(p["y"])) for p in hand["landmarks"]]
    cx = sum(raw[i][0] for i in PALM_IDS) / len(PALM_IDS)
    cy = sum(raw[i][1] for i in PALM_IDS) / len(PALM_IDS)
    palm_size = _distance(raw[WRIST], raw[MIDDLE_MCP])
    if not math.isfinite(palm_size) or palm_size <= config.min_palm_size:
        return None
    points = tuple(((x - cx) / palm_size, (y - cy) / palm_size) for x, y in raw)
    pinch_ratio = _distance(points[THUMB_TIP], points[INDEX_TIP])
    fingers = [_thumb_state(points, config)]
    for mcp, pip, tip in FINGER_CHAINS:
        fingers.append(_finger_state(points, mcp, pip, tip, config))
    return _Geometry(points, palm_size, pinch_ratio, tuple(fingers))


_geometry = build_geometry


def pinch_proximity_confidence(pinch_ratio: float, config: RecognizerConfig) -> float:
    full = config.pinch_threshold * 0.5
    if pinch_ratio <= full:
        return 1.0
    return min(
        1.0,
        max(0.0, (config.pinch_threshold - pinch_ratio) / (config.pinch_threshold - full)),
    )


def classify_geometry(geometry: _Geometry, config: RecognizerConfig) -> tuple[str, float, str]:
    fingers = geometry.fingers
    points = geometry.points
    thumb_index = _distance(points[THUMB_TIP], points[INDEX_TIP])
    thumb_to_index_mcp = _distance(points[THUMB_TIP], points[INDEX_MCP])
    index_tip_to_mcp = _distance(points[INDEX_TIP], points[INDEX_MCP])
    pinch_confidence = pinch_proximity_confidence(geometry.pinch_ratio, config)
    if (
        geometry.pinch_ratio < config.pinch_threshold
        and thumb_index < thumb_to_index_mcp * 0.85
        and index_tip_to_mcp > 0.15
        and pinch_confidence >= config.min_confidence
    ):
        return "Pinch", pinch_confidence, ""

    thumb, index, middle, ring, pinky = fingers
    non_index = (middle, ring, pinky)
    non_index_extended = sum(1 for value in non_index if value is True)
    non_index_folded = sum(1 for value in non_index if value is False)
    non_index_unknown = sum(1 for value in non_index if value is None)

    if index is True and non_index_extended == 3 and thumb is not False:
        return "OpenPalm", 0.9, ""
    if index is True and middle is False and ring is False and pinky is not True:
        # Thumb/pinky can be noisy in live camera frames for pointing poses.
        if geometry.pinch_ratio < config.pinch_threshold * 0.85:
            return UNKNOWN, 0.0, "ambiguous_pinch_or_point"
        if pinky is False or non_index_unknown <= 1:
            return "IndexPointing", 0.9, ""
    if index is False and non_index_extended == 0 and thumb is not True:
        # One noisy non-index finger should not force UNKNOWN during a stable fist.
        if non_index_unknown <= 1:
            return "ClosedFist", 0.9, ""
    return UNKNOWN, 0.0, "uncertain_geometry"


class StaticGestureRecognizer:
    def __init__(self, config: RecognizerConfig | None = None) -> None:
        self.config = config or RecognizerConfig()
        self.config.validate()
        self._slots = [_HandState() for _ in range(self.config.max_hands)]
        self._last_ts: int | None = None

    def reset(self) -> None:
        self._slots = [_HandState() for _ in range(self.config.max_hands)]
        self._last_ts = None

    def classify_hand(self, hand: Any) -> Classification:
        valid, reason = _valid_hand(hand, self.config)
        hand_id = hand.get("hand_id", 0) if isinstance(hand, dict) else 0
        handedness = hand.get("handedness", "Unknown") if isinstance(hand, dict) else "Unknown"
        if not valid:
            return Classification(UNKNOWN, 0.0, reason, hand_id, handedness)
        geometry = _geometry(hand, self.config)
        if geometry is None:
            return Classification(UNKNOWN, 0.0, "occluded_or_degenerate", hand_id, handedness)
        gesture, geometric_confidence, reason = classify_geometry(geometry, self.config)
        confidence = geometric_confidence * float(hand["handedness_score"])
        if gesture == UNKNOWN or confidence < self.config.min_confidence:
            return Classification(
                UNKNOWN,
                0.0,
                reason or "low_confidence",
                hand_id,
                handedness,
                geometry.fingers,
                geometry.pinch_ratio,
                geometry.palm_size,
            )
        return Classification(
            gesture,
            confidence,
            "",
            hand_id,
            handedness,
            geometry.fingers,
            geometry.pinch_ratio,
            geometry.palm_size,
        )

    def recognize(self, packet: Any) -> RecognitionResult:
        config = self.config
        ts = packet.get("timestamp_us") if isinstance(packet, dict) else None
        hands = packet.get("hands") if isinstance(packet, dict) else None
        state = packet.get("state") if isinstance(packet, dict) else None
        hand_count = len(hands) if isinstance(hands, (list, tuple)) else 0
        events: list[RecognitionEvent] = []
        reason = ""

        valid_packet = (
            isinstance(packet, dict)
            and type(ts) is int
            and ts >= 0
            and packet.get("frame_width", 0) > 0
            and packet.get("frame_height", 0) > 0
            and state in TRACKING_STATES
            and (
                isinstance(hands, (list, tuple))
                or (hands is None and state in ("TrackingLost", "NoHand"))
            )
        )
        non_monotonic = valid_packet and self._last_ts is not None and ts < self._last_ts
        if valid_packet:
            self._last_ts = max(self._last_ts or 0, ts)

        invalid_handling = (
            not valid_packet
            or non_monotonic
            or state != "Tracked"
            or hand_count == 0
            or hand_count > config.max_hands
        )
        if invalid_handling:
            if not valid_packet:
                reason = "invalid_packet"
            elif non_monotonic:
                reason = "non_monotonic"
            elif state != "Tracked" or hand_count == 0:
                reason = "tracking_lost"
            else:
                reason = "too_many_hands"
            now = ts if type(ts) is int and ts >= 0 else (self._last_ts or 0)
            primary_events: list[RecognitionEvent] = []
            for index, slot in enumerate(self._slots):
                released = self._release(slot, hand_count, now, "Invalidated", reason)
                events.extend(released)
                if index == 0:
                    primary_events = released
            return RecognitionResult(
                UNKNOWN,
                UNKNOWN,
                0.0,
                reason,
                0,
                "Unknown",
                min(hand_count, config.max_hands),
                now,
                tuple(events),
            )

        classifications = [self.classify_hand(hand) for hand in hands[: config.max_hands]]
        assigned: list[Classification | None] = [None] * config.max_hands
        used: set[int] = set()

        # Preserve identity by handedness first, then id, to avoid slot churn when
        # MediaPipe ordering/ids fluctuate frame-to-frame.
        for slot_index, slot in enumerate(self._slots):
            if slot.identity is None:
                continue
            for idx, classification in enumerate(classifications):
                if idx in used:
                    continue
                if classification.handedness == slot.identity[0]:
                    assigned[slot_index] = classification
                    used.add(idx)
                    break
        for slot_index, slot in enumerate(self._slots):
            if slot.identity is None or assigned[slot_index] is not None:
                continue
            for idx, classification in enumerate(classifications):
                if idx in used:
                    continue
                if (classification.handedness, classification.hand_id) == slot.identity:
                    assigned[slot_index] = classification
                    used.add(idx)
                    break
        for slot_index in range(config.max_hands):
            if assigned[slot_index] is not None:
                continue
            for idx, classification in enumerate(classifications):
                if idx in used:
                    continue
                assigned[slot_index] = classification
                used.add(idx)
                break

        primary_events: list[RecognitionEvent] = []
        for slot_index, classification in enumerate(assigned):
            slot = self._slots[slot_index]
            if classification is not None:
                slot.identity = (classification.handedness, classification.hand_id)
                slot.last_classification = classification
                slot_events = self._update_slot(slot, classification, hand_count, ts)
            else:
                slot.identity = None
                slot_events = self._release(
                    slot, hand_count, ts, "Invalidated", "tracking_lost"
                )
            events.extend(slot_events)
            if slot_index == 0:
                primary_events = slot_events

        primary = classifications[0]
        active = self._slots[0].active
        gesture = active[0] if active else UNKNOWN
        last_state = primary_events[-1].state if primary_events else ("Held" if active else UNKNOWN)
        confidence = primary.confidence if active else 0.0
        result_reason = "" if active else (primary.reason or "awaiting_confirmation")
        return RecognitionResult(
            gesture,
            last_state,
            confidence,
            result_reason,
            primary.hand_id,
            primary.handedness,
            hand_count,
            ts,
            tuple(events),
        )

    def _make_event(
        self,
        gesture: str,
        state: str,
        classification: Classification,
        hand_count: int,
        timestamp_us: int,
        started_us: int,
        reason: str = "",
    ) -> RecognitionEvent:
        return RecognitionEvent(
            gesture=gesture,
            state=state,
            hand_id=classification.hand_id,
            handedness=classification.handedness,
            hand_count=hand_count,
            confidence=classification.confidence,
            timestamp_us=timestamp_us,
            duration_us=max(0, timestamp_us - started_us),
            reason=reason,
        )

    def _release(
        self,
        slot: _HandState,
        hand_count: int,
        timestamp_us: int,
        final_state: str,
        reason: str,
    ) -> list[RecognitionEvent]:
        events: list[RecognitionEvent] = []
        if slot.active is not None:
            gesture, started = slot.active
            info = slot.last_classification or Classification(gesture, 0.0, reason, 0, "Unknown")
            for event_state in ("Released", final_state):
                self._emit(
                    slot,
                    events,
                    self._make_event(
                        gesture, event_state, info, hand_count, timestamp_us, started, reason
                    ),
                )
            slot.last_fired = (gesture, timestamp_us)
        slot.active = None
        slot.candidate = None
        slot.misses = 0
        slot.last_emitted = None
        return events

    def _emit(
        self,
        slot: _HandState,
        events: list[RecognitionEvent],
        event: RecognitionEvent,
        *,
        dedupe_held: bool = False,
    ) -> None:
        key = (event.gesture, event.state)
        if dedupe_held and event.state == "Held" and slot.last_emitted == key:
            return
        slot.last_emitted = key
        events.append(event)

    def _update_slot(
        self,
        slot: _HandState,
        classification: Classification,
        hand_count: int,
        timestamp_us: int,
    ) -> list[RecognitionEvent]:
        events: list[RecognitionEvent] = []
        if classification.gesture == UNKNOWN and classification.reason in SAFETY_REASONS:
            events.extend(
                self._release(slot, hand_count, timestamp_us, "Invalidated", classification.reason)
            )
            return events

        if slot.active is not None:
            if classification.gesture == slot.active[0]:
                slot.misses = 0
                slot.candidate = None
                self._emit(
                    slot,
                    events,
                    self._make_event(
                        slot.active[0],
                        "Held",
                        classification,
                        hand_count,
                        timestamp_us,
                        slot.active[1],
                    ),
                    dedupe_held=True,
                )
                return events
            slot.candidate = None
            if classification.gesture == UNKNOWN and classification.reason in TRANSIENT_REASONS:
                slot.misses += 1
                if slot.misses < self.config.release_frames:
                    return events
                final_state = "Invalidated"
                reason = classification.reason or "transient_unknown"
            elif classification.gesture == UNKNOWN:
                slot.misses = self.config.release_frames
                final_state = "Invalidated"
                reason = classification.reason or "unknown"
            else:
                slot.misses = self.config.release_frames
                final_state = "Completed"
                reason = "gesture_changed"
            events.extend(
                self._release(
                    slot,
                    hand_count,
                    timestamp_us,
                    final_state,
                    reason,
                )
            )
            return events

        gesture = classification.gesture
        if gesture == UNKNOWN:
            if slot.candidate is not None and classification.reason in TRANSIENT_REASONS:
                slot.misses += 1
                if slot.misses >= self.config.release_frames:
                    slot.candidate = None
                    slot.misses = 0
                return events
            slot.candidate = None
            slot.misses = 0
            return events

        cooldown = (
            slot.last_fired is not None
            and slot.last_fired[0] == gesture
            and timestamp_us - slot.last_fired[1] < self.config.cooldown_us
        )
        if cooldown:
            slot.candidate = None
            slot.misses = 0
            return events

        if slot.candidate is not None and slot.candidate[0] == gesture:
            cand_id, count, first_ts = slot.candidate
            next_count = count + 1
            slot.candidate = (cand_id, next_count, first_ts)
            slot.misses = 0
        else:
            slot.candidate = (gesture, 1, timestamp_us)
            slot.misses = 0
            self._emit(
                slot,
                events,
                self._make_event(
                    gesture, "Started", classification, hand_count, timestamp_us, timestamp_us
                ),
            )
            return events

        if next_count >= self.config.confirm_frames:
            slot.candidate = None
            slot.active = (gesture, first_ts)
            slot.last_fired = (gesture, timestamp_us)
            self._emit(
                slot,
                events,
                self._make_event(
                    gesture, "Recognized", classification, hand_count, timestamp_us, first_ts
                ),
            )
        return events

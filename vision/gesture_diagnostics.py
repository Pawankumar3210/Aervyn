from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any

from gesture_recognition import (
    FINGER_CHAINS,
    INDEX_MCP,
    INDEX_TIP,
    THUMB_TIP,
    UNKNOWN,
    RecognizerConfig,
    StaticGestureRecognizer,
    _distance,
    _valid_hand,
    build_geometry,
    measure_finger,
    measure_thumb,
    pinch_proximity_confidence,
)
from protocol import TRACKING_STATES

STATE_EXTENDED = "extended"
STATE_FOLDED = "folded"
STATE_AMBIGUOUS = "ambiguous"


@dataclass(frozen=True)
class FingerDiagnostic:
    state: str
    extension_ratio: float
    opposition: float
    alignment: float


@dataclass(frozen=True)
class HandDiagnostic:
    hand_id: int
    handedness: str
    confidence: float
    valid: bool
    candidate_gesture: str
    reason: str
    palm_size: float
    thumb_index_distance: float
    thumb_to_index_mcp: float
    index_tip_to_mcp: float
    pinch_threshold: float
    pinch_confidence: float
    min_confidence: float
    thumb: FingerDiagnostic
    index: FingerDiagnostic
    middle: FingerDiagnostic
    ring: FingerDiagnostic
    pinky: FingerDiagnostic

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _round(value: float) -> float:
    return round(value, 4) if math.isfinite(value) else 0.0


def _label(value: bool | None) -> str:
    if value is True:
        return STATE_EXTENDED
    if value is False:
        return STATE_FOLDED
    return STATE_AMBIGUOUS


def _empty_finger() -> FingerDiagnostic:
    return FingerDiagnostic(STATE_AMBIGUOUS, 0.0, 0.0, 0.0)


def diagnose_hand(
    hand: Any,
    config: RecognizerConfig | None = None,
    recognizer: StaticGestureRecognizer | None = None,
) -> HandDiagnostic:
    cfg = config or (recognizer.config if recognizer is not None else RecognizerConfig())
    classifier = recognizer or StaticGestureRecognizer(cfg)
    hand_id = hand.get("hand_id", 0) if isinstance(hand, dict) else 0
    handedness = hand.get("handedness", "Unknown") if isinstance(hand, dict) else "Unknown"
    valid, reason = _valid_hand(hand, cfg)
    classification = classifier.classify_hand(hand)
    geometry = build_geometry(hand, cfg) if valid else None

    if geometry is None:
        return HandDiagnostic(
            hand_id=hand_id,
            handedness=handedness,
            confidence=0.0,
            valid=False,
            candidate_gesture=UNKNOWN,
            reason=reason or "occluded_or_degenerate",
            palm_size=0.0,
            thumb_index_distance=0.0,
            thumb_to_index_mcp=0.0,
            index_tip_to_mcp=0.0,
            pinch_threshold=cfg.pinch_threshold,
            pinch_confidence=0.0,
            min_confidence=cfg.min_confidence,
            thumb=_empty_finger(),
            index=_empty_finger(),
            middle=_empty_finger(),
            ring=_empty_finger(),
            pinky=_empty_finger(),
        )

    points = geometry.points
    thumb_ratio, thumb_opposition, thumb_alignment = measure_thumb(points)
    finger_measurements = [
        measure_finger(points, mcp, pip, tip) for mcp, pip, tip in FINGER_CHAINS
    ]
    thumb, index, middle, ring, pinky = geometry.fingers

    def _finger(value: bool | None, measurement: tuple[float, float, float]) -> FingerDiagnostic:
        ratio, opposition, alignment = measurement
        return FingerDiagnostic(_label(value), _round(ratio), _round(opposition), _round(alignment))

    return HandDiagnostic(
        hand_id=hand_id,
        handedness=handedness,
        confidence=_round(classification.confidence),
        valid=True,
        candidate_gesture=classification.gesture,
        reason=classification.reason,
        palm_size=_round(geometry.palm_size),
        thumb_index_distance=_round(geometry.pinch_ratio),
        thumb_to_index_mcp=_round(_distance(points[THUMB_TIP], points[INDEX_MCP])),
        index_tip_to_mcp=_round(_distance(points[INDEX_TIP], points[INDEX_MCP])),
        pinch_threshold=cfg.pinch_threshold,
        pinch_confidence=pinch_proximity_confidence(geometry.pinch_ratio, cfg),
        min_confidence=cfg.min_confidence,
        thumb=FingerDiagnostic(
            _label(thumb), _round(thumb_ratio), _round(thumb_opposition), _round(thumb_alignment)
        ),
        index=_finger(index, finger_measurements[0]),
        middle=_finger(middle, finger_measurements[1]),
        ring=_finger(ring, finger_measurements[2]),
        pinky=_finger(pinky, finger_measurements[3]),
    )


def _signature(diagnostic: HandDiagnostic) -> tuple[object, ...]:
    return (
        diagnostic.candidate_gesture,
        diagnostic.reason,
        diagnostic.thumb.state,
        diagnostic.index.state,
        diagnostic.middle.state,
        diagnostic.ring.state,
        diagnostic.pinky.state,
    )


class DiagnosticTracker:
    def __init__(self, config: RecognizerConfig | None = None) -> None:
        self.config = config or RecognizerConfig()
        self._recognizer = StaticGestureRecognizer(self.config)
        self._last: dict[tuple[str, int], tuple[object, ...]] = {}
        self._last_ts: int | None = None

    def update_packet(self, packet: Any) -> list[dict[str, Any]]:
        if not isinstance(packet, dict) or packet.get("type") != "LandmarkPacket":
            return []
        ts = packet.get("timestamp_us")
        state = packet.get("state")
        hands = packet.get("hands")
        valid = (
            type(ts) is int
            and ts >= 0
            and packet.get("frame_width", 0) > 0
            and packet.get("frame_height", 0) > 0
            and state in TRACKING_STATES
            and (
                isinstance(hands, (list, tuple))
                or (hands is None and state in ("TrackingLost", "NoHand"))
            )
        )
        non_monotonic = valid and self._last_ts is not None and ts < self._last_ts
        if valid:
            self._last_ts = max(self._last_ts or 0, ts)
        if not valid:
            return self._emit_invalidation("invalid_packet", "Unknown", 0)
        if non_monotonic:
            return self._emit_invalidation("non_monotonic", "Unknown", 0)
        if state != "Tracked" or not hands:
            return self._emit_invalidation("tracking_lost", "Unknown", 0)
        if len(hands) > self.config.max_hands:
            return self._emit_invalidation(
                "too_many_hands",
                "Unknown",
                min(len(hands), self.config.max_hands),
                force=True,
            )

        changed: list[dict[str, Any]] = []
        seen: set[tuple[str, int]] = set()
        for hand in hands[: self.config.max_hands]:
            diagnostic = diagnose_hand(hand, self.config, self._recognizer)
            key = (diagnostic.handedness, diagnostic.hand_id)
            seen.add(key)
            signature = _signature(diagnostic)
            if self._last.get(key) != signature:
                self._last[key] = signature
                changed.append(diagnostic.to_dict())
        for key in list(self._last):
            if key not in seen:
                del self._last[key]
        return changed

    def _emit_invalidation(
        self, reason: str, handedness: str, hand_id: int, *, force: bool = False
    ) -> list[dict[str, Any]]:
        if not self._last and not force:
            return []
        changed: list[dict[str, Any]] = []
        signature = (
            UNKNOWN,
            reason,
            STATE_AMBIGUOUS,
            STATE_AMBIGUOUS,
            STATE_AMBIGUOUS,
            STATE_AMBIGUOUS,
            STATE_AMBIGUOUS,
        )
        keys = list(self._last.items()) if self._last else [((handedness, hand_id), None)]
        for key, previous in keys:
            if previous == signature:
                continue
            self._last[key] = signature
            changed.append(
                HandDiagnostic(
                    hand_id=key[1],
                    handedness=key[0],
                    confidence=0.0,
                    valid=False,
                    candidate_gesture=UNKNOWN,
                    reason=reason,
                    palm_size=0.0,
                    thumb_index_distance=0.0,
                    thumb_to_index_mcp=0.0,
                    index_tip_to_mcp=0.0,
                    pinch_threshold=self.config.pinch_threshold,
                    pinch_confidence=0.0,
                    min_confidence=self.config.min_confidence,
                    thumb=_empty_finger(),
                    index=_empty_finger(),
                    middle=_empty_finger(),
                    ring=_empty_finger(),
                    pinky=_empty_finger(),
                ).to_dict()
            )
        return changed

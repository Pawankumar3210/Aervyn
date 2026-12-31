from __future__ import annotations

import itertools
import math
import os
from collections import deque
from dataclasses import asdict, dataclass, field
from typing import Any, Mapping

from protocol import HANDEDNESS, LANDMARK_COUNT, MAX_HANDS, TRACKING_STATES

UNKNOWN = "UNKNOWN"
SWIPE_GESTURES = ("SwipeLeft", "SwipeRight", "SwipeUp", "SwipeDown")
SWIPE_DIRECTIONS = {
    "SwipeLeft": "left",
    "SwipeRight": "right",
    "SwipeUp": "up",
    "SwipeDown": "down",
}
DIRECTION_VECTORS = {
    "SwipeLeft": (-1.0, 0.0),
    "SwipeRight": (1.0, 0.0),
    "SwipeUp": (0.0, -1.0),
    "SwipeDown": (0.0, 1.0),
}

WRIST = 0
INDEX_MCP = 5
MIDDLE_MCP = 9
RING_MCP = 13
PINKY_MCP = 17
PALM_IDS = (WRIST, INDEX_MCP, MIDDLE_MCP, RING_MCP, PINKY_MCP)
EPS = 1e-9


@dataclass(frozen=True)
class DynamicSwipeConfig:
    window_us: int = 450_000
    min_samples: int = 3
    min_distance_palm: float = 0.85
    min_duration_us: int = 60_000
    max_duration_us: int = 400_000
    axis_ratio: float = 1.8
    min_straightness: float = 0.80
    max_perpendicular_palm: float = 0.25
    min_velocity_palm_s: float = 3.0
    max_velocity_palm_s: float = 30.0
    max_step_velocity_palm_s: float = 35.0
    min_confidence: float = 0.6
    cooldown_us: int = 350_000
    rearm_window_us: int = 120_000
    rearm_max_motion_palm: float = 0.20
    candidate_min_palm: float = 0.25
    reversal_ratio: float = 0.45
    max_frame_gap_us: int = 120_000
    max_identity_jump_palm: float = 2.0
    max_palm_scale_change: float = 0.30
    min_palm_size_px: float = 20.0
    max_hands: int = 2

    def validate(self) -> None:
        if not 50_000 <= self.window_us <= 5_000_000:
            raise ValueError("window_us out of range")
        if not 3 <= self.min_samples <= 60:
            raise ValueError("min_samples out of range")
        if not 1_000 <= self.min_duration_us <= self.max_duration_us <= self.window_us:
            raise ValueError("duration bounds out of range")
        if not 10_000 <= self.max_frame_gap_us <= self.window_us:
            raise ValueError("max_frame_gap_us out of range")
        for name, low, high in (
            ("min_distance_palm", 0.05, 10.0),
            ("axis_ratio", 1.0, 100.0),
            ("min_straightness", 0.05, 1.0),
            ("max_perpendicular_palm", 0.01, 10.0),
            ("min_velocity_palm_s", 0.05, 100.0),
            ("max_velocity_palm_s", 0.1, 200.0),
            ("max_step_velocity_palm_s", 0.1, 300.0),
            ("rearm_max_motion_palm", 0.01, 10.0),
            ("candidate_min_palm", 0.02, 10.0),
            ("reversal_ratio", 0.05, 0.95),
            ("max_identity_jump_palm", 0.1, 50.0),
            ("max_palm_scale_change", 0.01, 2.0),
        ):
            value = getattr(self, name)
            if not _is_number(value) or not low <= value <= high:
                raise ValueError(f"{name} out of range")
        if self.min_velocity_palm_s >= self.max_velocity_palm_s:
            raise ValueError("velocity bounds must have min < max")
        if self.candidate_min_palm >= self.min_distance_palm:
            raise ValueError("candidate_min_palm must be below min_distance_palm")
        if not _is_number(self.min_confidence) or not 0.0 < self.min_confidence <= 1.0:
            raise ValueError("min_confidence out of range")
        if not 0 <= self.cooldown_us <= 10_000_000:
            raise ValueError("cooldown_us out of range")
        if not 10_000 <= self.rearm_window_us <= self.window_us:
            raise ValueError("rearm_window_us out of range")
        if not _is_number(self.min_palm_size_px) or not 1.0 <= self.min_palm_size_px <= 500.0:
            raise ValueError("min_palm_size_px out of range")
        if not isinstance(self.max_hands, int) or isinstance(self.max_hands, bool):
            raise ValueError("max_hands must be an integer")
        if not 1 <= self.max_hands <= MAX_HANDS:
            raise ValueError("max_hands out of range")


def config_from_env(env: Mapping[str, str] | None = None) -> DynamicSwipeConfig:
    source = os.environ if env is None else env
    defaults = DynamicSwipeConfig()
    values: dict[str, Any] = {}
    for name, default in defaults.__dict__.items():
        key = f"AERVYN_DYNAMIC_SWIPE_{name.upper()}"
        if key not in source:
            continue
        raw = source[key]
        try:
            value = int(raw) if isinstance(default, int) else float(raw)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"invalid value for {key}") from exc
        values[name] = value
    config = DynamicSwipeConfig(**values)
    config.validate()
    return config


@dataclass(frozen=True)
class DynamicGestureEvent:
    gesture: str
    state: str
    hand_id: int
    handedness: str
    hand_count: int
    confidence: float
    timestamp_us: int
    duration_us: int
    direction: str
    displacement_x: float
    displacement_y: float
    displacement_palm: float
    velocity_palm_s: float
    straightness: float
    reason: str = ""
    category: str = "Dynamic"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class HandMotionCandidate:
    hand_id: int
    handedness: str
    valid: bool
    candidate_gesture: str
    direction: str
    state: str
    reason: str
    confidence: float
    duration_us: int
    displacement_x: float
    displacement_y: float
    displacement_palm: float
    primary_distance_palm: float
    velocity_palm_s: float
    straightness: float
    axis_ratio: float
    progress: float
    palm_size_px: float
    rearmed: bool

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class DynamicRecognitionResult:
    timestamp_us: int
    state: str
    reason: str
    hand_count: int
    events: tuple[DynamicGestureEvent, ...] = ()
    hands: tuple[HandMotionCandidate, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "timestamp_us": self.timestamp_us,
            "state": self.state,
            "reason": self.reason,
            "hand_count": self.hand_count,
            "events": [event.to_dict() for event in self.events],
            "hands": [hand.to_dict() for hand in self.hands],
        }


@dataclass(frozen=True)
class _Sample:
    ts: int
    x_px: float
    y_px: float
    nx: float
    ny: float
    palm_px: float


@dataclass(frozen=True)
class _ObservedHand:
    hand_id: int
    handedness: str
    handedness_score: float
    valid_landmarks: bool
    low_confidence: bool
    reason: str
    cx_px: float
    cy_px: float
    palm_px: float


@dataclass
class _Slot:
    slot_id: int
    hand_id: int = 0
    handedness: str = "Unknown"
    samples: deque[_Sample] = field(default_factory=deque)
    last_completed_us: int | None = None
    needs_rearm: bool = False
    candidate_started: bool = False
    candidate_gesture: str = UNKNOWN
    peak_progress: float = 0.0
    last_progress_us: int = 0


@dataclass(frozen=True)
class _Metrics:
    dur_us: int
    n_samples: int
    dx_palm: float
    dy_palm: float
    primary: float
    cross: float
    axis_ratio: float
    net_dist_palm: float
    velocity_palm_s: float
    max_step_velocity_palm_s: float
    straightness: float
    max_perp_palm: float
    scale_change: float
    palm_size_px: float
    gesture: str
    direction: str
    displacement_x: float
    displacement_y: float


def _is_number(value: object) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


def _invalid_obs(
    hid: int,
    handedness: str,
    score: float,
    reason: str,
    cx: float = 0.0,
    cy: float = 0.0,
    palm_px: float = 0.0,
    low_confidence: bool = False,
) -> _ObservedHand:
    return _ObservedHand(hid, handedness, score, False, low_confidence, reason, cx, cy, palm_px)


def _inspect_hand(
    raw: object,
    fw: float,
    fh: float,
    min_score: float,
    min_palm_px: float,
) -> _ObservedHand:
    if not isinstance(raw, dict):
        return _invalid_obs(-1, "Unknown", 0.0, "invalid_hand")
    hid = raw.get("hand_id")
    if type(hid) is not int or hid < 0:
        return _invalid_obs(-1, "Unknown", 0.0, "invalid_hand")
    handedness = raw.get("handedness")
    if not isinstance(handedness, str) or handedness not in HANDEDNESS:
        return _invalid_obs(hid, "Unknown", 0.0, "invalid_handedness")
    score = raw.get("handedness_score")
    if not _is_number(score) or not 0.0 <= float(score) <= 1.0:
        return _invalid_obs(hid, handedness, 0.0, "invalid_hand")
    score_f = float(score)
    landmarks = raw.get("landmarks")
    if not isinstance(landmarks, (list, tuple)) or len(landmarks) != LANDMARK_COUNT:
        return _invalid_obs(hid, handedness, score_f, "missing_landmarks")
    xs: list[float] = []
    ys: list[float] = []
    for point in landmarks:
        if not isinstance(point, dict):
            return _invalid_obs(hid, handedness, score_f, "invalid_landmarks")
        px, py, pz = point.get("x"), point.get("y"), point.get("z")
        if not _is_number(px) or not _is_number(py) or not _is_number(pz):
            return _invalid_obs(hid, handedness, score_f, "invalid_landmarks")
        if not (0.0 <= px <= 1.0 and 0.0 <= py <= 1.0 and -10.0 <= pz <= 10.0):
            return _invalid_obs(hid, handedness, score_f, "invalid_landmarks")
        xs.append(float(px))
        ys.append(float(py))
    palm_px = math.hypot(
        (xs[MIDDLE_MCP] - xs[WRIST]) * fw, (ys[MIDDLE_MCP] - ys[WRIST]) * fh
    )
    cx_px = sum(xs[i] for i in PALM_IDS) / len(PALM_IDS) * fw
    cy_px = sum(ys[i] for i in PALM_IDS) / len(PALM_IDS) * fh
    if not math.isfinite(palm_px) or palm_px < min_palm_px:
        return _invalid_obs(
            hid, handedness, score_f, "occluded_or_degenerate", cx_px, cy_px, palm_px
        )
    if score_f < min_score:
        return _invalid_obs(
            hid, handedness, score_f, "low_confidence", cx_px, cy_px, palm_px, True
        )
    return _ObservedHand(hid, handedness, score_f, True, False, "", cx_px, cy_px, palm_px)


def _metrics_for(seg: list[_Sample] | tuple[_Sample, ...], fw: float, fh: float) -> _Metrics:
    first, last = seg[0], seg[-1]
    mean_palm = max(sum(s.palm_px for s in seg) / len(seg), EPS)
    dx_px = last.x_px - first.x_px
    dy_px = last.y_px - first.y_px
    dx_palm = dx_px / mean_palm
    dy_palm = dy_px / mean_palm
    adx, ady = abs(dx_palm), abs(dy_palm)
    primary = max(adx, ady)
    cross = min(adx, ady)
    net_dist = math.hypot(dx_palm, dy_palm)
    dur_us = max(0, last.ts - first.ts)
    velocity = net_dist / max(dur_us / 1_000_000.0, EPS)
    path_px = 0.0
    max_step_vel = 0.0
    for prev, cur in zip(seg, seg[1:]):
        step_px = math.hypot(cur.x_px - prev.x_px, cur.y_px - prev.y_px)
        path_px += step_px
        step_dt_s = max((cur.ts - prev.ts) / 1_000_000.0, EPS)
        max_step_vel = max(max_step_vel, (step_px / mean_palm) / step_dt_s)
    straightness = net_dist / max(path_px / mean_palm, EPS)
    chord_px = math.hypot(dx_px, dy_px)
    max_perp = 0.0
    for point in seg[1:-1]:
        if chord_px > EPS:
            cross_px = dy_px * (point.x_px - first.x_px) - dx_px * (point.y_px - first.y_px)
            perp_px = abs(cross_px) / chord_px
        else:
            perp_px = math.hypot(point.x_px - first.x_px, point.y_px - first.y_px)
        max_perp = max(max_perp, perp_px / mean_palm)
    palms = [s.palm_px for s in seg]
    min_palm = max(min(palms), EPS)
    scale_change = max(palms) / min_palm - 1.0
    if primary < EPS:
        gesture, direction = UNKNOWN, "none"
    elif adx >= ady:
        gesture, direction = ("SwipeRight", "right") if dx_palm > 0 else ("SwipeLeft", "left")
    else:
        gesture, direction = ("SwipeDown", "down") if dy_palm > 0 else ("SwipeUp", "up")
    return _Metrics(
        dur_us=dur_us,
        n_samples=len(seg),
        dx_palm=dx_palm,
        dy_palm=dy_palm,
        primary=primary,
        cross=cross,
        axis_ratio=primary / max(cross, EPS),
        net_dist_palm=net_dist,
        velocity_palm_s=velocity,
        max_step_velocity_palm_s=max_step_vel,
        straightness=straightness,
        max_perp_palm=max_perp,
        scale_change=scale_change,
        palm_size_px=mean_palm,
        gesture=gesture,
        direction=direction,
        displacement_x=dx_px / fw,
        displacement_y=dy_px / fh,
    )


def _swipe_confidence(
    primary: float,
    velocity: float,
    straightness: float,
    min_dist: float,
    min_vel: float,
    score: float,
) -> float:
    distance_score = min(1.0, primary / max(1.4 * min_dist, EPS))
    speed_score = min(1.0, velocity / max(1.6 * min_vel, EPS))
    geo = 0.35 * distance_score + 0.25 * speed_score + 0.40 * _clamp(straightness, 0.0, 1.0)
    return _clamp(geo * score, 0.0, 1.0)


def _slot_interrupted(summaries: list[HandMotionCandidate]) -> bool:
    return any(s.state == "Invalidated" for s in summaries)


class DynamicGestureRecognizer:
    def __init__(self, config: DynamicSwipeConfig | None = None) -> None:
        self.config = config if config is not None else DynamicSwipeConfig()
        self.config.validate()
        self._slots: list[_Slot] = []
        self._last_ts: int | None = None
        self.reset()

    def reset(self) -> None:
        self._slots = [_Slot(slot_id=i) for i in range(self.config.max_hands)]
        self._last_ts = None

    def update(self, packet: dict[str, Any] | object) -> DynamicRecognitionResult:
        return self.recognize(packet)

    def recognize(self, packet: dict[str, Any] | object) -> DynamicRecognitionResult:
        if not isinstance(packet, dict):
            return DynamicRecognitionResult(self._last_ts or 0, "Tracking", "ignored_message", 0)
        msg_type = packet.get("type")
        if msg_type is not None and msg_type != "LandmarkPacket":
            ts_ignored = packet.get("timestamp_us")
            now_ignored = (
                ts_ignored
                if type(ts_ignored) is int and ts_ignored >= 0
                else (self._last_ts or 0)
            )
            return DynamicRecognitionResult(now_ignored, "Tracking", "ignored_message", 0)

        ts_raw = packet.get("timestamp_us")
        ts = ts_raw if type(ts_raw) is int and ts_raw >= 0 else (self._last_ts or 0)
        hands_raw = packet.get("hands")
        hand_count = len(hands_raw) if isinstance(hands_raw, (list, tuple)) else 0
        state = packet.get("state")
        state_str = state if isinstance(state, str) else ""

        fw_raw, fh_raw = packet.get("frame_width"), packet.get("frame_height")
        valid_dims = (
            _is_number(fw_raw)
            and float(fw_raw) > 0.0
            and _is_number(fh_raw)
            and float(fh_raw) > 0.0
        )
        hands_container_ok = isinstance(hands_raw, (list, tuple)) or (
            hands_raw is None and state_str in ("TrackingLost", "NoHand")
        )
        valid_packet = (
            type(ts_raw) is int
            and ts_raw >= 0
            and valid_dims
            and state_str in TRACKING_STATES
            and hands_container_ok
        )

        if not valid_packet:
            events = self._clear_all(reason="invalid_packet", ts=ts, hand_count=hand_count)
            self._advance_ts(ts_raw)
            return DynamicRecognitionResult(
                ts, "Invalidated", "invalid_packet", hand_count, tuple(events), ()
            )

        non_monotonic = self._last_ts is not None and ts < self._last_ts
        self._advance_ts(ts)
        if non_monotonic:
            events = self._clear_all(reason="non_monotonic", ts=ts, hand_count=hand_count)
            return DynamicRecognitionResult(
                ts, "Invalidated", "non_monotonic", hand_count, tuple(events), ()
            )

        if hand_count > self.config.max_hands:
            events = self._clear_all(reason="too_many_hands", ts=ts, hand_count=hand_count)
            return DynamicRecognitionResult(
                ts, "Invalidated", "too_many_hands", hand_count, tuple(events), ()
            )

        if state_str != "Tracked" or hand_count == 0:
            events = self._clear_all(reason="tracking_lost", ts=ts, hand_count=hand_count)
            return DynamicRecognitionResult(
                ts, "Invalidated", "tracking_lost", hand_count, tuple(events), ()
            )

        assert isinstance(hands_raw, (list, tuple))
        fw, fh = float(fw_raw), float(fh_raw)
        observed = [
            _inspect_hand(h, fw, fh, self.config.min_confidence, self.config.min_palm_size_px)
            for h in hands_raw
        ]
        assignments = self._assign_slots(observed, ts)
        events: list[DynamicGestureEvent] = []
        summaries: list[HandMotionCandidate] = []
        matched_slots = {a for a in assignments if a is not None}

        for slot in self._slots:
            if slot.slot_id in matched_slots or not (slot.samples or slot.candidate_started):
                continue
            if slot.candidate_started:
                events.append(
                    self._make_invalidation_event(slot, ts, hand_count, "tracking_lost")
                )
            self._reset_trajectory(slot)

        for obs, slot_index in zip(observed, assignments):
            slot = self._slots[slot_index]
            slot.hand_id = obs.hand_id
            slot.handedness = obs.handedness
            if not obs.valid_landmarks:
                had_candidate = slot.candidate_started
                last_sample = slot.samples[-1] if slot.samples else None
                if had_candidate:
                    events.append(self._make_invalidation_event(slot, ts, hand_count, obs.reason))
                self._reset_trajectory(slot)
                summary_state = "Invalidated" if had_candidate else "Tracking"
                summaries.append(
                    self._invalid_summary(
                        obs, summary_state, obs.reason, last_sample, slot
                    )
                )
                continue
            if slot.samples and ts - slot.samples[-1].ts > self.config.max_frame_gap_us:
                if slot.candidate_started:
                    events.append(self._make_invalidation_event(slot, ts, hand_count, "frame_gap"))
                self._reset_trajectory(slot)
            new_sample = _Sample(
                ts, obs.cx_px, obs.cy_px, obs.cx_px / fw, obs.cy_px / fh, obs.palm_px
            )
            if slot.samples and slot.samples[-1].ts == ts:
                slot.samples[-1] = new_sample
            else:
                slot.samples.append(new_sample)
            while slot.samples and ts - slot.samples[0].ts > self.config.window_us:
                slot.samples.popleft()

            summaries.append(
                self._evaluate_slot(slot, obs, new_sample, ts, hand_count, fw, fh, events)
            )

        states = {event.state for event in events}
        if "Completed" in states:
            top_state, top_reason = "Completed", ""
        elif "Invalidated" in states or _slot_interrupted(summaries):
            top_state = "Invalidated"
            top_reason = next(
                (s.reason for s in summaries if s.state == "Invalidated"), ""
            )
        else:
            top_state, top_reason = "Tracking", ""
        return DynamicRecognitionResult(
            ts, top_state, top_reason, hand_count, tuple(events), tuple(summaries)
        )

    def _advance_ts(self, ts_raw: object) -> None:
        if type(ts_raw) is int and ts_raw >= 0:
            self._last_ts = max(self._last_ts or 0, ts_raw)

    def _reset_trajectory(self, slot: _Slot) -> None:
        slot.samples.clear()
        slot.candidate_started = False
        slot.candidate_gesture = UNKNOWN
        slot.peak_progress = 0.0
        slot.last_progress_us = 0

    def _clear_all(self, reason: str, ts: int, hand_count: int) -> list[DynamicGestureEvent]:
        events: list[DynamicGestureEvent] = []
        for slot in self._slots:
            if slot.candidate_started:
                events.append(self._make_invalidation_event(slot, ts, hand_count, reason))
            self._reset_trajectory(slot)
        return events

    def _assign_slots(self, observed: list[_ObservedHand], ts: int) -> list[int]:
        n = len(observed)
        choices = [[s for s in range(self.config.max_hands)] for _ in range(n)]
        best_assign: tuple[int, ...] | None = None
        best_cost = math.inf
        for candidate in itertools.product(*choices):
            if len(set(candidate)) != len(candidate):
                continue
            total = 0.0
            for obs, s_idx in zip(observed, candidate):
                total += self._match_cost(obs, self._slots[s_idx], ts)
                if total >= best_cost:
                    break
            if total < best_cost:
                best_cost = total
                best_assign = candidate
        if best_assign is not None:
            return list(best_assign)
        return [0] * n

    def _match_cost(self, obs: _ObservedHand, slot: _Slot, ts: int) -> float:
        if not slot.samples:
            handed_match = obs.handedness == slot.handedness and slot.handedness != "Unknown"
            bonus = -0.1 if handed_match else 0.0
            return 4.0 + 0.05 * slot.slot_id + bonus
        last = slot.samples[-1]
        dt = ts - last.ts
        if dt < 0:
            return 1_000.0
        dist_palm = math.hypot(obs.cx_px - last.x_px, obs.cy_px - last.y_px) / max(
            last.palm_px, EPS
        )
        cost = dist_palm * dist_palm
        if dt > self.config.max_frame_gap_us or dist_palm > self.config.max_identity_jump_palm:
            cost += 8.0
        both_known = obs.handedness != "Unknown" and slot.handedness != "Unknown"
        if both_known and obs.handedness != slot.handedness:
            cost += 0.5
        if obs.handedness == slot.handedness and obs.hand_id == slot.hand_id:
            cost -= 0.05
        return cost

    def _make_event(
        self,
        slot: _Slot,
        ts: int,
        hand_count: int,
        state: str,
        gesture: str,
        direction: str,
        confidence: float,
        dur_us: int,
        displacement_x: float,
        displacement_y: float,
        displacement_palm: float,
        velocity: float,
        straightness: float,
        reason: str,
    ) -> DynamicGestureEvent:
        safe_gesture = gesture if gesture in SWIPE_GESTURES else UNKNOWN
        return DynamicGestureEvent(
            gesture=safe_gesture,
            state=state,
            hand_id=slot.hand_id,
            handedness=slot.handedness,
            hand_count=hand_count,
            confidence=round(_clamp(confidence, 0.0, 1.0), 6),
            timestamp_us=ts,
            duration_us=max(0, dur_us),
            direction=direction,
            displacement_x=displacement_x,
            displacement_y=displacement_y,
            displacement_palm=displacement_palm,
            velocity_palm_s=velocity,
            straightness=_clamp(straightness, 0.0, 1.0),
            reason=reason,
        )

    def _make_invalidation_event(
        self, slot: _Slot, ts: int, hand_count: int, reason: str
    ) -> DynamicGestureEvent:
        gesture = slot.candidate_gesture
        direction = SWIPE_DIRECTIONS.get(gesture, "none")
        return self._make_event(
            slot, ts, hand_count, "Invalidated", gesture, direction,
            0.0, 0, 0.0, 0.0, 0.0, 0.0, 0.0, reason,
        )

    def _invalid_summary(
        self,
        obs: _ObservedHand,
        state: str,
        reason: str,
        last_sample: _Sample | None,
        slot: _Slot,
    ) -> HandMotionCandidate:
        palm_px = last_sample.palm_px if last_sample is not None else obs.palm_px
        safe_palm = palm_px if math.isfinite(palm_px) else 0.0
        return HandMotionCandidate(
            hand_id=obs.hand_id,
            handedness=obs.handedness,
            valid=False,
            candidate_gesture=UNKNOWN,
            direction="none",
            state=state,
            reason=reason,
            confidence=0.0,
            duration_us=0,
            displacement_x=0.0,
            displacement_y=0.0,
            displacement_palm=0.0,
            primary_distance_palm=0.0,
            velocity_palm_s=0.0,
            straightness=0.0,
            axis_ratio=0.0,
            progress=0.0,
            palm_size_px=max(0.0, safe_palm),
            rearmed=not slot.needs_rearm,
        )

    def _summary_from_metrics(
        self,
        slot: _Slot,
        m: _Metrics,
        state: str,
        reason: str,
        confidence: float,
        candidate_gesture: str | None = None,
        rearmed: bool | None = None,
    ) -> HandMotionCandidate:
        direction = m.direction
        gesture_label = candidate_gesture if candidate_gesture is not None else m.gesture
        if direction == "none" and candidate_gesture:
            direction = SWIPE_DIRECTIONS.get(candidate_gesture, "none")
        return HandMotionCandidate(
            hand_id=slot.hand_id,
            handedness=slot.handedness,
            valid=True,
            candidate_gesture=gesture_label,
            direction=direction,
            state=state,
            reason=reason,
            confidence=round(_clamp(confidence, 0.0, 1.0), 6),
            duration_us=m.dur_us,
            displacement_x=m.displacement_x,
            displacement_y=m.displacement_y,
            displacement_palm=m.net_dist_palm,
            primary_distance_palm=m.primary,
            velocity_palm_s=m.velocity_palm_s,
            straightness=_clamp(m.straightness, 0.0, 1.0),
            axis_ratio=min(m.axis_ratio, 999.0),
            progress=min(m.primary / max(self.config.min_distance_palm, EPS), 999.0),
            palm_size_px=m.palm_size_px,
            rearmed=(not slot.needs_rearm) if rearmed is None else rearmed,
        )

    def _passes_gates(self, m: _Metrics) -> bool:
        cfg = self.config
        return (
            cfg.min_duration_us <= m.dur_us <= cfg.max_duration_us
            and m.n_samples >= cfg.min_samples
            and m.primary >= cfg.min_distance_palm
            and m.axis_ratio >= cfg.axis_ratio
            and m.straightness >= cfg.min_straightness
            and m.max_perp_palm <= cfg.max_perpendicular_palm
            and cfg.min_velocity_palm_s <= m.velocity_palm_s <= cfg.max_velocity_palm_s
            and m.max_step_velocity_palm_s <= cfg.max_step_velocity_palm_s
            and m.scale_change <= cfg.max_palm_scale_change
        )

    def _candidate_confidence(self, m: _Metrics, score: float) -> float:
        cfg = self.config
        return _swipe_confidence(
            m.primary, m.velocity_palm_s, m.straightness,
            cfg.min_distance_palm, cfg.min_velocity_palm_s, score,
        )

    def _evaluate_slot(
        self,
        slot: _Slot,
        obs: _ObservedHand,
        current: _Sample,
        ts: int,
        hand_count: int,
        fw: float,
        fh: float,
        events: list[DynamicGestureEvent],
    ) -> HandMotionCandidate:
        cfg = self.config
        samples = list(slot.samples)

        if slot.needs_rearm:
            frame_metrics = self._window_metrics(samples, fw, fh)
            in_cooldown = (
                slot.last_completed_us is not None
                and ts - slot.last_completed_us < cfg.cooldown_us
            )
            if in_cooldown:
                return self._summary_from_metrics(
                    slot, frame_metrics, "Cooldown", "cooldown", 0.0, UNKNOWN, False
                )
            recent = [s for s in samples if ts - s.ts <= cfg.rearm_window_us]
            settled = False
            if len(recent) >= 2 and recent[-1].ts > recent[0].ts:
                latest = recent[-1]
                mean_palm = max(
                    sum(s.palm_px for s in recent) / len(recent), EPS
                )
                max_dev = max(
                    math.hypot(s.x_px - latest.x_px, s.y_px - latest.y_px) / mean_palm
                    for s in recent
                )
                settled = max_dev <= cfg.rearm_max_motion_palm
            if settled:
                slot.needs_rearm = False
                slot.samples.clear()
                slot.samples.append(current)
                return self._summary_from_metrics(
                    slot, frame_metrics, "Tracking", "rearmed", 0.0, UNKNOWN, True
                )
            return self._summary_from_metrics(
                slot, frame_metrics, "Cooldown", "rearm_wait", 0.0, UNKNOWN, False
            )

        qualifying: list[tuple[_Metrics, float]] = []
        n = len(samples)
        for start in range(0, max(0, n - cfg.min_samples + 1)):
            seg = samples[start:]
            dur = seg[-1].ts - seg[0].ts
            if dur < cfg.min_duration_us or dur > cfg.max_duration_us:
                continue
            m = _metrics_for(seg, fw, fh)
            if self._passes_gates(m):
                conf = self._candidate_confidence(m, obs.handedness_score)
                if conf >= cfg.min_confidence:
                    qualifying.append((m, conf))

        if qualifying:
            m_best, conf_best = max(
                qualifying, key=lambda item: (round(item[1], 6), -item[0].dur_us, item[0].primary)
            )
            events.append(
                self._make_event(
                    slot, ts, hand_count, "Completed", m_best.gesture, m_best.direction,
                    conf_best, m_best.dur_us, m_best.displacement_x, m_best.displacement_y,
                    m_best.net_dist_palm, m_best.velocity_palm_s, m_best.straightness, "",
                )
            )
            slot.needs_rearm = True
            slot.last_completed_us = ts
            slot.candidate_started = False
            slot.candidate_gesture = UNKNOWN
            slot.peak_progress = 0.0
            slot.samples.clear()
            slot.samples.append(current)
            return self._summary_from_metrics(
                slot, m_best, "Completed", "", conf_best, m_best.gesture, False
            )

        cand_seg = [s for s in samples if ts - s.ts <= cfg.max_duration_us]
        cand = _metrics_for(cand_seg if cand_seg else samples, fw, fh)

        if slot.candidate_started:
            gesture = slot.candidate_gesture
            ux, uy = DIRECTION_VECTORS[gesture]
            mean_palm = max(cand.palm_size_px, EPS)
            coords = [(s.x_px * ux + s.y_px * uy) / mean_palm for s in samples]
            u_max = max(coords)
            retracement = max(0.0, u_max - coords[-1])
            excursion = max(0.0, u_max - min(coords))
            if slot.peak_progress + 0.02 < excursion:
                slot.last_progress_us = ts
            slot.peak_progress = max(slot.peak_progress, excursion)

            reversed_motion = (
                slot.peak_progress >= cfg.candidate_min_palm
                and retracement >= slot.peak_progress * (1.0 - cfg.reversal_ratio)
            )
            stalled = ts - slot.last_progress_us > cfg.max_duration_us
            if reversed_motion or stalled:
                reason = "direction_reversed" if reversed_motion else "incomplete_movement"
                events.append(
                    self._make_event(
                        slot, ts, hand_count, "Invalidated", gesture,
                        SWIPE_DIRECTIONS[gesture], 0.0, cand.dur_us,
                        cand.displacement_x, cand.displacement_y, cand.net_dist_palm,
                        cand.velocity_palm_s, cand.straightness, reason,
                    )
                )
                self._reset_trajectory(slot)
                slot.samples.append(current)
                return self._summary_from_metrics(
                    slot, cand, "Invalidated", reason, 0.0, gesture, True
                )

            conf_est = self._candidate_confidence(cand, obs.handedness_score)
            return self._summary_from_metrics(
                slot, cand, "Candidate", "candidate_tracking", conf_est, gesture, True
            )

        if (
            cand.primary >= cfg.candidate_min_palm
            and cand.straightness >= 0.5
            and cand.gesture != UNKNOWN
        ):
            slot.candidate_started = True
            slot.candidate_gesture = cand.gesture
            slot.peak_progress = cand.primary
            slot.last_progress_us = ts
            conf_est = self._candidate_confidence(cand, obs.handedness_score)
            events.append(
                self._make_event(
                    slot, ts, hand_count, "Started", cand.gesture, cand.direction,
                    conf_est, cand.dur_us, cand.displacement_x, cand.displacement_y,
                    cand.net_dist_palm, cand.velocity_palm_s, cand.straightness, "",
                )
            )
            return self._summary_from_metrics(
                slot, cand, "Candidate", "candidate_started", conf_est, cand.gesture, True
            )

        return self._summary_from_metrics(
            slot, cand, "Tracking", "", 0.0, UNKNOWN, True
        )

    def _window_metrics(
        self, samples: list[_Sample], fw: float, fh: float
    ) -> _Metrics:
        if len(samples) < 2:
            only = samples[0] if samples else _Sample(0, 0.0, 0.0, 0.0, 0.0, 1.0)
            twin = _Sample(
                only.ts + 1, only.x_px, only.y_px, only.nx, only.ny, only.palm_px
            )
            samples = [only, twin]
        return _metrics_for(samples, fw, fh)

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
import math
import os
import time
from typing import Callable

TRACKING_LOST_MISSED_FRAMES_DEFAULT = 2
TRACKING_RECOVERY_CONFIRM_FRAMES = 2
PENDING_DECAY_ON_REVERSAL = 0.75
MAX_RAW_JUMP_NORM = 0.12


def tracking_lost_missed_frames_from_env() -> int:
    raw = os.environ.get("AERVYN_TRACKING_LOST_MISSED_FRAMES")
    if raw is None or raw == "":
        return TRACKING_LOST_MISSED_FRAMES_DEFAULT
    try:
        value = int(raw)
    except ValueError as exc:
        raise ValueError("AERVYN_TRACKING_LOST_MISSED_FRAMES must be an integer") from exc
    if type(value) is not int or isinstance(value, bool) or not (1 <= value <= 10):
        raise ValueError("AERVYN_TRACKING_LOST_MISSED_FRAMES out of range")
    return value


class ControlState(str, Enum):
    STOPPED = "STOPPED"
    INITIALIZING = "INITIALIZING"
    PERMISSION_REQUIRED = "PERMISSION_REQUIRED"
    ARMED = "ARMED"
    ACTIVE = "ACTIVE"
    PAUSED = "PAUSED"
    TRACKING_LOST = "TRACKING_LOST"
    ERROR = "ERROR"


DEFAULT_MAX_CUMULATIVE_PX = 100.0
DIAGNOSTIC_MAX_CUMULATIVE_PX = 600.0


@dataclass(frozen=True)
class PointerConfig:
    sensitivity: float = 1800.0
    dead_zone: float = 0.004
    smoothing_alpha: float = 0.35
    max_step_px: float = 35.0
    max_cumulative_px: float = DEFAULT_MAX_CUMULATIVE_PX
    max_test_duration_s: float = 10.0
    mirror_x: bool = True
    mirror_y: bool = False
    min_confidence: float = 0.5
    max_landmark_age_us: int = 250_000
    max_future_skew_us: int = 250_000
    dispatch_hz_limit: float = 60.0
    tracking_lost_missed_frames: int = TRACKING_LOST_MISSED_FRAMES_DEFAULT

    def validate(self) -> None:
        if not (0.0 < self.sensitivity <= 20000.0):
            raise ValueError("sensitivity out of range")
        if not (0.0 <= self.dead_zone <= 0.2):
            raise ValueError("dead_zone out of range")
        if not (0.0 < self.smoothing_alpha <= 1.0):
            raise ValueError("smoothing_alpha out of range")
        if not (0.0 < self.max_step_px <= 200.0):
            raise ValueError("max_step_px out of range")
        if not (0.0 < self.max_cumulative_px <= DIAGNOSTIC_MAX_CUMULATIVE_PX):
            raise ValueError("max_cumulative_px out of range")
        if not (0.0 < self.max_test_duration_s <= 120.0):
            raise ValueError("max_test_duration_s out of range")
        if not (0.0 <= self.min_confidence <= 1.0):
            raise ValueError("min_confidence out of range")
        if not (0 <= self.max_landmark_age_us <= 5_000_000):
            raise ValueError("max_landmark_age_us out of range")
        if not (0 <= self.max_future_skew_us <= 5_000_000):
            raise ValueError("max_future_skew_us out of range")
        if not (1.0 <= self.dispatch_hz_limit <= 240.0):
            raise ValueError("dispatch_hz_limit out of range")
        if type(self.tracking_lost_missed_frames) is not int or isinstance(self.tracking_lost_missed_frames, bool) or not (1 <= self.tracking_lost_missed_frames <= 10):
            raise ValueError("tracking_lost_missed_frames out of range")
        if self.dead_zone * self.sensitivity > self.max_step_px:
            raise ValueError("dead_zone exceeds dispatch capacity")


@dataclass
class PointerStats:
    dispatch_count: int = 0
    rejected_count: int = 0
    rejected_by_reason: dict[str, int] = field(default_factory=dict)
    last_dx: float = 0.0
    last_dy: float = 0.0
    cumulative_dx: float = 0.0
    cumulative_dy: float = 0.0
    total_distance_px: float = 0.0
    last_dispatch_monotonic: float = 0.0
    last_requested_dx: float = 0.0
    last_requested_dy: float = 0.0
    last_rejection_reason: str = ""
    last_reason: str = ""
    watchdog_cancel_failures: int = 0


class PointerAdapter:
    """Interface for real/mocked pointer dispatch."""

    def move_relative(self, dx: float, dy: float) -> None:  # pragma: no cover - interface
        raise NotImplementedError

    def close(self) -> None:  # pragma: no cover - interface
        return None


class NullPointerAdapter(PointerAdapter):
    def __init__(self) -> None:
        self.moves: list[tuple[float, float]] = []

    def move_relative(self, dx: float, dy: float) -> None:
        self.moves.append((dx, dy))


class PointerController:
    def __init__(
        self,
        config: PointerConfig | None = None,
        adapter: PointerAdapter | None = None,
        now: Callable[[], float] | None = None,
        schedule_watchdog: Callable[[float, Callable[[], None]], int] | None = None,
        cancel_watchdog: Callable[[int], None] | None = None,
    ) -> None:
        self.config = config or PointerConfig()
        self.config.validate()
        self.adapter = adapter or NullPointerAdapter()
        self._now = now or time.monotonic
        self._schedule_watchdog = schedule_watchdog
        self._cancel_watchdog_hook = cancel_watchdog
        self.state = ControlState.STOPPED
        self.stats = PointerStats()
        self._calibration: tuple[float, float] | None = None
        self._smoothed: tuple[float, float] | None = None
        self._pending_dx_norm: float = 0.0
        self._pending_dy_norm: float = 0.0
        self._last_landmark_ts_us: int | None = None
        self._active_since: float | None = None
        self._active_deadline: float | None = None
        self._watchdog_generation = 0
        self._watchdog_source_id: int | None = None
        self._emergency_latched = False

    def now(self) -> float:
        return float(self._now())

    def _clear_motion_reference(self) -> None:
        self._smoothed = None
        self._pending_dx_norm = 0.0
        self._pending_dy_norm = 0.0

    def _watchdog_hooks_valid(self) -> bool:
        return callable(self._schedule_watchdog) and callable(self._cancel_watchdog_hook)

    def _remove_watchdog_source(self) -> bool:
        source_id = self._watchdog_source_id
        self._watchdog_source_id = None
        if source_id is None:
            return True
        if not callable(self._cancel_watchdog_hook):
            self.stats.watchdog_cancel_failures += 1
            return False
        try:
            result = self._cancel_watchdog_hook(source_id)
        except Exception:
            self.stats.watchdog_cancel_failures += 1
            return False
        if result is False:
            self.stats.watchdog_cancel_failures += 1
            return False
        return True

    def _cancel_watchdog(self) -> bool:
        self._watchdog_generation += 1
        ok = self._remove_watchdog_source()
        self._active_deadline = None
        return ok

    def _valid_watchdog_handle(self, handle: object) -> bool:
        return type(handle) is int and not isinstance(handle, bool) and handle > 0

    def _start_watchdog(self) -> bool:
        self._cancel_watchdog()
        if not self._watchdog_hooks_valid():
            self.stats.last_reason = "watchdog_required"
            return False
        generation = self._watchdog_generation
        try:
            handle = self._schedule_watchdog(
                float(self.config.max_test_duration_s),
                lambda: self._on_watchdog(generation),
            )
        except Exception:
            self._cancel_watchdog()
            self.stats.last_reason = "watchdog_schedule_failed"
            return False
        if not self._valid_watchdog_handle(handle):
            self._cancel_watchdog()
            self.stats.last_reason = "watchdog_invalid_handle"
            return False
        self._watchdog_source_id = handle
        self._active_deadline = self.now() + float(self.config.max_test_duration_s)
        return True

    def _on_watchdog(self, generation: int) -> bool:
        if generation != self._watchdog_generation:
            return False
        if self._emergency_latched:
            self._cancel_watchdog()
            if self.state != ControlState.PAUSED:
                self.state = ControlState.PAUSED
                self.stats.last_reason = "emergency_latched"
            return False
        if self._active_deadline is None or self.state not in {ControlState.ACTIVE, ControlState.TRACKING_LOST}:
            self._cancel_watchdog()
            return False
        remaining = self._active_deadline - self.now()
        if remaining > 0.0:
            if not self._remove_watchdog_source():
                self._cancel_watchdog()
                self.pause("test_timeout")
                return False
            try:
                handle = self._schedule_watchdog(remaining, lambda: self._on_watchdog(generation))
            except Exception:
                handle = None
            if not self._valid_watchdog_handle(handle):
                self._cancel_watchdog()
                self.pause("test_timeout")
                return False
            self._watchdog_source_id = handle
            return False
        self._cancel_watchdog()
        self.pause("test_timeout")
        return False

    def cancel_watchdog(self) -> None:
        if self.state in {ControlState.ACTIVE, ControlState.TRACKING_LOST}:
            self.pause("watchdog_cancelled")
        else:
            self._cancel_watchdog()

    def set_state(self, new_state: ControlState, reason: str = "") -> bool:
        allowed = {
            ControlState.STOPPED: {ControlState.INITIALIZING, ControlState.STOPPED, ControlState.ERROR},
            ControlState.INITIALIZING: {ControlState.PERMISSION_REQUIRED, ControlState.ARMED, ControlState.PAUSED, ControlState.ERROR, ControlState.STOPPED},
            ControlState.PERMISSION_REQUIRED: {ControlState.ARMED, ControlState.PAUSED, ControlState.ERROR, ControlState.STOPPED},
            ControlState.ARMED: {ControlState.ACTIVE, ControlState.PAUSED, ControlState.TRACKING_LOST, ControlState.ERROR, ControlState.STOPPED},
            ControlState.ACTIVE: {ControlState.PAUSED, ControlState.TRACKING_LOST, ControlState.ARMED, ControlState.ERROR, ControlState.STOPPED},
            ControlState.PAUSED: {ControlState.ARMED, ControlState.STOPPED, ControlState.ERROR, ControlState.PERMISSION_REQUIRED},
            ControlState.TRACKING_LOST: {ControlState.ARMED, ControlState.PAUSED, ControlState.ERROR, ControlState.STOPPED},
            ControlState.ERROR: {ControlState.STOPPED, ControlState.INITIALIZING},
        }
        if new_state == self.state:
            self.stats.last_reason = reason or self.stats.last_reason
            return True
        if new_state not in allowed[self.state]:
            self.stats.last_reason = f"invalid_transition:{self.state}->{new_state}"
            return False
        if new_state == ControlState.ACTIVE and self._emergency_latched:
            self.stats.last_reason = "emergency_latched"
            return False
        old = self.state
        self.state = new_state
        self.stats.last_reason = reason or f"{old}->{new_state}"
        if new_state == ControlState.ACTIVE:
            pass
        elif new_state == ControlState.TRACKING_LOST and old == ControlState.ACTIVE:
            pass
        else:
            self._cancel_watchdog()
        if new_state != ControlState.ACTIVE:
            self._active_since = None
            self._clear_motion_reference()
        if new_state == ControlState.STOPPED:
            self._emergency_latched = False
            self._calibration = None
        return True

    def arm(self) -> bool:
        if self._emergency_latched:
            self.stats.last_reason = "emergency_latched"
            return False
        if self.state in {ControlState.INITIALIZING, ControlState.PERMISSION_REQUIRED, ControlState.PAUSED, ControlState.TRACKING_LOST, ControlState.ACTIVE}:
            return self.set_state(ControlState.ARMED, "manual_arm")
        return False

    def _reset_session_stats(self) -> None:
        self.stats.dispatch_count = 0
        self.stats.rejected_count = 0
        self.stats.rejected_by_reason = {}
        self.stats.last_dx = 0.0
        self.stats.last_dy = 0.0
        self.stats.cumulative_dx = 0.0
        self.stats.cumulative_dy = 0.0
        self.stats.total_distance_px = 0.0
        self.stats.last_dispatch_monotonic = 0.0
        self.stats.last_requested_dx = 0.0
        self.stats.last_requested_dy = 0.0
        self.stats.last_rejection_reason = ""

    def _clear_pending(self) -> None:
        self._pending_dx_norm = 0.0
        self._pending_dy_norm = 0.0

    def _reject(self, reason: str) -> None:
        self.stats.rejected_count += 1
        self.stats.rejected_by_reason[reason] = self.stats.rejected_by_reason.get(reason, 0) + 1

    def activate(self) -> bool:
        if self._emergency_latched:
            self.stats.last_reason = "emergency_latched"
            return False
        if self.state != ControlState.ARMED:
            self.stats.last_reason = "activate_requires_armed"
            return False
        if self._calibration is None:
            self.stats.last_reason = "calibration_required"
            return False
        if not self._watchdog_hooks_valid():
            self.stats.last_reason = "watchdog_required"
            return False
        if not self._start_watchdog():
            return False
        self._active_since = self.now()
        if not self.set_state(ControlState.ACTIVE, "manual_activate"):
            self._cancel_watchdog()
            self._active_since = None
            return False
        self._smoothed = self._calibration
        self._clear_pending()
        self._reset_session_stats()
        return True

    def pause(self, reason: str = "manual_pause") -> bool:
        return self.set_state(ControlState.PAUSED, reason)

    def emergency_stop(self, reason: str = "emergency_shortcut") -> bool:
        self._emergency_latched = True
        self._clear_motion_reference()
        self._active_since = None
        self._last_landmark_ts_us = None
        self._cancel_watchdog()
        if self.state == ControlState.PAUSED:
            self.stats.last_reason = reason
            return True
        ok = self.set_state(ControlState.PAUSED, reason)
        if not ok:
            self.state = ControlState.PAUSED
            self.stats.last_reason = reason
            ok = True
        return ok

    def clear_emergency(self) -> bool:
        if self.state != ControlState.PAUSED:
            return False
        self._emergency_latched = False
        self.stats.last_reason = "emergency_cleared_manual"
        return True

    def mark_tracking_lost(self, reason: str = "tracking_lost") -> bool:
        self._clear_motion_reference()
        if self.state in {ControlState.ACTIVE, ControlState.ARMED}:
            return self.set_state(ControlState.TRACKING_LOST, reason)
        return False

    def mark_error(self, reason: str = "error") -> bool:
        self._clear_motion_reference()
        self._active_since = None
        if self.state == ControlState.ERROR:
            self.stats.last_reason = reason
            return True
        ok = self.set_state(ControlState.ERROR, reason)
        if not ok:
            self.state = ControlState.ERROR
            self.stats.last_reason = reason
        return True

    def _valid_landmark_timestamp(self, timestamp_us: int, now_us: int) -> bool:
        if isinstance(timestamp_us, bool) or type(timestamp_us) is not int or timestamp_us < 0:
            return False
        if self._last_landmark_ts_us is not None and timestamp_us <= self._last_landmark_ts_us:
            return False
        if timestamp_us > now_us + self.config.max_future_skew_us:
            return False
        if now_us - timestamp_us > self.config.max_landmark_age_us:
            return False
        return True

    def is_valid_active_landmark(
        self,
        *,
        x: float,
        y: float,
        confidence: float,
        timestamp_us: int,
        frame_width: int = 640,
        frame_height: int = 480,
    ) -> bool:
        if self._emergency_latched or not (self.can_dispatch() or self.state == ControlState.TRACKING_LOST):
            return False
        if frame_width <= 0 or frame_height <= 0:
            return False
        if not self._valid_point(x, y) or not self._valid_confidence(confidence):
            return False
        if confidence < self.config.min_confidence:
            return False
        return self._valid_landmark_timestamp(timestamp_us, int(self.now() * 1_000_000))

    def resume_from_tracking_lost(self, timestamp_us: int | None = None, reason: str = "tracking_recovered") -> bool:
        if self._emergency_latched:
            self.stats.last_reason = "emergency_latched"
            return False
        if self.state != ControlState.TRACKING_LOST:
            self.stats.last_reason = f"invalid_transition:{self.state.value}->ACTIVE"
            return False
        if self._calibration is None or self._active_deadline is None:
            self.stats.last_reason = "tracking_recovery_unavailable"
            return False
        now = self.now()
        if now >= self._active_deadline:
            self._on_watchdog(self._watchdog_generation)
            return False
        if timestamp_us is not None and not self._valid_landmark_timestamp(timestamp_us, int(now * 1_000_000)):
            self.stats.last_reason = "invalid_recovery_timestamp"
            return False
        self.state = ControlState.ACTIVE
        self._smoothed = self._calibration
        self._clear_pending()
        self.stats.last_reason = reason
        return True

    def _transform(self, x: float, y: float) -> tuple[float, float]:
        return (1.0 - x if self.config.mirror_x else x, 1.0 - y if self.config.mirror_y else y)

    def calibrate(self, x: float, y: float, confidence: float = 1.0) -> bool:
        if not self._valid_point(x, y) or not self._valid_confidence(confidence):
            self.stats.last_reason = "invalid_calibration"
            return False
        if confidence < self.config.min_confidence:
            self.stats.last_reason = "low_confidence_calibration"
            return False
        self._calibration = self._transform(x, y)
        self._clear_motion_reference()
        self.stats.last_reason = "calibrated"
        return True

    def is_valid_fresh_landmark(
        self,
        *,
        x: float,
        y: float,
        confidence: float,
        timestamp_us: int,
        now_us: int | None = None,
    ) -> bool:
        if not self._valid_point(x, y) or not self._valid_confidence(confidence):
            return False
        if confidence < self.config.min_confidence:
            return False
        if isinstance(timestamp_us, bool) or type(timestamp_us) is not int or timestamp_us < 0:
            return False
        if now_us is None:
            now_us = int(self.now() * 1_000_000)
        age_us = now_us - timestamp_us
        return 0 <= age_us <= self.config.max_landmark_age_us

    def rebase_calibration(
        self,
        *,
        x: float,
        y: float,
        confidence: float,
        timestamp_us: int,
        now_us: int | None = None,
    ) -> bool:
        if self._emergency_latched:
            self.stats.last_reason = "emergency_latched"
            return False
        if self.state not in {ControlState.ARMED, ControlState.TRACKING_LOST}:
            self.stats.last_reason = f"invalid_rebase_state:{self.state.value}"
            return False
        if not self.is_valid_fresh_landmark(x=x, y=y, confidence=confidence, timestamp_us=timestamp_us, now_us=now_us):
            self.stats.last_reason = "no_fresh_landmark"
            return False
        return self.calibrate(x, y, confidence)

    def can_dispatch(self) -> bool:
        return self.state == ControlState.ACTIVE and not self._emergency_latched

    def update_landmark(
        self,
        *,
        x: float,
        y: float,
        confidence: float,
        timestamp_us: int,
        handedness: str = "Right",
        frame_width: int = 640,
        frame_height: int = 480,
    ) -> dict:
        result = {
            "dispatched": False,
            "dx": 0.0,
            "dy": 0.0,
            "requested_dx": 0.0,
            "requested_dy": 0.0,
            "accepted_dx": 0.0,
            "accepted_dy": 0.0,
            "reason": "",
            "rejection_reason": "",
        }

        def finalize(reason: str, counted: bool = False) -> dict:
            result["reason"] = reason
            result["rejection_reason"] = "" if reason == "dispatched" else reason
            self.stats.last_requested_dx = result["requested_dx"]
            self.stats.last_requested_dy = result["requested_dy"]
            self.stats.last_rejection_reason = result["rejection_reason"]
            if counted:
                self._reject(reason)
            return result

        if not self.can_dispatch():
            return finalize("emergency_latched" if self._emergency_latched else f"state:{self.state.value}")
        if frame_width <= 0 or frame_height <= 0:
            return finalize("invalid_frame", counted=True)
        if not self._valid_point(x, y) or not self._valid_confidence(confidence):
            self.mark_tracking_lost("invalid_landmark")
            return finalize("invalid_landmark", counted=True)
        if confidence < self.config.min_confidence:
            return finalize("low_confidence", counted=True)
        if isinstance(timestamp_us, bool) or type(timestamp_us) is not int or timestamp_us < 0:
            return finalize("invalid_timestamp", counted=True)
        now_us = int(self.now() * 1_000_000)
        if self._last_landmark_ts_us is not None and timestamp_us <= self._last_landmark_ts_us:
            return finalize("stale_landmark", counted=True)
        if timestamp_us > now_us + self.config.max_future_skew_us:
            return finalize("future_landmark", counted=True)
        if now_us - timestamp_us > self.config.max_landmark_age_us:
            return finalize("stale_landmark", counted=True)
        self._last_landmark_ts_us = timestamp_us

        if self._active_deadline is not None and self.now() >= self._active_deadline:
            self._on_watchdog(self._watchdog_generation)
            return finalize("test_timeout")

        if self._calibration is None:
            return finalize("not_calibrated", counted=True)

        px, py = self._transform(x, y)
        if self._smoothed is None:
            self._smoothed = self._calibration
        raw_dx_norm = px - self._smoothed[0]
        raw_dy_norm = py - self._smoothed[1]
        if abs(raw_dx_norm) > MAX_RAW_JUMP_NORM or abs(raw_dy_norm) > MAX_RAW_JUMP_NORM:
            self._smoothed = (px, py)
            self._clear_pending()
            return finalize("jump_rejected", counted=True)
        a = self.config.smoothing_alpha
        new_smoothed = (
            a * px + (1.0 - a) * self._smoothed[0],
            a * py + (1.0 - a) * self._smoothed[1],
        )
        step_dx_norm = new_smoothed[0] - self._smoothed[0]
        step_dy_norm = new_smoothed[1] - self._smoothed[1]
        ema_limit_norm = self.config.dead_zone + (self.config.max_step_px / self.config.sensitivity)
        step_dx_norm = max(-ema_limit_norm, min(ema_limit_norm, step_dx_norm))
        step_dy_norm = max(-ema_limit_norm, min(ema_limit_norm, step_dy_norm))
        self._smoothed = (self._smoothed[0] + step_dx_norm, self._smoothed[1] + step_dy_norm)

        max_norm = self.config.max_step_px / self.config.sensitivity
        self._pending_dx_norm = max(-max_norm, min(max_norm, self._pending_dx_norm + step_dx_norm))
        self._pending_dy_norm = max(-max_norm, min(max_norm, self._pending_dy_norm + step_dy_norm))
        gated_dx_norm = self._pending_dx_norm if abs(self._pending_dx_norm) >= self.config.dead_zone else 0.0
        gated_dy_norm = self._pending_dy_norm if abs(self._pending_dy_norm) >= self.config.dead_zone else 0.0
        requested_dx = gated_dx_norm * self.config.sensitivity
        requested_dy = gated_dy_norm * self.config.sensitivity
        result["requested_dx"] = requested_dx
        result["requested_dy"] = requested_dy

        min_interval = 1.0 / self.config.dispatch_hz_limit
        if requested_dx == 0.0 and requested_dy == 0.0:
            if step_dx_norm == 0.0 or step_dx_norm * self._pending_dx_norm < 0.0:
                self._pending_dx_norm *= PENDING_DECAY_ON_REVERSAL
                if abs(self._pending_dx_norm) < 1e-9:
                    self._pending_dx_norm = 0.0
            if step_dy_norm == 0.0 or step_dy_norm * self._pending_dy_norm < 0.0:
                self._pending_dy_norm *= PENDING_DECAY_ON_REVERSAL
                if abs(self._pending_dy_norm) < 1e-9:
                    self._pending_dy_norm = 0.0
            return finalize("dead_zone_or_limit")
        if self.stats.dispatch_count > 0 and (self.now() - self.stats.last_dispatch_monotonic) < min_interval:
            return finalize("rate_limited")
        if requested_dx == 0.0:
            if step_dx_norm == 0.0 or step_dx_norm * self._pending_dx_norm < 0.0:
                self._pending_dx_norm *= PENDING_DECAY_ON_REVERSAL
                if abs(self._pending_dx_norm) < 1e-9:
                    self._pending_dx_norm = 0.0
        if requested_dy == 0.0:
            if step_dy_norm == 0.0 or step_dy_norm * self._pending_dy_norm < 0.0:
                self._pending_dy_norm *= PENDING_DECAY_ON_REVERSAL
                if abs(self._pending_dy_norm) < 1e-9:
                    self._pending_dy_norm = 0.0

        dx = max(-self.config.max_step_px, min(self.config.max_step_px, requested_dx))
        dy = max(-self.config.max_step_px, min(self.config.max_step_px, requested_dy))
        next_cum_x = self.stats.cumulative_dx + dx
        next_cum_y = self.stats.cumulative_dy + dy
        if abs(next_cum_x) > self.config.max_cumulative_px:
            dx = 0.0
            next_cum_x = self.stats.cumulative_dx
        if abs(next_cum_y) > self.config.max_cumulative_px:
            dy = 0.0
            next_cum_y = self.stats.cumulative_dy

        step_distance = math.hypot(dx, dy)
        if step_distance == 0.0:
            if requested_dx != 0.0 or requested_dy != 0.0:
                self._clear_pending()
            return finalize("dead_zone_or_limit")
        if self.stats.total_distance_px + step_distance > self.config.max_cumulative_px:
            self._clear_pending()
            self.stats.last_reason = "distance_budget_exhausted"
            return finalize("distance_budget_exhausted", counted=True)

        self.adapter.move_relative(dx, dy)
        if requested_dx != 0.0:
            self._pending_dx_norm = 0.0
        if requested_dy != 0.0:
            self._pending_dy_norm = 0.0
        self.stats.dispatch_count += 1
        self.stats.last_dx = dx
        self.stats.last_dy = dy
        self.stats.cumulative_dx = next_cum_x
        self.stats.cumulative_dy = next_cum_y
        self.stats.total_distance_px += step_distance
        self.stats.last_dispatch_monotonic = self.now()
        self.stats.last_reason = "dispatched"
        result.update({"dispatched": True, "dx": dx, "dy": dy, "accepted_dx": dx, "accepted_dy": dy})
        return finalize("dispatched")

    @staticmethod
    def _valid_point(x: float, y: float) -> bool:
        return isinstance(x, (int, float)) and isinstance(y, (int, float)) and math.isfinite(float(x)) and math.isfinite(float(y)) and 0.0 <= float(x) <= 1.0 and 0.0 <= float(y) <= 1.0

    @staticmethod
    def _valid_confidence(confidence: float) -> bool:
        return isinstance(confidence, (int, float)) and math.isfinite(float(confidence)) and 0.0 <= float(confidence) <= 1.0

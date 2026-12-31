from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from typing import Any

MAX_MESSAGE_BYTES = 65536
MAX_LINE_BYTES = 65536 + 2
LANDMARK_COUNT = 21
MAX_HANDS = 2

WORKER_TYPES = frozenset(
    {
        "LandmarkPacket",
        "TrackingStatus",
        "GestureEvent",
        "PerformanceStats",
        "DiagnosticRecord",
        "DiagnosticSummary",
    }
)
PARENT_TYPES = frozenset({"Shutdown"})
HANDEDNESS = frozenset({"Left", "Right", "Unknown"})
TRACKING_STATES = frozenset({"NoHand", "Tracked", "TrackingLost", "Unavailable"})
MODES = frozenset({"Balanced", "Performance"})
RUNNING_MODES = frozenset({"VIDEO"})
IMAGE_FORMATS = frozenset({"SRGB"})
STATUS_VALUES = frozenset(
    {"CameraReady", "TrackingOk", "TrackingLost", "CameraError", "ModelError", "Error", "Shutdown"}
)
GESTURES = frozenset(
    {
        "OpenPalm",
        "ClosedFist",
        "Pinch",
        "IndexPointing",
        "ThumbsUp",
        "SwipeLeft",
        "SwipeRight",
        "SwipeUp",
        "SwipeDown",
    }
)
GESTURE_CATEGORIES = frozenset({"Static", "Dynamic"})
GESTURE_STATES = frozenset(
    {"Started", "Recognized", "Held", "Released", "Completed", "Invalidated"}
)


class ProtocolError(ValueError):
    pass


@dataclass(frozen=True)
class LandmarkPacket:
    seq: int
    timestamp_us: int
    frame_width: int
    frame_height: int
    state: str
    hands: list[dict[str, Any]] = field(default_factory=list)
    type: str = "LandmarkPacket"


@dataclass(frozen=True)
class TrackingStatus:
    seq: int
    timestamp_us: int
    status: str
    detail: str = ""
    type: str = "TrackingStatus"


@dataclass(frozen=True)
class GestureEvent:
    seq: int
    timestamp_us: int
    gesture: str
    category: str
    state: str
    hand_id: int
    handedness: str
    hand_count: int
    confidence: float
    duration_us: int
    type: str = "GestureEvent"


@dataclass(frozen=True)
class PerformanceStats:
    seq: int
    timestamp_us: int
    camera_fps: float
    inference_fps: float
    camera_latency_ms: float
    inference_latency_ms: float
    frame_count: int
    dropped_frames: int
    type: str = "PerformanceStats"


@dataclass(frozen=True)
class DiagnosticRecord:
    seq: int
    timestamp_us: int
    frame_timestamp_us: int
    frame_width: int
    frame_height: int
    hand_count: int
    handedness: list[str]
    confidences: list[float]
    tracking_state: str
    inference_duration_ms: float
    callback_delay_ms: float
    end_to_end_ms: float
    type: str = "DiagnosticRecord"


@dataclass(frozen=True)
class DiagnosticSummary:
    seq: int
    timestamp_us: int
    mode: str
    config: dict[str, Any]
    captured_frames: int
    submitted_frames: int
    accepted_inference_requests: int
    completed_inference_results: int
    dropped_frames: int
    inference_errors: int
    results_with_hands: int
    results_with_two_hands: int
    hands_histogram: dict[str, int]
    camera_capture_rate: float
    submitted_rate: float
    accepted_rate: float
    completed_results_per_second: float
    mean_inference_duration_ms: float
    p50_inference_duration_ms: float
    p95_inference_duration_ms: float
    mean_callback_delay_ms: float
    mean_end_to_end_ms: float
    capture_to_result_latency_ms: float
    parsed_hands: int
    skipped_hands: int
    ipc_sent_messages: int
    type: str = "DiagnosticSummary"


@dataclass(frozen=True)
class Shutdown:
    seq: int
    type: str = "Shutdown"


MESSAGE_CLASSES = {
    "LandmarkPacket": LandmarkPacket,
    "TrackingStatus": TrackingStatus,
    "GestureEvent": GestureEvent,
    "PerformanceStats": PerformanceStats,
    "DiagnosticRecord": DiagnosticRecord,
    "DiagnosticSummary": DiagnosticSummary,
    "Shutdown": Shutdown,
}


def _reject_duplicates(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key, value in pairs:
        if key in out:
            raise ProtocolError(f"duplicate key: {key}")
        out[key] = value
    return out


def _require_keys(obj: dict[str, Any], exact: set[str], label: str) -> None:
    keys = set(obj.keys())
    if keys != exact:
        raise ProtocolError(
            f"{label} keys mismatch: missing={sorted(exact - keys)} extra={sorted(keys - exact)}"
        )


def _uint(obj: dict[str, Any], key: str, maximum: int, label: str) -> int:
    value = obj.get(key)
    if type(value) is not int or value < 0 or value > maximum:
        raise ProtocolError(f"{label}.{key} invalid uint")
    return value


def _float(obj: dict[str, Any], key: str, low: float, high: float, label: str) -> float:
    value = obj.get(key)
    if type(value) not in (int, float) or isinstance(value, bool):
        raise ProtocolError(f"{label}.{key} invalid number")
    value = float(value)
    if not math.isfinite(value) or value < low or value > high:
        raise ProtocolError(f"{label}.{key} out of range")
    return value


def _enum(obj: dict[str, Any], key: str, allowed: frozenset[str], label: str) -> str:
    value = obj.get(key)
    if type(value) is not str or value not in allowed:
        raise ProtocolError(f"{label}.{key} invalid enum")
    return value


def _text(obj: dict[str, Any], key: str, maximum: int, label: str) -> str:
    value = obj.get(key)
    if type(value) is not str or len(value) > maximum or "\x00" in value:
        raise ProtocolError(f"{label}.{key} invalid text")
    return value


CONFIG_KEYS = {
    "mode",
    "num_hands",
    "min_hand_detection_confidence",
    "min_hand_presence_confidence",
    "min_tracking_confidence",
    "running_mode",
    "image_format",
    "frame_width",
    "frame_height",
    "camera_fps_target",
    "mirrored",
    "orientation",
    "roi",
    "static_confirm_frames",
    "static_min_confidence",
    "static_pinch_threshold",
    "static_cooldown_us",
    "swipe_min_samples",
    "swipe_window_us",
    "swipe_min_distance",
    "swipe_min_duration_us",
    "swipe_max_duration_us",
    "swipe_axis_ratio",
    "swipe_min_confidence",
    "swipe_cooldown_us",
    "tracking_lost_grace_us",
}


def _validate_config(obj: Any, label: str) -> None:
    if type(obj) is not dict:
        raise ProtocolError(f"{label} is not an object")
    _require_keys(obj, CONFIG_KEYS, label)
    _enum(obj, "mode", MODES, label)
    _uint(obj, "num_hands", 2, label)
    _float(obj, "min_hand_detection_confidence", 0.0, 1.0, label)
    _float(obj, "min_hand_presence_confidence", 0.0, 1.0, label)
    _float(obj, "min_tracking_confidence", 0.0, 1.0, label)
    _enum(obj, "running_mode", RUNNING_MODES, label)
    _enum(obj, "image_format", IMAGE_FORMATS, label)
    _uint(obj, "frame_width", 4096, label)
    _uint(obj, "frame_height", 4096, label)
    _float(obj, "camera_fps_target", 0.0, 240.0, label)
    if type(obj["mirrored"]) is not bool:
        raise ProtocolError(f"{label}.mirrored invalid")
    _enum(obj, "orientation", frozenset({"upright"}), label)
    _enum(obj, "roi", frozenset({"full_frame"}), label)
    _uint(obj, "static_confirm_frames", 60, label)
    _float(obj, "static_min_confidence", 0.0, 1.0, label)
    _float(obj, "static_pinch_threshold", 0.0, 2.0, label)
    _uint(obj, "static_cooldown_us", 10_000_000, label)
    _uint(obj, "swipe_min_samples", 60, label)
    _uint(obj, "swipe_window_us", 5_000_000, label)
    _float(obj, "swipe_min_distance", 0.01, 2.0, label)
    _uint(obj, "swipe_min_duration_us", 2_000_000, label)
    _uint(obj, "swipe_max_duration_us", 5_000_000, label)
    _float(obj, "swipe_axis_ratio", 1.0, 10.0, label)
    _float(obj, "swipe_min_confidence", 0.0, 1.0, label)
    _uint(obj, "swipe_cooldown_us", 10_000_000, label)
    _uint(obj, "tracking_lost_grace_us", 5_000_000, label)


def validate_message(obj: Any, allowed_types: frozenset[str]) -> dict[str, Any]:
    if type(obj) is not dict:
        raise ProtocolError("message is not an object")
    msg_type = _enum(obj, "type", allowed_types & WORKER_TYPES | allowed_types & PARENT_TYPES, "message")
    common = {"type", "seq"}
    if msg_type == "Shutdown":
        _require_keys(obj, common, msg_type)
        _uint(obj, "seq", 2**63 - 1, msg_type)
        return obj
    common.add("timestamp_us")
    if msg_type == "LandmarkPacket":
        _require_keys(
            obj,
            common | {"frame_width", "frame_height", "state", "hands"},
            msg_type,
        )
        _uint(obj, "seq", 2**63 - 1, msg_type)
        _uint(obj, "timestamp_us", 2**63 - 1, msg_type)
        _uint(obj, "frame_width", 4096, msg_type)
        _uint(obj, "frame_height", 4096, msg_type)
        _enum(obj, "state", TRACKING_STATES, msg_type)
        hands = obj["hands"]
        if type(hands) is not list or len(hands) > MAX_HANDS:
            raise ProtocolError("LandmarkPacket.hands invalid")
        for index, hand in enumerate(hands):
            label = f"LandmarkPacket.hands[{index}]"
            if type(hand) is not dict:
                raise ProtocolError(f"{label} is not an object")
            _require_keys(hand, {"hand_id", "handedness", "handedness_score", "landmarks"}, label)
            _uint(hand, "hand_id", 2**32 - 1, label)
            _enum(hand, "handedness", HANDEDNESS, label)
            _float(hand, "handedness_score", 0.0, 1.0, label)
            points = hand["landmarks"]
            if type(points) is not list or len(points) != LANDMARK_COUNT:
                raise ProtocolError(f"{label}.landmarks must contain {LANDMARK_COUNT} points")
            for pindex, point in enumerate(points):
                plabel = f"{label}.landmarks[{pindex}]"
                if type(point) is not dict:
                    raise ProtocolError(f"{plabel} is not an object")
                _require_keys(point, {"x", "y", "z"}, plabel)
                _float(point, "x", 0.0, 1.0, plabel)
                _float(point, "y", 0.0, 1.0, plabel)
                _float(point, "z", -10.0, 10.0, plabel)
        return obj
    if msg_type == "TrackingStatus":
        _require_keys(obj, common | {"status", "detail"}, msg_type)
        _uint(obj, "seq", 2**63 - 1, msg_type)
        _uint(obj, "timestamp_us", 2**63 - 1, msg_type)
        _enum(obj, "status", STATUS_VALUES, msg_type)
        _text(obj, "detail", 256, msg_type)
        return obj
    if msg_type == "GestureEvent":
        _require_keys(
            obj,
            common
            | {
                "gesture",
                "category",
                "state",
                "hand_id",
                "handedness",
                "hand_count",
                "confidence",
                "duration_us",
            },
            msg_type,
        )
        _uint(obj, "seq", 2**63 - 1, msg_type)
        _uint(obj, "timestamp_us", 2**63 - 1, msg_type)
        _enum(obj, "gesture", GESTURES, msg_type)
        _enum(obj, "category", GESTURE_CATEGORIES, msg_type)
        _enum(obj, "state", GESTURE_STATES, msg_type)
        _uint(obj, "hand_id", 2**32 - 1, msg_type)
        _enum(obj, "handedness", HANDEDNESS, msg_type)
        _uint(obj, "hand_count", MAX_HANDS, msg_type)
        _float(obj, "confidence", 0.0, 1.0, msg_type)
        _uint(obj, "duration_us", 2**63 - 1, msg_type)
        return obj
    if msg_type == "PerformanceStats":
        _require_keys(
            obj,
            common
            | {
                "camera_fps",
                "inference_fps",
                "camera_latency_ms",
                "inference_latency_ms",
                "frame_count",
                "dropped_frames",
            },
            msg_type,
        )
        _uint(obj, "seq", 2**63 - 1, msg_type)
        _uint(obj, "timestamp_us", 2**63 - 1, msg_type)
        _float(obj, "camera_fps", 0.0, 1000.0, msg_type)
        _float(obj, "inference_fps", 0.0, 1000.0, msg_type)
        _float(obj, "camera_latency_ms", 0.0, 10000.0, msg_type)
        _float(obj, "inference_latency_ms", 0.0, 10000.0, msg_type)
        _uint(obj, "frame_count", 2**63 - 1, msg_type)
        _uint(obj, "dropped_frames", 2**63 - 1, msg_type)
        return obj
    if msg_type == "DiagnosticRecord":
        _require_keys(
            obj,
            common
            | {
                "frame_timestamp_us",
                "frame_width",
                "frame_height",
                "hand_count",
                "handedness",
                "confidences",
                "tracking_state",
                "inference_duration_ms",
                "callback_delay_ms",
                "end_to_end_ms",
            },
            msg_type,
        )
        _uint(obj, "seq", 2**63 - 1, msg_type)
        _uint(obj, "timestamp_us", 2**63 - 1, msg_type)
        _uint(obj, "frame_timestamp_us", 2**63 - 1, msg_type)
        _uint(obj, "frame_width", 4096, msg_type)
        _uint(obj, "frame_height", 4096, msg_type)
        _uint(obj, "hand_count", MAX_HANDS, msg_type)
        handedness = obj["handedness"]
        confidences = obj["confidences"]
        if (
            type(handedness) is not list
            or type(confidences) is not list
            or len(handedness) > MAX_HANDS
            or len(confidences) > MAX_HANDS
            or len(handedness) != len(confidences)
            or len(handedness) != obj["hand_count"]
        ):
            raise ProtocolError(f"{msg_type} hand metadata invalid")
        for index, value in enumerate(handedness):
            if type(value) is not str or value not in HANDEDNESS:
                raise ProtocolError(f"{msg_type}.handedness[{index}] invalid")
            score = confidences[index]
            if type(score) not in (int, float) or isinstance(score, bool) or not math.isfinite(score) or not 0.0 <= score <= 1.0:
                raise ProtocolError(f"{msg_type}.confidences[{index}] invalid")
        _enum(obj, "tracking_state", TRACKING_STATES, msg_type)
        _float(obj, "inference_duration_ms", 0.0, 10000.0, msg_type)
        _float(obj, "callback_delay_ms", 0.0, 10000.0, msg_type)
        _float(obj, "end_to_end_ms", 0.0, 10000.0, msg_type)
        return obj
    if msg_type == "DiagnosticSummary":
        _require_keys(
            obj,
            common
            | {
                "mode",
                "config",
                "captured_frames",
                "submitted_frames",
                "accepted_inference_requests",
                "completed_inference_results",
                "dropped_frames",
                "inference_errors",
                "results_with_hands",
                "results_with_two_hands",
                "hands_histogram",
                "camera_capture_rate",
                "submitted_rate",
                "accepted_rate",
                "completed_results_per_second",
                "mean_inference_duration_ms",
                "p50_inference_duration_ms",
                "p95_inference_duration_ms",
                "mean_callback_delay_ms",
                "mean_end_to_end_ms",
                "capture_to_result_latency_ms",
                "parsed_hands",
                "skipped_hands",
                "ipc_sent_messages",
            },
            msg_type,
        )
        _uint(obj, "seq", 2**63 - 1, msg_type)
        _uint(obj, "timestamp_us", 2**63 - 1, msg_type)
        _enum(obj, "mode", MODES, msg_type)
        _validate_config(obj["config"], f"{msg_type}.config")
        for key in (
            "captured_frames",
            "submitted_frames",
            "accepted_inference_requests",
            "completed_inference_results",
            "dropped_frames",
            "inference_errors",
            "results_with_hands",
            "results_with_two_hands",
            "parsed_hands",
            "skipped_hands",
            "ipc_sent_messages",
        ):
            _uint(obj, key, 2**63 - 1, msg_type)
        histogram = obj["hands_histogram"]
        if type(histogram) is not dict or set(histogram.keys()) != {"0", "1", "2"}:
            raise ProtocolError(f"{msg_type}.hands_histogram invalid")
        for key, value in histogram.items():
            if type(value) is not int or value < 0 or value > 2**63 - 1:
                raise ProtocolError(f"{msg_type}.hands_histogram[{key}] invalid")
        for key in (
            "camera_capture_rate",
            "submitted_rate",
            "accepted_rate",
            "completed_results_per_second",
            "mean_inference_duration_ms",
            "p50_inference_duration_ms",
            "p95_inference_duration_ms",
            "mean_callback_delay_ms",
            "mean_end_to_end_ms",
            "capture_to_result_latency_ms",
        ):
            _float(obj, key, 0.0, 10000.0, msg_type)
        return obj
    raise ProtocolError(f"unsupported message type: {msg_type}")


def encode_message(message: dict[str, Any], allowed_types: frozenset[str]) -> bytes:
    validate_message(message, allowed_types)
    payload = json.dumps(message, separators=(",", ":"), sort_keys=True, allow_nan=False)
    raw = payload.encode("utf-8")
    if len(raw) > MAX_MESSAGE_BYTES:
        raise ProtocolError("message exceeds MAX_MESSAGE_BYTES")
    return raw + b"\n"


class MessageStream:
    def __init__(self, sock: Any, allowed_types: frozenset[str], role: str) -> None:
        self.sock = sock
        self.allowed_types = allowed_types
        self.role = role
        self.buffer = bytearray()
        self.last_seq = 0
        self.last_timestamp_us = 0

    def send(self, message: dict[str, Any]) -> None:
        raw = encode_message(message, self.allowed_types)
        self.sock.sendall(raw)

    def recv(self) -> dict[str, Any] | None:
        while True:
            newline = self.buffer.find(b"\n")
            if newline >= 0:
                if newline > MAX_MESSAGE_BYTES:
                    raise ProtocolError("unbounded line")
                line = bytes(self.buffer[:newline])
                del self.buffer[: newline + 1]
                if b"\x00" in line:
                    raise ProtocolError("NUL byte in message")
                try:
                    obj = json.loads(
                        line.decode("utf-8"),
                        object_pairs_hook=_reject_duplicates,
                        parse_constant=lambda _: (_ for _ in ()).throw(ProtocolError("non-finite constant")),
                    )
                except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                    raise ProtocolError(f"invalid JSON: {exc}") from exc
                validate_message(obj, self.allowed_types)
                seq = obj["seq"]
                if seq <= self.last_seq:
                    raise ProtocolError("non-monotonic seq")
                self.last_seq = seq
                if self.role == "worker":
                    ts = obj["timestamp_us"]
                    if ts < self.last_timestamp_us:
                        raise ProtocolError("non-monotonic timestamp_us")
                    self.last_timestamp_us = ts
                return obj
            if len(self.buffer) > MAX_LINE_BYTES:
                raise ProtocolError("message exceeds MAX_LINE_BYTES")
            chunk = self.sock.recv(4096)
            if not chunk:
                return None
            self.buffer.extend(chunk)

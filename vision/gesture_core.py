from __future__ import annotations

import ctypes
from dataclasses import dataclass
from pathlib import Path

from protocol import (
    GESTURES,
    GESTURE_CATEGORIES,
    GESTURE_STATES,
    LANDMARK_COUNT,
)

HANDEDNESS_ORDER = ("Left", "Right", "Unknown")
HANDEDNESS_CODES = {"Left": 0, "Right": 1, "Unknown": 2}
GESTURE_NAMES = [
    "OpenPalm",
    "ClosedFist",
    "Pinch",
    "IndexPointing",
    "ThumbsUp",
    "SwipeLeft",
    "SwipeRight",
    "SwipeUp",
    "SwipeDown",
]
CATEGORY_NAMES = ["Static", "Dynamic"]
GESTURE_STATE_NAMES = [
    "Started",
    "Recognized",
    "Held",
    "Released",
    "Completed",
    "Invalidated",
]
SYSTEM_STATES = {
    "Stopped": 0,
    "CameraReady": 1,
    "Armed": 2,
    "Active": 3,
    "Paused": 4,
    "TrackingLost": 5,
    "EmergencyStop": 6,
    "Error": 7,
}


@dataclass(frozen=True)
class StaticCoreConfig:
    min_confidence: float = 0.6
    pinch_threshold: float = 0.35
    confirm_frames: int = 3
    cooldown_us: int = 250_000


@dataclass(frozen=True)
class SwipeCoreConfig:
    window_us: int = 350_000
    min_samples: int = 2
    min_distance: float = 0.12
    min_duration_us: int = 50_000
    max_duration_us: int = 350_000
    axis_ratio: float = 1.6
    min_confidence: float = 0.6
    cooldown_us: int = 350_000


class CHandFrame(ctypes.Structure):
    _fields_ = [
        ("hand_id", ctypes.c_uint32),
        ("handedness", ctypes.c_uint32),
        ("handedness_confidence", ctypes.c_float),
        ("confidence", ctypes.c_float),
        ("tracking_state", ctypes.c_uint32),
        ("landmarks", ctypes.c_float * (LANDMARK_COUNT * 3)),
    ]


class CGestureEvent(ctypes.Structure):
    _fields_ = [
        ("id", ctypes.c_uint32),
        ("category", ctypes.c_uint32),
        ("state", ctypes.c_uint32),
        ("hand_id", ctypes.c_uint32),
        ("handedness", ctypes.c_uint32),
        ("hand_count", ctypes.c_uint32),
        ("confidence", ctypes.c_float),
        ("timestamp_us", ctypes.c_uint64),
        ("duration_us", ctypes.c_uint64),
    ]


class CStaticConfig(ctypes.Structure):
    _fields_ = [
        ("min_confidence", ctypes.c_float),
        ("pinch_threshold", ctypes.c_float),
        ("confirm_frames", ctypes.c_uint32),
        ("cooldown_us", ctypes.c_uint64),
    ]


class CSwipeConfig(ctypes.Structure):
    _fields_ = [
        ("window_us", ctypes.c_uint64),
        ("min_samples", ctypes.c_size_t),
        ("min_distance", ctypes.c_float),
        ("min_duration_us", ctypes.c_uint64),
        ("max_duration_us", ctypes.c_uint64),
        ("axis_ratio", ctypes.c_float),
        ("min_confidence", ctypes.c_float),
        ("cooldown_us", ctypes.c_uint64),
    ]


class CHandDiagnostic(ctypes.Structure):
    _fields_ = [
        ("finger_mask", ctypes.c_uint32),
        ("gesture_id", ctypes.c_int32),
        ("confidence", ctypes.c_float),
        ("pinch_ratio", ctypes.c_float),
    ]


class CEngineCounters(ctypes.Structure):
    _fields_ = [
        ("packets_received", ctypes.c_uint64),
        ("packets_rejected_state", ctypes.c_uint64),
        ("packets_invalid", ctypes.c_uint64),
        ("packets_non_monotonic", ctypes.c_uint64),
        ("tracked_packets", ctypes.c_uint64),
        ("tracking_lost_packets", ctypes.c_uint64),
        ("static_evaluations", ctypes.c_uint64),
        ("swipe_evaluations", ctypes.c_uint64),
        ("events_emitted", ctypes.c_uint64),
    ]


class GestureCore:
    def __init__(
        self,
        library_path: str | Path,
        static_config: StaticCoreConfig | None = None,
        swipe_config: SwipeCoreConfig | None = None,
        tracking_lost_grace_us: int = 0,
    ) -> None:
        lib = ctypes.CDLL(str(library_path))
        lib.aervyn_engine_new.restype = ctypes.c_void_p
        lib.aervyn_engine_new.argtypes = []
        lib.aervyn_engine_new_with_config.restype = ctypes.c_void_p
        lib.aervyn_engine_new_with_config.argtypes = [
            CStaticConfig,
            CSwipeConfig,
            ctypes.c_uint64,
        ]
        lib.aervyn_engine_free.restype = None
        lib.aervyn_engine_free.argtypes = [ctypes.c_void_p]
        lib.aervyn_engine_transition.restype = ctypes.c_bool
        lib.aervyn_engine_transition.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
        lib.aervyn_engine_emergency_stop.restype = ctypes.c_uint32
        lib.aervyn_engine_emergency_stop.argtypes = [ctypes.c_void_p]
        lib.aervyn_hand_diagnostic.restype = CHandDiagnostic
        lib.aervyn_hand_diagnostic.argtypes = [ctypes.POINTER(CHandFrame)]
        lib.aervyn_engine_counters.restype = CEngineCounters
        lib.aervyn_engine_counters.argtypes = [ctypes.c_void_p]
        lib.aervyn_engine_process.restype = ctypes.c_size_t
        lib.aervyn_engine_process.argtypes = [
            ctypes.c_void_p,
            ctypes.c_uint64,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.POINTER(CHandFrame),
            ctypes.c_size_t,
            ctypes.c_uint32,
            ctypes.POINTER(CGestureEvent),
            ctypes.c_size_t,
        ]
        self.lib = lib
        static_cfg = static_config or StaticCoreConfig()
        swipe_cfg = swipe_config or SwipeCoreConfig()
        self.ptr = lib.aervyn_engine_new_with_config(
            CStaticConfig(
                static_cfg.min_confidence,
                static_cfg.pinch_threshold,
                static_cfg.confirm_frames,
                static_cfg.cooldown_us,
            ),
            CSwipeConfig(
                swipe_cfg.window_us,
                swipe_cfg.min_samples,
                swipe_cfg.min_distance,
                swipe_cfg.min_duration_us,
                swipe_cfg.max_duration_us,
                swipe_cfg.axis_ratio,
                swipe_cfg.min_confidence,
                swipe_cfg.cooldown_us,
            ),
            tracking_lost_grace_us,
        )
        if not self.ptr:
            raise RuntimeError("aervyn_engine_new_with_config returned null")

    def close(self) -> None:
        if self.ptr:
            self.lib.aervyn_engine_free(ctypes.c_void_p(self.ptr))
            self.ptr = None

    def transition(self, state: str) -> bool:
        return bool(self.lib.aervyn_engine_transition(ctypes.c_void_p(self.ptr), SYSTEM_STATES[state]))

    def emergency_stop(self) -> int:
        return int(self.lib.aervyn_engine_emergency_stop(ctypes.c_void_p(self.ptr)))

    def counters(self) -> dict[str, int]:
        c = self.lib.aervyn_engine_counters(ctypes.c_void_p(self.ptr))
        return {key: int(getattr(c, key)) for key, _ in CEngineCounters._fields_}

    def process(self, packet: dict) -> list[dict]:
        hands = []
        for hand in packet["hands"]:
            frame = CHandFrame()
            frame.hand_id = hand["hand_id"]
            frame.handedness = HANDEDNESS_CODES[hand["handedness"]]
            frame.handedness_confidence = hand["handedness_score"]
            frame.confidence = hand["handedness_score"]
            frame.tracking_state = 1 if hand["landmarks"] else 0
            flat = [
                component
                for point in hand["landmarks"]
                for component in (point["x"], point["y"], point["z"])
            ]
            for index, value in enumerate(flat):
                frame.landmarks[index] = value
            hands.append(frame)
        hand_array = (CHandFrame * len(hands))(*hands) if hands else None
        out = (CGestureEvent * 16)()
        count = self.lib.aervyn_engine_process(
            ctypes.c_void_p(self.ptr),
            packet["timestamp_us"],
            packet["frame_width"],
            packet["frame_height"],
            hand_array,
            len(hands),
            1 if packet["state"] == "Tracked" else 0,
            out,
            16,
        )
        events = []
        for event in list(out)[: min(count, 16)]:
            name = GESTURE_NAMES[event.id]
            category = CATEGORY_NAMES[event.category]
            state = GESTURE_STATE_NAMES[event.state]
            handedness = HANDEDNESS_ORDER[event.handedness]
            if (
                name not in GESTURES
                or category not in GESTURE_CATEGORIES
                or state not in GESTURE_STATES
            ):
                raise ValueError("invalid gesture enum from FFI")
            events.append(
                {
                    "gesture": name,
                    "category": category,
                    "state": state,
                    "hand_id": event.hand_id,
                    "handedness": handedness,
                    "hand_count": event.hand_count,
                    "confidence": event.confidence,
                    "timestamp_us": event.timestamp_us,
                    "duration_us": event.duration_us,
                }
            )
        return events

    def diagnose_hand(self, hand: dict) -> dict:
        frame = CHandFrame()
        frame.hand_id = hand["hand_id"]
        frame.handedness = HANDEDNESS_CODES[hand["handedness"]]
        frame.handedness_confidence = hand["handedness_score"]
        frame.confidence = hand["handedness_score"]
        frame.tracking_state = 1
        flat = [
            component
            for point in hand["landmarks"]
            for component in (point["x"], point["y"], point["z"])
        ]
        for index, value in enumerate(flat):
            frame.landmarks[index] = value
        result = self.lib.aervyn_hand_diagnostic(ctypes.byref(frame))
        gesture = GESTURE_NAMES[result.gesture_id] if 0 <= result.gesture_id < len(GESTURE_NAMES) else "None"
        fingers = [bool(result.finger_mask & (1 << index)) for index in range(5)]
        return {
            "fingers": fingers,
            "gesture": gesture,
            "confidence": float(result.confidence),
            "pinch_ratio": float(result.pinch_ratio),
        }

from __future__ import annotations

import collections
import json
import os
import re
import resource
import socket
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import cv2
import numpy as np

from gesture_core import GestureCore, StaticCoreConfig, SwipeCoreConfig
from protocol import (
    WORKER_TYPES,
    MessageStream,
    ProtocolError,
    validate_message,
)
from sandbox import FORWARDED_ENV, build_command

CORE_LIB = (
    Path(__file__).resolve().parent.parent
    / "crates"
    / "aervyn-core"
    / "target"
    / "release"
    / "libaervyn_core.so"
)
CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20),
    (0, 17),
]


def percentile(values: list[float], ratio: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    index = max(0, min(len(ordered) - 1, int(-(-len(ordered) * ratio // 1)) - 1))
    return ordered[index]


def render(packet: dict, gestures: list[dict], summary: dict, label: str) -> None:
    canvas = np.full((480, 640, 3), 18, dtype=np.uint8)
    for hand in packet["hands"]:
        points = [
            (int(round(point["x"] * 639)), int(round(point["y"] * 479)))
            for point in hand["landmarks"]
        ]
        color = (80, 220, 120) if hand["handedness"] == "Right" else (220, 160, 80)
        for start, end in CONNECTIONS:
            cv2.line(canvas, points[start], points[end], color, 2, cv2.LINE_AA)
        for index, point in enumerate(points):
            cv2.circle(canvas, point, 3, (255, 255, 255), -1, cv2.LINE_AA)
            if index in (0, 4, 8, 12, 16, 20):
                cv2.putText(canvas, str(index), point, cv2.FONT_HERSHEY_SIMPLEX, 0.35, (255, 255, 255), 1)
        cv2.putText(
            canvas,
            f"{hand['handedness']} conf={hand['handedness_score']:.3f}",
            (10, 24 + 20 * hand["hand_id"]),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            color,
            1,
        )
    cv2.putText(canvas, f"trial={label}", (10, 400), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 220, 255), 1)
    if gestures:
        cv2.putText(
            canvas,
            f"gesture={gestures[-1]['gesture']} {gestures[-1]['state']}",
            (10, 420),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (255, 230, 120),
            1,
        )
    cv2.putText(
        canvas,
        f"state={packet['state']} hands={len(packet['hands'])}",
        (10, 440),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.45,
        (220, 220, 220),
        1,
    )
    diag = summary.get("diagnostic_summary") or {}
    if diag:
        line = (
            f"cap={diag['camera_capture_rate']:.1f} done={diag['completed_results_per_second']:.1f} "
            f"inf={diag['mean_inference_duration_ms']:.1f}ms p95={diag['p95_inference_duration_ms']:.1f}ms"
        )
        cv2.putText(canvas, line, (10, 460), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (220, 220, 220), 1)
    cv2.imshow("AERVYN Hand Landmarks", canvas)


def main() -> int:
    trial_label = re.sub(r"[^A-Za-z0-9_-]", "_", os.environ.get("AERVYN_TRIAL_LABEL", "trial"))[:48]
    frames_target = int(os.environ.get("AERVYN_MAX_FRAMES", "180"))
    no_preview = os.environ.get("AERVYN_NO_PREVIEW", "") == "1"
    timeout_s = float(os.environ.get("AERVYN_PARENT_TIMEOUT_S", "180"))
    prompt = os.environ.get("AERVYN_TRIAL_PROMPT", "")
    prompt_delay = float(os.environ.get("AERVYN_PROMPT_DELAY_S", "2"))
    if prompt:
        print(f"AERVYN_TRIAL_PROMPT [{trial_label}]: {prompt}", flush=True)
        time.sleep(prompt_delay)

    env_overrides = {key: os.environ[key] for key in sorted(FORWARDED_ENV) if key in os.environ}
    env_overrides["AERVYN_MAX_FRAMES"] = str(frames_target)
    ipc_dir = Path(tempfile.mkdtemp(prefix="aervyn-vision-ipc-"))
    socket_path = ipc_dir / "aervyn.sock"
    listener = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    listener.bind(str(socket_path))
    listener.listen(1)
    cmd = build_command(ipc_dir, env_overrides=env_overrides)

    static_config = StaticCoreConfig(
        min_confidence=float(env_overrides.get("AERVYN_STATIC_MIN_CONFIDENCE", "0.6")),
        pinch_threshold=float(env_overrides.get("AERVYN_STATIC_PINCH_THRESHOLD", "0.35")),
        confirm_frames=int(env_overrides.get("AERVYN_STATIC_CONFIRM_FRAMES", "3")),
        cooldown_us=int(env_overrides.get("AERVYN_STATIC_COOLDOWN_US", "250000")),
    )
    swipe_config = SwipeCoreConfig(
        window_us=int(env_overrides.get("AERVYN_SWIPE_WINDOW_US", "450000")),
        min_samples=int(env_overrides.get("AERVYN_SWIPE_MIN_SAMPLES", "3")),
        min_distance=float(env_overrides.get("AERVYN_SWIPE_MIN_DISTANCE", "0.12")),
        min_duration_us=int(env_overrides.get("AERVYN_SWIPE_MIN_DURATION_US", "50000")),
        max_duration_us=int(env_overrides.get("AERVYN_SWIPE_MAX_DURATION_US", "450000")),
        axis_ratio=float(env_overrides.get("AERVYN_SWIPE_AXIS_RATIO", "1.8")),
        min_confidence=float(env_overrides.get("AERVYN_SWIPE_MIN_CONFIDENCE", "0.5")),
        cooldown_us=int(env_overrides.get("AERVYN_SWIPE_COOLDOWN_US", "350000")),
    )
    grace_us = int(env_overrides.get("AERVYN_TRACKING_LOST_GRACE_US", "250000"))
    core = GestureCore(
        CORE_LIB,
        static_config=static_config,
        swipe_config=swipe_config,
        tracking_lost_grace_us=grace_us,
    )
    for state in ("CameraReady", "Armed", "Active"):
        core.transition(state)

    summary: dict = {
        "trial": trial_label,
        "prompt": prompt,
        "frames": 0,
        "hands_histogram": collections.Counter(),
        "detected_hands": 0,
        "statuses": [],
        "handedness": collections.Counter(),
        "confidence_max": 0.0,
        "gestures": [],
        "gesture_states": collections.Counter(),
        "classification_histogram": collections.Counter(),
        "finger_mask_histogram": collections.Counter(),
        "pinch_ratio_min": None,
        "pinch_ratio_max": None,
        "pinch_ratio_sum": 0.0,
        "pinch_ratio_count": 0,
        "protocol_errors": [],
        "ipc_received_by_type": collections.Counter(),
        "diagnostic_record_count": 0,
        "diagnostic_summary": None,
        "performance_stats": None,
        "rust_eval_durations_ms": [],
        "render_calls": 0,
        "render_errors": [],
        "worker_exit": None,
        "launcher_rss_samples_kb": [],
    }
    records_path = Path(f"/tmp/aervyn_phase11_{trial_label}_records.jsonl")
    records_file = records_path.open("w", encoding="utf-8")
    process = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    sock = None
    try:
        listener.settimeout(45.0)
        sock, _ = listener.accept()
        sock.settimeout(30.0)
        inbound = MessageStream(sock, WORKER_TYPES, "worker")
        outbound = MessageStream(sock, frozenset({"Shutdown"}), "parent")
        print(f"AERVYN_VISION_CHECKPOINT START [{trial_label}]", flush=True)
        start = time.monotonic()
        while time.monotonic() - start < timeout_s:
            message = inbound.recv()
            if message is None:
                break
            msg_type = message["type"]
            summary["ipc_received_by_type"][msg_type] += 1
            if msg_type == "LandmarkPacket":
                summary["frames"] += 1
                summary["hands_histogram"][len(message["hands"])] += 1
                for hand in message["hands"]:
                    summary["detected_hands"] += 1
                    summary["handedness"][hand["handedness"]] += 1
                    summary["confidence_max"] = max(summary["confidence_max"], hand["handedness_score"])
                    diagnosis = core.diagnose_hand(hand)
                    summary["classification_histogram"][diagnosis["gesture"]] += 1
                    summary["finger_mask_histogram"][
                        "".join("1" if flag else "0" for flag in diagnosis["fingers"])
                    ] += 1
                    ratio = diagnosis["pinch_ratio"]
                    summary["pinch_ratio_min"] = ratio if summary["pinch_ratio_min"] is None else min(summary["pinch_ratio_min"], ratio)
                    summary["pinch_ratio_max"] = ratio if summary["pinch_ratio_max"] is None else max(summary["pinch_ratio_max"], ratio)
                    summary["pinch_ratio_sum"] += ratio
                    summary["pinch_ratio_count"] += 1
                eval_start = time.perf_counter()
                events = core.process(message)
                summary["rust_eval_durations_ms"].append((time.perf_counter() - eval_start) * 1000.0)
                for event in events:
                    candidate = {"type": "GestureEvent", "seq": 1, **event}
                    validate_message(candidate, WORKER_TYPES)
                    summary["gestures"].append(event)
                    summary["gesture_states"][event["state"]] += 1
                if not no_preview:
                    try:
                        render(message, summary["gestures"][-3:], summary, trial_label)
                        summary["render_calls"] += 1
                        if cv2.waitKey(1) & 0xFF == ord("q"):
                            break
                    except Exception as exc:
                        summary["render_errors"].append(f"{type(exc).__name__}: {exc}")
                        no_preview = True
            elif msg_type == "TrackingStatus":
                summary["statuses"].append(message["status"])
                if message["status"] in ("CameraError", "Error", "Shutdown"):
                    break
            elif msg_type == "PerformanceStats":
                summary["performance_stats"] = message
            elif msg_type == "DiagnosticRecord":
                record = dict(message)
                record.pop("seq", None)
                record.pop("type", None)
                records_file.write(json.dumps(record, sort_keys=True) + "\n")
                summary["diagnostic_record_count"] += 1
            elif msg_type == "DiagnosticSummary":
                summary["diagnostic_summary"] = message
            elif msg_type == "GestureEvent":
                validate_message(message, WORKER_TYPES)
                summary["gestures"].append(message)
                summary["gesture_states"][message["state"]] += 1
            if summary["frames"] % 30 == 0 and process.poll() is None:
                try:
                    status = Path(f"/proc/{process.pid}/status").read_text(encoding="utf-8")
                    for line in status.splitlines():
                        if line.startswith("VmRSS:"):
                            summary["launcher_rss_samples_kb"].append(int(line.split()[1]))
                            break
                except OSError:
                    pass
    except (ProtocolError, socket.timeout, OSError) as exc:
        summary["protocol_errors"].append(f"{type(exc).__name__}: {exc}")
        print(f"PARENT_ERROR {type(exc).__name__}: {exc}", file=sys.stderr, flush=True)
    finally:
        records_file.close()
        summary["diagnostic_records_path"] = str(records_path)
        if sock is not None:
            try:
                outbound.send({"type": "Shutdown", "seq": 1})
            except Exception:
                pass
            sock.close()
        listener.close()
        try:
            stdout, stderr = process.communicate(timeout=5)
        except subprocess.TimeoutExpired:
            process.terminate()
            stdout, stderr = process.communicate(timeout=5)
        usage = resource.getrusage(resource.RUSAGE_CHILDREN)
        eval_ms = summary["rust_eval_durations_ms"]
        summary["worker_exit"] = process.returncode
        summary["worker_stderr"] = stderr.strip().splitlines()[-8:]
        if stdout.strip():
            summary["worker_stdout"] = stdout.strip().splitlines()[-8:]
        summary["preview_disabled"] = no_preview
        summary["hands_histogram"] = dict(summary["hands_histogram"])
        summary["handedness"] = dict(summary["handedness"])
        summary["ipc_received_by_type"] = dict(summary["ipc_received_by_type"])
        summary["gesture_states"] = dict(summary["gesture_states"])
        summary["classification_histogram"] = dict(summary["classification_histogram"])
        summary["finger_mask_histogram"] = dict(summary["finger_mask_histogram"])
        summary["pinch_ratio_mean"] = (
            summary["pinch_ratio_sum"] / summary["pinch_ratio_count"]
            if summary["pinch_ratio_count"]
            else None
        )
        del summary["pinch_ratio_sum"]
        del summary["pinch_ratio_count"]
        summary["rust_counters"] = core.counters()
        summary["rust_eval_mean_ms"] = sum(eval_ms) / len(eval_ms) if eval_ms else 0.0
        summary["rust_eval_p95_ms"] = percentile(eval_ms, 0.95)
        summary["cpu_user_s"] = round(usage.ru_utime, 3)
        summary["cpu_system_s"] = round(usage.ru_stime, 3)
        summary["max_rss_kb"] = usage.ru_maxrss
        summary["launcher_rss_peak_kb"] = (
            max(summary["launcher_rss_samples_kb"]) if summary["launcher_rss_samples_kb"] else 0
        )
        summary["config"] = {
            "mode": env_overrides.get("AERVYN_MODE", "Balanced"),
            "static": static_config.__dict__,
            "swipe": swipe_config.__dict__,
            "tracking_lost_grace_us": grace_us,
        }
        core.emergency_stop()
        core.close()
        try:
            cv2.destroyAllWindows()
        except Exception:
            pass
        report = json.dumps(summary, indent=2, sort_keys=True)
        Path(f"/tmp/aervyn_phase11_{trial_label}.json").write_text(report, encoding="utf-8")
        Path("/tmp/aervyn_vision_checkpoint.json").write_text(report, encoding="utf-8")
        print(report, flush=True)
    return 0 if not summary["protocol_errors"] and summary["worker_exit"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())

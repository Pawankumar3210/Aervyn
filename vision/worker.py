from __future__ import annotations

import os
import select
import socket
import sys
import time
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks.python import BaseOptions
from mediapipe.tasks.python.vision import (
    HandLandmarker,
    HandLandmarkerOptions,
    RunningMode,
)

from parsing import parse_hand_result
from protocol import (
    PARENT_TYPES,
    WORKER_TYPES,
    MessageStream,
)


def percentile(values: list[float], ratio: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    index = max(0, min(len(ordered) - 1, int(-(-len(ordered) * ratio // 1)) - 1))
    return ordered[index]


def mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def main() -> int:
    socket_path = os.environ.get("AERVYN_VISION_SOCKET", "/run/aervyn-ipc/aervyn.sock")
    model_path = os.environ.get("AERVYN_MODEL_PATH", "/home/pawankumarg/Projects/Aervyn/models/hand_landmarker.task")
    max_frames = int(os.environ.get("AERVYN_MAX_FRAMES", "180"))
    mode = os.environ.get("AERVYN_MODE", "Balanced")
    diagnostic = os.environ.get("AERVYN_DIAGNOSTIC", "1") == "1"
    num_hands = int(os.environ.get("AERVYN_NUM_HANDS", "2"))
    min_detection = float(os.environ.get("AERVYN_MIN_HAND_DETECTION_CONFIDENCE", "0.5"))
    min_presence = float(os.environ.get("AERVYN_MIN_HAND_PRESENCE_CONFIDENCE", "0.5"))
    min_tracking = float(os.environ.get("AERVYN_MIN_TRACKING_CONFIDENCE", "0.5"))
    frame_width = int(os.environ.get("AERVYN_FRAME_WIDTH", "640"))
    frame_height = int(os.environ.get("AERVYN_FRAME_HEIGHT", "480"))
    fps_target = float(os.environ.get("AERVYN_CAMERA_FPS_TARGET", "30.0"))

    config = {
        "mode": mode,
        "num_hands": num_hands,
        "min_hand_detection_confidence": min_detection,
        "min_hand_presence_confidence": min_presence,
        "min_tracking_confidence": min_tracking,
        "running_mode": "VIDEO",
        "image_format": "SRGB",
        "frame_width": frame_width,
        "frame_height": frame_height,
        "camera_fps_target": fps_target,
        "mirrored": False,
        "orientation": "upright",
        "roi": "full_frame",
        "static_confirm_frames": int(os.environ.get("AERVYN_STATIC_CONFIRM_FRAMES", "3")),
        "static_min_confidence": float(os.environ.get("AERVYN_STATIC_MIN_CONFIDENCE", "0.6")),
        "static_pinch_threshold": float(os.environ.get("AERVYN_STATIC_PINCH_THRESHOLD", "0.35")),
        "static_cooldown_us": int(os.environ.get("AERVYN_STATIC_COOLDOWN_US", "250000")),
        "swipe_min_samples": int(os.environ.get("AERVYN_SWIPE_MIN_SAMPLES", "3")),
        "swipe_window_us": int(os.environ.get("AERVYN_SWIPE_WINDOW_US", "450000")),
        "swipe_min_distance": float(os.environ.get("AERVYN_SWIPE_MIN_DISTANCE", "0.12")),
        "swipe_min_duration_us": int(os.environ.get("AERVYN_SWIPE_MIN_DURATION_US", "50000")),
        "swipe_max_duration_us": int(os.environ.get("AERVYN_SWIPE_MAX_DURATION_US", "450000")),
        "swipe_axis_ratio": float(os.environ.get("AERVYN_SWIPE_AXIS_RATIO", "1.8")),
        "swipe_min_confidence": float(os.environ.get("AERVYN_SWIPE_MIN_CONFIDENCE", "0.5")),
        "swipe_cooldown_us": int(os.environ.get("AERVYN_SWIPE_COOLDOWN_US", "350000")),
        "tracking_lost_grace_us": int(os.environ.get("AERVYN_TRACKING_LOST_GRACE_US", "250000")),
    }

    sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    sock.connect(socket_path)
    outbound = MessageStream(sock, WORKER_TYPES, "worker")
    inbound = MessageStream(sock, PARENT_TYPES, "parent")
    seq = 0
    last_message_us = 0

    def send(message: dict) -> None:
        nonlocal seq, last_message_us, ipc_sent_messages
        seq += 1
        ipc_sent_messages += 1
        timestamp_us = int(time.monotonic_ns() // 1000)
        last_message_us = max(timestamp_us, last_message_us + 1)
        message["seq"] = seq
        message["timestamp_us"] = last_message_us
        outbound.send(message)

    def shutdown_requested() -> bool:
        readable, _, _ = select.select([sock], [], [], 0.0)
        if not readable:
            return False
        msg = inbound.recv()
        return msg is None or msg["type"] == "Shutdown"

    cap = None
    landmarker = None
    start_wall = time.monotonic()
    captured_frames = 0
    submitted_frames = 0
    accepted_inference_requests = 0
    completed_inference_results = 0
    camera_read_failures = 0
    inference_errors = 0
    results_with_hands = 0
    results_with_two_hands = 0
    hands_histogram = {"0": 0, "1": 0, "2": 0}
    parsed_hands = 0
    skipped_hands = 0
    clamped_coordinates = 0
    ipc_sent_messages = 0
    capture_intervals: list[float] = []
    inference_durations: list[float] = []
    callback_delays: list[float] = []
    end_to_end: list[float] = []
    last_frame_start = 0.0
    last_timestamp_ms = 0
    tracking_lost_streak = 0
    current_status = "TrackingOk"
    exit_code = 0

    def emit_summary() -> None:
        elapsed = max(time.monotonic() - start_wall, 1e-6)
        dropped = camera_read_failures + inference_errors
        duration_mean = mean(inference_durations)
        callback_mean = mean(callback_delays)
        capture_mean = mean(capture_intervals)
        end_to_end_mean = mean(end_to_end)
        send(
            {
                "type": "DiagnosticSummary",
                "mode": mode,
                "config": config,
                "captured_frames": captured_frames,
                "submitted_frames": submitted_frames,
                "accepted_inference_requests": accepted_inference_requests,
                "completed_inference_results": completed_inference_results,
                "dropped_frames": dropped,
                "inference_errors": inference_errors,
                "results_with_hands": results_with_hands,
                "results_with_two_hands": results_with_two_hands,
                "hands_histogram": hands_histogram,
                "camera_capture_rate": captured_frames / elapsed,
                "submitted_rate": submitted_frames / elapsed,
                "accepted_rate": accepted_inference_requests / elapsed,
                "completed_results_per_second": completed_inference_results / elapsed,
                "mean_inference_duration_ms": duration_mean,
                "p50_inference_duration_ms": percentile(inference_durations, 0.50),
                "p95_inference_duration_ms": percentile(inference_durations, 0.95),
                "mean_callback_delay_ms": callback_mean,
                "mean_end_to_end_ms": end_to_end_mean,
                "capture_to_result_latency_ms": end_to_end_mean,
                "parsed_hands": parsed_hands,
                "skipped_hands": skipped_hands,
                "ipc_sent_messages": ipc_sent_messages,
            }
        )
        send(
            {
                "type": "PerformanceStats",
                "camera_fps": captured_frames / elapsed,
                "inference_fps": completed_inference_results / elapsed,
                "camera_latency_ms": capture_mean,
                "inference_latency_ms": duration_mean,
                "frame_count": completed_inference_results,
                "dropped_frames": dropped,
            }
        )

    try:
        options = HandLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=model_path, delegate=BaseOptions.Delegate.CPU),
            running_mode=RunningMode.VIDEO,
            num_hands=num_hands,
            min_hand_detection_confidence=min_detection,
            min_hand_presence_confidence=min_presence,
            min_tracking_confidence=min_tracking,
        )
        landmarker = HandLandmarker.create_from_options(options)
        cap = cv2.VideoCapture(0, cv2.CAP_V4L2)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, frame_width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, frame_height)
        cap.set(cv2.CAP_PROP_FPS, fps_target)
        if mode == "Performance":
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        if not cap.isOpened():
            send({"type": "TrackingStatus", "status": "CameraError", "detail": ""})
            return 1
        send({"type": "TrackingStatus", "status": "CameraReady", "detail": ""})

        while completed_inference_results < max_frames:
            if shutdown_requested():
                break
            capture_start = time.perf_counter()
            ok, frame = cap.read()
            if not ok or frame is None:
                camera_read_failures += 1
                if camera_read_failures > max_frames * 2:
                    break
                continue
            captured_frames += 1
            now_us = int(time.monotonic_ns() // 1000)
            if last_frame_start:
                capture_intervals.append((capture_start - last_frame_start) * 1000.0)
            last_frame_start = capture_start
            timestamp_ms = now_us // 1000
            if timestamp_ms <= last_timestamp_ms:
                timestamp_ms = last_timestamp_ms + 1
            last_timestamp_ms = timestamp_ms

            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            inference_entry = time.perf_counter()
            submitted_frames += 1
            inference_start = time.perf_counter()
            try:
                result = landmarker.detect_for_video(mp_image, timestamp_ms)
            except Exception:
                inference_errors += 1
                continue
            inference_end = time.perf_counter()
            accepted_inference_requests += 1
            completed_inference_results += 1
            inference_ms = (inference_end - inference_start) * 1000.0
            callback_ms = (inference_end - inference_entry) * 1000.0
            total_ms = (inference_end - capture_start) * 1000.0
            inference_durations.append(inference_ms)
            callback_delays.append(callback_ms)
            end_to_end.append(total_ms)

            parsed = parse_hand_result(result, now_us, int(frame.shape[1]), int(frame.shape[0]))
            hands = parsed["packet"]["hands"]
            count = parsed["hand_count"]
            parsed_hands += count
            skipped_hands += parsed["skipped_hands"]
            clamped_coordinates += parsed["clamped_coordinates"]
            hands_histogram[str(min(count, 2))] += 1
            if count >= 1:
                results_with_hands += 1
            if count >= 2:
                results_with_two_hands += 1

            if diagnostic:
                send(
                    {
                        "type": "DiagnosticRecord",
                        "frame_timestamp_us": now_us,
                        "frame_width": int(frame.shape[1]),
                        "frame_height": int(frame.shape[0]),
                        "hand_count": count,
                        "handedness": parsed["handedness"],
                        "confidences": parsed["confidences"],
                        "tracking_state": parsed["packet"]["state"],
                        "inference_duration_ms": inference_ms,
                        "callback_delay_ms": callback_ms,
                        "end_to_end_ms": total_ms,
                    }
                )

            send(parsed["packet"])

            if hands:
                tracking_lost_streak = 0
                new_status = "TrackingOk"
            else:
                tracking_lost_streak += 1
                new_status = "TrackingLost" if tracking_lost_streak >= 2 else current_status
            if new_status != current_status:
                current_status = new_status
                send({"type": "TrackingStatus", "status": current_status, "detail": ""})

            if completed_inference_results % 30 == 0 or completed_inference_results == max_frames:
                emit_summary()
    except Exception as exc:
        exit_code = 1
        try:
            send({"type": "TrackingStatus", "status": "Error", "detail": str(exc)[:256]})
        except Exception:
            pass
        print(f"WORKER_ERROR {type(exc).__name__}: {exc}", file=sys.stderr, flush=True)
    finally:
        try:
            emit_summary()
        except Exception:
            pass
        try:
            send({"type": "TrackingStatus", "status": "Shutdown", "detail": ""})
        except Exception:
            pass
        if cap is not None:
            cap.release()
        if landmarker is not None:
            landmarker.close()
        sock.close()
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())

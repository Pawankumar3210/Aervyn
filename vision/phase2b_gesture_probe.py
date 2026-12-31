#!/usr/bin/env python3
from __future__ import annotations

import json
import os
import select
import signal
import socket
import subprocess
import sys
import tempfile
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any, Callable

from dynamic_gesture_recognition import (
    SWIPE_GESTURES,
    UNKNOWN,
    DynamicGestureRecognizer,
    DynamicRecognitionResult,
    DynamicSwipeConfig,
    HandMotionCandidate,
    config_from_env,
)
from protocol import WORKER_TYPES, MessageStream
from sandbox import FORWARDED_ENV, build_command

NOTE = "Camera-only dynamic gesture diagnostic. No portal, no pointer movement, no desktop input."


def log(status: str, **fields: object) -> None:
    print(json.dumps({"status": status, **fields}, sort_keys=True), flush=True)


def candidate_payload(hand: HandMotionCandidate) -> dict[str, Any]:
    return {
        "hand_id": hand.hand_id,
        "handedness": hand.handedness,
        "valid": hand.valid,
        "candidate_gesture": hand.candidate_gesture,
        "direction": hand.direction,
        "state": hand.state,
        "reason": hand.reason,
        "confidence": round(hand.confidence, 4),
        "duration_us": hand.duration_us,
        "displacement_x": round(hand.displacement_x, 5),
        "displacement_y": round(hand.displacement_y, 5),
        "displacement_palm": round(hand.displacement_palm, 4),
        "primary_distance_palm": round(hand.primary_distance_palm, 4),
        "velocity_palm_s": round(hand.velocity_palm_s, 3),
        "straightness": round(hand.straightness, 4),
        "axis_ratio": round(hand.axis_ratio, 4),
        "progress": round(hand.progress, 4),
        "palm_size_px": round(hand.palm_size_px, 2),
        "rearmed": hand.rearmed,
    }


def format_result(result: DynamicRecognitionResult) -> dict[str, Any]:
    return {
        "state": result.state,
        "reason": result.reason,
        "hand_count": result.hand_count,
        "timestamp_us": result.timestamp_us,
        "event_count": len(result.events),
        "hands": [candidate_payload(hand) for hand in result.hands],
    }


def event_payload(event) -> dict[str, Any]:
    return {
        "gesture": event.gesture,
        "category": event.category,
        "state": event.state,
        "direction": event.direction,
        "hand_id": event.hand_id,
        "handedness": event.handedness,
        "hand_count": event.hand_count,
        "confidence": round(event.confidence, 4),
        "timestamp_us": event.timestamp_us,
        "duration_us": event.duration_us,
        "displacement_x": round(event.displacement_x, 5),
        "displacement_y": round(event.displacement_y, 5),
        "displacement_palm": round(event.displacement_palm, 4),
        "velocity_palm_s": round(event.velocity_palm_s, 3),
        "straightness": round(event.straightness, 4),
        "reason": event.reason,
    }


def _candidate_signature(payload: dict[str, Any]) -> tuple[object, ...]:
    return (
        payload.get("state"),
        payload.get("reason"),
        payload.get("candidate_gesture"),
        payload.get("direction"),
        payload.get("hand_id"),
        payload.get("handedness"),
        payload.get("valid"),
        payload.get("rearmed"),
        round(float(payload.get("progress", 0.0)), 1),
    )


def process_worker_message(
    message: dict[str, Any] | object,
    recognizer: DynamicGestureRecognizer,
    *,
    emit: Callable[..., None] | None = None,
    last_signatures: dict[str, tuple[object, ...]] | None = None,
    return_signature: bool = False,
) -> Any:
    if emit is None:
        emit = log
    if not isinstance(message, dict):
        return (None, last_signatures or {}) if return_signature else None
    msg_type = message.get("type")
    if msg_type == "TrackingStatus":
        emit(
            "INFO",
            step="worker_tracking_status",
            worker_status=message.get("status"),
            detail=message.get("detail", ""),
        )
        return (None, last_signatures or {}) if return_signature else None
    if msg_type != "LandmarkPacket":
        return (None, last_signatures or {}) if return_signature else None

    result = recognizer.recognize(message)
    payload = format_result(result)
    signatures = dict(last_signatures) if last_signatures is not None else {}

    top_signature = (result.state, result.reason, result.hand_count)
    if result.events or top_signature != signatures.get("__top__"):
        emit(
            "INFO",
            step="dynamic_state",
            state=result.state,
            reason=result.reason,
            hand_count=result.hand_count,
            timestamp_us=result.timestamp_us,
        )
        signatures["__top__"] = top_signature

    for hand in payload["hands"]:
        key = f"{hand['handedness']}:{hand['hand_id']}"
        sig = _candidate_signature(hand)
        if sig != signatures.get(key) or hand["state"] in ("Completed", "Invalidated"):
            emit("INFO", step="dynamic_candidate", timestamp_us=result.timestamp_us, **hand)
            signatures[key] = sig

    for event in result.events:
        emit("INFO", step="dynamic_gesture_event", **event_payload(event))

    if return_signature:
        return payload, signatures
    return payload


class DynamicGestureProbe:
    def __init__(self, config: DynamicSwipeConfig | None = None) -> None:
        cfg = config if config is not None else config_from_env()
        self.recognizer = DynamicGestureRecognizer(cfg)
        self.worker: subprocess.Popen[str] | None = None
        self.listener: socket.socket | None = None
        self.sock: socket.socket | None = None
        self.stream: MessageStream | None = None
        self.ipc_dir: Path | None = None
        self.exit_code = 0
        self.running = False
        self.started_at = time.monotonic()
        self._last_result: dict[str, Any] | None = None
        self._signatures: dict[str, tuple[object, ...]] = {}

    def start_worker(self, env_overrides: dict[str, str] | None = None) -> None:
        self.ipc_dir = Path(tempfile.mkdtemp(prefix="aervyn-dynamic-ipc-"))
        socket_path = self.ipc_dir / "aervyn.sock"
        self.listener = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self.listener.bind(str(socket_path))
        self.listener.listen(1)
        forwarded = {k: os.environ[k] for k in sorted(FORWARDED_ENV) if k in os.environ}
        if env_overrides:
            forwarded.update(env_overrides)
        forwarded.setdefault("AERVYN_MAX_FRAMES", "1000000")
        forwarded.setdefault("AERVYN_DIAGNOSTIC", "0")
        cmd = build_command(self.ipc_dir, env_overrides=forwarded)
        self.worker = subprocess.Popen(
            cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True
        )
        self.listener.settimeout(30.0)
        self.sock, _ = self.listener.accept()
        self.sock.settimeout(0.0)
        self.stream = MessageStream(self.sock, WORKER_TYPES, "worker")
        log("PASS", step="dynamic_worker_started", pid=self.worker.pid)

    def shutdown_worker(self) -> None:
        if self.sock is not None:
            try:
                MessageStream(self.sock, frozenset({"Shutdown"}), "parent").send(
                    {"type": "Shutdown", "seq": 1}
                )
            except Exception:
                pass
            try:
                self.sock.close()
            except Exception:
                pass
            self.sock = None
        if self.listener is not None:
            try:
                self.listener.close()
            except Exception:
                pass
            self.listener = None
        if self.worker is not None:
            try:
                self.worker.terminate()
                self.worker.wait(timeout=5)
            except Exception:
                try:
                    self.worker.kill()
                except Exception:
                    pass
            self.worker = None

    def cleanup(self) -> None:
        self.shutdown_worker()
        if self.ipc_dir is not None:
            try:
                sock_path = self.ipc_dir / "aervyn.sock"
                if sock_path.exists():
                    sock_path.unlink()
                self.ipc_dir.rmdir()
            except Exception:
                pass
            self.ipc_dir = None

    def handle_message(self, message: dict[str, Any] | None) -> bool:
        if message is None:
            log("FAIL", step="worker_eof")
            self.exit_code = 1
            return False
        payload, self._signatures = process_worker_message(
            message,
            self.recognizer,
            last_signatures=self._signatures,
            return_signature=True,
        )
        if isinstance(payload, dict) and message.get("type") == "LandmarkPacket":
            self._last_result = payload
        return True

    def status_snapshot(self) -> dict[str, Any]:
        return {
            "running": self.running,
            "exit_code": self.exit_code,
            "uptime_s": round(time.monotonic() - self.started_at, 3),
            "supported_gestures": list(SWIPE_GESTURES),
            "thresholds": asdict(self.recognizer.config),
            "last_result": self._last_result,
        }

    def run(self) -> int:
        self.running = True

        def _stop(_sig: int, _frame: object) -> None:
            self.running = False

        signal.signal(signal.SIGINT, _stop)
        signal.signal(signal.SIGTERM, _stop)
        try:
            log(
                "INFO",
                step="start",
                note=NOTE,
                supported_gestures=list(SWIPE_GESTURES),
                unknown=UNKNOWN,
                thresholds=asdict(self.recognizer.config),
            )
            self.start_worker()
            while self.running:
                if self.sock is None or self.stream is None:
                    break
                readable, _, _ = select.select([self.sock, sys.stdin], [], [], 0.2)
                for source in readable:
                    if source is sys.stdin:
                        line = sys.stdin.readline()
                        if not line:
                            self.running = False
                            break
                        cmd = line.strip().lower()
                        if cmd in {"quit", "exit", "q"}:
                            log("INFO", step="quit_command")
                            self.running = False
                            break
                        if cmd == "status":
                            log("INFO", step="status", **self.status_snapshot())
                        elif cmd == "reset":
                            self.recognizer.reset()
                            self._signatures = {}
                            self._last_result = None
                            log("INFO", step="reset", note="dynamic gesture state cleared")
                        elif cmd:
                            log("INFO", step="unknown_command", command=cmd)
                    else:
                        try:
                            message = self.stream.recv()
                        except Exception as exc:
                            log("FAIL", step="worker_ipc", error=f"{type(exc).__name__}: {exc}")
                            self.exit_code = 1
                            self.running = False
                            break
                        if not self.handle_message(message):
                            self.running = False
                            break
        except Exception as exc:
            log("FAIL", step="exception", error=f"{type(exc).__name__}: {exc}")
            self.exit_code = 1
        finally:
            log("INFO", step="shutdown")
            self.cleanup()
            log("INFO", step="summary", exit_code=self.exit_code)
        return self.exit_code


if __name__ == "__main__":
    raise SystemExit(DynamicGestureProbe().run())

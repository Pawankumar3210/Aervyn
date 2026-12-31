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
from pathlib import Path

from gesture_diagnostics import DiagnosticTracker
from gesture_recognition import GESTURE_NAMES, UNKNOWN, StaticGestureRecognizer
from protocol import WORKER_TYPES, MessageStream
from sandbox import FORWARDED_ENV, build_command


def log(status: str, **fields: object) -> None:
    print(json.dumps({"status": status, **fields}, sort_keys=True), flush=True)


def format_result(result) -> dict[str, object]:
    return {
        "gesture": result.gesture,
        "state": result.state,
        "confidence": round(result.confidence, 4),
        "reason": result.reason,
        "hand_id": result.hand_id,
        "handedness": result.handedness,
        "hand_count": result.hand_count,
        "timestamp_us": result.timestamp_us,
    }


def _state_signature(payload: dict[str, object]) -> tuple[object, ...]:
    return (
        payload.get("gesture"),
        payload.get("state"),
        payload.get("reason"),
        payload.get("hand_id"),
        payload.get("handedness"),
        payload.get("hand_count"),
    )


def process_worker_message(
    message: dict[str, object],
    recognizer: StaticGestureRecognizer,
    *,
    emit=log,
    last_signature: tuple[object, ...] | None = None,
    return_signature: bool = False,
) -> dict[str, object] | None | tuple[dict[str, object] | None, tuple[object, ...] | None]:
    msg_type = message.get("type")
    if msg_type == "TrackingStatus":
        emit(
            "INFO",
            step="worker_tracking_status",
            worker_status=message.get("status"),
            detail=message.get("detail", ""),
        )
        return (None, last_signature) if return_signature else None
    if msg_type != "LandmarkPacket":
        return (None, last_signature) if return_signature else None
    result = recognizer.recognize(message)
    payload = format_result(result)
    signature = _state_signature(payload)
    if result.events or signature != last_signature:
        emit("INFO", step="gesture_state", **payload)
        last_signature = signature
    for event in result.events:
        emit(
            "INFO",
            step="gesture_event",
            gesture=event.gesture,
            state=event.state,
            hand_id=event.hand_id,
            handedness=event.handedness,
            hand_count=event.hand_count,
            confidence=round(event.confidence, 4),
            timestamp_us=event.timestamp_us,
            duration_us=event.duration_us,
            reason=event.reason,
        )
    return (payload, last_signature) if return_signature else payload


class GestureProbe:
    def __init__(self, diagnostics: bool | None = None) -> None:
        self.recognizer = StaticGestureRecognizer()
        enabled = (
            os.environ.get("AERVYN_GESTURE_DIAGNOSTICS", "0") == "1"
            if diagnostics is None
            else diagnostics
        )
        self.diagnostic_tracker = DiagnosticTracker() if enabled else None
        self.worker: subprocess.Popen[str] | None = None
        self.listener: socket.socket | None = None
        self.sock: socket.socket | None = None
        self.stream: MessageStream | None = None
        self.ipc_dir: Path | None = None
        self.exit_code = 0
        self.running = False
        self._last_signature: tuple[object, ...] | None = None

    def start_worker(self, env_overrides: dict[str, str] | None = None) -> None:
        self.ipc_dir = Path(tempfile.mkdtemp(prefix="aervyn-gesture-ipc-"))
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
        log("PASS", step="gesture_worker_started", pid=self.worker.pid)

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

    def handle_message(self, message: dict[str, object] | None) -> bool:
        if message is None:
            log("FAIL", step="worker_eof")
            self.exit_code = 1
            return False
        _, self._last_signature = process_worker_message(
            message,
            self.recognizer,
            last_signature=self._last_signature,
            return_signature=True,
        )
        if self.diagnostic_tracker is not None:
            for diagnostic in self.diagnostic_tracker.update_packet(message):
                log("INFO", step="gesture_diagnostics", **diagnostic)
        return True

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
                note=(
                    "Camera-only gesture diagnostic. "
                    "No portal, no pointer movement, no desktop input."
                ),
                supported_gestures=list(GESTURE_NAMES),
                unknown=UNKNOWN,
                diagnostics_enabled=self.diagnostic_tracker is not None,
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
                            log("INFO", step="status", running=self.running)
                        elif cmd == "reset":
                            self.recognizer.reset()
                            if self.diagnostic_tracker is not None:
                                self.diagnostic_tracker = DiagnosticTracker()
                            log("INFO", step="reset", note="gesture state cleared")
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
    raise SystemExit(GestureProbe().run())

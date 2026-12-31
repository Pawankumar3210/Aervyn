#!/usr/bin/env python3
from __future__ import annotations

import json
import os
import signal
import socket
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import gi

gi.require_version("Gio", "2.0")
gi.require_version("GLib", "2.0")
from gi.repository import Gio, GLib  # noqa: E402

from protocol import WORKER_TYPES, MessageStream
from sandbox import FORWARDED_ENV, build_command
from pointer_control import ControlState, PointerConfig, PointerController, PointerAdapter, TRACKING_RECOVERY_CONFIRM_FRAMES, tracking_lost_missed_frames_from_env, DIAGNOSTIC_MAX_CUMULATIVE_PX
from portal_backend import PortalBackend, PortalError, GS_IFACE

APP_ID = "com.example.AervynDev"
DEFAULT_SHORTCUT = "CTRL+SHIFT+Escape"


def log(status: str, **fields: object) -> None:
    print(json.dumps({"status": status, **fields}, sort_keys=True), flush=True)


class PortalPointerAdapter(PointerAdapter):
    def __init__(self, backend: PortalBackend, session_handle: str) -> None:
        self.backend = backend
        self.session_handle = session_handle

    def move_relative(self, dx: float, dy: float) -> None:
        self.backend.notify_pointer_motion(self.session_handle, dx, dy)


class App:
    def __init__(self) -> None:
        self.loop = GLib.MainLoop()
        self.backend = PortalBackend(APP_ID)
        self.gs_session = None
        self.rd_session = None
        self.config = PointerConfig(
            max_cumulative_px=DIAGNOSTIC_MAX_CUMULATIVE_PX,
            tracking_lost_missed_frames=tracking_lost_missed_frames_from_env(),
        )
        self.controller = PointerController(
            self.config,
            schedule_watchdog=self._schedule_watchdog,
            cancel_watchdog=self._cancel_watchdog,
        )
        self.missed_hand_frames = 0
        self.recovery_confirm_frames = 0
        self.worker = None
        self.listener = None
        self.sock = None
        self.stream = None
        self.frame_watch_id = None
        self.calibration_samples = []
        self.calibrated = False
        self.latest_tip: tuple[float, float, float, int] | None = None
        self.exit_code = 0
        self.activated = 0
        self.deactivated = 0
        self.last_packet_us = 0
        self.dispatch_log_every = 10
        self.rejection_log_counts: dict[str, int] = {}

    def _reset_tracking_counters(self) -> None:
        self.missed_hand_frames = 0
        self.recovery_confirm_frames = 0

    def _schedule_watchdog(self, seconds: float, callback) -> int:
        generation = self.controller._watchdog_generation

        def wrapped():
            if generation != self.controller._watchdog_generation:
                return False
            already_timed_out = (
                self.controller.state == ControlState.PAUSED
                and self.controller.stats.last_reason == "test_timeout"
            )
            callback()
            if not already_timed_out and self.controller.state == ControlState.PAUSED and self.controller.stats.last_reason == "test_timeout":
                log("PASS", step="pointer_test_timeout", dispatch_count=self.controller.stats.dispatch_count, cumulative_dx=self.controller.stats.cumulative_dx, cumulative_dy=self.controller.stats.cumulative_dy, total_distance_px=self.controller.stats.total_distance_px, watchdog_cancel_failures=self.controller.stats.watchdog_cancel_failures)
            return False

        return GLib.timeout_add(max(1, int(seconds * 1000)), wrapped)

    def _cancel_watchdog(self, source_id: int) -> None:
        context = GLib.MainContext.default()
        if context.find_source_by_id(source_id) is not None:
            GLib.source_remove(source_id)

    def run(self) -> int:
        signal.signal(signal.SIGINT, lambda *_: self.cmd_quit())
        signal.signal(signal.SIGTERM, lambda *_: self.cmd_quit())
        try:
            self.start()
            self.loop.run()
        except Exception as exc:
            log("FAIL", step="exception", error=f"{type(exc).__name__}: {exc}", state=self.controller.state.value)
            self.exit_code = 1
        finally:
            self.cleanup()
        return self.exit_code

    def start(self) -> None:
        log("INFO", step="start", app_id=APP_ID, diagnostic_max_cumulative_px=self.config.max_cumulative_px, max_step_px=self.config.max_step_px, max_test_duration_s=self.config.max_test_duration_s, dispatch_hz_limit=self.config.dispatch_hz_limit, note="No pointer movement will occur until permission granted, armed, calibrated, and explicitly started. Emergency shortcut is required first.")
        self.controller.set_state(ControlState.INITIALIZING, "startup")
        unique = self.backend.connect_private()
        log("PASS", step="private_connection", unique_name=unique)
        self.backend.register()  # FIRST portal call on this connection
        log("PASS", step="registry_register", app_id=APP_ID, connection=unique)

        # GlobalShortcuts on same connection
        self.gs_session = self.backend.create_global_shortcuts_session()
        log("PASS", step="global_shortcuts_create_session", session_handle=self.gs_session)
        self.backend.subscribe_signal(GS_IFACE, "Activated", "/org/freedesktop/portal/desktop", self.on_activated)
        self.backend.subscribe_signal(GS_IFACE, "Deactivated", "/org/freedesktop/portal/desktop", self.on_deactivated)
        bind = self.backend.bind_shortcut(self.gs_session, "aervyn_emergency_stop", "AERVYN emergency stop (sets PAUSED state only)", DEFAULT_SHORTCUT)
        if bind.code != 0:
            log("BLOCKED" if bind.code in (1, 2) else "FAIL", step="bind_shortcuts_response", code=bind.code, results=bind.results)
            raise PortalError(f"BindShortcuts failed: code={bind.code}")
        log("PASS", step="bind_shortcuts_response", code=bind.code, shortcuts=bind.results.get("shortcuts"))
        log("INFO", step="preflight_required", note="Press Ctrl+Shift+Escape once (can be while unfocused) to verify emergency stop, then follow prompts.")
        GLib.io_add_watch(sys.stdin.fileno(), GLib.IO_IN, self.on_stdin)

    def on_activated(self, connection, sender_name, object_path, interface_name, signal_name, parameters, user_data) -> None:
        session_handle, shortcut_id, timestamp, options = parameters.unpack()
        self.activated += 1
        was_active = self.controller.state == ControlState.ACTIVE
        self.controller.emergency_stop("emergency_shortcut")
        self._reset_tracking_counters()
        log("PASS", step="activated", shortcut_id=shortcut_id, timestamp=timestamp, state=self.controller.state.value, activated_count=self.activated, was_active_pointer_test=was_active)
        if was_active:
            log("PASS", step="pointer_dispatch_stopped", note="PAUSED latched; no movement dispatched after this point")
        if self.activated == 1 and self.rd_session is None:
            GLib.idle_add(self.after_preflight)

    def on_deactivated(self, connection, sender_name, object_path, interface_name, signal_name, parameters, user_data) -> None:
        session_handle, shortcut_id, timestamp, options = parameters.unpack()
        self.deactivated += 1
        log("PASS", step="deactivated", shortcut_id=shortcut_id, timestamp=timestamp, state=self.controller.state.value, note="Deactivated does not resume movement")

    def after_preflight(self) -> bool:
        log("INFO", step="emergency_preflight_verified", state=self.controller.state.value)
        log("INFO", step="next", note="Type 'camera' to start camera/worker, 'portal' to request RemoteDesktop pointer permission, 'arm', 'start', 'pause', 'status', 'quit'.")
        return False

    def on_stdin(self, fd, condition):
        line = sys.stdin.readline()
        if not line:
            return True
        cmd = line.strip().lower()
        try:
            if cmd == "camera":
                self.cmd_camera()
            elif cmd == "portal":
                self.cmd_portal()
            elif cmd == "arm":
                self.cmd_arm()
            elif cmd == "start":
                self.cmd_start()
            elif cmd == "pause":
                self.controller.pause("manual_pause")
                log("INFO", step="manual_pause", state=self.controller.state.value)
            elif cmd == "status":
                self.cmd_status()
            elif cmd == "quit":
                self.cmd_quit()
            elif cmd == "":
                pass
            else:
                log("INFO", step="unknown_command", command=cmd)
        except Exception as exc:
            log("FAIL", step="command_error", command=cmd, error=f"{type(exc).__name__}: {exc}")
        return True

    def cmd_camera(self) -> None:
        if self.worker is not None:
            log("INFO", step="camera_already_started")
            return
        ipc_dir = Path(tempfile.mkdtemp(prefix="aervyn-ptr-ipc-"))
        socket_path = ipc_dir / "aervyn.sock"
        self.listener = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self.listener.bind(str(socket_path))
        self.listener.listen(1)
        env_overrides = {k: os.environ[k] for k in sorted(FORWARDED_ENV) if k in os.environ}
        env_overrides.setdefault("AERVYN_MAX_FRAMES", "1000000")
        env_overrides.setdefault("AERVYN_DIAGNOSTIC", "0")
        cmd = build_command(ipc_dir, env_overrides=env_overrides)
        self.worker = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        self.listener.settimeout(30.0)
        self.sock, _ = self.listener.accept()
        self.sock.settimeout(0.0)
        self.stream = MessageStream(self.sock, WORKER_TYPES, "worker")
        GLib.io_add_watch(self.sock.fileno(), GLib.IO_IN, self.on_worker_data)
        log("PASS", step="camera_worker_started", pid=self.worker.pid)

    def cmd_portal(self) -> None:
        if self.rd_session is not None:
            log("INFO", step="remote_desktop_already_started")
            return
        if self.activated < 1:
            log("BLOCKED", step="remote_desktop_requires_emergency_preflight")
            return
        props = self.backend.get_remote_desktop_properties()
        log("INFO", step="remote_desktop_properties", version=props.version, available_device_types=props.available_device_types)
        if not (props.available_device_types & 2):
            raise PortalError("pointer device type not available")
        if not self.controller._emergency_latched:
            self.controller.set_state(ControlState.PERMISSION_REQUIRED, "remote_desktop")
        else:
            log("INFO", step="permission_request_preserves_emergency_pause", state=self.controller.state.value, latched=True)
        self.rd_session = self.backend.create_remote_desktop_session()
        log("PASS", step="remote_desktop_create_session", session_handle=self.rd_session)
        sel = self.backend.select_pointer_devices(self.rd_session)
        if sel.code != 0:
            log("BLOCKED" if sel.code in (1, 2) else "FAIL", step="remote_desktop_select_devices", code=sel.code, results=sel.results)
            return
        log("PASS", step="remote_desktop_select_devices", code=sel.code)
        log("INFO", step="remote_desktop_start_waiting_for_consent", note="Approve pointer-only permission")
        start = self.backend.start_remote_desktop(self.rd_session)
        if start.code != 0:
            log("BLOCKED" if start.code in (1, 2) else "FAIL", step="remote_desktop_start", code=start.code, results=start.results)
            return
        devices = int(start.results.get("devices", 0))
        pointer_allowed = bool(devices & 2)
        log("PASS" if pointer_allowed else "FAIL", step="remote_desktop_start", code=start.code, devices=devices, pointer_allowed=pointer_allowed)
        if not pointer_allowed:
            raise PortalError("pointer capability not granted")
        self.controller.adapter = PortalPointerAdapter(self.backend, self.rd_session)
        # Permission success must never clear an emergency latch or resume movement.
        log("INFO", step="remote_desktop_ready", state=self.controller.state.value, emergency_latched=self.controller._emergency_latched, note="If emergency-latched, state remains PAUSED until explicit manual recovery then arm/start.")

    def cmd_arm(self) -> None:
        self._reset_tracking_counters()
        if self.controller._emergency_latched:
            self.controller.clear_emergency()
            log("INFO", step="emergency_latch_cleared_manual")
        if self.controller.state == ControlState.PAUSED:
            self.controller.set_state(ControlState.ARMED, "manual_arm")
        else:
            self.controller.arm()
        log("INFO", step="arm", state=self.controller.state.value, calibrated=self.calibrated, reason=self.controller.stats.last_reason)

    def cmd_start(self) -> None:
        if not self.calibrated:
            log("BLOCKED", step="start", reason="not_calibrated")
            return
        if self.rd_session is None:
            log("BLOCKED", step="start", reason="no_remote_desktop_session")
            return
        if self.controller.state != ControlState.ARMED:
            log("BLOCKED", step="start", reason="not_armed", state=self.controller.state.value)
            return
        tip = self.latest_tip
        now_us = int(self.controller.now() * 1_000_000)
        sample_age_us = now_us - tip[3] if tip is not None else None
        if tip is None or not self.controller.is_valid_fresh_landmark(x=tip[0], y=tip[1], confidence=tip[2], timestamp_us=tip[3], now_us=now_us):
            self.controller.stats.last_reason = "no_fresh_landmark"
            log("BLOCKED", step="start", reason="no_fresh_landmark", sample_age_us=sample_age_us)
            return
        x, y, conf, ts_us = tip
        if not self.controller.rebase_calibration(x=x, y=y, confidence=conf, timestamp_us=ts_us, now_us=now_us):
            log("BLOCKED", step="start", reason=self.controller.stats.last_reason, raw_x=x, raw_y=y, sample_age_us=sample_age_us)
            return
        tx, ty = self.controller._calibration
        log("PASS", step="activation_rebase", raw_x=x, raw_y=y, calibration_x=tx, calibration_y=ty, confidence=conf, sample_age_us=sample_age_us)
        self._reset_tracking_counters()
        ok = self.controller.activate()
        log("PASS" if ok else "FAIL", step="start_pointer_test", state=self.controller.state.value, reason=self.controller.stats.last_reason, limits={"max_cumulative_px": self.config.max_cumulative_px, "max_test_duration_s": self.config.max_test_duration_s})

    def cmd_status(self) -> None:
        log("INFO", step="status", state=self.controller.state.value, calibrated=self.calibrated, activated=self.activated, deactivated=self.deactivated, dispatch_count=self.controller.stats.dispatch_count, rejected_count=self.controller.stats.rejected_count, rejected_by_reason=dict(self.controller.stats.rejected_by_reason), cumulative_dx=self.controller.stats.cumulative_dx, cumulative_dy=self.controller.stats.cumulative_dy, total_distance_px=self.controller.stats.total_distance_px, missed_hand_frames=self.missed_hand_frames, recovery_confirm_frames=self.recovery_confirm_frames, tracking_lost_missed_frames=self.config.tracking_lost_missed_frames, reason=self.controller.stats.last_reason, last_requested_dx=self.controller.stats.last_requested_dx, last_requested_dy=self.controller.stats.last_requested_dy, last_rejection_reason=self.controller.stats.last_rejection_reason)

    def cmd_quit(self) -> None:
        log("INFO", step="quit")
        self.quit(0)

    def on_worker_data(self, fd, condition):
        if self.stream is None:
            return False
        try:
            msg = self.stream.recv()
        except Exception as exc:
            self.controller.mark_error("ipc_error")
            self._reset_tracking_counters()
            log("FAIL", step="worker_ipc", error=f"{type(exc).__name__}: {exc}")
            return False
        if msg is None:
            self.controller.mark_error("worker_eof")
            self._reset_tracking_counters()
            log("FAIL", step="worker_eof")
            return False
        if msg.get("type") != "LandmarkPacket":
            return True
        self.handle_packet(msg)
        return True

    def handle_packet(self, packet: dict) -> None:
        hands = packet.get("hands", [])
        now_us = packet.get("timestamp_us", int(time.monotonic_ns() // 1000))
        frame_width = packet.get("frame_width", 640)
        frame_height = packet.get("frame_height", 480)
        if not hands:
            if self.controller.state in {ControlState.ACTIVE, ControlState.TRACKING_LOST}:
                self.missed_hand_frames += 1
                self.recovery_confirm_frames = 0
                if self.controller.state == ControlState.ACTIVE and self.missed_hand_frames >= self.config.tracking_lost_missed_frames:
                    if self.controller.mark_tracking_lost("no_hand"):
                        log("INFO", step="tracking_lost", state=self.controller.state.value, missed_frames=self.missed_hand_frames)
            else:
                self.missed_hand_frames = 0
                self.recovery_confirm_frames = 0
            return
        hand = hands[0]
        lm = hand["landmarks"][8]
        x, y = float(lm["x"]), float(lm["y"])
        conf = float(hand.get("handedness_score", 0.0))
        if self.controller.is_valid_fresh_landmark(x=x, y=y, confidence=conf, timestamp_us=now_us, now_us=now_us):
            self.latest_tip = (x, y, conf, now_us)
        valid_candidate = self.controller.is_valid_active_landmark(x=x, y=y, confidence=conf, timestamp_us=now_us, frame_width=frame_width, frame_height=frame_height)
        if valid_candidate:
            self.missed_hand_frames = 0
        else:
            self.recovery_confirm_frames = 0
        if not self.calibrated and conf >= self.config.min_confidence:
            self.calibration_samples.append((x, y))
            if len(self.calibration_samples) >= 15:
                sx = sum(p[0] for p in self.calibration_samples) / len(self.calibration_samples)
                sy = sum(p[1] for p in self.calibration_samples) / len(self.calibration_samples)
                if self.controller.calibrate(sx, sy, conf):
                    self.calibrated = True
                    log("PASS", step="calibrated", x=sx, y=sy, samples=len(self.calibration_samples))
                    log("INFO", step="ready", note=f"Type 'arm' then 'start' to begin bounded 10s/{int(self.config.max_cumulative_px)}px pointer test.")
        if self.controller.state == ControlState.TRACKING_LOST:
            if valid_candidate:
                self.recovery_confirm_frames += 1
                if self.recovery_confirm_frames >= TRACKING_RECOVERY_CONFIRM_FRAMES:
                    if not self.controller.rebase_calibration(x=x, y=y, confidence=conf, timestamp_us=now_us, now_us=now_us):
                        self.recovery_confirm_frames = 0
                        log("BLOCKED", step="tracking_rebase", reason=self.controller.stats.last_reason, raw_x=x, raw_y=y, sample_age_us=0)
                    else:
                        tx, ty = self.controller._calibration
                        log("PASS", step="tracking_rebase", raw_x=x, raw_y=y, calibration_x=tx, calibration_y=ty, confidence=conf, sample_age_us=0)
                        if self.controller.resume_from_tracking_lost(timestamp_us=now_us):
                            self.recovery_confirm_frames = 0
                            log("INFO", step="tracking_recovered", state=self.controller.state.value, confirmed_frames=TRACKING_RECOVERY_CONFIRM_FRAMES, watchdog_cancel_failures=self.controller.stats.watchdog_cancel_failures)
                        elif self.controller.state == ControlState.PAUSED and self.controller.stats.last_reason == "test_timeout":
                            self.recovery_confirm_frames = 0
                            log("PASS", step="pointer_test_timeout", dispatch_count=self.controller.stats.dispatch_count, cumulative_dx=self.controller.stats.cumulative_dx, cumulative_dy=self.controller.stats.cumulative_dy, total_distance_px=self.controller.stats.total_distance_px, watchdog_cancel_failures=self.controller.stats.watchdog_cancel_failures)
                        else:
                            self.recovery_confirm_frames = 0
            return
        if self.controller.state == ControlState.ACTIVE:
            res = self.controller.update_landmark(x=x, y=y, confidence=conf, timestamp_us=now_us, frame_width=frame_width, frame_height=frame_height)
            if res.get("dispatched"):
                if self.controller.stats.dispatch_count % self.dispatch_log_every == 0:
                    log("INFO", step="pointer_dispatch", dispatch_count=self.controller.stats.dispatch_count, requested_dx=res["requested_dx"], requested_dy=res["requested_dy"], accepted_dx=res["accepted_dx"], accepted_dy=res["accepted_dy"], dx=res["dx"], dy=res["dy"], rejection_reason=res["rejection_reason"], cumulative_dx=self.controller.stats.cumulative_dx, cumulative_dy=self.controller.stats.cumulative_dy, total_distance_px=self.controller.stats.total_distance_px)
            else:
                reason = res.get("rejection_reason", "")
                if reason:
                    counts = getattr(self, "rejection_log_counts", None)
                    if counts is None:
                        counts = {}
                        self.rejection_log_counts = counts
                    count = counts.get(reason, 0) + 1
                    counts[reason] = count
                    if count == 1 or count % 10 == 0:
                        log("INFO", step="pointer_rejection", dispatch_count=self.controller.stats.dispatch_count, requested_dx=res["requested_dx"], requested_dy=res["requested_dy"], accepted_dx=0.0, accepted_dy=0.0, rejection_reason=reason, rejected_count=self.controller.stats.rejected_count, rejected_by_reason=dict(self.controller.stats.rejected_by_reason), cumulative_dx=self.controller.stats.cumulative_dx, cumulative_dy=self.controller.stats.cumulative_dy, total_distance_px=self.controller.stats.total_distance_px)
            if self.controller.state == ControlState.PAUSED and self.controller.stats.last_reason == "test_timeout":
                log("PASS", step="pointer_test_timeout", dispatch_count=self.controller.stats.dispatch_count, cumulative_dx=self.controller.stats.cumulative_dx, cumulative_dy=self.controller.stats.cumulative_dy, total_distance_px=self.controller.stats.total_distance_px)

    def cleanup(self) -> None:
        self.controller.cancel_watchdog()
        try:
            if self.sock:
                try:
                    MessageStream(self.sock, frozenset({"Shutdown"}), "parent").send({"type": "Shutdown", "seq": 1})
                except Exception:
                    pass
                self.sock.close()
        except Exception:
            pass
        try:
            if self.listener:
                self.listener.close()
        except Exception:
            pass
        try:
            if self.worker:
                self.worker.terminate()
                try:
                    self.worker.wait(timeout=5)
                except Exception:
                    self.worker.kill()
        except Exception:
            pass
        try:
            if self.rd_session:
                self.backend.close_session(self.rd_session)
                log("PASS", step="remote_desktop_session_close")
        except Exception as exc:
            log("PARTIAL", step="remote_desktop_session_close", error=f"{type(exc).__name__}: {exc}")
        try:
            if self.gs_session:
                self.backend.close_session(self.gs_session)
                log("PASS", step="global_shortcuts_session_close")
        except Exception as exc:
            log("PARTIAL", step="global_shortcuts_session_close", error=f"{type(exc).__name__}: {exc}")
        try:
            self.backend.close()
        except Exception:
            pass
        log("INFO", step="summary", state=self.controller.state.value, dispatch_count=self.controller.stats.dispatch_count, rejected_count=self.controller.stats.rejected_count, rejected_by_reason=dict(self.controller.stats.rejected_by_reason), cumulative_dx=self.controller.stats.cumulative_dx, cumulative_dy=self.controller.stats.cumulative_dy, total_distance_px=self.controller.stats.total_distance_px, missed_hand_frames=self.missed_hand_frames, recovery_confirm_frames=self.recovery_confirm_frames, tracking_lost_missed_frames=self.config.tracking_lost_missed_frames, watchdog_cancel_failures=self.controller.stats.watchdog_cancel_failures, reason=self.controller.stats.last_reason, last_requested_dx=self.controller.stats.last_requested_dx, last_requested_dy=self.controller.stats.last_requested_dy, last_rejection_reason=self.controller.stats.last_rejection_reason)

    def quit(self, code: int) -> None:
        self.exit_code = code
        if self.loop.is_running():
            self.loop.quit()


if __name__ == "__main__":
    raise SystemExit(App().run())

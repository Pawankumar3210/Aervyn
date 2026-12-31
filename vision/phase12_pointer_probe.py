#!/usr/bin/env python3
from __future__ import annotations

import json
import os
import signal
import sys
import time
from pathlib import Path

import gi

gi.require_version("Gio", "2.0")
gi.require_version("GLib", "2.0")
from gi.repository import Gio, GLib  # noqa: E402

from parsing import parse_hand_result
from pointer_control import ControlState, PointerConfig, PointerController, PointerAdapter, TRACKING_RECOVERY_CONFIRM_FRAMES, tracking_lost_missed_frames_from_env, DIAGNOSTIC_MAX_CUMULATIVE_PX
from portal_backend import PortalBackend, PortalError, GS_IFACE, REQUEST_IFACE

APP_ID = "com.example.AervynDev"
DEFAULT_SHORTCUT = "CTRL+SHIFT+Escape"


def log(status: str, **fields: object) -> None:
    print(json.dumps({"status": status, **fields}, sort_keys=True), flush=True)


class PortalPointerAdapter(PointerAdapter):
    def __init__(self, backend: PortalBackend, session_handle: str) -> None:
        self.backend = backend
        self.session_handle = session_handle
        self.moves: list[tuple[float, float]] = []

    def move_relative(self, dx: float, dy: float) -> None:
        # real pointer motion through RemoteDesktop portal only
        self.backend.notify_pointer_motion(self.session_handle, dx, dy)
        self.moves.append((dx, dy))


class Probe:
    def __init__(self) -> None:
        self.loop = GLib.MainLoop()
        self.backend = PortalBackend(APP_ID)
        self.gs_session: str | None = None
        self.rd_session: str | None = None
        self.controller = PointerController(
            PointerConfig(
                max_cumulative_px=DIAGNOSTIC_MAX_CUMULATIVE_PX,
                tracking_lost_missed_frames=tracking_lost_missed_frames_from_env(),
            ),
            schedule_watchdog=self._schedule_watchdog,
            cancel_watchdog=self._cancel_watchdog,
        )
        self.missed_hand_frames = 0
        self.recovery_confirm_frames = 0
        self.adapter: PortalPointerAdapter | None = None
        self.exit_code = 0
        self.activated = 0
        self.deactivated = 0
        self.pointer_test_started = False
        self.pointer_test_done = False
        self.calibration_samples: list[tuple[float, float]] = []
        self.calibrated = False
        self.latest_tip: tuple[float, float, float, int] | None = None  # x,y,conf,ts
        self.camera = None
        self.landmarker = None
        self.capture_source_id = None
        self.last_status = None
        self.dispatches = 0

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
                self.pointer_test_done = True
            return False

        return GLib.timeout_add(max(1, int(seconds * 1000)), wrapped)

    def _cancel_watchdog(self, source_id: int) -> None:
        context = GLib.MainContext.default()
        if context.find_source_by_id(source_id) is not None:
            GLib.source_remove(source_id)

    def quit(self, code: int = 0) -> None:
        self.exit_code = code
        if self.loop.is_running():
            self.loop.quit()

    def run(self) -> int:
        signal.signal(signal.SIGINT, lambda *_: self.quit(130))
        signal.signal(signal.SIGTERM, lambda *_: self.quit(143))
        GLib.timeout_add(int(os.environ.get("AERVYN_POINTER_PROBE_TIMEOUT_S", "120")) * 1000, self.on_timeout)
        try:
            self.start()
            self.loop.run()
        except Exception as exc:
            log("FAIL", step="exception", error=f"{type(exc).__name__}: {exc}", state=self.controller.state.value)
            self.exit_code = 1
        finally:
            self.cleanup()
        return self.exit_code

    def on_timeout(self) -> bool:
        log("BLOCKED", step="timeout", state=self.controller.state.value)
        self.exit_code = 2
        self.quit(2)
        return False

    def start(self) -> None:
        self.controller.set_state(ControlState.INITIALIZING, "startup")
        unique = self.backend.connect_private()
        log("PASS", step="private_connection", unique_name=unique)
        log("INFO", step="diagnostic_config", diagnostic_max_cumulative_px=self.controller.config.max_cumulative_px, max_step_px=self.controller.config.max_step_px, max_test_duration_s=self.controller.config.max_test_duration_s, dispatch_hz_limit=self.controller.config.dispatch_hz_limit)
        # Register first - mandatory.
        self.backend.register()
        log("PASS", step="registry_register", app_id=APP_ID, connection=unique)

        # GlobalShortcuts on same connection.
        self.gs_session = self.backend.create_global_shortcuts_session()
        log("PASS", step="global_shortcuts_create_session", session_handle=self.gs_session)

        # subscribe activated/deactivated before bind response handling continues
        self.backend.subscribe_signal(GS_IFACE, "Activated", "/org/freedesktop/portal/desktop", self.on_gs_activated)
        self.backend.subscribe_signal(GS_IFACE, "Deactivated", "/org/freedesktop/portal/desktop", self.on_gs_deactivated)

        bind = self.backend.bind_shortcut(
            self.gs_session,
            "aervyn_emergency_stop",
            "AERVYN emergency stop (sets PAUSED state only)",
            DEFAULT_SHORTCUT,
        )
        if bind.code != 0:
            log("BLOCKED" if bind.code in (1, 2) else "FAIL", step="bind_shortcuts_response", code=bind.code, results=bind.results)
            raise PortalError(f"BindShortcuts failed: code={bind.code}")
        log("PASS", step="bind_shortcuts_response", code=bind.code, shortcuts=bind.results.get("shortcuts"))

        # Preflight activation check: require user to press shortcut once? We'll wait for first activation.
        log("INFO", step="waiting_for_emergency_shortcut_preflight", note="Press Ctrl+Shift+Escape once to verify emergency stop before pointer permission request.")

    def on_gs_activated(self, connection, sender_name, object_path, interface_name, signal_name, parameters, user_data) -> None:
        session_handle, shortcut_id, timestamp, options = parameters.unpack()
        self.activated += 1
        was_active = self.controller.state == ControlState.ACTIVE
        self.controller.emergency_stop("emergency_shortcut")
        self._reset_tracking_counters()
        log("PASS", step="activated", shortcut_id=shortcut_id, timestamp=timestamp, state=self.controller.state.value, activated_count=self.activated, was_active_pointer_test=was_active)
        if was_active:
            log("PASS", step="pointer_movement_stopped_by_emergency", note="No further pointer dispatch will occur; PAUSED is latched")
        # After first verified activation (preflight), proceed to RemoteDesktop flow once.
        if self.activated == 1 and self.rd_session is None:
            GLib.idle_add(self.start_remote_desktop_flow)

    def on_gs_deactivated(self, connection, sender_name, object_path, interface_name, signal_name, parameters, user_data) -> None:
        session_handle, shortcut_id, timestamp, options = parameters.unpack()
        self.deactivated += 1
        # never resume
        log("PASS", step="deactivated", shortcut_id=shortcut_id, timestamp=timestamp, state=self.controller.state.value, deactivated_count=self.deactivated, note="Deactivated does not resume pointer movement")

    def start_remote_desktop_flow(self) -> bool:
        try:
            props = self.backend.get_remote_desktop_properties()
            log("INFO", step="remote_desktop_properties", version=props.version, available_device_types=props.available_device_types)
            if not (props.available_device_types & 2):
                log("FAIL", step="remote_desktop_pointer_capability", available_device_types=props.available_device_types)
                self.quit(1)
                return False
            if not self.controller._emergency_latched:
                self.controller.set_state(ControlState.PERMISSION_REQUIRED, "remote_desktop")
            else:
                log("INFO", step="permission_request_preserves_emergency_pause", state=self.controller.state.value, latched=True)
            self.rd_session = self.backend.create_remote_desktop_session()
            log("PASS", step="remote_desktop_create_session", session_handle=self.rd_session)
            sel = self.backend.select_pointer_devices(self.rd_session)
            if sel.code != 0:
                log("BLOCKED" if sel.code in (1, 2) else "FAIL", step="remote_desktop_select_devices", code=sel.code, results=sel.results)
                self.quit(1)
                return False
            log("PASS", step="remote_desktop_select_devices", code=sel.code, results=sel.results)
            log("INFO", step="waiting_for_remote_desktop_user_consent", note="Approve pointer-only access in the portal dialog")
            start = self.backend.start_remote_desktop(self.rd_session)
            if start.code != 0:
                log("BLOCKED" if start.code in (1, 2) else "FAIL", step="remote_desktop_start", code=start.code, results=start.results)
                self.quit(1)
                return False
            devices = int(start.results.get("devices", 0))
            pointer_allowed = bool(devices & 2)
            log("PASS" if pointer_allowed else "FAIL", step="remote_desktop_start", code=start.code, devices=devices, pointer_allowed=pointer_allowed, results=start.results)
            if not pointer_allowed:
                self.quit(1)
                return False
            # Create adapter but DO NOT move pointer yet.
            self.adapter = PortalPointerAdapter(self.backend, self.rd_session)
            self.controller.adapter = self.adapter
            # after preflight emergency stop, require manual clear/arm by explicit user action via stdin? we'll auto-arm after calibration but only if not latched.
            # Reset emergency latch only by explicit manual command; preflight consumed latch. For safety require user to type ARM.
            log("INFO", step="pointer_session_ready", note="Pointer permission granted. Emergency stop was verified and system is PAUSED/latched. Type 'arm' then Enter to arm after calibration; 'start' to begin 10s bounded movement test; 'quit' to exit.")
            self.start_camera()
            self.start_stdin_watch()
        except Exception as exc:
            log("FAIL", step="remote_desktop_flow", error=f"{type(exc).__name__}: {exc}")
            self.quit(1)
        return False

    def start_stdin_watch(self) -> None:
        # simple stdin line watcher
        def on_stdin(fd, condition):
            try:
                line = sys.stdin.readline()
            except Exception:
                return False
            if not line:
                return False
            cmd = line.strip().lower()
            if cmd == "arm":
                self._reset_tracking_counters()
                if self.controller._emergency_latched:
                    self.controller.clear_emergency()
                    log("INFO", step="manual_clear_emergency", state=self.controller.state.value)
                if self.controller.state == ControlState.PAUSED:
                    self.controller.set_state(ControlState.ARMED, "manual_arm_after_pause")
                elif self.controller.state in {ControlState.INITIALIZING, ControlState.PERMISSION_REQUIRED, ControlState.TRACKING_LOST}:
                    self.controller.arm()
                else:
                    self.controller.arm()
                log("INFO", step="arm_command", state=self.controller.state.value, calibrated=self.calibrated, reason=self.controller.stats.last_reason)
            elif cmd == "start":
                if self.controller.state == ControlState.ARMED and self.calibrated:
                    tip = self.latest_tip
                    now_us = int(self.controller.now() * 1_000_000)
                    sample_age_us = now_us - tip[3] if tip is not None else None
                    if tip is None or not self.controller.is_valid_fresh_landmark(x=tip[0], y=tip[1], confidence=tip[2], timestamp_us=tip[3], now_us=now_us):
                        self.controller.stats.last_reason = "no_fresh_landmark"
                        log("BLOCKED", step="start_pointer_test", state=self.controller.state.value, calibrated=self.calibrated, reason="no_fresh_landmark", sample_age_us=sample_age_us)
                    else:
                        x, y, conf, ts_us = tip
                        if not self.controller.rebase_calibration(x=x, y=y, confidence=conf, timestamp_us=ts_us, now_us=now_us):
                            log("BLOCKED", step="start_pointer_test", state=self.controller.state.value, calibrated=self.calibrated, reason=self.controller.stats.last_reason, raw_x=x, raw_y=y, sample_age_us=sample_age_us)
                        else:
                            tx, ty = self.controller._calibration
                            log("PASS", step="activation_rebase", raw_x=x, raw_y=y, calibration_x=tx, calibration_y=ty, confidence=conf, sample_age_us=sample_age_us)
                            self._reset_tracking_counters()
                            ok = self.controller.activate()
                            self.pointer_test_started = ok
                            log("PASS" if ok else "FAIL", step="start_pointer_test", state=self.controller.state.value, reason=self.controller.stats.last_reason)
                else:
                    log("BLOCKED", step="start_pointer_test", state=self.controller.state.value, calibrated=self.calibrated, reason="requires_armed_and_calibrated")
            elif cmd == "status":
                log("INFO", step="status", state=self.controller.state.value, calibrated=self.calibrated, activated=self.activated, deactivated=self.deactivated, dispatch_count=self.controller.stats.dispatch_count, rejected_count=self.controller.stats.rejected_count, rejected_by_reason=dict(self.controller.stats.rejected_by_reason), cumulative_dx=self.controller.stats.cumulative_dx, cumulative_dy=self.controller.stats.cumulative_dy, total_distance_px=self.controller.stats.total_distance_px, missed_hand_frames=self.missed_hand_frames, recovery_confirm_frames=self.recovery_confirm_frames, tracking_lost_missed_frames=self.controller.config.tracking_lost_missed_frames, reason=self.controller.stats.last_reason, last_requested_dx=self.controller.stats.last_requested_dx, last_requested_dy=self.controller.stats.last_requested_dy, last_rejection_reason=self.controller.stats.last_rejection_reason)
            elif cmd == "pause":
                self.controller.pause("manual_pause")
                log("INFO", step="pause_command", state=self.controller.state.value)
            elif cmd == "quit":
                log("INFO", step="quit_command")
                self.quit(0)
            else:
                log("INFO", step="unknown_command", command=cmd)
            return True
        try:
            GLib.io_add_watch(sys.stdin.fileno(), GLib.IO_IN, on_stdin)
        except Exception as exc:
            log("BLOCKED", step="stdin_watch", error=f"{type(exc).__name__}: {exc}")

    def start_camera(self) -> None:
        try:
            import cv2
            import mediapipe as mp
            from mediapipe.tasks.python import BaseOptions
            from mediapipe.tasks.python.vision import HandLandmarker, HandLandmarkerOptions, RunningMode
        except Exception as exc:
            log("FAIL", step="camera_import", error=f"{type(exc).__name__}: {exc}")
            self.quit(1)
            return
        model_path = os.environ.get("AERVYN_MODEL_PATH", str(Path(__file__).resolve().parent.parent / "models" / "hand_landmarker.task"))
        options = HandLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=model_path, delegate=BaseOptions.Delegate.CPU),
            running_mode=RunningMode.VIDEO,
            num_hands=1,
            min_hand_detection_confidence=0.5,
            min_hand_presence_confidence=0.5,
            min_tracking_confidence=0.5,
        )
        self.landmarker = HandLandmarker.create_from_options(options)
        self.camera = cv2.VideoCapture(0, cv2.CAP_V4L2)
        self.camera.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        self.camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        self.camera.set(cv2.CAP_PROP_FPS, 30)
        if not self.camera.isOpened():
            log("FAIL", step="camera_open")
            self.quit(1)
            return
        self._cv2 = cv2
        self._mp = mp
        self._last_ts_ms = 0
        self._frame_count = 0
        log("PASS", step="camera_open")
        self.capture_source_id = GLib.timeout_add(33, self.on_frame)

    def on_frame(self) -> bool:
        if self.camera is None or self.landmarker is None:
            return False
        if self.controller.state == ControlState.ERROR:
            return False
        ok, frame = self.camera.read()
        if not ok or frame is None:
            self.controller.mark_error("camera_read_failed")
            self._reset_tracking_counters()
            log("FAIL", step="camera_read", state=self.controller.state.value)
            return False
        self._frame_count += 1
        now_us = int(time.monotonic_ns() // 1000)
        ts_ms = now_us // 1000
        if ts_ms <= self._last_ts_ms:
            ts_ms = self._last_ts_ms + 1
        self._last_ts_ms = ts_ms
        rgb = self._cv2.cvtColor(frame, self._cv2.COLOR_BGR2RGB)
        mp_image = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=rgb)
        result = self.landmarker.detect_for_video(mp_image, ts_ms)
        parsed = parse_hand_result(result, now_us, int(frame.shape[1]), int(frame.shape[0]))
        hands = parsed["packet"]["hands"]
        if not hands:
            if self.controller.state in {ControlState.ACTIVE, ControlState.TRACKING_LOST}:
                self.missed_hand_frames += 1
                self.recovery_confirm_frames = 0
                if self.controller.state == ControlState.ACTIVE and self.missed_hand_frames >= self.controller.config.tracking_lost_missed_frames:
                    if self.controller.mark_tracking_lost("no_hand"):
                        log("INFO", step="tracking_lost", state=self.controller.state.value, missed_frames=self.missed_hand_frames)
            else:
                self.missed_hand_frames = 0
                self.recovery_confirm_frames = 0
            return True
        hand = hands[0]
        lm = hand["landmarks"][8]  # index fingertip
        x, y = float(lm["x"]), float(lm["y"])
        conf = float(hand["handedness_score"])
        if self.controller.is_valid_fresh_landmark(x=x, y=y, confidence=conf, timestamp_us=now_us, now_us=now_us):
            self.latest_tip = (x, y, conf, now_us)
        valid_candidate = self.controller.is_valid_active_landmark(x=x, y=y, confidence=conf, timestamp_us=now_us, frame_width=640, frame_height=480)
        if valid_candidate:
            self.missed_hand_frames = 0
        else:
            self.recovery_confirm_frames = 0
        if not self.calibrated and conf >= self.controller.config.min_confidence:
            self.calibration_samples.append((x, y))
            if len(self.calibration_samples) >= 15:
                sx = sum(p[0] for p in self.calibration_samples) / len(self.calibration_samples)
                sy = sum(p[1] for p in self.calibration_samples) / len(self.calibration_samples)
                if self.controller.calibrate(sx, sy, conf):
                    self.calibrated = True
                    if self.controller.state in {ControlState.INITIALIZING, ControlState.PERMISSION_REQUIRED}:
                        self.controller.set_state(ControlState.ARMED, "calibrated")
                    log("PASS", step="calibrated", x=sx, y=sy, state=self.controller.state.value)
                    log("INFO", step="ready_to_arm", note=f"Type 'arm' if needed then 'start' to begin bounded pointer test (10s, {int(self.controller.config.max_cumulative_px)}px limit)")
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
                            self.pointer_test_done = True
                        else:
                            self.recovery_confirm_frames = 0
            return True
        if self.controller.state == ControlState.ACTIVE:
            res = self.controller.update_landmark(x=x, y=y, confidence=conf, timestamp_us=now_us, frame_width=640, frame_height=480)
            if res.get("dispatched"):
                self.dispatches += 1
                if self.dispatches % 10 == 0:
                    log("INFO", step="pointer_dispatch", requested_dx=res["requested_dx"], requested_dy=res["requested_dy"], accepted_dx=res["accepted_dx"], accepted_dy=res["accepted_dy"], dx=res["dx"], dy=res["dy"], rejection_reason=res["rejection_reason"], cumulative_dx=self.controller.stats.cumulative_dx, cumulative_dy=self.controller.stats.cumulative_dy, total_distance_px=self.controller.stats.total_distance_px, dispatch_count=self.controller.stats.dispatch_count)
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
                        log("INFO", step="pointer_rejection", requested_dx=res["requested_dx"], requested_dy=res["requested_dy"], accepted_dx=0.0, accepted_dy=0.0, rejection_reason=reason, rejected_count=self.controller.stats.rejected_count, rejected_by_reason=dict(self.controller.stats.rejected_by_reason), cumulative_dx=self.controller.stats.cumulative_dx, cumulative_dy=self.controller.stats.cumulative_dy, total_distance_px=self.controller.stats.total_distance_px, dispatch_count=self.controller.stats.dispatch_count)
            if self.controller.state == ControlState.PAUSED and self.controller.stats.last_reason == "test_timeout":
                log("PASS", step="pointer_test_timeout", dispatch_count=self.controller.stats.dispatch_count, cumulative_dx=self.controller.stats.cumulative_dx, cumulative_dy=self.controller.stats.cumulative_dy, total_distance_px=self.controller.stats.total_distance_px)
                self.pointer_test_done = True
        return True

    def cleanup(self) -> None:
        self.controller.cancel_watchdog()
        try:
            if self.capture_source_id is not None:
                GLib.source_remove(self.capture_source_id)
        except Exception:
            pass
        try:
            if self.camera is not None:
                self.camera.release()
        except Exception:
            pass
        try:
            if self.landmarker is not None:
                self.landmarker.close()
        except Exception:
            pass
        # close sessions
        try:
            if self.rd_session:
                self.backend.close_session(self.rd_session)
                log("PASS", step="remote_desktop_session_close", session_handle=self.rd_session)
        except Exception as exc:
            log("PARTIAL", step="remote_desktop_session_close", error=f"{type(exc).__name__}: {exc}")
        try:
            if self.gs_session:
                self.backend.close_session(self.gs_session)
                log("PASS", step="global_shortcuts_session_close", session_handle=self.gs_session)
        except Exception as exc:
            log("PARTIAL", step="global_shortcuts_session_close", error=f"{type(exc).__name__}: {exc}")
        try:
            self.backend.close()
        except Exception as exc:
            log("PARTIAL", step="backend_close", error=f"{type(exc).__name__}: {exc}", state=self.controller.state.value, exit_code=self.exit_code)
        log("INFO", step="summary", state=self.controller.state.value, activated=self.activated, deactivated=self.deactivated, dispatch_count=self.controller.stats.dispatch_count, rejected_count=self.controller.stats.rejected_count, rejected_by_reason=dict(self.controller.stats.rejected_by_reason), cumulative_dx=self.controller.stats.cumulative_dx, cumulative_dy=self.controller.stats.cumulative_dy, total_distance_px=self.controller.stats.total_distance_px, missed_hand_frames=self.missed_hand_frames, recovery_confirm_frames=self.recovery_confirm_frames, tracking_lost_missed_frames=self.controller.config.tracking_lost_missed_frames, watchdog_cancel_failures=self.controller.stats.watchdog_cancel_failures, reason=self.controller.stats.last_reason, last_requested_dx=self.controller.stats.last_requested_dx, last_requested_dy=self.controller.stats.last_requested_dy, last_rejection_reason=self.controller.stats.last_rejection_reason, exit_code=self.exit_code)


if __name__ == "__main__":
    raise SystemExit(Probe().run())

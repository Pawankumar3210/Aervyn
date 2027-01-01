#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import select
import signal
import socket
import subprocess
import sys
import tempfile
import time
import weakref
from pathlib import Path
from typing import Any, Callable

from async_action_dispatcher import (
    AsyncActionDispatcher,
    DispatchKind,
    ReadinessState,
)
from dynamic_gesture_recognition import DynamicGestureRecognizer, DynamicSwipeConfig
from gesture_action_engine import (
    ActionEngineState,
    ContractValidationError,
    DEFAULT_PACKET_TIMESTAMP_NOW_US,
    GestureActionEngine,
    GestureTrigger,
    ProfileSet,
    ProfileValidationError,
    RecordingActionExecutor,
    SafetyGateConfig,
    load_profiles_file,
    starter_profiles,
)
from gesture_recognition import StaticGestureRecognizer
from mpris_media_executor import MprisExecutorConfig, MprisMediaExecutor
from protocol import WORKER_TYPES, MessageStream
from sandbox import FORWARDED_ENV, build_command

APP_ID = "com.example.AervynDev"
DEFAULT_SHORTCUT = "CTRL+SHIFT+Escape"
SHORTCUT_ID = "aervyn_emergency_stop"
GS_IFACE = "org.freedesktop.portal.GlobalShortcuts"
PORTAL_PATH = "/org/freedesktop/portal/desktop"
NOTE = "Camera-only dry-run gesture-to-action probe. Simulated desktop actions only."
TRACKING_LOST_GRACE_US = 250_000
TRACKING_LOST_GRACE_MAX_US = 5_000_000
TRACKING_RECOVERY_CONFIRM_FRAMES = 2
FATAL_STATUS_VALUES = frozenset({"CameraError", "ModelError", "Error"})
ROUTINE_GESTURE_STATES = frozenset({"Started", "Held", "Released", "Invalidated"})
PROMPT = "aervyn> "


def log(status: str, **fields: object) -> None:
    print(json.dumps({"status": status, **fields}, sort_keys=True), flush=True)


_DEFAULT_MSG_STATES: weakref.WeakKeyDictionary[Any, dict[str, Any]] = (
    weakref.WeakKeyDictionary()
)


def _init_msg_state(
    engine: GestureActionEngine, state: dict[str, Any] | None
) -> dict[str, Any]:
    if isinstance(state, dict):
        st: dict[str, Any] = state
    else:
        st = _DEFAULT_MSG_STATES.get(engine) or {}
        _DEFAULT_MSG_STATES[engine] = st
    st.setdefault("missed", 0)
    st.setdefault("tracked", 0)
    st.setdefault("static_used", False)
    st.setdefault("dyn_used", False)
    st.setdefault("signatures", {})
    st.setdefault("quitting", False)
    st.setdefault("grace_us", TRACKING_LOST_GRACE_US)
    st.setdefault("loss_started_us", None)
    st.setdefault("loss_started_packet_ts_us", None)
    st.setdefault("dropout_active", False)
    st.setdefault("dispatch_invalidated", False)
    st.setdefault("dispatcher", None)
    st.setdefault("last_packet_ts_us", None)
    st.setdefault("last_mono_us", None)
    return st


def _grace_us(st: dict[str, Any]) -> int:
    val = st.get("grace_us")
    if type(val) is not int or not (0 <= val <= TRACKING_LOST_GRACE_MAX_US):
        return TRACKING_LOST_GRACE_US
    return val


def _mono_now_us(
    engine: GestureActionEngine,
    st: dict[str, Any],
    now_us: Callable[[], int] | None,
) -> int | None:
    clock = now_us if callable(now_us) else getattr(engine, "_timestamp_now_us", None)
    if not callable(clock):
        clock = DEFAULT_PACKET_TIMESTAMP_NOW_US
    try:
        val = clock()
    except Exception:
        return None
    if type(val) is not int or val < 0:
        return None
    last = st.get("last_mono_us")
    if type(last) is int and val < last:
        return None
    st["last_mono_us"] = val
    return val


def _validated_packet_ts(
    message: dict[str, Any],
    now_mono: int | None,
    prev_pkt_ts: int | None,
    engine: GestureActionEngine,
) -> int | None:
    if now_mono is None:
        return None
    ts = message.get("timestamp_us")
    if type(ts) is not int or ts < 0 or ts > 2**63 - 1:
        return None
    if prev_pkt_ts is not None and ts < prev_pkt_ts:
        return None
    skew = getattr(getattr(engine, "_gate", None), "max_future_skew_us", 250_000)
    if type(skew) is not int or skew < 0:
        skew = 250_000
    if ts > now_mono + skew:
        return None
    return ts


def _reset_recognizer_state(
    static_rec: Any, dyn_rec: Any, st: dict[str, Any]
) -> None:
    static_rec.reset()
    dyn_rec.reset()
    st["static_used"] = False
    st["dyn_used"] = False
    st["signatures"] = {}


def _enter_tracking_lost(
    engine: GestureActionEngine,
    st: dict[str, Any],
    emit: Callable[..., None],
    reason: str,
) -> None:
    st["loss_started_us"] = None
    st["loss_started_packet_ts_us"] = None
    if engine.mark_tracking_lost():
        emit("WARN", step="tracking_lost", state=engine.state.value, reason=reason)


def _elapsed_grace_us(now_mono: int, pkt_ts: int, st: dict[str, Any]) -> int:
    proc = max(0, now_mono - int(st["loss_started_us"]))
    pkt = max(0, pkt_ts - int(st["loss_started_packet_ts_us"]))
    return max(proc, pkt)


def _log_decisions(decisions: Any, emit: Callable[..., None], st: dict[str, Any]) -> None:
    sigs = st.setdefault("signatures", {})
    for d in decisions:
        if d.outcome == "ignored":
            sig = (d.gesture, d.event_state, d.reason, d.binding_id)
            if sigs.get(d.gesture) != sig:
                sigs[d.gesture] = sig
                emit("INFO", step="action_decision", **d.to_dict())
        elif d.outcome in ("executed", "simulated", "queued", "cancelled"):
            emit("INFO", step="action_decision", **d.to_dict())
        else:
            emit("WARN", step="action_decision", **d.to_dict())


def _invalidate_pending_dispatch(st: dict[str, Any], reason: str) -> None:
    if st.get("dispatch_invalidated"):
        return
    st["dispatch_invalidated"] = True
    dispatcher = st.get("dispatcher")
    if dispatcher is None:
        return
    if reason == "tracking_dropout":
        fn = getattr(dispatcher, "invalidate_tracking_dropout", None)
    else:
        fn = getattr(dispatcher, "invalidate_engine_state", None)
    if callable(fn):
        fn(reason)


def _run_recognizers(
    message: dict[str, Any],
    static_rec: Any,
    dyn_rec: Any,
    engine: GestureActionEngine,
    emit: Callable[..., None],
    st: dict[str, Any],
) -> None:
    bindings = engine.active_profile.bindings
    need_static = any(b.enabled and b.category == "Static" for b in bindings)
    need_dynamic = any(b.enabled and b.category == "Dynamic" for b in bindings)

    if st.get("static_used") and not need_static:
        static_rec.reset()
        st["static_used"] = False
    if st.get("dyn_used") and not need_dynamic:
        dyn_rec.reset()
        st["dyn_used"] = False

    triggers: list[GestureTrigger] = []
    if need_static:
        res = static_rec.recognize(message)
        st["static_used"] = True
        for ev in getattr(res, "events", ()):
            try:
                triggers.append(GestureTrigger.from_static(ev))
            except ContractValidationError:
                emit("WARN", step="trigger_skipped", source="static")

    if need_dynamic:
        dyn_res = dyn_rec.recognize(message)
        st["dyn_used"] = True
        for ev in getattr(dyn_res, "events", ()):
            try:
                triggers.append(GestureTrigger.from_dynamic(ev))
            except ContractValidationError:
                emit("WARN", step="trigger_skipped", source="dynamic")

    decisions = engine.process_events(triggers)
    _log_decisions(decisions, emit, st)


def process_worker_message(
    message: dict[str, Any] | object,
    static_rec: Any,
    dyn_rec: Any,
    engine: GestureActionEngine,
    *,
    emit: Callable[..., None] | None = None,
    state: dict[str, Any] | None = None,
    now_us: Callable[[], int] | None = None,
) -> bool:
    if emit is None:
        emit = log
    if not isinstance(message, dict):
        return True
    st = _init_msg_state(engine, state)
    msg_type = message.get("type")

    if msg_type == "TrackingStatus":
        status = message.get("status")
        emit(
            "INFO",
            step="worker_tracking_status",
            worker_status=status,
            detail=message.get("detail", ""),
        )
        if status in FATAL_STATUS_VALUES:
            engine.mark_error()
            emit("FAIL", step="worker_fatal_status", worker_status=status)
            return False
        if status == "Shutdown":
            quitting = bool(st.get("quitting"))
            if not quitting:
                engine.emergency_stop("worker_shutdown")
                emit("FAIL", step="worker_shutdown_unexpected", state=engine.state.value)
            return False
        return True

    if msg_type != "LandmarkPacket":
        return True

    hands = message.get("hands")
    tracked_frame = message.get("state") == "Tracked" and isinstance(hands, list) and bool(hands)

    raw_prev_ts = st.get("last_packet_ts_us")
    prev_pkt_ts = raw_prev_ts if type(raw_prev_ts) is int else None
    now_mono = _mono_now_us(engine, st, now_us)
    pkt_ts = _validated_packet_ts(message, now_mono, prev_pkt_ts, engine)
    if pkt_ts is not None:
        st["last_packet_ts_us"] = pkt_ts

    if now_mono is None or pkt_ts is None:
        st["missed"] = int(st.get("missed", 0)) + 1
        st["tracked"] = 0
        st["dropout_active"] = True
        _reset_recognizer_state(static_rec, dyn_rec, st)
        _invalidate_pending_dispatch(st, "tracking_dropout")
        _enter_tracking_lost(engine, st, emit, "invalid_timing")
        return True

    grace_us = _grace_us(st)
    silence_limit_us = grace_us if grace_us > 0 else TRACKING_LOST_GRACE_US
    gap_loss = prev_pkt_ts is not None and (pkt_ts - prev_pkt_ts) > silence_limit_us

    if gap_loss:
        _reset_recognizer_state(static_rec, dyn_rec, st)
        _invalidate_pending_dispatch(st, "tracking_dropout")
        if engine.state is not ActionEngineState.TRACKING_LOST:
            _enter_tracking_lost(engine, st, emit, "packet_gap")
        if engine.state is ActionEngineState.TRACKING_LOST:
            if tracked_frame:
                st["missed"] = 0
                st["tracked"] = 1
                st["dropout_active"] = False
            else:
                st["missed"] = int(st.get("missed", 0)) + 1
                st["tracked"] = 0
                st["dropout_active"] = True
        else:
            st["missed"] = int(st.get("missed", 0)) + 1
            st["tracked"] = 0
            st["dropout_active"] = True
        return True

    if not tracked_frame:
        st["missed"] = int(st.get("missed", 0)) + 1
        st["tracked"] = 0
        if not st.get("dropout_active"):
            st["dropout_active"] = True
            _reset_recognizer_state(static_rec, dyn_rec, st)
            _invalidate_pending_dispatch(st, "tracking_dropout")
            if engine.state is not ActionEngineState.TRACKING_LOST:
                st["loss_started_us"] = now_mono
                st["loss_started_packet_ts_us"] = pkt_ts
        if (
            engine.state is not ActionEngineState.TRACKING_LOST
            and type(st.get("loss_started_us")) is int
            and type(st.get("loss_started_packet_ts_us")) is int
        ):
            elapsed = _elapsed_grace_us(now_mono, pkt_ts, st)
            if grace_us == 0 or elapsed > grace_us:
                _enter_tracking_lost(engine, st, emit, "grace_expired")
        return True

    if (
        engine.state is not ActionEngineState.TRACKING_LOST
        and type(st.get("loss_started_us")) is int
        and type(st.get("loss_started_packet_ts_us")) is int
    ):
        elapsed = _elapsed_grace_us(now_mono, pkt_ts, st)
        if grace_us > 0 and elapsed <= grace_us:
            st["missed"] = 0
            st["tracked"] = 1
            st["dropout_active"] = False
            st["dispatch_invalidated"] = False
            st["loss_started_us"] = None
            st["loss_started_packet_ts_us"] = None
            st["signatures"] = {}
            emit("INFO", step="tracking_recovered", state=engine.state.value, within_grace=True)
            _run_recognizers(message, static_rec, dyn_rec, engine, emit, st)
            return True
        _enter_tracking_lost(engine, st, emit, "grace_expired")

    st["dropout_active"] = False
    st["loss_started_us"] = None
    st["loss_started_packet_ts_us"] = None
    st["missed"] = 0
    st["tracked"] = int(st.get("tracked", 0)) + 1
    if engine.state is ActionEngineState.TRACKING_LOST:
        if st["tracked"] >= TRACKING_RECOVERY_CONFIRM_FRAMES:
            _reset_recognizer_state(static_rec, dyn_rec, st)
            engine.notify_tracking_recovered()
            st["dispatch_invalidated"] = False
            emit("INFO", step="tracking_recovered", state=engine.state.value)
        return True

    _run_recognizers(message, static_rec, dyn_rec, engine, emit, st)
    return True


class ActionProbe:
    def __init__(
        self,
        profile_set: ProfileSet | None = None,
        *,
        initial_profile: str | None = None,
        global_hotkey: bool = False,
        allow_missing_hotkey: bool = False,
        portal_factory: Callable[[], Any] | None = None,
        main_context: Any = None,
        now: Callable[[], float] | None = None,
        timestamp_now_us: Callable[[], int] | None = None,
        gate_config: SafetyGateConfig | None = None,
        static_rec: Any = None,
        dyn_rec: Any = None,
        verbose: bool = False,
        tracking_lost_grace_us: int = TRACKING_LOST_GRACE_US,
        dispatcher: Any = None,
        executor_mode: str = "recording",
        real_mpris: bool = False,
    ) -> None:
        if (
            type(tracking_lost_grace_us) is not int
            or not (0 <= tracking_lost_grace_us <= TRACKING_LOST_GRACE_MAX_US)
        ):
            raise ValueError("tracking_lost_grace_us out of range")
        if executor_mode not in ("recording", "mpris"):
            raise ValueError("executor_mode must be recording or mpris")
        if real_mpris and dispatcher is None:
            raise ValueError("real_mpris requires a dispatcher")
        ps = profile_set if profile_set is not None else starter_profiles()
        executor = dispatcher if dispatcher is not None else RecordingActionExecutor()
        self.dispatcher = dispatcher
        self.executor_mode = executor_mode
        self.real_mpris = bool(real_mpris)
        self.engine = GestureActionEngine(
            ps,
            executor=executor,
            gate_config=gate_config,
            now=now,
            timestamp_now_us=timestamp_now_us,
            on_dispatch_invalidation=(
                dispatcher.invalidate_engine_state if dispatcher is not None else None
            ),
        )
        if initial_profile is not None and not self.engine.select_profile(initial_profile):
            raise ProfileValidationError(f"unknown initial profile: {initial_profile}")
        self.static_rec = static_rec if static_rec is not None else StaticGestureRecognizer()
        self.dyn_rec = dyn_rec if dyn_rec is not None else DynamicGestureRecognizer(
            DynamicSwipeConfig()
        )
        self.use_global_hotkey = bool(global_hotkey)
        self.allow_missing_hotkey = bool(allow_missing_hotkey)
        self.portal_factory = portal_factory
        self.main_context = main_context
        self.backend: Any = None
        self.gs_session: str | None = None
        self.hotkey_active = False
        self.worker: subprocess.Popen[str] | None = None
        self.listener: socket.socket | None = None
        self.sock: socket.socket | None = None
        self.stream: MessageStream | None = None
        self.ipc_dir: Path | None = None
        self.exit_code = 0
        self.running = False
        self._quitting = False
        self._msg_state: dict[str, Any] = {
            "quitting": False,
            "grace_us": tracking_lost_grace_us,
            "dispatcher": dispatcher,
            "dispatch_invalidated": False,
        }
        self._old_sig_handlers: dict[int, Any] = {}
        self.verbose = bool(verbose)
        self._interactive = False
        self._prompt_visible = False

    def _reset_tracking_counters(self) -> None:
        self._msg_state["missed"] = 0
        self._msg_state["tracked"] = 0
        self._msg_state["signatures"] = {}
        self._msg_state["loss_started_us"] = None
        self._msg_state["loss_started_packet_ts_us"] = None
        self._msg_state["dropout_active"] = False
        self._msg_state["dispatch_invalidated"] = False

    def _reset_recognizers(self) -> None:
        self.static_rec.reset()
        self.dyn_rec.reset()
        self._msg_state["static_used"] = False
        self._msg_state["dyn_used"] = False
        self._reset_tracking_counters()

    def start_worker(self, env_overrides: dict[str, str] | None = None) -> None:
        self.ipc_dir = Path(tempfile.mkdtemp(prefix="aervyn-action-ipc-"))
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
        self._log("PASS", step="action_worker_started", pid=self.worker.pid)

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

    def _real_execution_blocked(self) -> bool:
        if not self.real_mpris or self.dispatcher is None:
            return False
        if self.engine.executor_backend_invalidated:
            return True
        return self.dispatcher.readiness is not ReadinessState.READY

    def _drain_completions(self) -> None:
        dispatcher = self.dispatcher
        if dispatcher is None:
            return
        for completion in dispatcher.drain_completions():
            decisions: list[Any] = []
            result = completion.result_or_exc
            if completion.kind is DispatchKind.REFRESH:
                fatal = isinstance(result, BaseException) or completion.backend_invalidated
                if fatal:
                    reason = type(result).__name__ if isinstance(result, BaseException) else (
                        completion.detail or "backend_invalidated"
                    )
                    self.engine.mark_executor_unavailable(reason, decisions=decisions)
                else:
                    self.engine.set_executor(dispatcher)
                _log_decisions(decisions, self._emit, self._msg_state)
                self._log(
                    "WARN" if fatal else "INFO",
                    step="mpris_refresh_result",
                    ok=not fatal,
                    detail=completion.detail,
                )
            else:
                accepted = self.engine.complete_async_action(
                    completion.job_id,
                    completion.intent,
                    result,
                    completion.epoch,
                    backend_invalidated=completion.backend_invalidated,
                    decisions=decisions,
                )
                if accepted:
                    _log_decisions(decisions, self._emit, self._msg_state)
            dispatcher.release_credit(completion.job_id)
        fatal_latch = dispatcher.take_fatal_latch()
        if fatal_latch is not None:
            decisions = []
            self.engine.mark_executor_unavailable(fatal_latch[2], decisions=decisions)
            _log_decisions(decisions, self._emit, self._msg_state)
            self._log(
                "FAIL",
                step="dispatcher_fatal",
                reason=fatal_latch[1],
                detail=fatal_latch[2],
                state=self.engine.state.value,
            )

    def cleanup(self) -> None:
        self._drain_completions()
        if self.dispatcher is not None:
            self.dispatcher.stop()
        self.shutdown_worker()
        if self.backend is not None:
            try:
                self.backend.close()
            except Exception:
                pass
            self.backend = None
        self.hotkey_active = False
        if self.ipc_dir is not None:
            try:
                sock_path = self.ipc_dir / "aervyn.sock"
                if sock_path.exists():
                    sock_path.unlink()
                self.ipc_dir.rmdir()
            except Exception:
                pass
            self.ipc_dir = None
        self.engine.close()

    def status_snapshot(self) -> dict[str, Any]:
        ex = self.engine.executor
        intents = ex.total_count if isinstance(ex, RecordingActionExecutor) else 0
        dispatcher = self.dispatcher
        status: dict[str, Any] = {
            "state": self.engine.state.value,
            "emergency_latched": self.engine.emergency_latched,
            "active_profile": self.engine.active_profile.name,
            "profiles": list(self.engine.profile_names),
            "bindings": len(self.engine.active_profile.bindings),
            "simulated_only": not self.real_mpris,
            "simulated_intents": intents,
            "hotkey_active": self.hotkey_active,
            "executor_mode": self.executor_mode,
        }
        if dispatcher is not None:
            status["readiness"] = dispatcher.readiness.value
            status["queue_depth"] = dispatcher.outstanding
            status["in_flight"] = dispatcher.in_flight
            status["backend_invalidated"] = dispatcher.backend_invalidated
            status["dropped_count"] = dispatcher.dropped_count
            status["pending_actions"] = self.engine.pending_dispatch_count
        return status

    @staticmethod
    def _isatty(stream: Any) -> bool:
        try:
            fn = getattr(stream, "isatty", None)
            return bool(fn()) if callable(fn) else False
        except Exception:
            return False

    def _detect_interactive(self) -> bool:
        return self._isatty(sys.stdin) and self._isatty(sys.stdout)

    def _should_suppress(self, status: str, fields: dict[str, Any]) -> bool:
        if self.verbose or status != "INFO":
            return False
        step = fields.get("step")
        if step == "worker_tracking_status":
            return True
        if fields.get("event_state") in ROUTINE_GESTURE_STATES:
            return True
        return bool(
            step in ("gesture_event", "gesture_state")
            and fields.get("state") in ROUTINE_GESTURE_STATES
        )

    def _emit(self, status: str, **fields: object) -> None:
        if not self._should_suppress(status, dict(fields)):
            self._log(status, **fields)

    def _log(self, status: str, **fields: object) -> None:
        if not self._interactive:
            log(status, **fields)
            return
        line = json.dumps({"status": status, **fields}, sort_keys=True)
        if self._prompt_visible:
            sys.stdout.write(f"\r\x1b[2K{line}\n{PROMPT}")
        else:
            sys.stdout.write(f"{line}\n")
        sys.stdout.flush()

    def _show_prompt(self) -> None:
        if self._interactive and not self._prompt_visible:
            sys.stdout.write(PROMPT)
            sys.stdout.flush()
            self._prompt_visible = True

    def handle_command(self, line: str) -> bool:
        if not isinstance(line, str):
            return True
        stripped = line.strip()
        if not stripped:
            return True
        parts = stripped.split(None, 1)
        cmd = parts[0].lower()
        arg = parts[1].strip() if len(parts) > 1 else ""

        if cmd in {"quit", "exit", "q"}:
            self._quitting = True
            self._msg_state["quitting"] = True
            self.running = False
            self._log("INFO", step="quit_command")
            return False
        if cmd == "status":
            self._log("INFO", step="status", **self.status_snapshot())
            return True
        if cmd == "mpris_refresh":
            if self.dispatcher is None:
                self._log("WARN", step="mpris_refresh", ok=False, reason="executor_not_mpris")
                return True
            res = self.dispatcher.submit_refresh()
            self._log(
                "INFO" if res.ok else "WARN",
                step="mpris_refresh",
                ok=res.ok,
                reason=res.detail,
            )
            return True
        if cmd in {"arm", "start", "activate"} and self._real_execution_blocked():
            self._log(
                "WARN",
                step=cmd,
                ok=False,
                reason="executor_not_ready",
                state=self.engine.state.value,
            )
            return True
        if cmd == "arm":
            ok = self.engine.arm()
            if ok:
                self._reset_recognizers()
            reason = "armed" if ok else (
                "emergency_latched" if self.engine.emergency_latched else "arm_refused"
            )
            self._log(
                "PASS" if ok else "WARN",
                step="arm",
                ok=ok,
                reason=reason,
                state=self.engine.state.value,
                emergency_latched=self.engine.emergency_latched,
            )
            return True
        if cmd in {"start", "activate"}:
            if self.engine.state is ActionEngineState.ARMED:
                tracked = int(self._msg_state.get("tracked", 0))
                missed = int(self._msg_state.get("missed", 0))
                if tracked <= 0 or missed != 0:
                    self._log(
                        "WARN",
                        step="start",
                        ok=False,
                        reason="not_tracking",
                        state=self.engine.state.value,
                    )
                    return True
            ok = self.engine.activate()
            self._log(
                "PASS" if ok else "WARN", step="start", ok=ok, state=self.engine.state.value
            )
            return True
        if cmd == "pause":
            ok = self.engine.pause()
            self._log("INFO", step="pause", ok=ok, state=self.engine.state.value)
            return True
        if cmd in {"emergency", "stop_emergency"}:
            self.engine.emergency_stop("stdin_emergency")
            self._reset_tracking_counters()
            self._log(
                "PASS",
                step="emergency_stop",
                state=self.engine.state.value,
                emergency_latched=self.engine.emergency_latched,
            )
            return True
        if cmd == "clear_emergency":
            ok = self.engine.clear_emergency()
            self._log(
                "INFO",
                step="clear_emergency",
                ok=ok,
                state=self.engine.state.value,
                emergency_latched=self.engine.emergency_latched,
            )
            return True
        if cmd == "profile":
            ok = self.engine.select_profile(arg) if arg else False
            if ok:
                self._reset_recognizers()
            self._log(
                "PASS" if ok else "WARN",
                step="select_profile",
                ok=ok,
                requested=arg,
                active_profile=self.engine.active_profile.name,
                state=self.engine.state.value,
            )
            return True
        if cmd == "load_profiles":
            if not arg:
                self._log("WARN", step="load_profiles", ok=False, reason="missing_path")
                return True
            try:
                ps = load_profiles_file(arg)
            except ProfileValidationError as exc:
                self._log(
                    "WARN",
                    step="load_profiles",
                    ok=False,
                    reason=exc.reason,
                    detail=str(exc),
                    active_profile=self.engine.active_profile.name,
                )
                return True
            summary = {p.name: len(p.bindings) for p in ps.profiles}
            self._log("INFO", step="load_profiles_dry_run", ok=True, summary=summary)
            try:
                self.engine.apply_profiles(ps)
            except ProfileValidationError as exc:
                self._log("WARN", step="load_profiles", ok=False, reason=exc.reason)
                return True
            self._reset_recognizers()
            self._log(
                "PASS",
                step="load_profiles",
                ok=True,
                active_profile=self.engine.active_profile.name,
                state=self.engine.state.value,
            )
            return True
        self._log("WARN", step="unknown_command", command=cmd)
        return True

    def handle_message(self, message: dict[str, Any] | None) -> bool:
        if message is None:
            if not self._quitting:
                self._log("FAIL", step="worker_eof")
                self.engine.emergency_stop("worker_eof")
            self.exit_code = 1
            self.running = False
            self._quitting = True
            self._msg_state["quitting"] = True
            return False
        ok = process_worker_message(
            message,
            self.static_rec,
            self.dyn_rec,
            self.engine,
            emit=self._emit,
            state=self._msg_state,
        )
        if not ok:
            if self.exit_code == 0:
                self.exit_code = 1
            self.running = False
            return False
        return True

    def on_hotkey_activated(self, *args: Any) -> None:
        shortcut_id = SHORTCUT_ID
        if len(args) == 1 and isinstance(args[0], str):
            shortcut_id = args[0]
        elif len(args) >= 6 and hasattr(args[5], "unpack"):
            try:
                unpacked = args[5].unpack()
                if isinstance(unpacked, (tuple, list)) and len(unpacked) >= 2:
                    shortcut_id = str(unpacked[1])
            except Exception:
                pass
        self.engine.emergency_stop("emergency_shortcut")
        self._reset_tracking_counters()
        self._log(
            "PASS",
            step="emergency_shortcut",
            shortcut_id=shortcut_id,
            state=self.engine.state.value,
            emergency_latched=self.engine.emergency_latched,
        )

    def on_hotkey_deactivated(self, *args: Any) -> None:
        self._log(
            "INFO",
            step="hotkey_deactivated",
            state=self.engine.state.value,
            emergency_latched=self.engine.emergency_latched,
            note="Deactivated never resumes",
        )

    def _setup_global_shortcut(self) -> None:
        if self.main_context is None:
            from gi.repository import GLib

            self.main_context = GLib.MainContext.get_thread_default()
            if self.main_context is None:
                self.main_context = GLib.MainContext.default()
        if self.portal_factory is not None:
            portal = self.portal_factory()
        else:
            from portal_backend import PortalBackend

            portal = PortalBackend(APP_ID)
        try:
            portal.connect_private()
            portal.register()
            session = portal.create_global_shortcuts_session()
            portal.subscribe_signal(
                GS_IFACE, "Activated", PORTAL_PATH, self.on_hotkey_activated
            )
            portal.subscribe_signal(
                GS_IFACE, "Deactivated", PORTAL_PATH, self.on_hotkey_deactivated
            )
            bind = portal.bind_shortcut(
                session,
                SHORTCUT_ID,
                "AERVYN emergency stop (simulated actions only)",
                DEFAULT_SHORTCUT,
            )
            if bind.code != 0:
                raise RuntimeError(f"BindShortcuts failed: code={bind.code}")
        except Exception:
            try:
                portal.close()
            except Exception:
                pass
            raise
        self.backend = portal
        self.gs_session = session
        self.hotkey_active = True
        self._log("PASS", step="global_shortcuts_ready", shortcut=DEFAULT_SHORTCUT, app_id=APP_ID)

    def _pump_main_context(self) -> None:
        if self.main_context is None:
            return
        for _ in range(32):
            try:
                more = self.main_context.iteration(False)
            except Exception as exc:
                self._log("WARN", step="main_context_error", error=type(exc).__name__)
                break
            if not more:
                break

    def _drain_worker_messages(self) -> None:
        while self.running and self.stream is not None:
            try:
                message = self.stream.recv()
            except BlockingIOError:
                break
            except Exception as exc:
                self._log("FAIL", step="worker_ipc", error=f"{type(exc).__name__}: {exc}")
                self.engine.emergency_stop("worker_ipc_error")
                self.exit_code = 1
                self.running = False
                break
            if not self.handle_message(message):
                break

    def run(self) -> int:
        self.running = True
        self.exit_code = 0
        self._quitting = False
        self._msg_state["quitting"] = False
        self._interactive = self._detect_interactive()
        self._prompt_visible = False

        def _on_signal(_sig: int, _frame: object) -> None:
            self._quitting = True
            self._msg_state["quitting"] = True
            self.engine.emergency_stop("signal")
            self.running = False

        for sig in (signal.SIGINT, signal.SIGTERM):
            try:
                self._old_sig_handlers[sig] = signal.signal(sig, _on_signal)
            except (ValueError, OSError):
                pass
        try:
            self._log(
                "INFO",
                step="start",
                note=NOTE,
                hotkey_enabled=self.use_global_hotkey,
                simulated_only=not self.real_mpris,
            )
            if self.use_global_hotkey:
                try:
                    self._setup_global_shortcut()
                except Exception as exc:
                    self._log(
                        "WARN" if self.allow_missing_hotkey else "FAIL",
                        step="hotkey_setup_failed",
                        error=f"{type(exc).__name__}: {exc}",
                        continuing=self.allow_missing_hotkey,
                    )
                    if not self.allow_missing_hotkey:
                        self.exit_code = 2
                        return self.exit_code
            if self.dispatcher is not None:
                self.dispatcher.start()
            self.start_worker()
            self._log(
                "INFO",
                step="ready",
                note="Engine starts INITIALIZING. Use arm, start, pause, status, quit.",
            )
            self._show_prompt()
            while self.running:
                timeout = 0.05 if self.hotkey_active or self.dispatcher is not None else 0.2
                watch: list[Any] = []
                if self.sock is not None:
                    watch.append(self.sock)
                watch.append(sys.stdin)
                wakeup_fd = self.dispatcher.wakeup_fd if self.dispatcher is not None else None
                if wakeup_fd is not None:
                    watch.append(wakeup_fd)
                readable, _, _ = select.select(watch, [], [], timeout)
                if self.main_context is not None and self.backend is not None:
                    self._pump_main_context()
                if not self.running:
                    break
                self._drain_worker_messages()
                self._drain_completions()
                if wakeup_fd in readable and self.dispatcher is not None:
                    self.dispatcher.consume_wakeup()
                for source in readable:
                    if not self.running:
                        break
                    if source is sys.stdin:
                        self._prompt_visible = False
                        line = sys.stdin.readline()
                        if not line:
                            self._log("INFO", step="stdin_eof")
                            self._quitting = True
                            self._msg_state["quitting"] = True
                            self.running = False
                            break
                        self.handle_command(line)
                        if self.running:
                            self._show_prompt()
                self._drain_completions()
                if self.running and self.worker is not None and not self._quitting:
                    code = self.worker.poll()
                    if code is not None:
                        self._log("FAIL", step="worker_exited", returncode=code)
                        self.engine.emergency_stop("worker_exited")
                        self.exit_code = 1
                        self.running = False
        except Exception as exc:
            self._log("FAIL", step="exception", error=f"{type(exc).__name__}: {exc}")
            if self.exit_code == 0:
                self.exit_code = 1
            self.engine.emergency_stop("unhandled_exception")
        finally:
            self._quitting = True
            self._msg_state["quitting"] = True
            if self._prompt_visible:
                sys.stdout.write("\r\x1b[2K")
                sys.stdout.flush()
            self._prompt_visible = False
            self._interactive = False
            self._log("INFO", step="shutdown")
            self.cleanup()
            for sig, handler in self._old_sig_handlers.items():
                try:
                    signal.signal(sig, handler)
                except (ValueError, OSError):
                    pass
            self._old_sig_handlers.clear()
            self._log("INFO", step="summary", exit_code=self.exit_code)
        return self.exit_code


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="AERVYN Phase 2C simulated action probe")
    parser.add_argument("--profiles", default=None, help="Path to JSON or TOML profiles")
    parser.add_argument("--profile", default="default", help="Initial profile name")
    parser.add_argument("--global-hotkey", action="store_true", default=False)
    parser.add_argument("--allow-missing-hotkey", action="store_true", default=False)
    parser.add_argument("--verbose", action="store_true", default=False)
    parser.add_argument("--executor", choices=("recording", "mpris"), default="recording")
    parser.add_argument("--real-mpris", action="store_true", default=False)
    parser.add_argument("--mpris-player-bus", default="")
    parser.add_argument("--mpris-player-identity", default="")
    parser.add_argument("--mpris-volume-step", type=float, default=0.05)
    parser.add_argument("--mpris-dispatch-queue-size", type=int, default=8)
    parser.add_argument("--mpris-dispatch-max-wait-s", type=float, default=0.5)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.real_mpris and args.executor != "mpris":
        log("FAIL", step="invalid_options", detail="--real-mpris requires --executor mpris")
        return 2
    try:
        ps = load_profiles_file(args.profiles) if args.profiles else starter_profiles()
    except ProfileValidationError as exc:
        log("FAIL", step="profiles_load_failed", reason=exc.reason, error=str(exc))
        return 2
    names = [p.name for p in ps.profiles]
    if args.profile not in names:
        log("FAIL", step="unknown_initial_profile", profile=args.profile, available=names)
        return 2
    dispatcher: AsyncActionDispatcher | None = None
    if args.executor == "mpris":
        try:
            cfg = MprisExecutorConfig(
                enabled=bool(args.real_mpris),
                simulate=not bool(args.real_mpris),
                preferred_bus_name=args.mpris_player_bus,
                preferred_identity=args.mpris_player_identity,
                volume_step=args.mpris_volume_step,
            )
        except ValueError as exc:
            log("FAIL", step="mpris_config_failed", detail=str(exc))
            return 2

        def executor_factory() -> MprisMediaExecutor:
            return MprisMediaExecutor(cfg)

        try:
            dispatcher = AsyncActionDispatcher(
                executor_factory,
                max_outstanding=args.mpris_dispatch_queue_size,
                max_wait_s=args.mpris_dispatch_max_wait_s,
            )
        except ValueError as exc:
            log("FAIL", step="dispatcher_config_failed", detail=str(exc))
            return 2
    probe = ActionProbe(
        profile_set=ps,
        initial_profile=args.profile,
        global_hotkey=args.global_hotkey,
        allow_missing_hotkey=args.allow_missing_hotkey,
        verbose=args.verbose,
        dispatcher=dispatcher,
        executor_mode=args.executor,
        real_mpris=bool(args.real_mpris),
    )
    return probe.run()


if __name__ == "__main__":
    raise SystemExit(main())

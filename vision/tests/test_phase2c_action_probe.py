from __future__ import annotations

import ast
import copy
import io
import json
import os
import select
import signal
import socket
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from contextlib import ExitStack, redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

import phase2c_action_probe as probe_mod
from async_action_dispatcher import (
    AsyncActionDispatcher,
    DispatchCompletion,
    DispatchKind,
    ReadinessState,
)
from gesture_action_engine import (
    MAX_PROFILE_BYTES,
    ActionEngineState,
    ActionResult,
    ActionProfile,
    ActionSpec,
    GestureBinding,
    ProfileSet,
    ProfileValidationError,
    RecordingActionExecutor,
    SafetyGateConfig,
    starter_profiles,
)
from phase2c_action_probe import (
    APP_ID,
    DEFAULT_SHORTCUT,
    GS_IFACE,
    PORTAL_PATH,
    SHORTCUT_ID,
    ActionProbe,
    main,
    parse_args,
    process_worker_message,
)
from protocol import (
    WORKER_TYPES,
    MessageStream,
    ProtocolError,
    encode_message,
)
from tests.test_gesture_recognition import make_hand as base_make_hand

FW = 640
FH = 480


class FakeClock:
    def __init__(self, start_us: int = 10_000_000_000) -> None:
        self.u = start_us

    def now(self) -> float:
        return self.u / 1_000_000

    def us(self) -> int:
        return self.u

    def advance_us(self, delta_us: int) -> None:
        self.u += delta_us


def make_hand(pose: str = "OpenPalm", handedness: str = "Right", hand_id: int = 0) -> dict:
    return base_make_hand(pose, handedness=handedness, hand_id=hand_id, confidence=0.95)


def shifted(template: dict, dx: float, dy: float) -> dict:
    hand = copy.deepcopy(template)
    for point in hand["landmarks"]:
        point["x"] += dx
        point["y"] += dy
    return hand


def packet(ts: int, hands: list[dict], state: str = "Tracked") -> dict:
    return {
        "type": "LandmarkPacket",
        "seq": max(1, ts // 1000),
        "timestamp_us": ts,
        "frame_width": FW,
        "frame_height": FH,
        "state": state,
        "hands": hands,
    }


def untracked_packet(ts: int) -> dict:
    return packet(ts, [], state="TrackingLost")


def status_msg(status: str, detail: str = "") -> dict:
    return {
        "type": "TrackingStatus",
        "seq": 1,
        "timestamp_us": 1,
        "status": status,
        "detail": detail,
    }


def binding(
    binding_id: str,
    gesture: str,
    action: ActionSpec | None = None,
    **kwargs,
) -> GestureBinding:
    return GestureBinding(
        binding_id=binding_id,
        gesture=gesture,
        action=action if action is not None else ActionSpec.click("left"),
        **kwargs,
    )


def profile_set_for(
    bindings: tuple[GestureBinding, ...],
    extra: tuple[ActionProfile, ...] = (),
    active: str = "default",
) -> ProfileSet:
    base = ActionProfile(name="default", bindings=bindings)
    return ProfileSet(active_profile=active, profiles=(base,) + extra)


def activated_probe(
    bindings: tuple[GestureBinding, ...],
    *,
    extra: tuple[ActionProfile, ...] = (),
    gate: SafetyGateConfig | None = None,
    static_rec=None,
    dyn_rec=None,
) -> tuple[ActionProbe, FakeClock, RecordingActionExecutor]:
    clock = FakeClock()
    cfg = gate if gate is not None else SafetyGateConfig(
        resume_guard_us=0,
        global_min_interval_us=0,
    )
    probe = ActionProbe(
        profile_set=profile_set_for(bindings, extra),
        gate_config=cfg,
        now=clock.now,
        timestamp_now_us=clock.us,
        static_rec=static_rec,
        dyn_rec=dyn_rec,
    )
    probe.engine.arm()
    probe.engine.activate()
    ex = probe.engine.executor
    assert isinstance(ex, RecordingActionExecutor)
    assert probe.engine.state is ActionEngineState.ACTIVE
    return probe, clock, ex


class FakeRec:
    def __init__(self) -> None:
        self.calls: list[dict] = []
        self.reset_calls = 0

    def recognize(self, pkt: dict) -> SimpleNamespace:
        self.calls.append(pkt)
        return SimpleNamespace(events=())

    def reset(self) -> None:
        self.reset_calls += 1


class FakeStdin(io.StringIO):
    def __init__(self, lines: list[str]) -> None:
        super().__init__()
        self.lines = list(lines)
        self.read_calls = 0

    def readline(self, _limit: int = -1) -> str:
        self.read_calls += 1
        if self.lines:
            return self.lines.pop(0)
        return ""

    def isatty(self) -> bool:
        return False


class FakeSocket:
    def __init__(self) -> None:
        self.bind_calls: list[str] = []
        self.listen_calls: list[int] = []
        self.closed = 0
        self.timeout: float | None = None
        self.sent = bytearray()
        self.conn: FakeSocket | None = None

    def bind(self, addr: str) -> None:
        self.bind_calls.append(addr)

    def listen(self, backlog: int) -> None:
        self.listen_calls.append(backlog)

    def accept(self):
        if self.conn is None:
            self.conn = FakeSocket()
        return self.conn, None

    def settimeout(self, value: float | None) -> None:
        self.timeout = value

    def close(self) -> None:
        self.closed += 1

    def sendall(self, data: bytes) -> None:
        self.sent.extend(data)


class FakeProc:
    def __init__(self) -> None:
        self.pid = 4242
        self.returncode: int | None = None
        self.terminated = 0
        self.killed = 0
        self.waits: list[float | None] = []
        self.poll_value: int | None = None
        self.fail_terminate = False

    def poll(self) -> int | None:
        return self.poll_value

    def terminate(self) -> None:
        self.terminated += 1
        if self.fail_terminate:
            raise RuntimeError("terminate failed")
        self.poll_value = 0
        self.returncode = 0

    def wait(self, timeout: float | None = None) -> int:
        self.waits.append(timeout)
        if self.fail_terminate:
            raise subprocess.TimeoutExpired(["fake"], timeout or 1)
        if self.returncode is None:
            self.returncode = 0
        return self.returncode

    def kill(self) -> None:
        self.killed += 1
        self.returncode = -9
        self.poll_value = -9


class FakeStream:
    instances: list["FakeStream"] = []
    recv_script: list = []

    def __init__(self, sock, allowed_types, role: str) -> None:
        self.sock = sock
        self.allowed_types = allowed_types
        self.role = role
        self.sent: list[dict] = []
        FakeStream.instances.append(self)

    def send(self, msg: dict) -> None:
        self.sent.append(msg)

    def recv(self):
        if FakeStream.recv_script:
            item = FakeStream.recv_script.pop(0)
            if isinstance(item, BaseException):
                raise item
            return item
        raise BlockingIOError()


class FakeVariant:
    def __init__(self, values) -> None:
        self._values = values

    def unpack(self):
        return self._values


class FakePortal:
    def __init__(self, bind_code: int = 0, bind_error: Exception | None = None) -> None:
        self.bind_code = bind_code
        self.bind_error = bind_error
        self.calls: list[str] = []
        self.subs: dict[str, object] = {}
        self.bind_args: tuple | None = None
        self.closed = False

    def connect_private(self) -> str:
        self.calls.append("connect_private")
        return ":1.77"

    def register(self) -> None:
        self.calls.append("register")

    def create_global_shortcuts_session(self) -> str:
        self.calls.append("create_global_shortcuts_session")
        return "/org/freedesktop/portal/desktop/session/test1"

    def subscribe_signal(self, iface, signal_name, path, cb):
        self.calls.append(f"subscribe:{signal_name}")
        self.subs[signal_name] = cb
        return len(self.subs)

    def bind_shortcut(self, session, shortcut_id, description, trigger):
        self.calls.append("bind_shortcut")
        self.bind_args = (session, shortcut_id, description, trigger)
        if self.bind_error is not None:
            raise self.bind_error
        return SimpleNamespace(code=self.bind_code, results={})

    def close(self) -> None:
        self.calls.append("close")
        self.closed = True

    def create_remote_desktop_session(self, *args, **kwargs):
        raise AssertionError("RemoteDesktop session must never be created")

    def select_pointer_devices(self, *args, **kwargs):
        raise AssertionError("Pointer devices must never be selected")


class FakeMainContext:
    def __init__(self) -> None:
        self.iterations: list[bool] = []

    def iteration(self, may_block: bool) -> bool:
        self.iterations.append(may_block)
        return False


class LoopHarness:
    def __init__(
        self,
        probe: ActionProbe,
        stdin_lines: list[str] | None = None,
        stream_script: list | None = None,
        select_plan=None,
        max_selects: int = 50,
    ) -> None:
        self.probe = probe
        self.fake_stdin = FakeStdin(stdin_lines or [])
        FakeStream.instances = []
        FakeStream.recv_script = list(stream_script or [])
        self.select_plan = select_plan
        self.max_selects = max_selects
        self.select_calls = 0
        self.select_timeouts: list[float] = []
        self.fake_listener = FakeSocket()
        self.fake_proc = FakeProc()
        self.popen_mock = mock.MagicMock(return_value=self.fake_proc)
        self.signal_calls: list[tuple[int, object]] = []
        self.installed_signals: dict[int, object] = {}
        self._prev_sentinel = object()
        self._stack = ExitStack()
        self._stdout = io.StringIO()

    def _select(self, rlist, _wlist, _xlist, timeout):
        self.select_calls += 1
        self.select_timeouts.append(timeout)
        if self.select_calls > self.max_selects:
            raise AssertionError("select called too many times; possible busy spin")
        if self.select_plan is not None:
            chosen = self.select_plan(
                self.select_calls,
                self.probe,
                self.fake_stdin,
                FakeStream.recv_script,
            )
            return list(chosen), [], []
        if self.fake_stdin.lines:
            return [self.fake_stdin], [], []
        if FakeStream.recv_script and self.probe.sock is not None:
            return [self.probe.sock], [], []
        return [self.fake_stdin], [], []

    def _signal(self, sig, handler):
        self.signal_calls.append((sig, handler))
        if handler is not self._prev_sentinel:
            self.installed_signals[sig] = handler
            return self._prev_sentinel
        return None

    def __enter__(self) -> "LoopHarness":
        self._stack.enter_context(redirect_stdout(self._stdout))
        m_socket = mock.patch.object(
            probe_mod.socket, "socket", lambda *a, **k: self.fake_listener
        )
        m_popen = mock.patch.object(probe_mod.subprocess, "Popen", self.popen_mock)
        m_cmd = mock.patch.object(
            probe_mod, "build_command", lambda *a, **k: ["fake-worker-cmd"]
        )
        m_stream = mock.patch.object(probe_mod, "MessageStream", FakeStream)
        m_select = mock.patch.object(probe_mod.select, "select", self._select)
        m_signal = mock.patch.object(probe_mod.signal, "signal", self._signal)
        m_stdin = mock.patch.object(sys, "stdin", self.fake_stdin)
        for m in (m_socket, m_popen, m_cmd, m_stream, m_select, m_signal, m_stdin):
            m.__enter__()
            self._stack.callback(m.__exit__, None, None, None)
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self._stack.close()

    def worker_stream(self) -> FakeStream | None:
        for s in FakeStream.instances:
            if s.role == "worker":
                return s
        return None

    def parent_sends(self) -> list[dict]:
        out: list[dict] = []
        for s in FakeStream.instances:
            if s.role == "parent":
                out.extend(s.sent)
        return out


class ProbeHygieneTests(unittest.TestCase):
    def test_probe_ast_and_format_rules(self) -> None:
        src = Path(probe_mod.__file__).resolve()
        text = src.read_text(encoding="utf-8")
        self.assertTrue(text.endswith("\n"))
        lines = text.splitlines()
        self.assertEqual(lines[0], chr(35) + "!/usr/bin/env python3")
        self.assertEqual(text.count(chr(35)), 1)
        for lineno, line in enumerate(lines, 1):
            self.assertLessEqual(len(line), 100, f"line {lineno} exceeds 100 chars")
            self.assertNotIn("\t", line)
            self.assertEqual(line, line.rstrip())
            if lineno > 1:
                self.assertNotIn(chr(35), line, f"comment on line {lineno}")

        tree = ast.parse(text)
        for node in tree.body:
            if isinstance(node, ast.Import):
                for alias in node.names:
                    self.assertNotIn(alias.name, {"gi", "portal_backend"})
            elif isinstance(node, ast.ImportFrom):
                self.assertNotIn(node.module, {"gi", "portal_backend"})
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    self.assertNotIn(
                        alias.name.split(".")[0],
                        {"pointer_control", "gesture_core"},
                    )
            elif isinstance(node, ast.ImportFrom):
                root = (node.module or "").split(".")[0]
                self.assertNotIn(root, {"pointer_control", "gesture_core"})
            elif isinstance(node, ast.Call):
                for kw in node.keywords:
                    self.assertNotEqual(kw.arg, "shell")


class QuietTestCase(unittest.TestCase):
    def setUp(self) -> None:
        self._out_ctx = redirect_stdout(io.StringIO())
        self._out_ctx.__enter__()
        self.addCleanup(self._out_ctx.__exit__, None, None, None)


class ProcessWorkerMessageTests(QuietTestCase):
    def test_static_open_palm_recognized_fires_once_not_on_held_or_release(self) -> None:
        probe, clock, rec = activated_probe(
            (binding("open_click", "OpenPalm", ActionSpec.click("left")),)
        )
        hand = make_hand("OpenPalm")
        for _ in range(10):
            ok = process_worker_message(
                packet(clock.us(), [hand]), probe.static_rec, probe.dyn_rec, probe.engine
            )
            self.assertTrue(ok)
            clock.advance_us(33_000)
        self.assertEqual(rec.total_count, 1)
        self.assertEqual(len(rec.records), 1)
        self.assertEqual(rec.records[0].binding_id, "open_click")
        self.assertEqual(rec.records[0].action, ActionSpec.click("left"))
        simulated = [d for d in probe.engine.audit_log if d.outcome == "simulated"]
        self.assertEqual(len(simulated), 1)
        self.assertTrue(simulated[0].simulated)

        closed = make_hand("ClosedFist")
        for _ in range(8):
            process_worker_message(
                packet(clock.us(), [closed]), probe.static_rec, probe.dyn_rec, probe.engine
            )
            clock.advance_us(33_000)
        self.assertEqual(rec.total_count, 1, "release must not emit a second trigger")
        self.assertEqual(probe.engine.state, ActionEngineState.ACTIVE)

    def test_dynamic_swipe_right_completed_dispatches_once(self) -> None:
        probe, clock, rec = activated_probe(
            (binding("sw_right", "SwipeRight", ActionSpec.key_combo(("right",))),)
        )
        template = make_hand("OpenPalm")
        steps = 12
        for i in range(steps):
            frac = (i / (steps - 1)) * 0.22
            msg = packet(clock.us(), [shifted(template, frac, 0.0)])
            process_worker_message(
                msg, probe.static_rec, probe.dyn_rec, probe.engine, emit=lambda *a, **k: None
            )
            clock.advance_us(20_000)
        for _ in range(5):
            process_worker_message(
                packet(clock.us(), [template]),
                probe.static_rec,
                probe.dyn_rec,
                probe.engine,
            )
            clock.advance_us(20_000)

        self.assertEqual(rec.total_count, 1)
        intent = rec.records[0]
        self.assertEqual(intent.binding_id, "sw_right")
        self.assertEqual(intent.trigger.gesture, "SwipeRight")
        self.assertEqual(intent.trigger.state, "Completed")
        self.assertEqual(intent.action, ActionSpec.key_combo(("right",)))

    def test_emit_none_resolves_module_log_patchably(self) -> None:
        bindings = (binding("open_click", "OpenPalm"),)
        probe, clock, _ = activated_probe(bindings)
        hand = make_hand("OpenPalm")

        with mock.patch.object(probe_mod, "log") as mlog:
            for _ in range(4):
                process_worker_message(
                    packet(clock.us(), [hand]), probe.static_rec, probe.dyn_rec, probe.engine
                )
                clock.advance_us(33_000)
        self.assertTrue(mlog.called)
        steps = [c.kwargs.get("step") for c in mlog.call_args_list if c.kwargs]
        self.assertIn("action_decision", steps)

        logs: list[tuple[str, dict]] = []
        with mock.patch.object(probe_mod, "log") as mlog2:
            process_worker_message(
                status_msg("CameraReady"),
                probe.static_rec,
                probe.dyn_rec,
                probe.engine,
                emit=lambda s, **f: logs.append((s, f)),
            )
        self.assertFalse(mlog2.called)
        self.assertTrue(any(f.get("step") == "worker_tracking_status" for _, f in logs))

    def test_non_dict_and_non_landmark_messages_are_safe_noops(self) -> None:
        probe, _, _ = activated_probe(())
        for bad in (None, "x", 123, {"type": "GestureEvent"}, {"type": "Other"}):
            self.assertTrue(
                process_worker_message(
                    bad, probe.static_rec, probe.dyn_rec, probe.engine, emit=lambda *a, **k: None
                )
            )
        self.assertEqual(probe.engine.state, ActionEngineState.ACTIVE)

    def test_category_pruning_static_dynamic_mixed_and_default(self) -> None:
        fake_s = FakeRec()
        fake_d = FakeRec()
        ps = ProfileSet(
            active_profile="default",
            profiles=(
                ActionProfile(name="default", bindings=()),
                ActionProfile(
                    name="dyn_only",
                    bindings=(
                        GestureBinding("d1", "SwipeRight", ActionSpec.click("left")),
                        GestureBinding("d2", "SwipeLeft", ActionSpec.click("left")),
                    ),
                ),
                ActionProfile(
                    name="static_only",
                    bindings=(GestureBinding("s1", "OpenPalm", ActionSpec.click("left")),),
                ),
                ActionProfile(
                    name="mixed",
                    bindings=(
                        GestureBinding("m1", "OpenPalm", ActionSpec.click("left")),
                        GestureBinding("m2", "SwipeRight", ActionSpec.click("right")),
                    ),
                ),
            ),
        )
        clock = FakeClock()
        probe = ActionProbe(
            profile_set=ps,
            static_rec=fake_s,
            dyn_rec=fake_d,
            now=clock.now,
            timestamp_now_us=clock.us,
            gate_config=SafetyGateConfig(resume_guard_us=0, global_min_interval_us=0),
        )
        self.assertTrue(probe.handle_command("arm\n"))
        probe.handle_message(packet(clock.us(), [make_hand()]))
        clock.advance_us(33_000)
        self.assertTrue(probe.handle_command("start\n"))
        self.assertEqual(probe.engine.state, ActionEngineState.ACTIVE)

        for _ in range(3):
            probe.handle_message(packet(clock.us(), [make_hand()]))
            clock.advance_us(33_000)
        self.assertEqual(fake_s.calls, [])
        self.assertEqual(fake_d.calls, [])
        self.assertEqual(fake_s.reset_calls, 1)
        self.assertEqual(fake_d.reset_calls, 1)

        probe.handle_command("profile dyn_only\n")
        s_cnt, d_cnt = fake_s.reset_calls, fake_d.reset_calls
        for _ in range(2):
            probe.handle_message(packet(clock.us(), [make_hand()]))
            clock.advance_us(33_000)
        self.assertEqual(len(fake_d.calls), 2)
        self.assertEqual(fake_s.calls, [])
        self.assertEqual((fake_s.reset_calls, fake_d.reset_calls), (s_cnt, d_cnt))

        probe.handle_command("profile static_only\n")
        self.assertEqual(
            (fake_s.reset_calls, fake_d.reset_calls), (s_cnt + 1, d_cnt + 1)
        )
        s_cnt, d_cnt = fake_s.reset_calls, fake_d.reset_calls
        for _ in range(2):
            probe.handle_message(packet(clock.us(), [make_hand()]))
            clock.advance_us(33_000)
        self.assertEqual(len(fake_d.calls), 2)
        self.assertEqual(len(fake_s.calls), 2)
        self.assertEqual((fake_s.reset_calls, fake_d.reset_calls), (s_cnt, d_cnt))

        self.assertTrue(probe.engine.select_profile("dyn_only"))
        for _ in range(2):
            probe.handle_message(packet(clock.us(), [make_hand()]))
            clock.advance_us(33_000)
        self.assertEqual(len(fake_s.calls), 2, "static recognizer pruned on switch")
        self.assertEqual(len(fake_d.calls), 4)
        self.assertEqual(fake_s.reset_calls, s_cnt + 1, "used->unused resets static once")
        self.assertEqual(fake_d.reset_calls, d_cnt)
        s_cnt, d_cnt = fake_s.reset_calls, fake_d.reset_calls

        probe.handle_command("profile mixed\n")
        self.assertEqual(
            (fake_s.reset_calls, fake_d.reset_calls), (s_cnt + 1, d_cnt + 1)
        )
        s_cnt, d_cnt = fake_s.reset_calls, fake_d.reset_calls
        for _ in range(2):
            probe.handle_message(packet(clock.us(), [make_hand()]))
            clock.advance_us(33_000)
        self.assertEqual(len(fake_s.calls), 4)
        self.assertEqual(len(fake_d.calls), 6)
        self.assertEqual((fake_s.reset_calls, fake_d.reset_calls), (s_cnt, d_cnt))

        probe.handle_command("profile default\n")
        self.assertEqual(
            (fake_s.reset_calls, fake_d.reset_calls), (s_cnt + 1, d_cnt + 1)
        )
        s_cnt, d_cnt = fake_s.reset_calls, fake_d.reset_calls
        for _ in range(3):
            probe.handle_message(packet(clock.us(), [make_hand()]))
            clock.advance_us(33_000)
        self.assertEqual(len(fake_d.calls), 6)
        self.assertEqual(len(fake_s.calls), 4)
        self.assertEqual((fake_s.reset_calls, fake_d.reset_calls), (s_cnt, d_cnt))
        probe.engine.close()

    def test_tracking_loss_grace_and_recovery_to_armed_correction1(self) -> None:
        fake_s = FakeRec()
        fake_d = FakeRec()
        probe, clock, rec = activated_probe(
            (binding("open_click", "OpenPalm"),),
            static_rec=fake_s,
            dyn_rec=fake_d,
        )
        hand = make_hand("OpenPalm")

        probe.handle_message(untracked_packet(clock.us()))
        self.assertEqual(probe.engine.state, ActionEngineState.ACTIVE)
        self.assertEqual(fake_s.reset_calls, 1)
        self.assertEqual(fake_d.reset_calls, 1)
        self.assertEqual(len(fake_s.calls), 0)
        self.assertEqual(len(fake_d.calls), 0)
        clock.advance_us(100_000)
        probe.handle_message(packet(clock.us(), [hand]))
        self.assertEqual(probe.engine.state, ActionEngineState.ACTIVE)
        self.assertEqual(probe._msg_state["missed"], 0)

        probe.handle_message(untracked_packet(clock.us()))
        self.assertEqual(probe.engine.state, ActionEngineState.ACTIVE)
        self.assertEqual(fake_s.reset_calls, 2)
        clock.advance_us(125_000)
        probe.handle_message(untracked_packet(clock.us()))
        self.assertEqual(probe.engine.state, ActionEngineState.ACTIVE)
        clock.advance_us(125_001)
        probe.handle_message(untracked_packet(clock.us()))
        self.assertEqual(probe.engine.state, ActionEngineState.TRACKING_LOST)
        self.assertEqual(fake_s.reset_calls, 2)
        self.assertEqual(fake_d.reset_calls, 2)

        with mock.patch.object(probe_mod, "log") as mlog:
            probe.handle_command("arm\n")
        self.assertEqual(probe.engine.state, ActionEngineState.TRACKING_LOST)
        arm_logs = [c for c in mlog.call_args_list if c.kwargs.get("step") == "arm"]
        self.assertTrue(arm_logs)
        self.assertFalse(arm_logs[-1].kwargs["ok"])
        self.assertEqual(arm_logs[-1].kwargs["reason"], "arm_refused")

        probe.handle_command("start\n")
        self.assertEqual(probe.engine.state, ActionEngineState.TRACKING_LOST)
        calls_before = len(fake_s.calls)
        probe.handle_message(packet(clock.us(), [hand]))
        self.assertEqual(probe.engine.state, ActionEngineState.TRACKING_LOST)
        probe.handle_message(packet(clock.us(), [hand]))
        self.assertEqual(probe.engine.state, ActionEngineState.ARMED)
        self.assertNotEqual(probe.engine.state, ActionEngineState.ACTIVE)
        self.assertFalse(probe.engine.emergency_latched)
        self.assertEqual(fake_s.reset_calls, 3)
        self.assertEqual(fake_d.reset_calls, 3)
        self.assertEqual(len(fake_s.calls), calls_before)
        self.assertEqual(rec.total_count, 0)

        probe.handle_command("start\n")
        self.assertEqual(probe.engine.state, ActionEngineState.ACTIVE)
        probe.engine.close()

    def test_tracking_recovery_respects_default_resume_guard(self) -> None:
        clock = FakeClock()
        probe = ActionProbe(
            profile_set=profile_set_for(
                (binding("sw", "SwipeRight", ActionSpec.click("right")),)
            ),
            now=clock.now,
            timestamp_now_us=clock.us,
        )
        probe.handle_command("arm")
        probe.handle_message(packet(clock.us(), [make_hand()]))
        clock.advance_us(33_000)
        probe.handle_command("start")
        clock.advance_us(1_000_000)
        probe.handle_message(untracked_packet(clock.us()))
        clock.advance_us(251_000)
        probe.handle_message(untracked_packet(clock.us()))
        self.assertEqual(probe.engine.state, ActionEngineState.TRACKING_LOST)
        probe.handle_message(packet(clock.us(), [make_hand()]))
        probe.handle_message(packet(clock.us(), [make_hand()]))
        self.assertEqual(probe.engine.state, ActionEngineState.ARMED)
        probe.handle_command("start")
        self.assertEqual(probe.engine.state, ActionEngineState.ACTIVE)
        tr = probe.engine.process_events
        from gesture_action_engine import GestureTrigger

        trig = GestureTrigger(
            gesture="SwipeRight",
            category="Dynamic",
            state="Completed",
            hand_id=0,
            handedness="Right",
            hand_count=1,
            confidence=0.95,
            timestamp_us=clock.us(),
            duration_us=100_000,
        )
        out = tr([trig])
        self.assertEqual(out[0].reason, "resume_guard")
        clock.advance_us(600_000)
        out2 = tr([trig])
        self.assertEqual(out2[0].reason, "stale_event")
        probe.engine.close()

    def test_tracking_status_messages_fatal_shutdown_and_lost(self) -> None:
        for fatal in ("CameraError", "ModelError", "Error"):
            with self.subTest(status=fatal):
                probe, _, _ = activated_probe(())
                ok = process_worker_message(
                    status_msg(fatal), probe.static_rec, probe.dyn_rec, probe.engine
                )
                self.assertFalse(ok)
                self.assertEqual(probe.engine.state, ActionEngineState.ERROR)

        probe, _, _ = activated_probe(())
        self.assertFalse(
            process_worker_message(
                status_msg("Shutdown"), probe.static_rec, probe.dyn_rec, probe.engine
            )
        )
        self.assertTrue(probe.engine.emergency_latched)
        self.assertEqual(probe.engine.state, ActionEngineState.PAUSED)

        probe2, _, _ = activated_probe(())
        self.assertFalse(
            process_worker_message(
                status_msg("Shutdown"),
                probe2.static_rec,
                probe2.dyn_rec,
                probe2.engine,
                state={"quitting": True},
            )
        )
        self.assertFalse(probe2.engine.emergency_latched)

        probe3, clock3, _ = activated_probe(())
        self.assertTrue(
            process_worker_message(
                status_msg("CameraReady"), probe3.static_rec, probe3.dyn_rec, probe3.engine
            )
        )
        self.assertTrue(
            process_worker_message(
                status_msg("TrackingOk"), probe3.static_rec, probe3.dyn_rec, probe3.engine
            )
        )
        probe3.handle_message(status_msg("TrackingLost"))
        probe3.handle_message(status_msg("TrackingLost"))
        self.assertEqual(probe3.engine.state, ActionEngineState.ACTIVE)
        probe3.handle_message(untracked_packet(clock3.us()))
        probe3.handle_message(status_msg("TrackingLost"))
        self.assertEqual(probe3.engine.state, ActionEngineState.ACTIVE)
        clock3.advance_us(251_000)
        probe3.handle_message(untracked_packet(clock3.us()))
        self.assertEqual(probe3.engine.state, ActionEngineState.TRACKING_LOST)
        self.assertEqual(probe3._msg_state["missed"], 2)
        probe3.engine.close()


class StdinCommandTests(QuietTestCase):
    def test_status_arm_start_pause_and_refusal(self) -> None:
        probe = ActionProbe()
        self.assertEqual(probe.engine.state, ActionEngineState.INITIALIZING)
        with mock.patch.object(probe_mod, "log") as mlog:
            self.assertTrue(probe.handle_command("status\n"))
        st_calls = [c for c in mlog.call_args_list if c.kwargs.get("step") == "status"]
        self.assertEqual(len(st_calls), 1)
        fields = st_calls[0].kwargs
        self.assertTrue(fields["simulated_only"])
        self.assertEqual(fields["state"], "INITIALIZING")
        self.assertFalse(fields["emergency_latched"])
        self.assertEqual(fields["active_profile"], "default")

        self.assertTrue(probe.handle_command("arm\n"))
        self.assertEqual(probe.engine.state, ActionEngineState.ARMED)
        probe.handle_message(packet(10_000_000_000, [make_hand()]))
        self.assertTrue(probe.handle_command("start\n"))
        self.assertEqual(probe.engine.state, ActionEngineState.ACTIVE)
        self.assertTrue(probe.handle_command("pause\n"))
        self.assertEqual(probe.engine.state, ActionEngineState.PAUSED)
        self.assertTrue(probe.handle_command("start\n"))
        self.assertEqual(probe.engine.state, ActionEngineState.PAUSED)
        self.assertTrue(probe.handle_command("arm\n"))
        self.assertEqual(probe.engine.state, ActionEngineState.ARMED)
        probe.engine.close()

    def test_emergency_latches_during_cooldown_and_requires_explicit_clear(self) -> None:
        probe, clock, rec = activated_probe(
            (binding("open", "OpenPalm", ActionSpec.click("left"), cooldown_us=5_000_000),)
        )
        for _ in range(4):
            probe.handle_message(packet(clock.us(), [make_hand("OpenPalm")]))
            clock.advance_us(33_000)
        self.assertEqual(rec.total_count, 1)
        self.assertEqual(probe.engine.state, ActionEngineState.ACTIVE)

        self.assertTrue(probe.handle_command("emergency\n"))
        self.assertEqual(probe.engine.state, ActionEngineState.PAUSED)
        self.assertTrue(probe.engine.emergency_latched)

        with mock.patch.object(probe_mod, "log") as mlog:
            probe.handle_command("arm\n")
        arm_call = [c for c in mlog.call_args_list if c.kwargs.get("step") == "arm"][-1]
        self.assertFalse(arm_call.kwargs["ok"])
        self.assertEqual(arm_call.kwargs["reason"], "emergency_latched")
        self.assertTrue(probe.engine.emergency_latched)

        probe.handle_command("start\n")
        self.assertEqual(probe.engine.state, ActionEngineState.PAUSED)

        probe2, clock2, _ = activated_probe(())
        self.assertFalse(probe2.engine.clear_emergency())
        probe2.handle_command("clear_emergency\n")
        self.assertEqual(probe2.engine.state, ActionEngineState.ACTIVE)
        probe2.handle_command("stop_emergency\n")
        self.assertTrue(probe2.engine.emergency_latched)
        self.assertEqual(probe2.engine.state, ActionEngineState.PAUSED)
        probe2.handle_command("clear_emergency\n")
        self.assertFalse(probe2.engine.emergency_latched)
        self.assertEqual(probe2.engine.state, ActionEngineState.PAUSED)
        probe2.handle_command("start\n")
        self.assertEqual(probe2.engine.state, ActionEngineState.PAUSED)
        probe2.handle_command("arm\n")
        probe2.handle_message(packet(clock2.us(), [make_hand()]))
        probe2.handle_command("start\n")
        self.assertEqual(probe2.engine.state, ActionEngineState.ACTIVE)
        probe2.engine.close()

    def test_profile_select_preserves_state_and_latch_and_unknown_ignored(self) -> None:
        extra = (ActionProfile(name="presentation"), ActionProfile(name="media"))
        probe, _, _ = activated_probe((), extra=extra)
        self.assertTrue(probe.handle_command("profile presentation\n"))
        self.assertEqual(probe.engine.active_profile.name, "presentation")
        self.assertEqual(probe.engine.state, ActionEngineState.ACTIVE)

        probe.handle_command("profile unknown_profile\n")
        self.assertEqual(probe.engine.active_profile.name, "presentation")
        probe.handle_command("profile\n")
        self.assertEqual(probe.engine.active_profile.name, "presentation")
        self.assertEqual(probe.engine.state, ActionEngineState.ACTIVE)

        probe.handle_command("emergency\n")
        probe.handle_command("profile media\n")
        self.assertEqual(probe.engine.active_profile.name, "media")
        self.assertTrue(probe.engine.emergency_latched)
        self.assertEqual(probe.engine.state, ActionEngineState.PAUSED)
        probe.engine.close()

    def test_load_profiles_valid_and_malicious_no_writes(self) -> None:
        ps_custom = ProfileSet(
            active_profile="custom",
            profiles=(
                ActionProfile(
                    name="custom",
                    bindings=(
                        GestureBinding(
                            binding_id="c1",
                            gesture="ThumbsUp",
                            action=ActionSpec.media_command("play_pause"),
                        ),
                    ),
                ),
                ActionProfile(name="default", bindings=()),
            ),
        )
        probe, _, _ = activated_probe(())
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            jfile = root / "good.json"
            jfile.write_text(json.dumps(ps_custom.to_dict()), encoding="utf-8")
            tfile = root / "good.toml"
            tfile.write_text(
                'schema_version = 1\nactive_profile = "default"\n'
                '[[profiles]]\nname = "default"\n',
                encoding="utf-8",
            )
            probe.handle_command(f"load_profiles {jfile}\n")
            self.assertEqual(probe.engine.active_profile.name, "custom")
            self.assertIn("custom", probe.engine.profile_names)
            self.assertEqual(probe.engine.state, ActionEngineState.ACTIVE)

            probe.handle_command(f"load_profiles {tfile}\n")
            self.assertEqual(probe.engine.active_profile.name, "default")
            self.assertEqual(probe.engine.state, ActionEngineState.ACTIVE)

            bad_shell = {
                "schema_version": 1,
                "active_profile": "x",
                "profiles": [
                    {
                        "name": "x",
                        "bindings": [
                            {
                                "binding_id": "b",
                                "gesture": "OpenPalm",
                                "action": {"type": "shell", "command": "echo bad"},
                            }
                        ],
                    }
                ],
            }
            b1 = root / "shell.json"
            b1.write_text(json.dumps(bad_shell), encoding="utf-8")
            b2 = root / "dup.json"
            b2.write_text(
                '{"schema_version": 1, "schema_version": 1, "active_profile": "a", '
                '"profiles": []}',
                encoding="utf-8",
            )
            b3 = root / "huge.json"
            b3.write_bytes(b" " * (MAX_PROFILE_BYTES + 1))
            b4 = root / "ver.json"
            b4.write_text(
                '{"schema_version": 2, "active_profile": "default", "profiles": []}',
                encoding="utf-8",
            )
            b5 = root / "bad.toml"
            b5.write_text("schema_version = = 1\n", encoding="utf-8")
            b6 = root / "wrong.txt"
            b6.write_text(json.dumps(ps_custom.to_dict()), encoding="utf-8")

            before_names = probe.engine.profile_names
            before_listing = sorted(os.listdir(root))
            for bad in (b1, b2, b3, b4, b5, b6, root / "missing.json"):
                self.assertTrue(probe.handle_command(f"load_profiles {bad}\n"))
                self.assertEqual(probe.engine.profile_names, before_names)
                self.assertEqual(probe.engine.active_profile.name, "default")
                self.assertEqual(probe.engine.state, ActionEngineState.ACTIVE)
            self.assertTrue(probe.handle_command("load_profiles\n"))
            self.assertEqual(sorted(os.listdir(root)), before_listing)
        probe.engine.close()

    def test_quit_unknown_and_blank_commands(self) -> None:
        for word in ("quit", "exit", "q", "QUIT"):
            probe = ActionProbe()
            probe.running = True
            self.assertFalse(probe.handle_command(f"{word}\n"))
            self.assertFalse(probe.running)
            self.assertTrue(probe._quitting)
            self.assertTrue(probe._msg_state["quitting"])
            probe.engine.close()

        probe = ActionProbe()
        probe.running = True
        self.assertTrue(probe.handle_command("\n"))
        self.assertTrue(probe.handle_command("nonsense_cmd\n"))
        self.assertTrue(probe.handle_command(None))
        self.assertTrue(probe.running)
        probe.engine.close()


class HandleMessageAndCleanupTests(QuietTestCase):
    def test_worker_eof_latches_exit_1_and_cleanup(self) -> None:
        probe, _, _ = activated_probe(())
        probe.running = True
        self.assertFalse(probe.handle_message(None))
        self.assertFalse(probe.running)
        self.assertEqual(probe.exit_code, 1)
        self.assertTrue(probe.engine.emergency_latched)
        self.assertEqual(probe.engine.state, ActionEngineState.PAUSED)
        probe.cleanup()
        probe.cleanup()
        self.assertEqual(probe.engine.process_events([]), [])

    def test_handle_message_fatal_status_sets_error_and_exit_1(self) -> None:
        probe, _, _ = activated_probe(())
        probe.running = True
        self.assertFalse(probe.handle_message(status_msg("CameraError")))
        self.assertFalse(probe.running)
        self.assertEqual(probe.exit_code, 1)
        self.assertEqual(probe.engine.state, ActionEngineState.ERROR)
        probe.engine.close()

    def test_cleanup_removes_real_ipc_dir_and_calls_executor_close(self) -> None:
        probe = ActionProbe()
        ex = probe.engine.executor
        self.assertIsInstance(ex, RecordingActionExecutor)
        with ExitStack() as stack:
            stack.enter_context(
                mock.patch.object(probe_mod, "build_command", lambda *a, **k: ["fake"])
            )
            stack.enter_context(
                mock.patch.object(probe_mod.subprocess, "Popen", lambda *a, **k: FakeProc())
            )
            fake_sock = FakeSocket()
            stack.enter_context(
                mock.patch.object(probe_mod.socket, "socket", lambda *a, **k: fake_sock)
            )
            stack.enter_context(
                mock.patch.object(probe_mod, "MessageStream", FakeStream)
            )
            FakeStream.instances = []
            probe.start_worker()
            ipc_dir = probe.ipc_dir
            self.assertIsNotNone(ipc_dir)
            assert ipc_dir is not None
            self.assertTrue(ipc_dir.is_dir())
            self.assertEqual(ipc_dir.stat().st_mode & 0o777, 0o700)
            probe.cleanup()
            self.assertFalse(ipc_dir.exists())
            self.assertIsNone(probe.ipc_dir)
            self.assertIsNotNone(probe.engine.executor)
            res = ex.execute(rec_all_intent())
            self.assertFalse(res.ok)


def rec_all_intent():
    from gesture_action_engine import ActionIntent, GestureTrigger

    trig = GestureTrigger(
        gesture="OpenPalm",
        category="Static",
        state="Recognized",
        hand_id=0,
        handedness="Right",
        hand_count=1,
        confidence=0.9,
        timestamp_us=1,
        duration_us=1,
    )
    return ActionIntent("default", "b", ActionSpec.click("left"), trig)


class RunLoopTests(QuietTestCase):
    def test_stdin_commands_then_eof_clean_exit_and_shutdown_sent(self) -> None:
        probe = ActionProbe()
        lines = ["arm\n", "start\n", "status\n", "pause\n"]
        with LoopHarness(probe, stdin_lines=lines) as h:
            rc = probe.run()
            self.assertEqual(rc, 0)
            self.assertEqual(probe.exit_code, 0)
            self.assertLessEqual(h.select_calls, 8)
            self.assertEqual(h.fake_stdin.read_calls, len(lines) + 1)
            self.assertEqual(h.fake_proc.terminated, 1)
            self.assertEqual(h.fake_proc.waits, [5])
            self.assertEqual(h.parent_sends(), [{"type": "Shutdown", "seq": 1}])
            self.assertIsNone(probe.ipc_dir)
            self.assertEqual(probe.engine.state, ActionEngineState.PAUSED)

    def test_quit_command_stops_loop_without_reading_eof(self) -> None:
        probe = ActionProbe()
        with LoopHarness(probe, stdin_lines=["q\n"]) as h:
            rc = probe.run()
            self.assertEqual(rc, 0)
            self.assertEqual(h.fake_stdin.read_calls, 1)
            self.assertEqual(h.select_calls, 1)

    def test_stdin_eof_immediate_no_spin_and_no_auto_activate(self) -> None:
        probe = ActionProbe()
        with LoopHarness(probe, stdin_lines=[]) as h:
            rc = probe.run()
            self.assertEqual(rc, 0)
            self.assertEqual(h.select_calls, 1)
            self.assertEqual(probe.engine.state, ActionEngineState.INITIALIZING)
            self.assertFalse(probe.engine.emergency_latched)

    def test_worker_eof_message_in_loop_exit_1_and_latch(self) -> None:
        probe = ActionProbe()
        with LoopHarness(probe, stream_script=[None]) as h:
            rc = probe.run()
            self.assertEqual(rc, 1)
            self.assertEqual(probe.exit_code, 1)
            self.assertTrue(probe.engine.emergency_latched)
            self.assertEqual(probe.engine.state, ActionEngineState.PAUSED)
            self.assertEqual(h.fake_proc.terminated, 1)

    def test_worker_nonzero_exit_detected_without_spin(self) -> None:
        probe = ActionProbe()
        plan = lambda *a: []
        with LoopHarness(probe, select_plan=plan) as h:
            h.fake_proc.poll_value = 7
            rc = probe.run()
            self.assertEqual(rc, 1)
            self.assertEqual(h.select_calls, 1)
            self.assertTrue(probe.engine.emergency_latched)

    def test_sigint_and_sigterm_latch_emergency_and_restore_handlers(self) -> None:
        for sig in (signal.SIGINT, signal.SIGTERM):
            with self.subTest(sig=sig):
                probe = ActionProbe()
                holder: dict = {}

                def real_plan(call, p, stdin, script):
                    if call == 1:
                        holder["cb"](sig, None)
                    return []

                with LoopHarness(probe, select_plan=real_plan) as h:
                    def _cap_sig(s, handler):
                        holder["cb"] = handler
                        return h._prev_sentinel

                    with mock.patch.object(probe_mod.signal, "signal", _cap_sig):
                        rc = probe.run()
                    self.assertEqual(rc, 0)
                    self.assertTrue(probe.engine.emergency_latched)
                    self.assertEqual(probe.engine.state, ActionEngineState.PAUSED)
                    self.assertEqual(h.fake_proc.terminated, 1)

    def test_signal_restoration_includes_previous_handlers(self) -> None:
        probe = ActionProbe()
        restored: list[tuple[int, object]] = []

        def fake_signal(sig, handler):
            restored.append((sig, handler))
            return "PREV_HANDLER"

        with LoopHarness(probe, stdin_lines=[]) as h:
            with mock.patch.object(probe_mod.signal, "signal", fake_signal):
                rc = probe.run()
            self.assertEqual(rc, 0)
            pairs = restored[-2:]
            self.assertEqual([p[0] for p in pairs], [signal.SIGINT, signal.SIGTERM])
            self.assertTrue(all(p[1] == "PREV_HANDLER" for p in pairs))
            del h

    def test_ipc_protocol_exception_latches_and_exits_1(self) -> None:
        probe = ActionProbe()
        plan = lambda call, p, stdin, script: [p.sock]
        with LoopHarness(
            probe,
            stream_script=[ProtocolError("bad frame")],
            select_plan=plan,
        ) as h:
            rc = probe.run()
            self.assertEqual(rc, 1)
            self.assertTrue(probe.engine.emergency_latched)
            self.assertEqual(h.fake_proc.terminated, 1)


class GlobalHotkeyTests(QuietTestCase):
    def test_hotkey_off_by_default_never_calls_factory(self) -> None:
        factory = mock.MagicMock()
        probe = ActionProbe(portal_factory=factory, main_context=FakeMainContext())
        with LoopHarness(probe, stdin_lines=[]):
            rc = probe.run()
            self.assertEqual(rc, 0)
            factory.assert_not_called()
            self.assertIsNone(probe.backend)
            self.assertFalse(probe.hotkey_active)

    def test_hotkey_latches_from_active_during_cooldown_and_deactivated_no_resume(self) -> None:
        fake_portal = FakePortal()
        ctx = FakeMainContext()
        clock = FakeClock()
        ps = profile_set_for(
            (binding("open", "OpenPalm", ActionSpec.click("left"), cooldown_us=5_000_000),)
        )
        probe = ActionProbe(
            profile_set=ps,
            global_hotkey=True,
            portal_factory=lambda: fake_portal,
            main_context=ctx,
            now=clock.now,
            timestamp_now_us=clock.us,
            gate_config=SafetyGateConfig(resume_guard_us=0, global_min_interval_us=0),
        )
        probe._setup_global_shortcut()
        self.assertTrue(probe.hotkey_active)
        self.assertEqual(fake_portal.calls[0], "connect_private")
        self.assertEqual(fake_portal.calls[1], "register")
        self.assertIsNotNone(fake_portal.bind_args)
        assert fake_portal.bind_args is not None
        self.assertEqual(fake_portal.bind_args[1], SHORTCUT_ID)
        self.assertEqual(fake_portal.bind_args[3], DEFAULT_SHORTCUT)
        self.assertIn(GS_IFACE, probe_mod.GS_IFACE)
        self.assertEqual(probe_mod.APP_ID, APP_ID)
        self.assertEqual(probe_mod.PORTAL_PATH, PORTAL_PATH)

        probe.engine.arm()
        probe.engine.activate()
        for _ in range(4):
            probe.handle_message(packet(clock.us(), [make_hand("OpenPalm")]))
            clock.advance_us(33_000)
        self.assertEqual(probe.engine.executor.total_count, 1)

        cb = fake_portal.subs["Activated"]
        assert callable(cb)
        cb(
            None,
            None,
            PORTAL_PATH,
            GS_IFACE,
            "Activated",
            FakeVariant((probe.gs_session, SHORTCUT_ID, 1234, {})),
            None,
        )
        self.assertTrue(probe.engine.emergency_latched)
        self.assertEqual(probe.engine.state, ActionEngineState.PAUSED)

        dcb = fake_portal.subs["Deactivated"]
        assert callable(dcb)
        dcb(
            None,
            None,
            PORTAL_PATH,
            GS_IFACE,
            "Deactivated",
            FakeVariant((probe.gs_session, SHORTCUT_ID, 1235, {})),
            None,
        )
        self.assertTrue(probe.engine.emergency_latched)
        self.assertEqual(probe.engine.state, ActionEngineState.PAUSED)
        self.assertEqual(probe.engine.executor.total_count, 1)

        probe._pump_main_context()
        self.assertTrue(ctx.iterations)
        self.assertTrue(all(m is False for m in ctx.iterations))
        probe.cleanup()
        self.assertTrue(fake_portal.closed)

    def test_hotkey_simple_callback_args_also_latch(self) -> None:
        probe = ActionProbe()
        probe.engine.arm()
        probe.engine.activate()
        probe.on_hotkey_activated(SHORTCUT_ID)
        self.assertTrue(probe.engine.emergency_latched)
        probe.on_hotkey_deactivated()
        self.assertTrue(probe.engine.emergency_latched)
        probe.engine.close()

    def test_hotkey_setup_prefers_thread_default_context(self) -> None:
        import sys
        import types

        thread_ctx = FakeMainContext()
        default_ctx = FakeMainContext()
        glib = types.ModuleType("gi.repository.GLib")
        glib.MainContext = types.SimpleNamespace(
            get_thread_default=lambda: thread_ctx,
            default=lambda: default_ctx,
        )
        repo = types.ModuleType("gi.repository")
        repo.GLib = glib
        gi = types.ModuleType("gi")
        gi.repository = repo
        originals = {k: sys.modules.get(k) for k in ("gi", "gi.repository", "gi.repository.GLib")}
        sys.modules["gi"] = gi
        sys.modules["gi.repository"] = repo
        sys.modules["gi.repository.GLib"] = glib
        try:
            probe = ActionProbe(
                global_hotkey=True,
                portal_factory=lambda: FakePortal(),
            )
            probe._setup_global_shortcut()
            self.assertIs(probe.main_context, thread_ctx)
            probe._pump_main_context()
            self.assertTrue(thread_ctx.iterations)
            self.assertFalse(default_ctx.iterations)
        finally:
            for key, val in originals.items():
                if val is None:
                    sys.modules.pop(key, None)
                else:
                    sys.modules[key] = val

    def test_hotkey_setup_falls_back_to_default_context_and_pumps_it(self) -> None:
        import sys
        import types

        thread_default_calls: list[str] = []
        default_calls: list[str] = []
        default_ctx = FakeMainContext()

        def get_thread_default():
            thread_default_calls.append("called")
            return None

        def get_default():
            default_calls.append("called")
            return default_ctx

        glib = types.ModuleType("gi.repository.GLib")
        glib.MainContext = types.SimpleNamespace(
            get_thread_default=get_thread_default,
            default=get_default,
        )
        repo = types.ModuleType("gi.repository")
        repo.GLib = glib
        gi = types.ModuleType("gi")
        gi.repository = repo
        originals = {k: sys.modules.get(k) for k in ("gi", "gi.repository", "gi.repository.GLib")}
        sys.modules["gi"] = gi
        sys.modules["gi.repository"] = repo
        sys.modules["gi.repository.GLib"] = glib
        try:
            probe = ActionProbe(
                global_hotkey=True,
                portal_factory=lambda: FakePortal(),
            )
            self.assertIsNone(probe.main_context)
            probe._setup_global_shortcut()
            self.assertIs(probe.main_context, default_ctx)
            self.assertEqual(thread_default_calls, ["called"])
            self.assertEqual(default_calls, ["called"])
            probe._pump_main_context()
            self.assertEqual(default_ctx.iterations, [False])
            probe.cleanup()
        finally:
            for key, val in originals.items():
                if val is None:
                    sys.modules.pop(key, None)
                else:
                    sys.modules[key] = val

    def test_hotkey_setup_context_fallback_failure_stays_fail_closed(self) -> None:
        import sys
        import types

        glib = types.ModuleType("gi.repository.GLib")
        glib.MainContext = types.SimpleNamespace(
            get_thread_default=lambda: None,
            default=lambda: (_ for _ in ()).throw(RuntimeError("no-default")),
        )
        repo = types.ModuleType("gi.repository")
        repo.GLib = glib
        gi = types.ModuleType("gi")
        gi.repository = repo
        originals = {k: sys.modules.get(k) for k in ("gi", "gi.repository", "gi.repository.GLib")}
        sys.modules["gi"] = gi
        sys.modules["gi.repository"] = repo
        sys.modules["gi.repository.GLib"] = glib
        try:
            fake_portal = FakePortal()
            probe = ActionProbe(
                global_hotkey=True,
                allow_missing_hotkey=False,
                portal_factory=lambda: fake_portal,
                main_context=None,
            )
            with LoopHarness(probe, stdin_lines=[]) as h:
                rc = probe.run()
            self.assertEqual(rc, 2)
            self.assertEqual(probe.exit_code, 2)
            h.popen_mock.assert_not_called()
            self.assertFalse(probe.engine.emergency_latched)
            self.assertNotEqual(probe.engine.state, ActionEngineState.ACTIVE)
        finally:
            for key, val in originals.items():
                if val is None:
                    sys.modules.pop(key, None)
                else:
                    sys.modules[key] = val

    def test_hotkey_bind_failure_default_exits_2_before_worker_spawn(self) -> None:
        for bind_error in (None, RuntimeError("portal unavailable")):
            with self.subTest(bind_error=bind_error):
                fake_portal = FakePortal(bind_code=1 if bind_error is None else 0)
                if bind_error is not None:
                    fake_portal.bind_error = bind_error
                probe = ActionProbe(
                    global_hotkey=True,
                    allow_missing_hotkey=False,
                    portal_factory=lambda: fake_portal,
                    main_context=FakeMainContext(),
                )
                with LoopHarness(probe, stdin_lines=[]) as h:
                    rc = probe.run()
                    self.assertEqual(rc, 2)
                    self.assertEqual(probe.exit_code, 2)
                    h.popen_mock.assert_not_called()
                    self.assertTrue(fake_portal.closed)
                    self.assertFalse(probe.engine.emergency_latched)
                    self.assertNotEqual(probe.engine.state, ActionEngineState.ACTIVE)

    def test_hotkey_failure_allow_missing_hotkey_continues_without_hotkey(self) -> None:
        fake_portal = FakePortal(bind_code=1)
        probe = ActionProbe(
            global_hotkey=True,
            allow_missing_hotkey=True,
            portal_factory=lambda: fake_portal,
            main_context=FakeMainContext(),
        )
        with mock.patch.object(probe_mod, "log") as mlog:
            with LoopHarness(probe, stdin_lines=["status\n"]) as h:
                rc = probe.run()
                self.assertEqual(rc, 0)
                h.popen_mock.assert_called_once()
        failed = [
            c for c in mlog.call_args_list if c.kwargs.get("step") == "hotkey_setup_failed"
        ]
        self.assertTrue(failed)
        self.assertTrue(failed[0].kwargs["continuing"])
        self.assertEqual(probe.engine.state, ActionEngineState.INITIALIZING)

    def test_hotkey_end_to_end_in_loop_pumps_and_stops_actions(self) -> None:
        fake_portal = FakePortal()
        ctx = FakeMainContext()
        bindings = (binding("open", "OpenPalm", ActionSpec.click("left")),)
        ps = profile_set_for(bindings)
        clock = FakeClock()
        probe = ActionProbe(
            profile_set=ps,
            global_hotkey=True,
            portal_factory=lambda: fake_portal,
            main_context=ctx,
            now=clock.now,
            timestamp_now_us=clock.us,
            gate_config=SafetyGateConfig(resume_guard_us=0, global_min_interval_us=0),
        )

        state_seen: dict[str, str] = {}

        def plan(call, p, stdin, script):
            if call == 1:
                return [stdin]
            if call == 2:
                script.append(packet(clock.us(), [make_hand()]))
                return [stdin]
            if call == 3:
                self.assertEqual(p.engine.state, ActionEngineState.ACTIVE)
                cb = fake_portal.subs["Activated"]
                assert callable(cb)
                cb(SHORTCUT_ID)
                state_seen["after_hotkey"] = p.engine.state.value
                return []
            if call == 4:
                return [stdin]
            return [stdin]

        with LoopHarness(
            probe, stdin_lines=["arm\n", "start\n", "status\n", "q\n"], select_plan=plan
        ) as h:
            rc = probe.run()
            self.assertEqual(rc, 0)
            self.assertEqual(state_seen["after_hotkey"], "PAUSED")
            self.assertTrue(probe.engine.emergency_latched)
            self.assertIn(0.05, h.select_timeouts)
            self.assertTrue(ctx.iterations)
            self.assertTrue(fake_portal.closed)


class TrackingGateAndDrainTests(QuietTestCase):
    def test_arm_then_immediate_start_rejected_not_tracking(self) -> None:
        for cmd in ("start", "activate"):
            with self.subTest(cmd=cmd):
                probe = ActionProbe()
                try:
                    probe.handle_command("arm")
                    self.assertEqual(probe.engine.state, ActionEngineState.ARMED)
                    self.assertEqual(probe._msg_state["tracked"], 0)
                    self.assertEqual(probe._msg_state["missed"], 0)
                    with mock.patch.object(probe_mod, "log") as mlog:
                        probe.handle_command(cmd)
                    self.assertEqual(probe.engine.state, ActionEngineState.ARMED)
                    start_logs = [
                        c
                        for c in mlog.call_args_list
                        if c.kwargs.get("step") == "start"
                    ]
                    self.assertEqual(len(start_logs), 1)
                    self.assertEqual(start_logs[0].args[0], "WARN")
                    self.assertFalse(start_logs[0].kwargs["ok"])
                    self.assertEqual(start_logs[0].kwargs["reason"], "not_tracking")
                    self.assertEqual(start_logs[0].kwargs["state"], "ARMED")
                finally:
                    probe.engine.close()

    def test_arm_tracked_packet_then_start_succeeds(self) -> None:
        probe = ActionProbe()
        try:
            probe.handle_command("arm")
            self.assertEqual(probe.engine.state, ActionEngineState.ARMED)
            probe.handle_message(packet(10_000_000_000, [make_hand()]))
            self.assertEqual(probe._msg_state["tracked"], 1)
            self.assertEqual(probe._msg_state["missed"], 0)
            probe.handle_command("start")
            self.assertEqual(probe.engine.state, ActionEngineState.ACTIVE)
        finally:
            probe.engine.close()

    def test_arm_untracked_packet_then_start_rejected(self) -> None:
        probe = ActionProbe()
        try:
            probe.handle_command("arm")
            self.assertEqual(probe.engine.state, ActionEngineState.ARMED)
            probe.handle_message(untracked_packet(10_000_000_000))
            self.assertEqual(probe._msg_state["tracked"], 0)
            self.assertEqual(probe._msg_state["missed"], 1)
            self.assertEqual(probe.engine.state, ActionEngineState.ARMED)
            with mock.patch.object(probe_mod, "log") as mlog:
                probe.handle_command("start")
            self.assertEqual(probe.engine.state, ActionEngineState.ARMED)
            start_logs = [
                c for c in mlog.call_args_list if c.kwargs.get("step") == "start"
            ]
            self.assertEqual(len(start_logs), 1)
            self.assertFalse(start_logs[0].kwargs["ok"])
            self.assertEqual(start_logs[0].kwargs["reason"], "not_tracking")
        finally:
            probe.engine.close()

    def test_stale_missed_cleared_on_arm_and_grace_expiry_required(self) -> None:
        clock = FakeClock()
        probe = ActionProbe(now=clock.now, timestamp_now_us=clock.us)
        try:
            probe.handle_command("arm")
            probe.handle_message(packet(clock.us(), [make_hand()]))
            clock.advance_us(33_000)
            probe.handle_command("start")
            self.assertEqual(probe.engine.state, ActionEngineState.ACTIVE)
            probe.handle_command("pause")
            self.assertEqual(probe.engine.state, ActionEngineState.PAUSED)
            for _ in range(5):
                probe.handle_message(untracked_packet(clock.us()))
                clock.advance_us(33_000)
            self.assertGreaterEqual(probe._msg_state["missed"], 5)
            clock.advance_us(167_000)
            probe.handle_message(untracked_packet(clock.us()))
            self.assertEqual(probe.engine.state, ActionEngineState.PAUSED)
            self.assertIsNone(probe._msg_state["loss_started_us"])
            self.assertIsNone(probe._msg_state["loss_started_packet_ts_us"])
            self.assertGreaterEqual(probe._msg_state["missed"], 6)
            probe.handle_command("arm")
            self.assertEqual(probe.engine.state, ActionEngineState.ARMED)
            self.assertEqual(probe._msg_state["missed"], 0)
            self.assertEqual(probe._msg_state["tracked"], 0)
            probe.handle_message(packet(clock.us(), [make_hand()]))
            self.assertEqual(probe._msg_state["tracked"], 1)
            probe.handle_command("start")
            self.assertEqual(probe.engine.state, ActionEngineState.ACTIVE)
            probe.handle_message(untracked_packet(clock.us()))
            self.assertEqual(probe.engine.state, ActionEngineState.ACTIVE)
            self.assertEqual(probe._msg_state["missed"], 1)
            clock.advance_us(251_000)
            probe.handle_message(untracked_packet(clock.us()))
            self.assertEqual(probe.engine.state, ActionEngineState.TRACKING_LOST)
            self.assertEqual(probe._msg_state["missed"], 2)
        finally:
            probe.engine.close()

    def test_recovery_requires_explicit_start_and_never_auto_resumes_active(self) -> None:
        probe, clock, _ = activated_probe(())
        try:
            probe.handle_message(untracked_packet(clock.us()))
            clock.advance_us(251_000)
            probe.handle_message(untracked_packet(clock.us()))
            clock.advance_us(33_000)
            self.assertEqual(probe.engine.state, ActionEngineState.TRACKING_LOST)

            probe.handle_command("arm")
            probe.handle_command("start")
            self.assertEqual(probe.engine.state, ActionEngineState.TRACKING_LOST)
            self.assertEqual(probe._msg_state["missed"], 2)

            probe.handle_message(packet(clock.us(), [make_hand()]))
            clock.advance_us(33_000)
            self.assertEqual(probe.engine.state, ActionEngineState.TRACKING_LOST)
            self.assertEqual(probe._msg_state["tracked"], 1)
            self.assertEqual(probe._msg_state["missed"], 0)
            probe.handle_command("start")
            self.assertEqual(probe.engine.state, ActionEngineState.TRACKING_LOST)
            self.assertEqual(probe._msg_state["tracked"], 1)

            probe.handle_message(packet(clock.us(), [make_hand()]))
            clock.advance_us(33_000)
            self.assertEqual(probe.engine.state, ActionEngineState.ARMED)
            self.assertNotEqual(probe.engine.state, ActionEngineState.ACTIVE)
            self.assertEqual(probe._msg_state["tracked"], 2)

            for _ in range(5):
                probe.handle_message(packet(clock.us(), [make_hand()]))
                clock.advance_us(33_000)
            self.assertEqual(probe.engine.state, ActionEngineState.ARMED)
            self.assertFalse(probe.engine.emergency_latched)

            probe.handle_command("start")
            self.assertEqual(probe.engine.state, ActionEngineState.ACTIVE)
        finally:
            probe.engine.close()

    def test_tracking_status_messages_never_mutate_tracking_counters(self) -> None:
        probe, clock, _ = activated_probe(())
        try:
            probe.handle_message(untracked_packet(clock.us()))
            self.assertEqual(probe._msg_state["missed"], 1)
            probe.handle_message(status_msg("TrackingLost"))
            probe.handle_message(status_msg("TrackingOk"))
            self.assertEqual(probe._msg_state["missed"], 1)
            self.assertEqual(probe.engine.state, ActionEngineState.ACTIVE)
            probe.handle_message(packet(clock.us(), [make_hand()]))
            probe.handle_message(untracked_packet(clock.us()))
            probe.handle_message(status_msg("TrackingLost"))
            clock.advance_us(251_000)
            probe.handle_message(untracked_packet(clock.us()))
            self.assertEqual(probe._msg_state["missed"], 2)
            self.assertEqual(probe.engine.state, ActionEngineState.TRACKING_LOST)
        finally:
            probe.engine.close()

    def test_run_loop_drains_queued_recovery_packets_before_stdin_start(self) -> None:
        probe, clock, _ = activated_probe(())
        probe.handle_message(untracked_packet(clock.us()))
        clock.advance_us(251_000)
        probe.handle_message(untracked_packet(clock.us()))
        clock.advance_us(33_000)
        self.assertEqual(probe.engine.state, ActionEngineState.TRACKING_LOST)
        script = [
            packet(clock.us(), [make_hand()]),
            packet(clock.us() + 33_000, [make_hand()]),
        ]
        lines = ["start\n", "status\n", "q\n"]
        with LoopHarness(probe, stdin_lines=lines, stream_script=script) as h:
            rc = probe.run()
        self.assertEqual(rc, 0)
        self.assertEqual(probe.exit_code, 0)
        self.assertEqual(probe.engine.state, ActionEngineState.ACTIVE)
        self.assertEqual(probe._msg_state["tracked"], 2)
        self.assertEqual(h.parent_sends(), [{"type": "Shutdown", "seq": 1}])
        probe.engine.close()

    def test_drain_worker_messages_empties_userspace_buffer_over_socketpair(self) -> None:
        probe, clock, _ = activated_probe(())
        sender, receiver = socket.socketpair()
        self.addCleanup(sender.close)
        self.addCleanup(receiver.close)
        self.addCleanup(probe.engine.close)
        receiver.settimeout(0.0)
        stream = MessageStream(receiver, WORKER_TYPES, "worker")
        probe.sock = receiver
        probe.stream = stream

        probe.handle_message(untracked_packet(clock.us()))
        clock.advance_us(251_000)
        probe.handle_message(untracked_packet(clock.us()))
        self.assertEqual(probe.engine.state, ActionEngineState.TRACKING_LOST)
        clock.advance_us(33_000)
        m1 = packet(clock.us(), [make_hand()])
        clock.advance_us(33_000)
        m2 = packet(clock.us(), [make_hand()])
        wire = (
            encode_message(status_msg("CameraReady"), WORKER_TYPES)
            + encode_message(m1, WORKER_TYPES)
            + encode_message(m2, WORKER_TYPES)
        )
        sender.sendall(wire)

        first = stream.recv()
        self.assertTrue(probe.handle_message(first))
        self.assertGreater(len(stream.buffer), 0)
        self.assertEqual(select.select([receiver], [], [], 0)[0], [])
        self.assertEqual(probe.engine.state, ActionEngineState.TRACKING_LOST)

        probe.running = True
        probe._drain_worker_messages()
        self.assertEqual(probe.engine.state, ActionEngineState.ARMED)
        self.assertEqual(probe._msg_state["tracked"], 2)
        self.assertEqual(len(stream.buffer), 0)


def make_trigger_event(
    state: str,
    gesture: str = "OpenPalm",
    ts: int = 10_000_000_000,
    duration_us: int = 33_000,
) -> SimpleNamespace:
    return SimpleNamespace(
        gesture=gesture,
        category="Dynamic" if gesture.startswith("Swipe") else "Static",
        state=state,
        hand_id=0,
        handedness="Right",
        hand_count=1,
        confidence=0.95,
        timestamp_us=ts,
        duration_us=duration_us,
        reason="",
    )


class ScriptedRec(FakeRec):
    def __init__(self, batches=()) -> None:
        super().__init__()
        self.batches = list(batches)

    def recognize(self, pkt: dict) -> SimpleNamespace:
        self.calls.append(pkt)
        batch = self.batches.pop(0) if self.batches else ()
        return SimpleNamespace(events=tuple(batch))


class QuietModeAndPromptTests(QuietTestCase):
    def _binding_set(self) -> tuple:
        return (
            binding("open_click", "OpenPalm", ActionSpec.click("left")),
            binding("sw_right", "SwipeRight", ActionSpec.key_combo(("right",))),
            binding("closed_click", "ClosedFist", ActionSpec.click("left")),
        )

    def _make_probe(
        self,
        clock: FakeClock,
        static_batches=(),
        dyn_batches=(),
        verbose: bool = False,
    ) -> ActionProbe:
        probe = ActionProbe(
            profile_set=profile_set_for(self._binding_set()),
            gate_config=SafetyGateConfig(resume_guard_us=0, global_min_interval_us=0),
            now=clock.now,
            timestamp_now_us=clock.us,
            static_rec=ScriptedRec(static_batches),
            dyn_rec=ScriptedRec(dyn_batches),
            verbose=verbose,
        )
        self.addCleanup(probe.engine.close)
        return probe

    def test_default_quiet_suppresses_lifecycle_and_status_but_verbose_restores(self) -> None:
        states_and_gestures = [
            ("Started", "OpenPalm"),
            ("Started", "ClosedFist"),
            ("Held", "OpenPalm"),
            ("Held", "ClosedFist"),
            ("Released", "OpenPalm"),
            ("Invalidated", "ClosedFist"),
            ("Started", "OpenPalm"),
        ]
        for verbose in (False, True):
            clock = FakeClock()
            batches = [
                [make_trigger_event(s, g, clock.us() + i * 33_000)]
                for i, (s, g) in enumerate(states_and_gestures)
            ]
            probe = self._make_probe(clock, static_batches=batches, verbose=verbose)
            self.assertEqual(probe.verbose, verbose)
            probe.engine.arm()
            probe.engine.activate()

            with mock.patch.object(probe_mod, "log") as mlog:
                for msg in (
                    status_msg("CameraReady"),
                    status_msg("TrackingOk"),
                    status_msg("TrackingLost"),
                ):
                    self.assertTrue(probe.handle_message(msg))
                for i in range(len(states_and_gestures)):
                    probe.handle_message(packet(clock.us(), [make_hand("OpenPalm")]))
                    clock.advance_us(33_000)

            calls = mlog.call_args_list
            steps = [c.kwargs.get("step") for c in calls]
            if verbose:
                self.assertIn("worker_tracking_status", steps)
            else:
                self.assertNotIn("worker_tracking_status", steps)
            decision_states = [
                c.kwargs.get("event_state")
                for c in calls
                if c.kwargs.get("step") == "action_decision"
            ]
            routine = {"Started", "Held", "Released", "Invalidated"}
            if verbose:
                self.assertTrue(routine.issubset(set(decision_states)))
            else:
                self.assertFalse(routine.intersection(decision_states))
            self.assertEqual(probe.engine.state, ActionEngineState.ACTIVE)

    def test_default_retains_completed_gestures_decisions_and_safety_errors(self) -> None:
        clock = FakeClock()
        t0 = clock.us()
        probe = self._make_probe(
            clock,
            static_batches=[
                [],
                [make_trigger_event("Recognized", "OpenPalm", t0 + 33_000)],
                [make_trigger_event("Recognized", "Pinch", t0 + 66_000)],
            ],
            dyn_batches=[
                [],
                [],
                [],
            ],
        )
        probe.handle_command("arm")
        probe.handle_message(packet(clock.us(), [make_hand("OpenPalm")]))
        clock.advance_us(33_000)
        with mock.patch.object(probe_mod, "log") as mlog:
            probe.handle_command("start")
            self.assertEqual(probe.engine.state, ActionEngineState.ACTIVE)
            probe.handle_message(packet(clock.us(), [make_hand("OpenPalm")]))
            clock.advance_us(33_000)
            probe.handle_message(packet(clock.us(), [make_hand("OpenPalm")]))
        decisions = [
            c.kwargs for c in mlog.call_args_list if c.kwargs.get("step") == "action_decision"
        ]
        sim_states = {
            (c["gesture"], c["event_state"], c["outcome"])
            for c in decisions
            if c["outcome"] == "simulated"
        }
        self.assertIn(("OpenPalm", "Recognized", "simulated"), sim_states)
        self.assertTrue(
            any(c["gesture"] == "Pinch" and c["reason"] == "no_binding" for c in decisions)
        )

        dyn_clock = FakeClock()
        dyn_probe = self._make_probe(
            dyn_clock,
            static_batches=[[]],
            dyn_batches=[[make_trigger_event("Completed", "SwipeRight", dyn_clock.us(), 100_000)]],
        )
        dyn_probe.engine.arm()
        dyn_probe.engine.activate()
        with mock.patch.object(probe_mod, "log") as mlog_dyn:
            dyn_probe.handle_message(packet(dyn_clock.us(), [make_hand("OpenPalm")]))
        dyn_decisions = [
            c.kwargs
            for c in mlog_dyn.call_args_list
            if c.kwargs.get("step") == "action_decision"
        ]
        self.assertTrue(
            any(
                c["event_state"] == "Completed"
                and c["outcome"] == "simulated"
                and c["gesture"] == "SwipeRight"
                for c in dyn_decisions
            )
        )

        gate_probe = ActionProbe()
        self.addCleanup(gate_probe.engine.close)
        with mock.patch.object(probe_mod, "log") as mlog_gate:
            gate_probe.handle_command("arm")
            gate_probe.handle_command("start")
            gate_probe.handle_message(
                packet(10_000_000_000, [make_hand("OpenPalm")])
            )
            gate_probe.handle_command("start")
            gate_probe.handle_command("emergency")
            gate_probe.handle_command("arm")
            gate_probe.handle_message(status_msg("CameraError"))
        gate_steps = [
            (c.args[0], c.kwargs.get("step"), c.kwargs.get("reason"))
            for c in mlog_gate.call_args_list
        ]
        self.assertIn(("WARN", "start", "not_tracking"), gate_steps)
        self.assertTrue(any(s == "emergency_stop" and a == "PASS" for a, s, _ in gate_steps))
        self.assertIn(("WARN", "arm", "emergency_latched"), gate_steps)
        self.assertIn(("FAIL", "worker_fatal_status", None), gate_steps)
        self.assertFalse(any(s == "worker_tracking_status" for _, s, _ in gate_steps))

        warn_probe, wclock, _ = activated_probe(
            (binding("open_click", "OpenPalm", ActionSpec.click("left")),)
        )
        warn_probe.engine.pause()
        warn_probe.static_rec = ScriptedRec(
            [[make_trigger_event("Recognized", "OpenPalm", wclock.us())]]
        )
        self.addCleanup(warn_probe.engine.close)
        with mock.patch.object(probe_mod, "log") as mlog_warn:
            warn_probe.handle_message(packet(wclock.us(), [make_hand("OpenPalm")]))
        self.assertTrue(
            any(
                c.args[0] == "WARN"
                and c.kwargs.get("step") == "action_decision"
                and c.kwargs.get("reason") == "not_active"
                for c in mlog_warn.call_args_list
            )
        )

    def test_quiet_keeps_tracking_state_transitions_and_fatal_shutdown_logs(self) -> None:
        probe, clock, _ = activated_probe(())
        self.addCleanup(probe.engine.close)
        with mock.patch.object(probe_mod, "log") as mlog:
            probe.handle_message(status_msg("TrackingLost"))
            probe.handle_message(untracked_packet(clock.us()))
            clock.advance_us(251_000)
            probe.handle_message(untracked_packet(clock.us()))
            self.assertEqual(probe.engine.state, ActionEngineState.TRACKING_LOST)
            clock.advance_us(33_000)
            probe.handle_message(packet(clock.us(), [make_hand("OpenPalm")]))
            clock.advance_us(33_000)
            probe.handle_message(packet(clock.us(), [make_hand("OpenPalm")]))
            self.assertEqual(probe.engine.state, ActionEngineState.ARMED)
        steps = [c.kwargs.get("step") for c in mlog.call_args_list]
        self.assertNotIn("worker_tracking_status", steps)
        self.assertIn("tracking_lost", steps)
        self.assertIn("tracking_recovered", steps)

        for status, expected_step in (
            ("Shutdown", "worker_shutdown_unexpected"),
            ("CameraError", "worker_fatal_status"),
        ):
            p2, _, _ = activated_probe(())
            self.addCleanup(p2.engine.close)
            with mock.patch.object(probe_mod, "log") as mlog2:
                self.assertFalse(p2.handle_message(status_msg(status)))
            self.assertIn(expected_step, [c.kwargs.get("step") for c in mlog2.call_args_list])
            steps2 = [c.kwargs.get("step") for c in mlog2.call_args_list]
            self.assertNotIn("worker_tracking_status", steps2)

    def test_suppression_predicate_never_filters_warn_fail_or_pass(self) -> None:
        probe = ActionProbe()
        self.addCleanup(probe.engine.close)
        self.assertFalse(probe.verbose)
        self.assertTrue(
            probe._should_suppress(
                "INFO", {"step": "worker_tracking_status", "worker_status": "TrackingOk"}
            )
        )
        for state in ("Started", "Held", "Released", "Invalidated"):
            self.assertTrue(
                probe._should_suppress("INFO", {"step": "action_decision", "event_state": state})
            )
            self.assertTrue(
                probe._should_suppress("INFO", {"step": "gesture_event", "state": state})
            )
            self.assertFalse(
                probe._should_suppress("WARN", {"step": "action_decision", "event_state": state})
            )
            self.assertFalse(
                probe._should_suppress("FAIL", {"step": "action_decision", "event_state": state})
            )
            self.assertFalse(
                probe._should_suppress("PASS", {"step": "action_decision", "event_state": state})
            )
        for state in ("Recognized", "Completed"):
            self.assertFalse(
                probe._should_suppress("INFO", {"step": "action_decision", "event_state": state})
            )
        self.assertFalse(
            probe._should_suppress("INFO", {"step": "tracking_recovered", "state": "ARMED"})
        )
        probe.verbose = True
        self.assertFalse(probe._should_suppress("INFO", {"step": "worker_tracking_status"}))
        self.assertFalse(
            probe._should_suppress("INFO", {"step": "action_decision", "event_state": "Held"})
        )

    def test_filtering_output_never_drops_internal_events_or_decisions(self) -> None:
        base = 10_000_000_000
        s_batches = [
            [
                make_trigger_event("Started", "OpenPalm", base),
                make_trigger_event("Started", "ClosedFist", base),
            ],
            [
                make_trigger_event("Recognized", "OpenPalm", base + 33_000),
                make_trigger_event("Held", "OpenPalm", base + 33_000),
            ],
            [
                make_trigger_event("Held", "ClosedFist", base + 66_000),
                make_trigger_event("Released", "OpenPalm", base + 66_000),
            ],
            [
                make_trigger_event("Invalidated", "ClosedFist", base + 99_000),
                make_trigger_event("Completed", "OpenPalm", base + 99_000),
            ],
        ]
        d_batches = [
            [make_trigger_event("Started", "SwipeRight", base)],
            [],
            [make_trigger_event("Completed", "SwipeRight", base + 66_000, 100_000)],
            [make_trigger_event("Invalidated", "SwipeRight", base + 99_000)],
        ]
        results = []
        for verbose in (False, True):
            clock = FakeClock()
            probe = self._make_probe(
                clock,
                static_batches=[list(b) for b in s_batches],
                dyn_batches=[list(b) for b in d_batches],
                verbose=verbose,
            )
            probe.engine.arm()
            probe.engine.activate()
            real_pe = probe.engine.process_events
            seen_triggers: list = []

            def spy(events, _real=real_pe, _sink=seen_triggers):
                items = list(events)
                _sink.extend(items)
                return _real(items)

            with mock.patch.object(probe_mod, "log") as mlog:
                with mock.patch.object(probe.engine, "process_events", side_effect=spy):
                    for _ in range(4):
                        probe.handle_message(packet(clock.us(), [make_hand("OpenPalm")]))
                        clock.advance_us(33_000)
            logs = [(c.args[0], dict(c.kwargs)) for c in mlog.call_args_list]
            results.append((probe, seen_triggers, logs))

        qp, q_trigs, q_logs = results[0]
        vp, v_trigs, v_logs = results[1]
        q_trig_tuples = [(t.gesture, t.state, t.timestamp_us) for t in q_trigs]
        v_trig_tuples = [(t.gesture, t.state, t.timestamp_us) for t in v_trigs]
        self.assertEqual(q_trig_tuples, v_trig_tuples)
        self.assertTrue(
            {"Started", "Held", "Released", "Invalidated", "Recognized", "Completed"}
            <= {t[1] for t in q_trig_tuples}
        )
        q_audit = [(d.gesture, d.event_state, d.outcome, d.reason) for d in qp.engine.audit_log]
        v_audit = [(d.gesture, d.event_state, d.outcome, d.reason) for d in vp.engine.audit_log]
        self.assertEqual(q_audit, v_audit)
        self.assertIn(("OpenPalm", "Started", "ignored", "not_trigger_state"), q_audit)
        self.assertIn(("ClosedFist", "Invalidated", "ignored", "not_trigger_state"), q_audit)
        self.assertEqual(qp.static_rec.calls, vp.static_rec.calls)
        self.assertEqual(qp.dyn_rec.calls, vp.dyn_rec.calls)
        self.assertEqual(
            [r.binding_id for r in qp.engine.executor.records],
            [r.binding_id for r in vp.engine.executor.records],
        )
        self.assertEqual(len(qp.engine.executor.records), 2)

        q_dec_states = {
            f["event_state"] for _, f in q_logs if f.get("step") == "action_decision"
        }
        v_dec_states = {
            f["event_state"] for _, f in v_logs if f.get("step") == "action_decision"
        }
        self.assertFalse({"Started", "Held", "Released", "Invalidated"} & q_dec_states)
        self.assertTrue({"Started", "Held", "Released", "Invalidated"} <= v_dec_states)
        self.assertIn("Completed", q_dec_states)
        self.assertIn("Recognized", q_dec_states)

        unfiltered: list = []
        process_worker_message(
            status_msg("TrackingOk"),
            qp.static_rec,
            qp.dyn_rec,
            qp.engine,
            emit=lambda s, **f: unfiltered.append((s, f)),
        )
        self.assertTrue(any(f.get("step") == "worker_tracking_status" for _, f in unfiltered))

    def test_verbose_cli_argument_and_main_passthrough(self) -> None:
        self.assertFalse(parse_args([]).verbose)
        self.assertTrue(parse_args(["--verbose"]).verbose)
        for argv, expected in (([], False), (["--verbose"], True)):
            with mock.patch.object(probe_mod, "ActionProbe") as mprobe:
                inst = mprobe.return_value
                inst.run.return_value = 0
                self.assertEqual(main(argv), 0)
                self.assertEqual(mprobe.call_args.kwargs["verbose"], expected)

    def test_non_interactive_harness_keeps_json_only_and_stdin_semantics(self) -> None:
        cases = [
            (["q\n"], 1),
            (["status\n", "arm\n", "quit\n"], 3),
            ([], 1),
        ]
        for lines, expected_reads in cases:
            probe = ActionProbe()
            with LoopHarness(probe, stdin_lines=list(lines)) as h:
                rc = probe.run()
                out = h._stdout.getvalue()
            self.assertEqual(rc, 0)
            self.assertNotIn("PROMPT", out)
            self.assertNotIn("aervyn>", out)
            self.assertNotIn("\x1b", out)
            self.assertEqual(h.fake_stdin.read_calls, expected_reads)
            parsed = [json.loads(line) for line in out.splitlines() if line.strip()]
            self.assertTrue(parsed)
            self.assertTrue(all("status" in item for item in parsed))
            self.assertEqual(parsed[-1]["step"], "summary")
            probe.engine.close()

        probe = ActionProbe()
        with LoopHarness(probe, stdin_lines=["status\n", "q\n"]) as h:
            h.fake_stdin.isatty = lambda: True
            rc = probe.run()
            out = h._stdout.getvalue()
        self.assertEqual(rc, 0)
        self.assertNotIn("aervyn>", out)
        self.assertNotIn("\x1b", out)
        for line in out.splitlines():
            self.assertIsInstance(json.loads(line), dict)
        probe.engine.close()

    def test_interactive_prompt_displayed_and_redrawn_without_threads(self) -> None:
        probe = ActionProbe()
        with LoopHarness(probe, stdin_lines=["status\n", "q\n"]) as h:
            h.fake_stdin.isatty = lambda: True
            h._stdout.isatty = lambda: True
            rc = probe.run()
            out = h._stdout.getvalue()
        self.assertEqual(rc, 0)
        self.assertEqual(out.count("aervyn> "), 2)
        self.assertIn("\naervyn> ", out)
        last_lines = out.rstrip("\n").split("\n")[-2:]
        parsed_last = [json.loads(line) for line in last_lines]
        self.assertEqual([p["step"] for p in parsed_last], ["shutdown", "summary"])
        self.assertFalse(out.endswith("aervyn> "))
        probe.engine.close()

        clock = FakeClock()
        p2 = ActionProbe()
        self.addCleanup(p2.engine.close)
        p2.engine.arm()
        seen_states: list[str] = []

        def plan(call, p, stdin, script):
            if call == 1:
                p.handle_message(status_msg("TrackingLost"))
                p.handle_message(untracked_packet(clock.us()))
                clock.advance_us(251_000)
                p.handle_message(untracked_packet(clock.us()))
                seen_states.append(p.engine.state.value)
            if call == 1:
                return []
            return [stdin]

        with LoopHarness(probe=p2, stdin_lines=["q\n"], select_plan=plan) as h:
            h.fake_stdin.isatty = lambda: True
            h._stdout.isatty = lambda: True
            rc = p2.run()
            out2 = h._stdout.getvalue()
        self.assertEqual(rc, 0)
        self.assertEqual(seen_states, ["TRACKING_LOST"])
        self.assertNotIn("worker_tracking_status", out2)
        self.assertIn('"step": "tracking_lost"', out2)
        idx = out2.index('"step": "tracking_lost"')
        brace_idx = out2.rfind("{", 0, idx)
        line_start = out2.rfind("\n", 0, brace_idx) + 1
        self.assertEqual(out2[line_start:brace_idx], "aervyn> \r\x1b[2K")
        line_end = out2.find("\n", idx)
        self.assertEqual(out2[line_end + 1 : line_end + 1 + len("aervyn> ")], "aervyn> ")
        self.assertEqual(out2.count("aervyn> "), 2)
        self.assertFalse(out2.endswith("aervyn> "))
        last2 = out2.rstrip("\n").split("\n")[-1]
        self.assertEqual(json.loads(last2)["step"], "summary")

    def test_interactive_eof_cleans_prompt_and_no_threading_import(self) -> None:
        probe = ActionProbe()
        with LoopHarness(probe, stdin_lines=[]) as h:
            h.fake_stdin.isatty = lambda: True
            h._stdout.isatty = lambda: True
            rc = probe.run()
            out = h._stdout.getvalue()
        self.assertEqual(rc, 0)
        self.assertEqual(out.count("aervyn> "), 1)
        self.assertFalse(out.endswith("aervyn> "))
        self.assertEqual(json.loads(out.rstrip("\n").split("\n")[-1])["step"], "summary")
        probe.engine.close()

        src = Path(probe_mod.__file__).resolve().read_text(encoding="utf-8")
        self.assertNotIn("import threading", src)
        self.assertNotIn("from threading", src)


class TrackingLossGracePeriodTests(QuietTestCase):
    def _make_probe(
        self,
        bindings=(binding("open_click", "OpenPalm"),),
        *,
        grace_us=250_000,
        static_rec=None,
        dyn_rec=None,
        gate=None,
        start_state=ActionEngineState.ACTIVE,
    ):
        clock = FakeClock()
        cfg = gate if gate is not None else SafetyGateConfig(
            resume_guard_us=0, global_min_interval_us=0
        )
        probe = ActionProbe(
            profile_set=profile_set_for(bindings),
            gate_config=cfg,
            now=clock.now,
            timestamp_now_us=clock.us,
            static_rec=static_rec,
            dyn_rec=dyn_rec,
            tracking_lost_grace_us=grace_us,
        )
        self.addCleanup(probe.engine.close)
        probe.engine.arm()
        if start_state in (ActionEngineState.ACTIVE, ActionEngineState.PAUSED):
            probe.engine.activate()
        if start_state is ActionEngineState.PAUSED:
            probe.engine.pause()
        self.assertEqual(probe.engine.state, start_state)
        return probe, clock

    def test_first_untracked_resets_recognizers_and_blocks_actions(self) -> None:
        fake_s = FakeRec()
        fake_d = FakeRec()
        probe, clock = self._make_probe(static_rec=fake_s, dyn_rec=fake_d)
        hand = make_hand("OpenPalm")
        for _ in range(2):
            probe.handle_message(packet(clock.us(), [hand]))
            clock.advance_us(33_000)
        self.assertEqual(len(fake_s.calls), 2)
        self.assertEqual(fake_s.reset_calls, 0)

        probe.handle_message(untracked_packet(clock.us()))
        self.assertEqual(probe.engine.state, ActionEngineState.ACTIVE)
        self.assertEqual(probe._msg_state["missed"], 1)
        self.assertEqual(probe._msg_state["tracked"], 0)
        self.assertEqual(fake_s.reset_calls, 1)
        self.assertEqual(fake_d.reset_calls, 1)
        self.assertEqual(len(fake_s.calls), 2)

        clock.advance_us(33_000)
        probe.handle_message(untracked_packet(clock.us()))
        self.assertEqual(probe.engine.state, ActionEngineState.ACTIVE)
        self.assertEqual(probe._msg_state["missed"], 2)
        self.assertEqual(fake_s.reset_calls, 1)
        self.assertEqual(fake_d.reset_calls, 1)
        self.assertEqual(len(fake_s.calls), 2)

        armed, aclock = self._make_probe(start_state=ActionEngineState.ARMED)
        armed.handle_message(untracked_packet(aclock.us()))
        self.assertEqual(armed.engine.state, ActionEngineState.ARMED)
        with mock.patch.object(probe_mod, "log") as mlog:
            armed.handle_command("start")
        start_logs = [
            c for c in mlog.call_args_list if c.kwargs.get("step") == "start"
        ]
        self.assertEqual(len(start_logs), 1)
        self.assertFalse(start_logs[0].kwargs["ok"])
        self.assertEqual(start_logs[0].kwargs["reason"], "not_tracking")

        real_p, rclock, rec = activated_probe((binding("open_click", "OpenPalm"),))
        self.addCleanup(real_p.engine.close)
        for _ in range(2):
            real_p.handle_message(packet(rclock.us(), [make_hand("OpenPalm")]))
            rclock.advance_us(33_000)
        self.assertEqual(rec.total_count, 0)
        for _ in range(3):
            real_p.handle_message(untracked_packet(rclock.us()))
            rclock.advance_us(50_000)
        self.assertEqual(real_p.engine.state, ActionEngineState.ACTIVE)
        self.assertEqual(rec.total_count, 0)

    def test_grace_boundary_250ms_vs_250_001ms(self) -> None:
        probe, clock = self._make_probe()
        t0 = clock.us()
        probe.handle_message(untracked_packet(t0))
        self.assertEqual(probe._msg_state["loss_started_us"], t0)
        self.assertEqual(probe._msg_state["loss_started_packet_ts_us"], t0)

        for step in (100_000, 100_000, 50_000):
            clock.advance_us(step)
            probe.handle_message(untracked_packet(clock.us()))
            self.assertEqual(probe.engine.state, ActionEngineState.ACTIVE)
        self.assertEqual(clock.us() - t0, 250_000)

        clock.advance_us(1)
        with mock.patch.object(probe_mod, "log") as mlog:
            probe.handle_message(untracked_packet(clock.us()))
        self.assertEqual(probe.engine.state, ActionEngineState.TRACKING_LOST)
        warns = [
            c.kwargs
            for c in mlog.call_args_list
            if c.kwargs.get("step") == "tracking_lost"
        ]
        self.assertEqual(len(warns), 1)
        self.assertEqual(warns[0]["reason"], "grace_expired")
        self.assertIsNone(probe._msg_state["loss_started_us"])
        self.assertIsNone(probe._msg_state["loss_started_packet_ts_us"])

    def test_within_grace_recovery_keeps_active_and_resets_recognizers(self) -> None:
        probe, clock = self._make_probe()
        rec = probe.engine.executor
        hand = make_hand("OpenPalm")

        probe.handle_message(packet(clock.us(), [hand]))
        clock.advance_us(33_000)
        probe.handle_message(packet(clock.us(), [hand]))
        self.assertEqual(rec.total_count, 0)
        active_since = probe.engine._active_since_mono

        probe.handle_message(untracked_packet(clock.us()))
        self.assertEqual(probe.engine.state, ActionEngineState.ACTIVE)
        clock.advance_us(100_000)
        probe.handle_message(untracked_packet(clock.us()))
        self.assertEqual(probe.engine.state, ActionEngineState.ACTIVE)
        self.assertEqual(rec.total_count, 0)

        clock.advance_us(50_000)
        with mock.patch.object(probe_mod, "log") as mlog:
            probe.handle_message(packet(clock.us(), [hand]))
        self.assertEqual(probe.engine.state, ActionEngineState.ACTIVE)
        self.assertEqual(probe.engine._active_since_mono, active_since)
        self.assertEqual(probe._msg_state["missed"], 0)
        self.assertIsNone(probe._msg_state["loss_started_us"])
        self.assertEqual(rec.total_count, 0, "2 pre-dropout + 1 post-dropout must not be 3")
        rec_logs = [
            c.kwargs
            for c in mlog.call_args_list
            if c.kwargs.get("step") == "tracking_recovered"
        ]
        self.assertEqual(len(rec_logs), 1)
        self.assertTrue(rec_logs[0]["within_grace"])

        clock.advance_us(33_000)
        probe.handle_message(packet(clock.us(), [hand]))
        self.assertEqual(rec.total_count, 0)
        clock.advance_us(33_000)
        probe.handle_message(packet(clock.us(), [hand]))
        self.assertEqual(rec.total_count, 1)
        self.assertEqual(probe.engine.state, ActionEngineState.ACTIVE)

    def test_within_grace_preserves_armed_and_paused_states(self) -> None:
        armed, aclock = self._make_probe(start_state=ActionEngineState.ARMED)
        armed.handle_message(untracked_packet(aclock.us()))
        self.assertEqual(armed.engine.state, ActionEngineState.ARMED)
        aclock.advance_us(50_000)
        armed.handle_message(packet(aclock.us(), [make_hand("OpenPalm")]))
        self.assertEqual(armed.engine.state, ActionEngineState.ARMED)
        self.assertEqual(armed._msg_state["missed"], 0)
        self.assertEqual(armed._msg_state["tracked"], 1)
        armed.handle_command("start")
        self.assertEqual(armed.engine.state, ActionEngineState.ACTIVE)

        paused, pclock = self._make_probe(start_state=ActionEngineState.PAUSED)
        paused.handle_message(untracked_packet(pclock.us()))
        self.assertEqual(paused.engine.state, ActionEngineState.PAUSED)
        pclock.advance_us(50_000)
        paused.handle_message(packet(pclock.us(), [make_hand("OpenPalm")]))
        self.assertEqual(paused.engine.state, ActionEngineState.PAUSED)
        self.assertEqual(paused._msg_state["missed"], 0)
        paused.handle_command("start")
        self.assertEqual(paused.engine.state, ActionEngineState.PAUSED)

    def test_post_grace_expiry_requires_two_tracked_and_explicit_start(self) -> None:
        fake_s = FakeRec()
        fake_d = FakeRec()
        probe, clock = self._make_probe(static_rec=fake_s, dyn_rec=fake_d)
        probe.handle_message(untracked_packet(clock.us()))
        clock.advance_us(130_000)
        probe.handle_message(untracked_packet(clock.us()))
        self.assertEqual(probe.engine.state, ActionEngineState.ACTIVE)
        clock.advance_us(130_000)
        with mock.patch.object(probe_mod, "log") as mlog:
            probe.handle_message(untracked_packet(clock.us()))
        self.assertEqual(probe.engine.state, ActionEngineState.TRACKING_LOST)
        self.assertEqual(probe._msg_state["missed"], 3)
        self.assertIsNone(probe._msg_state["loss_started_us"])
        warns = [
            c.kwargs
            for c in mlog.call_args_list
            if c.kwargs.get("step") == "tracking_lost"
        ]
        self.assertEqual(len(warns), 1)
        self.assertEqual(warns[0]["reason"], "grace_expired")
        self.assertEqual(fake_s.reset_calls, 1)

        probe.handle_command("arm")
        probe.handle_command("start")
        self.assertEqual(probe.engine.state, ActionEngineState.TRACKING_LOST)

        probe.handle_message(packet(clock.us(), [make_hand()]))
        self.assertEqual(probe.engine.state, ActionEngineState.TRACKING_LOST)
        self.assertEqual(probe._msg_state["tracked"], 1)
        self.assertEqual(probe._msg_state["missed"], 0)
        self.assertEqual(len(fake_s.calls), 0)
        probe.handle_command("start")
        self.assertEqual(probe.engine.state, ActionEngineState.TRACKING_LOST)

        probe.handle_message(packet(clock.us(), [make_hand()]))
        self.assertEqual(probe.engine.state, ActionEngineState.ARMED)
        self.assertNotEqual(probe.engine.state, ActionEngineState.ACTIVE)
        self.assertEqual(fake_s.reset_calls, 2)
        self.assertEqual(fake_d.reset_calls, 2)
        self.assertEqual(len(fake_s.calls), 0)

        for _ in range(3):
            probe.handle_message(packet(clock.us(), [make_hand()]))
        self.assertEqual(probe.engine.state, ActionEngineState.ARMED)
        probe.handle_command("start")
        self.assertEqual(probe.engine.state, ActionEngineState.ACTIVE)

    def test_tracked_return_after_grace_expiry_counts_as_recovery_frame_one(self) -> None:
        fake_s = FakeRec()
        fake_d = FakeRec()
        probe, clock = self._make_probe(static_rec=fake_s, dyn_rec=fake_d)
        t0 = clock.us()
        probe.handle_message(untracked_packet(t0))
        self.assertEqual(probe.engine.state, ActionEngineState.ACTIVE)

        clock.advance_us(251_000)
        with mock.patch.object(probe_mod, "log") as mlog:
            probe.handle_message(packet(t0 + 10_000, [make_hand()]))
        self.assertEqual(probe.engine.state, ActionEngineState.TRACKING_LOST)
        self.assertEqual(probe._msg_state["tracked"], 1)
        self.assertEqual(probe._msg_state["missed"], 0)
        self.assertEqual(len(fake_s.calls), 0)
        warns = [
            c.kwargs
            for c in mlog.call_args_list
            if c.kwargs.get("step") == "tracking_lost"
        ]
        self.assertEqual(len(warns), 1)
        self.assertEqual(warns[0]["reason"], "grace_expired")

        probe.handle_message(packet(clock.us(), [make_hand()]))
        self.assertEqual(probe.engine.state, ActionEngineState.ARMED)
        self.assertEqual(probe._msg_state["tracked"], 2)

    def test_invalid_future_nonmonotonic_packet_timestamps_fail_closed(self) -> None:
        bad_values = [True, "100", -1, 2**63, 1.5, None]
        for label, val in [("value_" + str(i), v) for i, v in enumerate(bad_values)] + [
            ("missing_key", object())
        ]:
            with self.subTest(bad=label):
                probe, clock, _ = activated_probe(
                    (binding("open_click", "OpenPalm"),)
                )
                self.addCleanup(probe.engine.close)
                fake_s = FakeRec()
                fake_d = FakeRec()
                st: dict = {}
                t0 = clock.us()
                logs: list = []
                process_worker_message(
                    packet(t0, [make_hand()]), fake_s, fake_d, probe.engine,
                    emit=lambda s, **f: logs.append((s, f)), state=st,
                    now_us=clock.us,
                )
                self.assertEqual(probe.engine.state, ActionEngineState.ACTIVE)
                self.assertEqual(st["last_packet_ts_us"], t0)
                bad = packet(t0, [make_hand()])
                if label == "missing_key":
                    del bad["timestamp_us"]
                else:
                    bad["timestamp_us"] = val
                ok = process_worker_message(
                    bad, fake_s, fake_d, probe.engine,
                    emit=lambda s, **f: logs.append((s, f)), state=st,
                    now_us=clock.us,
                )
                self.assertTrue(ok)
                self.assertEqual(probe.engine.state, ActionEngineState.TRACKING_LOST)
                self.assertEqual(st["last_packet_ts_us"], t0)
                self.assertEqual(st["missed"], 1)
                self.assertEqual(st["tracked"], 0)
                self.assertIsNone(st["loss_started_us"])
                self.assertEqual(fake_s.reset_calls, 1)
                self.assertEqual(len(fake_s.calls), 1)
                warns = [f for _, f in logs if f.get("step") == "tracking_lost"]
                self.assertEqual(len(warns), 1)
                self.assertEqual(warns[0]["reason"], "invalid_timing")

        mono_p, mclock, _ = activated_probe(())
        self.addCleanup(mono_p.engine.close)
        st2: dict = {}
        t0 = mclock.us()
        for ts, advance in ((t0, 0), (t0 + 10_000, 10_000)):
            mclock.advance_us(advance)
            process_worker_message(
                packet(ts, [make_hand()]), FakeRec(), FakeRec(), mono_p.engine,
                emit=lambda *a, **k: None, state=st2, now_us=mclock.us,
            )
        self.assertEqual(st2["last_packet_ts_us"], t0 + 10_000)
        process_worker_message(
            packet(t0 + 5_000, [make_hand()]), FakeRec(), FakeRec(), mono_p.engine,
            emit=lambda *a, **k: None, state=st2, now_us=mclock.us,
        )
        self.assertEqual(mono_p.engine.state, ActionEngineState.TRACKING_LOST)
        self.assertEqual(st2["last_packet_ts_us"], t0 + 10_000)

        for ts, expected_state in (
            (t0 + 250_000, ActionEngineState.ACTIVE),
            (t0 + 250_001, ActionEngineState.TRACKING_LOST),
        ):
            with self.subTest(future_ts=ts):
                fp, fclock, _ = activated_probe(())
                self.addCleanup(fp.engine.close)
                fst: dict = {}
                process_worker_message(
                    packet(ts, [make_hand()]), FakeRec(), FakeRec(), fp.engine,
                    emit=lambda *a, **k: None, state=fst, now_us=fclock.us,
                )
                self.assertEqual(fp.engine.state, expected_state)

        eq_p, eclock, _ = activated_probe(())
        self.addCleanup(eq_p.engine.close)
        est: dict = {}
        for _ in range(3):
            process_worker_message(
                packet(eclock.us(), [make_hand()]), FakeRec(), FakeRec(), eq_p.engine,
                emit=lambda *a, **k: None, state=est, now_us=eclock.us,
            )
        self.assertEqual(eq_p.engine.state, ActionEngineState.ACTIVE)
        self.assertEqual(est["missed"], 0)

        skew_gate = SafetyGateConfig(
            resume_guard_us=0, global_min_interval_us=0, max_future_skew_us=1_000
        )
        sp, sclock, _ = activated_probe((), gate=skew_gate)
        self.addCleanup(sp.engine.close)
        sst: dict = {}
        process_worker_message(
            packet(sclock.us() + 1_000, [make_hand()]), FakeRec(), FakeRec(), sp.engine,
            emit=lambda *a, **k: None, state=sst, now_us=sclock.us,
        )
        self.assertEqual(sp.engine.state, ActionEngineState.ACTIVE)
        process_worker_message(
            packet(sclock.us() + 1_001, [make_hand()]), FakeRec(), FakeRec(), sp.engine,
            emit=lambda *a, **k: None, state=sst, now_us=sclock.us,
        )
        self.assertEqual(sp.engine.state, ActionEngineState.TRACKING_LOST)

    def test_invalid_nonmonotonic_and_raising_processing_clock_fails_closed(self) -> None:
        bad_clocks = [
            ("bool", lambda: True),
            ("negative", lambda: -5),
            ("str", lambda: "123"),
            ("float", lambda: 10.5),
            ("none", lambda: None),
            ("raise", mock.MagicMock(side_effect=RuntimeError("clock boom"))),
        ]
        for label, bad_clock in bad_clocks:
            with self.subTest(clock=label):
                probe, clock, _ = activated_probe(())
                self.addCleanup(probe.engine.close)
                st: dict = {}
                t0 = clock.us()
                logs: list = []
                process_worker_message(
                    packet(t0, [make_hand()]), FakeRec(), FakeRec(), probe.engine,
                    emit=lambda *a, **k: None, state=st, now_us=lambda: t0,
                )
                self.assertEqual(probe.engine.state, ActionEngineState.ACTIVE)
                self.assertEqual(st["last_mono_us"], t0)
                ok = process_worker_message(
                    packet(t0, [make_hand()]), FakeRec(), FakeRec(), probe.engine,
                    emit=lambda s, **f: logs.append((s, f)), state=st,
                    now_us=bad_clock,
                )
                self.assertTrue(ok)
                self.assertEqual(probe.engine.state, ActionEngineState.TRACKING_LOST)
                self.assertEqual(st["last_mono_us"], t0)
                self.assertEqual(st["last_packet_ts_us"], t0)
                warns = [f for _, f in logs if f.get("step") == "tracking_lost"]
                self.assertEqual(len(warns), 1)
                self.assertEqual(warns[0]["reason"], "invalid_timing")

        back_p, bclock, _ = activated_probe(())
        self.addCleanup(back_p.engine.close)
        bst: dict = {}
        t0 = bclock.us()
        process_worker_message(
            packet(t0, [make_hand()]), FakeRec(), FakeRec(), back_p.engine,
            emit=lambda *a, **k: None, state=bst, now_us=lambda: t0,
        )
        process_worker_message(
            packet(t0 + 5_000, [make_hand()]), FakeRec(), FakeRec(), back_p.engine,
            emit=lambda *a, **k: None, state=bst, now_us=lambda: t0 - 1,
        )
        self.assertEqual(back_p.engine.state, ActionEngineState.TRACKING_LOST)
        self.assertEqual(bst["last_mono_us"], t0)
        self.assertEqual(bst["last_packet_ts_us"], t0)

        eng_p, eclock, _ = activated_probe(())
        self.addCleanup(eng_p.engine.close)
        est: dict = {}
        with mock.patch.object(
            eng_p.engine, "_timestamp_now_us", side_effect=RuntimeError("boom")
        ):
            process_worker_message(
                packet(eclock.us(), [make_hand()]), FakeRec(), FakeRec(), eng_p.engine,
                emit=lambda *a, **k: None, state=est,
            )
        self.assertEqual(eng_p.engine.state, ActionEngineState.TRACKING_LOST)

        ok_p, oclock, _ = activated_probe(())
        self.addCleanup(ok_p.engine.close)
        process_worker_message(
            packet(oclock.us(), [make_hand()]), FakeRec(), FakeRec(), ok_p.engine,
            emit=lambda *a, **k: None, state={},
        )
        self.assertEqual(ok_p.engine.state, ActionEngineState.ACTIVE)

    def test_grace_setting_default_override_and_validation(self) -> None:
        default_p = ActionProbe()
        try:
            self.assertEqual(default_p._msg_state["grace_us"], 250_000)
            self.assertEqual(probe_mod.TRACKING_LOST_GRACE_US, 250_000)
        finally:
            default_p.engine.close()
        for good in (0, 50_000, 5_000_000):
            gp = ActionProbe(tracking_lost_grace_us=good)
            try:
                self.assertEqual(gp._msg_state["grace_us"], good)
            finally:
                gp.engine.close()
        for bad in (-1, 5_000_001, True, False, 1.5, "250000", None):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    ActionProbe(tracking_lost_grace_us=bad)

        clock = FakeClock()
        st = {"grace_us": "bad"}
        probe, _, _ = activated_probe(())
        self.addCleanup(probe.engine.close)
        process_worker_message(
            untracked_packet(clock.us()), FakeRec(), FakeRec(), probe.engine,
            emit=lambda *a, **k: None, state=st, now_us=clock.us,
        )
        self.assertEqual(probe.engine.state, ActionEngineState.ACTIVE)

        extra = untracked_packet(clock.us())
        extra["tracking_lost_grace_us"] = 0
        probe.handle_message(extra)
        self.assertEqual(probe.engine.state, ActionEngineState.ACTIVE)

        before = dict(probe._msg_state)
        diag = {
            "type": "DiagnosticSummary",
            "timestamp_us": 999_999_999_999,
            "config": {"tracking_lost_grace_us": 0},
        }
        self.assertTrue(probe.handle_message(diag))
        after = dict(probe._msg_state)
        self.assertEqual(before, after)
        self.assertEqual(probe.engine.state, ActionEngineState.ACTIVE)

    def test_tracking_status_and_loop_drain_behaviour_preserved_with_grace(self) -> None:
        probe, clock = self._make_probe()
        for status in ("TrackingLost", "TrackingOk", "CameraReady"):
            probe.handle_message(status_msg(status))
            self.assertEqual(probe._msg_state["missed"], 0)
            self.assertIsNone(probe._msg_state["loss_started_us"])
            self.assertEqual(probe.engine.state, ActionEngineState.ACTIVE)

        t0 = clock.us()
        probe.handle_message(untracked_packet(t0))
        probe.handle_message(status_msg("TrackingLost"))
        self.assertEqual(probe._msg_state["missed"], 1)
        self.assertEqual(probe._msg_state["loss_started_us"], t0)
        self.assertEqual(probe.engine.state, ActionEngineState.ACTIVE)

        script = [packet(clock.us(), [make_hand("OpenPalm")])]
        with LoopHarness(probe, stdin_lines=["q\n"], stream_script=script) as h:
            rc = probe.run()
        self.assertEqual(rc, 0)
        self.assertEqual(probe.exit_code, 0)
        self.assertEqual(probe.engine.state, ActionEngineState.ACTIVE)
        self.assertEqual(probe._msg_state["missed"], 0)
        self.assertEqual(h.parent_sends(), [{"type": "Shutdown", "seq": 1}])

        p_err, _, _ = activated_probe(())
        self.addCleanup(p_err.engine.close)
        self.assertFalse(p_err.handle_message(status_msg("CameraError")))
        self.assertEqual(p_err.engine.state, ActionEngineState.ERROR)

        p_sd, _, _ = activated_probe(())
        self.addCleanup(p_sd.engine.close)
        self.assertFalse(p_sd.handle_message(status_msg("Shutdown")))
        self.assertTrue(p_sd.engine.emergency_latched)
        self.assertEqual(p_sd.engine.state, ActionEngineState.PAUSED)

    def test_buffered_packets_over_250ms_capture_apart_do_not_preserve_active(self) -> None:
        fake_s = FakeRec()
        fake_d = FakeRec()
        probe, clock = self._make_probe(static_rec=fake_s, dyn_rec=fake_d)
        t0 = clock.us()
        probe.handle_message(packet(t0 - 500_000, [make_hand()]))
        self.assertEqual(probe.engine.state, ActionEngineState.ACTIVE)
        self.assertEqual(len(fake_s.calls), 1)

        clock.advance_us(5_000)
        with mock.patch.object(probe_mod, "log") as mlog:
            probe.handle_message(packet(t0 - 200_000, [make_hand()]))
        self.assertEqual(probe.engine.state, ActionEngineState.TRACKING_LOST)
        self.assertEqual(probe._msg_state["tracked"], 1)
        self.assertEqual(probe._msg_state["missed"], 0)
        self.assertEqual(len(fake_s.calls), 1)
        warns = [
            c.kwargs
            for c in mlog.call_args_list
            if c.kwargs.get("step") == "tracking_lost"
        ]
        self.assertEqual(len(warns), 1)
        self.assertEqual(warns[0]["reason"], "packet_gap")

        probe.handle_command("start")
        self.assertEqual(probe.engine.state, ActionEngineState.TRACKING_LOST)
        clock.advance_us(33_000)
        probe.handle_message(packet(t0 - 167_000, [make_hand()]))
        self.assertEqual(probe.engine.state, ActionEngineState.ARMED)
        probe.handle_command("start")
        self.assertEqual(probe.engine.state, ActionEngineState.ACTIVE)

    def test_tracked_after_250ms_packet_silence_without_untracked_requires_full_recovery(self) -> None:
        fake_s = FakeRec()
        exact_p, eclock = self._make_probe(static_rec=fake_s, dyn_rec=FakeRec())
        eclock.advance_us(33_000)
        exact_p.handle_message(packet(eclock.us(), [make_hand()]))
        eclock.advance_us(250_000)
        exact_p.handle_message(packet(eclock.us(), [make_hand()]))
        self.assertEqual(exact_p.engine.state, ActionEngineState.ACTIVE)
        self.assertEqual(len(fake_s.calls), 2)
        self.assertIsNone(exact_p._msg_state["loss_started_us"])

        fake_s2 = FakeRec()
        probe, clock = self._make_probe(static_rec=fake_s2, dyn_rec=FakeRec())
        probe.handle_message(packet(clock.us(), [make_hand()]))
        self.assertEqual(probe.engine.state, ActionEngineState.ACTIVE)
        self.assertEqual(len(fake_s2.calls), 1)
        self.assertEqual(probe._msg_state["missed"], 0)

        clock.advance_us(250_001)
        with mock.patch.object(probe_mod, "log") as mlog:
            probe.handle_message(packet(clock.us(), [make_hand()]))
        self.assertEqual(probe.engine.state, ActionEngineState.TRACKING_LOST)
        self.assertEqual(probe._msg_state["tracked"], 1)
        self.assertEqual(probe._msg_state["missed"], 0)
        self.assertEqual(len(fake_s2.calls), 1)
        warns = [
            c.kwargs
            for c in mlog.call_args_list
            if c.kwargs.get("step") == "tracking_lost"
        ]
        self.assertEqual(len(warns), 1)
        self.assertEqual(warns[0]["reason"], "packet_gap")

        probe.handle_command("start")
        self.assertEqual(probe.engine.state, ActionEngineState.TRACKING_LOST)
        clock.advance_us(33_000)
        probe.handle_message(packet(clock.us(), [make_hand()]))
        self.assertEqual(probe.engine.state, ActionEngineState.ARMED)
        self.assertNotEqual(probe.engine.state, ActionEngineState.ACTIVE)
        for _ in range(3):
            probe.handle_message(packet(clock.us(), [make_hand()]))
        self.assertEqual(probe.engine.state, ActionEngineState.ARMED)
        probe.handle_command("start")
        self.assertEqual(probe.engine.state, ActionEngineState.ACTIVE)

    def test_tracked_silence_gap_during_tracking_lost_recovery_resets_consecutive_count(self) -> None:
        fake_s = FakeRec()
        probe, clock = self._make_probe(static_rec=fake_s, dyn_rec=FakeRec())
        probe.engine.mark_tracking_lost()
        self.assertEqual(probe.engine.state, ActionEngineState.TRACKING_LOST)

        probe.handle_message(packet(clock.us(), [make_hand()]))
        self.assertEqual(probe._msg_state["tracked"], 1)
        self.assertEqual(probe.engine.state, ActionEngineState.TRACKING_LOST)

        clock.advance_us(300_000)
        probe.handle_message(packet(clock.us(), [make_hand()]))
        self.assertEqual(probe._msg_state["tracked"], 1)
        self.assertEqual(probe._msg_state["missed"], 0)
        self.assertEqual(probe.engine.state, ActionEngineState.TRACKING_LOST)

        clock.advance_us(33_000)
        probe.handle_message(packet(clock.us(), [make_hand()]))
        self.assertEqual(probe._msg_state["tracked"], 2)
        self.assertEqual(probe.engine.state, ActionEngineState.ARMED)

    def test_grace_expiry_uses_larger_of_processing_and_packet_elapsed(self) -> None:
        probe_a, clock_a = self._make_probe()
        t0 = clock_a.us()
        probe_a.handle_message(untracked_packet(t0 - 500_000))
        clock_a.advance_us(5_000)
        probe_a.handle_message(untracked_packet(t0 - 370_000))
        self.assertEqual(probe_a.engine.state, ActionEngineState.ACTIVE)
        clock_a.advance_us(5_000)
        with mock.patch.object(probe_mod, "log") as mlog_a:
            probe_a.handle_message(untracked_packet(t0 - 240_000))
        self.assertEqual(probe_a.engine.state, ActionEngineState.TRACKING_LOST)
        warns_a = [
            c.kwargs
            for c in mlog_a.call_args_list
            if c.kwargs.get("step") == "tracking_lost"
        ]
        self.assertEqual(warns_a[-1]["reason"], "grace_expired")

        probe_b, clock_b = self._make_probe()
        t0b = clock_b.us()
        probe_b.handle_message(untracked_packet(t0b))
        clock_b.advance_us(125_000)
        probe_b.handle_message(untracked_packet(t0b + 10_000))
        self.assertEqual(probe_b.engine.state, ActionEngineState.ACTIVE)
        clock_b.advance_us(125_001)
        with mock.patch.object(probe_mod, "log") as mlog_b:
            probe_b.handle_message(untracked_packet(t0b + 20_000))
        self.assertEqual(probe_b.engine.state, ActionEngineState.TRACKING_LOST)
        warns_b = [
            c.kwargs
            for c in mlog_b.call_args_list
            if c.kwargs.get("step") == "tracking_lost"
        ]
        self.assertEqual(warns_b[-1]["reason"], "grace_expired")

    def test_gap_loss_in_paused_preserves_pause_and_blocks_start(self) -> None:
        fake_s = FakeRec()
        probe, clock = self._make_probe(
            static_rec=fake_s, dyn_rec=FakeRec(), start_state=ActionEngineState.PAUSED
        )
        probe.handle_message(packet(clock.us(), [make_hand()]))
        self.assertEqual(probe._msg_state["tracked"], 1)
        self.assertEqual(probe.engine.state, ActionEngineState.PAUSED)

        clock.advance_us(300_000)
        with mock.patch.object(probe_mod, "log") as mlog:
            probe.handle_message(packet(clock.us(), [make_hand()]))
        self.assertEqual(probe.engine.state, ActionEngineState.PAUSED)
        self.assertEqual(probe._msg_state["tracked"], 0)
        self.assertEqual(probe._msg_state["missed"], 1)
        self.assertIsNone(probe._msg_state["loss_started_us"])
        warns = [
            c for c in mlog.call_args_list if c.kwargs.get("step") == "tracking_lost"
        ]
        self.assertEqual(warns, [])
        resets_after_gap = fake_s.reset_calls

        probe.handle_command("start")
        self.assertEqual(probe.engine.state, ActionEngineState.PAUSED)
        for _ in range(3):
            clock.advance_us(33_000)
            probe.handle_message(untracked_packet(clock.us()))
            self.assertEqual(probe.engine.state, ActionEngineState.PAUSED)
        self.assertEqual(fake_s.reset_calls, resets_after_gap)

    def test_zero_grace_first_untracked_immediately_enters_tracking_lost(self) -> None:
        for state in (ActionEngineState.ACTIVE, ActionEngineState.ARMED):
            with self.subTest(start_state=state):
                fake_s = FakeRec()
                fake_d = FakeRec()
                probe, clock = self._make_probe(
                    grace_us=0, static_rec=fake_s, dyn_rec=fake_d, start_state=state
                )
                probe.handle_message(packet(clock.us(), [make_hand()]))
                self.assertEqual(probe.engine.state, state)
                self.assertEqual(probe._msg_state["missed"], 0)
                calls_before = len(fake_s.calls)

                with mock.patch.object(probe_mod, "log") as mlog:
                    probe.handle_message(untracked_packet(clock.us()))
                    for _ in range(3):
                        clock.advance_us(33_000)
                        probe.handle_message(untracked_packet(clock.us()))
                self.assertEqual(probe.engine.state, ActionEngineState.TRACKING_LOST)
                self.assertIsNone(probe._msg_state["loss_started_us"])
                self.assertIsNone(probe._msg_state["loss_started_packet_ts_us"])
                self.assertEqual(fake_s.reset_calls, 1)
                self.assertEqual(fake_d.reset_calls, 1)
                self.assertEqual(len(fake_s.calls), calls_before)
                warns = [
                    c for c in mlog.call_args_list
                    if c.kwargs.get("step") == "tracking_lost"
                ]
                self.assertEqual(len(warns), 1)

                probe.handle_message(packet(clock.us(), [make_hand()]))
                self.assertEqual(probe.engine.state, ActionEngineState.TRACKING_LOST)
                probe.handle_message(packet(clock.us(), [make_hand()]))
                self.assertEqual(probe.engine.state, ActionEngineState.ARMED)
                probe.handle_command("start")
                self.assertEqual(probe.engine.state, ActionEngineState.ACTIVE)

        direct_p, dclock, _ = activated_probe(())
        self.addCleanup(direct_p.engine.close)
        process_worker_message(
            untracked_packet(dclock.us()), FakeRec(), FakeRec(), direct_p.engine,
            emit=lambda *a, **k: None, state={"grace_us": 0}, now_us=dclock.us,
        )
        self.assertEqual(direct_p.engine.state, ActionEngineState.TRACKING_LOST)

    def test_zero_grace_consecutive_tracked_packets_never_lose_tracking(self) -> None:
        fake_s = FakeRec()
        fake_d = FakeRec()
        probe, clock = self._make_probe(grace_us=0, static_rec=fake_s, dyn_rec=fake_d)
        intervals = [33_000] * 10 + [0, 0] + [100_000] * 3 + [250_000]
        with mock.patch.object(probe_mod, "log") as mlog:
            for dt in intervals:
                clock.advance_us(dt)
                probe.handle_message(packet(clock.us(), [make_hand()]))
                self.assertEqual(probe.engine.state, ActionEngineState.ACTIVE)
                self.assertIsNone(probe._msg_state["loss_started_us"])
                self.assertIsNone(probe._msg_state["loss_started_packet_ts_us"])
                self.assertEqual(probe._msg_state["missed"], 0)
        self.assertEqual(len(fake_s.calls), len(intervals))
        self.assertEqual(fake_s.reset_calls, 0)
        warns = [
            c for c in mlog.call_args_list if c.kwargs.get("step") == "tracking_lost"
        ]
        self.assertEqual(warns, [])

    def test_zero_grace_packet_silence_timeout_remains_250ms(self) -> None:
        fake_s = FakeRec()
        exact_p, eclock = self._make_probe(
            grace_us=0, static_rec=fake_s, dyn_rec=FakeRec()
        )
        exact_p.handle_message(packet(eclock.us(), [make_hand()]))
        eclock.advance_us(250_000)
        exact_p.handle_message(packet(eclock.us(), [make_hand()]))
        self.assertEqual(exact_p.engine.state, ActionEngineState.ACTIVE)
        self.assertEqual(len(fake_s.calls), 2)

        exact_p.handle_message(untracked_packet(eclock.us()))
        self.assertEqual(exact_p.engine.state, ActionEngineState.TRACKING_LOST)

        fake_s2 = FakeRec()
        probe, clock = self._make_probe(
            grace_us=0, static_rec=fake_s2, dyn_rec=FakeRec()
        )
        probe.handle_message(packet(clock.us(), [make_hand()]))
        clock.advance_us(250_001)
        with mock.patch.object(probe_mod, "log") as mlog:
            probe.handle_message(packet(clock.us(), [make_hand()]))
        self.assertEqual(probe.engine.state, ActionEngineState.TRACKING_LOST)
        self.assertEqual(probe._msg_state["tracked"], 1)
        self.assertEqual(probe._msg_state["missed"], 0)
        self.assertEqual(len(fake_s2.calls), 1)
        warns = [
            c.kwargs
            for c in mlog.call_args_list
            if c.kwargs.get("step") == "tracking_lost"
        ]
        self.assertEqual(warns[0]["reason"], "packet_gap")

        probe.handle_command("start")
        self.assertEqual(probe.engine.state, ActionEngineState.TRACKING_LOST)
        probe.handle_message(packet(clock.us(), [make_hand()]))
        self.assertEqual(probe.engine.state, ActionEngineState.ARMED)
        self.assertNotEqual(probe.engine.state, ActionEngineState.ACTIVE)
        probe.handle_command("start")
        self.assertEqual(probe.engine.state, ActionEngineState.ACTIVE)

    def test_positive_custom_grace_retains_grace_and_gap_semantics(self) -> None:
        probe_a, clock_a = self._make_probe(grace_us=50_000)
        probe_a.handle_message(untracked_packet(clock_a.us()))
        for _ in range(2):
            clock_a.advance_us(20_000)
            probe_a.handle_message(untracked_packet(clock_a.us()))
        self.assertEqual(probe_a.engine.state, ActionEngineState.ACTIVE)
        clock_a.advance_us(10_000)
        probe_a.handle_message(packet(clock_a.us(), [make_hand()]))
        self.assertEqual(probe_a.engine.state, ActionEngineState.ACTIVE)
        self.assertEqual(probe_a._msg_state["missed"], 0)

        probe_b, clock_b = self._make_probe(grace_us=50_000)
        probe_b.handle_message(untracked_packet(clock_b.us()))
        for step in (20_000, 20_000):
            clock_b.advance_us(step)
            probe_b.handle_message(untracked_packet(clock_b.us()))
        self.assertEqual(probe_b.engine.state, ActionEngineState.ACTIVE)
        clock_b.advance_us(20_000)
        with mock.patch.object(probe_mod, "log") as mlog_b:
            probe_b.handle_message(untracked_packet(clock_b.us()))
        self.assertEqual(probe_b.engine.state, ActionEngineState.TRACKING_LOST)
        warns_b = [
            c.kwargs
            for c in mlog_b.call_args_list
            if c.kwargs.get("step") == "tracking_lost"
        ]
        self.assertEqual(warns_b[-1]["reason"], "grace_expired")

        fake_c = FakeRec()
        probe_c, clock_c = self._make_probe(grace_us=50_000, static_rec=fake_c)
        probe_c.handle_message(packet(clock_c.us(), [make_hand()]))
        clock_c.advance_us(50_000)
        probe_c.handle_message(packet(clock_c.us(), [make_hand()]))
        self.assertEqual(probe_c.engine.state, ActionEngineState.ACTIVE)
        self.assertEqual(len(fake_c.calls), 2)

        clock_c.advance_us(50_001)
        with mock.patch.object(probe_mod, "log") as mlog_c:
            probe_c.handle_message(packet(clock_c.us(), [make_hand()]))
        self.assertEqual(probe_c.engine.state, ActionEngineState.TRACKING_LOST)
        self.assertEqual(probe_c._msg_state["tracked"], 1)
        self.assertEqual(len(fake_c.calls), 2)
        warns_c = [
            c.kwargs
            for c in mlog_c.call_args_list
            if c.kwargs.get("step") == "tracking_lost"
        ]
        self.assertEqual(warns_c[-1]["reason"], "packet_gap")
        probe_c.handle_message(packet(clock_c.us(), [make_hand()]))
        self.assertEqual(probe_c.engine.state, ActionEngineState.ARMED)
        probe_c.handle_command("start")
        self.assertEqual(probe_c.engine.state, ActionEngineState.ACTIVE)

        zero_p, zclock = self._make_probe(grace_us=0)
        zero_p.handle_message(packet(zclock.us(), [make_hand()]))
        zclock.advance_us(50_001)
        zero_p.handle_message(packet(zclock.us(), [make_hand()]))
        self.assertEqual(zero_p.engine.state, ActionEngineState.ACTIVE)


class MainAndArgsTests(QuietTestCase):
    def test_parse_args_flags(self) -> None:
        args = parse_args([])
        self.assertIsNone(args.profiles)
        self.assertEqual(args.profile, "default")
        self.assertFalse(args.global_hotkey)
        self.assertFalse(args.allow_missing_hotkey)

        args2 = parse_args(
            [
                "--profiles",
                "/tmp/x.json",
                "--profile",
                "media",
                "--global-hotkey",
                "--allow-missing-hotkey",
            ]
        )
        self.assertEqual(args2.profiles, "/tmp/x.json")
        self.assertEqual(args2.profile, "media")
        self.assertTrue(args2.global_hotkey)
        self.assertTrue(args2.allow_missing_hotkey)

    def test_main_invalid_profiles_or_profile_exit_2_without_probe(self) -> None:
        with mock.patch.object(probe_mod, "ActionProbe") as mprobe:
            self.assertEqual(main(["--profiles", "/nonexistent_dir/nope.json"]), 2)
            mprobe.assert_not_called()
        with mock.patch.object(probe_mod, "ActionProbe") as mprobe2:
            self.assertEqual(main(["--profile", "does_not_exist"]), 2)
            mprobe2.assert_not_called()

    def test_main_valid_invokes_probe_run(self) -> None:
        with mock.patch.object(probe_mod, "ActionProbe") as mprobe:
            inst = mprobe.return_value
            inst.run.return_value = 0
            rc = main(["--profile", "media", "--global-hotkey"])
            self.assertEqual(rc, 0)
            self.assertTrue(mprobe.called)
            kwargs = mprobe.call_args.kwargs
            self.assertEqual(kwargs["initial_profile"], "media")
            self.assertTrue(kwargs["global_hotkey"])
            self.assertEqual(kwargs["profile_set"].active_profile, "default")
            inst.run.assert_called_once_with()


class FakeDispatcher:
    is_async = True

    def __init__(self, *, dispatch_id: str = "d00000001") -> None:
        self.dispatch_id = dispatch_id
        self.readiness = ReadinessState.READY
        self.backend_invalidated = False
        self.outstanding = 0
        self.in_flight = False
        self.dropped_count = 0
        self.dropout_epoch = 0
        self.state_cancel_epoch = 0
        self.dropout_reasons: list[str] = []
        self.state_reasons: list[str] = []
        self.completions: list[DispatchCompletion] = []
        self.released: list[str] = []
        self.refreshes = 0
        self.fatal_latch: tuple[str, str, str] | None = None
        self.intents: list[object] = []

    def capabilities(self) -> frozenset[str]:
        return frozenset({"media.command"})

    def execute(self, intent, *, engine_epoch: int | None = None) -> ActionResult:
        self.intents.append((intent, engine_epoch))
        self.outstanding += 1
        return ActionResult(ok=True, simulated=False, detail="queued", dispatch_id=self.dispatch_id)

    def refresh_capabilities(self) -> BaseException | None:
        return None

    def close(self) -> None:
        return None

    def invalidate_tracking_dropout(self, reason: str = "tracking_dropout") -> None:
        self.dropout_epoch += 1
        self.dropout_reasons.append(reason)

    def invalidate_engine_state(self, reason: str = "engine_state") -> None:
        self.state_cancel_epoch += 1
        self.state_reasons.append(reason)

    def drain_completions(self) -> list[DispatchCompletion]:
        out = list(self.completions)
        self.completions.clear()
        return out

    def take_fatal_latch(self) -> tuple[str, str, str] | None:
        latch = self.fatal_latch
        self.fatal_latch = None
        return latch

    def release_credit(self, job_id: str) -> bool:
        self.released.append(job_id)
        self.outstanding = max(0, self.outstanding - 1)
        return True

    def submit_refresh(self) -> ActionResult:
        self.refreshes += 1
        return ActionResult(ok=True, simulated=False, detail="queued", dispatch_id="r1")


class AsyncPhase2cIntegrationTests(QuietTestCase):
    def _make_async_probe(self) -> tuple[ActionProbe, FakeClock, FakeDispatcher]:
        clock = FakeClock()
        dispatcher = FakeDispatcher()
        probe = ActionProbe(
            profile_set=profile_set_for(
                (binding("m1", "OpenPalm", ActionSpec.media_command("play_pause")),)
            ),
            gate_config=SafetyGateConfig(resume_guard_us=0, global_min_interval_us=0),
            now=clock.now,
            timestamp_now_us=clock.us,
            dispatcher=dispatcher,
            executor_mode="mpris",
            real_mpris=True,
        )
        probe.engine.arm()
        probe.engine.activate()
        return probe, clock, dispatcher

    @staticmethod
    def _fire_open_palm(probe: ActionProbe, clock: FakeClock) -> None:
        hand = make_hand("OpenPalm")
        for _ in range(10):
            process_worker_message(
                packet(clock.us(), [hand]),
                probe.static_rec,
                probe.dyn_rec,
                probe.engine,
                state=probe._msg_state,
            )
            clock.advance_us(33_000)

    def test_first_untracked_invalidates_and_marker_clears_on_within_grace(self) -> None:
        probe, clock, dispatcher = self._make_async_probe()
        self._fire_open_palm(probe, clock)
        self.assertEqual(probe.engine.pending_dispatch_count, 1)
        hand = make_hand("OpenPalm")
        self.assertEqual(dispatcher.dropout_epoch, 0)
        clock.advance_us(33_000)
        self.assertTrue(process_worker_message(untracked_packet(clock.us()), probe.static_rec,
                                               probe.dyn_rec, probe.engine,
                                               state=probe._msg_state))
        self.assertEqual(probe.engine.state, ActionEngineState.ACTIVE)
        self.assertTrue(probe._msg_state["dispatch_invalidated"])
        self.assertEqual(dispatcher.dropout_epoch, 1)
        self.assertEqual(dispatcher.dropout_reasons, ["tracking_dropout"])
        clock.advance_us(50_000)
        self.assertTrue(process_worker_message(untracked_packet(clock.us()), probe.static_rec,
                                               probe.dyn_rec, probe.engine,
                                               state=probe._msg_state))
        self.assertEqual(dispatcher.dropout_epoch, 1)
        clock.advance_us(33_000)
        self.assertTrue(process_worker_message(packet(clock.us(), [hand]), probe.static_rec,
                                               probe.dyn_rec, probe.engine,
                                               state=probe._msg_state))
        self.assertFalse(probe._msg_state["dispatch_invalidated"])
        self.assertEqual(probe.engine.state, ActionEngineState.ACTIVE)
        self.assertEqual(dispatcher.dropout_epoch, 1)

    def test_prolonged_dropout_recovery_preserves_dropout_epoch(self) -> None:
        probe, clock, dispatcher = self._make_async_probe()
        for _ in range(3):
            self.assertTrue(process_worker_message(untracked_packet(clock.us()), probe.static_rec,
                                                   probe.dyn_rec, probe.engine,
                                                   state=probe._msg_state))
            clock.advance_us(130_000)
        self.assertEqual(probe.engine.state, ActionEngineState.TRACKING_LOST)
        self.assertTrue(probe._msg_state["dispatch_invalidated"])
        epoch = dispatcher.dropout_epoch
        self.assertGreaterEqual(epoch, 1)
        for _ in range(2):
            self.assertTrue(process_worker_message(packet(clock.us(), [make_hand()]),
                                                   probe.static_rec, probe.dyn_rec,
                                                   probe.engine, state=probe._msg_state))
        self.assertEqual(probe.engine.state, ActionEngineState.ARMED)
        self.assertFalse(probe._msg_state["dispatch_invalidated"])
        self.assertEqual(dispatcher.dropout_epoch, epoch)

    def test_drain_completions_releases_credit_and_handles_fatal_latch(self) -> None:
        probe, clock, dispatcher = self._make_async_probe()
        self._fire_open_palm(probe, clock)
        self.assertEqual(probe.engine.pending_dispatch_count, 1)
        dispatcher.completions.append(
            DispatchCompletion(
                job_id="d00000001",
                kind=DispatchKind.ACTION,
                intent=None,
                epoch=probe.engine.dispatch_epoch,
                result_or_exc=ActionResult(ok=True, simulated=False, detail="played"),
            )
        )
        probe._drain_completions()
        self.assertEqual(probe.engine.pending_dispatch_count, 0)
        self.assertEqual(dispatcher.released, ["d00000001"])
        self.assertEqual(dispatcher.outstanding, 0)
        probe.engine.activate()
        dispatcher.fatal_latch = ("", "completion_queue_full", "QueueFull")
        probe._drain_completions()
        self.assertEqual(probe.engine.state, ActionEngineState.PAUSED)
        self.assertTrue(probe.engine.executor_backend_invalidated)
        self.assertIsNone(dispatcher.fatal_latch)

    def test_real_mpris_readiness_gate_status_and_refresh_command(self) -> None:
        probe, _clock, dispatcher = self._make_async_probe()
        self.assertFalse(probe.status_snapshot()["simulated_only"])
        self.assertEqual(probe.status_snapshot()["executor_mode"], "mpris")
        self.assertEqual(probe.status_snapshot()["readiness"], "ready")
        gate_probe = ActionProbe(
            profile_set=profile_set_for(
                (binding("m1", "OpenPalm", ActionSpec.media_command("play_pause")),)
            ),
            gate_config=SafetyGateConfig(resume_guard_us=0, global_min_interval_us=0),
            now=_clock.now,
            timestamp_now_us=_clock.us,
            dispatcher=dispatcher,
            executor_mode="mpris",
            real_mpris=True,
        )
        dispatcher.readiness = ReadinessState.FAILED
        with mock.patch.object(probe_mod, "log") as mlog:
            gate_probe.handle_command("arm")
        warns = [
            c.kwargs for c in mlog.call_args_list if c.kwargs.get("step") == "arm"
        ]
        self.assertEqual(len(warns), 1)
        self.assertEqual(warns[0]["reason"], "executor_not_ready")
        self.assertEqual(gate_probe.engine.state, ActionEngineState.INITIALIZING)
        dispatcher.readiness = ReadinessState.READY
        gate_probe.handle_command("arm")
        self.assertEqual(gate_probe.engine.state, ActionEngineState.ARMED)
        self.assertTrue(probe.handle_command("mpris_refresh"))
        self.assertEqual(dispatcher.refreshes, 1)

    def test_cli_mpris_options_and_validation(self) -> None:
        args = parse_args(
            [
                "--executor",
                "mpris",
                "--real-mpris",
                "--mpris-player-bus",
                "org.mpris.MediaPlayer2.chromium.instance1836121",
                "--mpris-player-identity",
                "Chrome",
                "--mpris-volume-step",
                "0.1",
                "--mpris-dispatch-queue-size",
                "4",
                "--mpris-dispatch-max-wait-s",
                "0.3",
            ]
        )
        self.assertEqual(args.executor, "mpris")
        self.assertTrue(args.real_mpris)
        self.assertEqual(args.mpris_player_bus, "org.mpris.MediaPlayer2.chromium.instance1836121")
        self.assertEqual(args.mpris_player_identity, "Chrome")
        self.assertEqual(args.mpris_volume_step, 0.1)
        self.assertEqual(args.mpris_dispatch_queue_size, 4)
        self.assertEqual(args.mpris_dispatch_max_wait_s, 0.3)
        self.assertEqual(main(["--real-mpris"]), 2)
        self.assertEqual(main(["--executor", "mpris", "--mpris-dispatch-queue-size", "0"]), 2)
        self.assertEqual(main(["--executor", "mpris", "--mpris-dispatch-max-wait-s", "0"]), 2)
        self.assertEqual(main(["--executor", "mpris", "--mpris-volume-step", "2"]), 2)

    def test_real_dispatcher_in_probe_drain_and_cleanup(self) -> None:
        clock = FakeClock()
        block = threading.Event()
        started = threading.Event()

        class BlockingExecutor:
            def capabilities(self):
                return frozenset({"media.command"})

            def refresh_capabilities(self):
                return None

            def execute(self, intent, *, engine_epoch=None):
                started.set()
                block.wait(2.0)
                return ActionResult(ok=True, simulated=False, detail="played")

            def close(self):
                return None

        real = AsyncActionDispatcher(lambda: BlockingExecutor(), max_outstanding=4)
        probe = ActionProbe(
            profile_set=profile_set_for(
                (binding("m1", "OpenPalm", ActionSpec.media_command("play_pause")),)
            ),
            gate_config=SafetyGateConfig(resume_guard_us=0, global_min_interval_us=0),
            now=clock.now,
            timestamp_now_us=clock.us,
            dispatcher=real,
            executor_mode="mpris",
            real_mpris=True,
        )
        probe.engine.arm()
        probe.engine.activate()
        self.assertTrue(real.start())
        self.addCleanup(block.set)
        self.addCleanup(probe.cleanup)
        deadline = time.monotonic() + 2.0
        while real.readiness is not ReadinessState.READY and time.monotonic() < deadline:
            time.sleep(0.002)
        self.assertEqual(real.readiness, ReadinessState.READY)
        self._fire_open_palm(probe, clock)
        self.assertTrue(started.wait(2.0))
        self.assertEqual(probe.engine.pending_dispatch_count, 1)
        self.assertEqual(real.outstanding, 1)
        self.assertEqual(real.dropped_count, 0)
        block.set()
        deadline = time.monotonic() + 2.0
        while probe.engine.pending_dispatch_count and time.monotonic() < deadline:
            probe._drain_completions()
            time.sleep(0.002)
        self.assertEqual(probe.engine.pending_dispatch_count, 0)
        self.assertEqual(real.outstanding, 0)
        self.assertEqual(probe.status_snapshot()["readiness"], "ready")


if __name__ == "__main__":
    unittest.main()

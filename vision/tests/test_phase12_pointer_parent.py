import io
import os
import sys
import unittest
from unittest import mock

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from pointer_control import ControlState, PointerController, NullPointerAdapter
import phase12_pointer_parent as parent
import phase12_pointer_probe as probe_module


class FakeClock:
    def __init__(self, start=1000.0):
        self.t = start

    def now(self):
        return self.t

    def advance(self, dt):
        self.t += dt

    def us(self):
        return int(self.now() * 1_000_000)


class FakeWatchdog:
    def __init__(self):
        self.items = {}
        self.cancelled = []
        self.next_id = 1

    def schedule(self, seconds, callback):
        handle = self.next_id
        self.next_id += 1
        self.items[handle] = (seconds, callback)
        return handle

    def cancel(self, source_id):
        self.cancelled.append(source_id)
        self.items.pop(source_id, None)

    def fire_all(self):
        for handle, (_, callback) in list(self.items.items()):
            self.items.pop(handle, None)
            callback()


class FakePortalResponse:
    def __init__(self, code=0, results=None):
        self.code = code
        self.results = results or {}


class FakeRemoteState:
    available_device_types = 2
    version = 2


class FakeBackend:
    def __init__(self):
        self.notify_calls = []

    def get_remote_desktop_properties(self):
        return FakeRemoteState()

    def create_remote_desktop_session(self):
        return "/org/freedesktop/portal/desktop/session/fake"

    def select_pointer_devices(self, session_handle):
        return FakePortalResponse(code=0, results={})

    def start_remote_desktop(self, session_handle):
        return FakePortalResponse(code=0, results={"devices": 2})

    def notify_pointer_motion(self, session_handle, dx, dy):
        self.notify_calls.append((session_handle, dx, dy))

    def close_session(self, session_handle):
        return None

    def close(self):
        return None


def make_app(**config_kwargs):
    app = parent.App.__new__(parent.App)
    app.loop = mock.Mock()
    app.backend = FakeBackend()
    app.gs_session = "gs"
    app.rd_session = None
    app.config = parent.PointerConfig(**config_kwargs)
    app.clock = FakeClock()
    app.fake_watchdog = FakeWatchdog()
    app.controller = PointerController(
        app.config,
        adapter=NullPointerAdapter(),
        now=app.clock.now,
        schedule_watchdog=app.fake_watchdog.schedule,
        cancel_watchdog=app.fake_watchdog.cancel,
    )
    app.worker = None
    app.listener = None
    app.sock = None
    app.stream = None
    app.frame_watch_id = None
    app.calibration_samples = []
    app.calibrated = False
    app.latest_tip = (0.5, 0.5, 1.0, app.clock.us())
    app.missed_hand_frames = 0
    app.recovery_confirm_frames = 0
    app.exit_code = 0
    app.activated = 1
    app.deactivated = 0
    app.last_packet_us = 0
    app.dispatch_log_every = 10
    return app


def make_hand_packet(clock, x=0.5, y=0.5, conf=1.0, hands=None):
    if hands is None:
        hands = [{"hand_id": 0, "handedness": "Right", "handedness_score": conf, "landmarks": [{"x": x, "y": y, "z": 0.0}] * 21}]
    return {"type": "LandmarkPacket", "hands": hands, "timestamp_us": clock.us(), "frame_width": 640, "frame_height": 480}


def empty_hand_packet(clock):
    return make_hand_packet(clock, hands=[])


def activate_controller(app, case):
    case.assertTrue(app.controller.set_state(ControlState.INITIALIZING))
    case.assertTrue(app.controller.set_state(ControlState.PERMISSION_REQUIRED))
    case.assertTrue(app.controller.arm())
    case.assertTrue(app.controller.calibrate(0.5, 0.5, 1.0))
    case.assertTrue(app.controller.activate())


def prepare_stale_calibration(app):
    app.controller.set_state(ControlState.INITIALIZING)
    app.controller.set_state(ControlState.PERMISSION_REQUIRED)
    app.controller.calibrate(0.6573, 0.6407, 1.0)
    app.calibrated = True
    app.rd_session = "rd"


class Phase12PointerParentSafetyTests(unittest.TestCase):
    def test_emergency_stop_then_permission_setup_remains_paused(self):
        app = make_app()
        app.controller.set_state(ControlState.INITIALIZING, "startup")
        app.controller.set_state(ControlState.ARMED, "armed")
        app.controller.calibrate(0.5, 0.5, 1.0)
        app.controller.activate()
        self.assertTrue(app.controller.emergency_stop("emergency_shortcut"))
        self.assertEqual(app.controller.state, ControlState.PAUSED)
        self.assertTrue(app.controller._emergency_latched)

        app.cmd_portal()

        self.assertEqual(app.controller.state, ControlState.PAUSED)
        self.assertTrue(app.controller._emergency_latched)
        self.assertIsNotNone(app.rd_session)
        self.assertEqual(app.backend.notify_calls, [])
        self.assertEqual(app.controller.stats.dispatch_count, 0)

    def test_permission_granted_does_not_clear_emergency_latch(self):
        app = make_app()
        app.controller.set_state(ControlState.INITIALIZING, "startup")
        app.controller.emergency_stop("emergency_shortcut")
        app.cmd_portal()

        self.assertTrue(app.controller._emergency_latched)
        self.assertEqual(app.controller.state, ControlState.PAUSED)
        app.on_deactivated(None, None, None, None, "Deactivated", mock.Mock(unpack=lambda: ("sess", "id", 1, {})), None)
        self.assertTrue(app.controller._emergency_latched)
        self.assertEqual(app.controller.state, ControlState.PAUSED)
        self.assertEqual(app.controller.stats.dispatch_count, 0)

    def test_arm_cannot_bypass_latch_without_manual_recovery(self):
        app = make_app()
        app.controller.set_state(ControlState.INITIALIZING, "startup")
        app.controller.emergency_stop("emergency_shortcut")
        app.cmd_portal()
        self.assertFalse(app.controller.arm())
        self.assertTrue(app.controller._emergency_latched)
        self.assertEqual(app.controller.state, ControlState.PAUSED)
        self.assertEqual(app.controller.stats.dispatch_count, 0)

    def test_explicit_manual_recovery_then_arm_works(self):
        app = make_app()
        app.controller.set_state(ControlState.INITIALIZING, "startup")
        app.controller.emergency_stop("emergency_shortcut")
        app.cmd_portal()
        self.assertTrue(app.controller._emergency_latched)

        app.cmd_arm()

        self.assertFalse(app.controller._emergency_latched)
        self.assertEqual(app.controller.state, ControlState.ARMED)
        self.assertEqual(app.controller.stats.dispatch_count, 0)

    def test_normal_permission_setup_without_emergency_latch(self):
        app = make_app()
        app.controller.set_state(ControlState.INITIALIZING, "startup")
        self.assertFalse(app.controller._emergency_latched)

        app.cmd_portal()

        self.assertEqual(app.controller.state, ControlState.PERMISSION_REQUIRED)
        self.assertFalse(app.controller._emergency_latched)
        self.assertIsNotNone(app.rd_session)
        self.assertEqual(app.backend.notify_calls, [])
        self.assertEqual(app.controller.stats.dispatch_count, 0)

    def test_glib_watchdog_hooks_wired_and_cleanup_cancels(self):
        app = make_app()
        app.controller._schedule_watchdog = app._schedule_watchdog
        app.controller._cancel_watchdog_hook = app._cancel_watchdog
        app.gs_session = None
        context = mock.Mock()
        context.find_source_by_id.return_value = object()
        with mock.patch.object(parent.GLib, "timeout_add", return_value=77) as add, \
             mock.patch.object(parent.GLib.MainContext, "default", return_value=context), \
             mock.patch.object(parent.GLib, "source_remove") as remove:
            app.controller.set_state(ControlState.INITIALIZING)
            app.controller.set_state(ControlState.PERMISSION_REQUIRED)
            self.assertTrue(app.controller.arm())
            self.assertTrue(app.controller.calibrate(0.5, 0.5, 1.0))
            self.assertTrue(app.controller.activate())
            self.assertTrue(add.called)
            self.assertEqual(app.controller._watchdog_source_id, 77)
            app.cleanup()
            context.find_source_by_id.assert_called_with(77)
            remove.assert_called_with(77)
        self.assertEqual(app.controller.state, ControlState.PAUSED)
        self.assertIsNone(app.controller._active_deadline)

    def test_probe_injects_glib_watchdog_hooks(self):
        unit = probe_module.Probe()
        self.assertEqual(unit.controller._schedule_watchdog, unit._schedule_watchdog)
        self.assertEqual(unit.controller._cancel_watchdog_hook, unit._cancel_watchdog)
        unit.backend.close()
        self.assertEqual(unit.controller.state, ControlState.STOPPED)

    def test_watchdog_timeout_logged_without_frames(self):
        app = make_app()
        app.controller._schedule_watchdog = app._schedule_watchdog
        app.controller._cancel_watchdog_hook = app._cancel_watchdog
        callbacks = []
        context = mock.Mock()
        context.find_source_by_id.return_value = object()

        def fake_timeout_add(ms, callback):
            callbacks.append((ms, callback))
            return 91

        with mock.patch.object(parent.GLib, "timeout_add", side_effect=fake_timeout_add), \
             mock.patch.object(parent.GLib.MainContext, "default", return_value=context), \
             mock.patch.object(parent.GLib, "source_remove"), \
             mock.patch.object(parent, "log") as log:
            app.controller.set_state(ControlState.INITIALIZING)
            app.controller.set_state(ControlState.PERMISSION_REQUIRED)
            self.assertTrue(app.controller.arm())
            self.assertTrue(app.controller.calibrate(0.5, 0.5, 1.0))
            self.assertTrue(app.controller.activate())
            self.assertEqual(callbacks[0][0], 10000)
            app.clock.advance(10.1)
            callbacks[0][1]()

        self.assertEqual(app.controller.state, ControlState.PAUSED)
        self.assertEqual(app.controller.stats.last_reason, "test_timeout")
        self.assertFalse(app.controller._emergency_latched)
        self.assertTrue(any(call.kwargs.get("step") == "pointer_test_timeout" and call.args[0] == "PASS" for call in log.call_args_list))

    def test_emergency_stop_precedes_watchdog_and_tracking_loss(self):
        app = make_app()
        stale_callbacks = []
        original_schedule = app.fake_watchdog.schedule

        def capturing_schedule(seconds, callback):
            stale_callbacks.append(callback)
            return original_schedule(seconds, callback)

        app.controller._schedule_watchdog = capturing_schedule
        app.controller.set_state(ControlState.INITIALIZING)
        app.controller.set_state(ControlState.PERMISSION_REQUIRED)
        self.assertTrue(app.controller.arm())
        self.assertTrue(app.controller.calibrate(0.5, 0.5, 1.0))
        self.assertTrue(app.controller.activate())
        self.assertTrue(app.controller.mark_tracking_lost())
        self.assertTrue(app.controller.emergency_stop())
        self.assertFalse(stale_callbacks[0]())
        self.assertEqual(app.controller.state, ControlState.PAUSED)
        self.assertTrue(app.controller._emergency_latched)
        self.assertIsNone(app.controller._active_deadline)
        app.clock.advance(0.02)
        res = app.controller.update_landmark(x=0.55, y=0.5, confidence=1.0, timestamp_us=app.clock.us())
        self.assertFalse(res["dispatched"])
        self.assertEqual(app.backend.notify_calls, [])
    def test_stale_glib_callback_is_noop_and_logs_timeout_once(self):
        app = make_app()
        app.controller._schedule_watchdog = app._schedule_watchdog
        app.controller._cancel_watchdog_hook = app._cancel_watchdog
        callbacks = []
        context = mock.Mock()
        context.find_source_by_id.return_value = object()

        def fake_timeout_add(ms, callback):
            callbacks.append((ms, callback))
            return 90 + len(callbacks)

        with mock.patch.object(parent.GLib, "timeout_add", side_effect=fake_timeout_add), \
             mock.patch.object(parent.GLib.MainContext, "default", return_value=context), \
             mock.patch.object(parent.GLib, "source_remove"), \
             mock.patch.object(parent, "log") as log:
            app.controller.set_state(ControlState.INITIALIZING)
            app.controller.set_state(ControlState.PERMISSION_REQUIRED)
            self.assertTrue(app.controller.arm())
            self.assertTrue(app.controller.calibrate(0.5, 0.5, 1.0))
            self.assertTrue(app.controller.activate())
            app.clock.advance(10.1)
            callbacks[0][1]()
            self.assertEqual(app.controller.state, ControlState.PAUSED)
            self.assertEqual(app.controller.stats.last_reason, "test_timeout")
            callbacks[0][1]()
            callbacks[0][1]()

        timeout_logs = [c for c in log.call_args_list if c.kwargs.get("step") == "pointer_test_timeout" and c.args[0] == "PASS"]
        self.assertEqual(len(timeout_logs), 1)

    def test_stale_glib_callback_after_emergency_cannot_affect_later_activation(self):
        app = make_app()
        app.controller._schedule_watchdog = app._schedule_watchdog
        app.controller._cancel_watchdog_hook = app._cancel_watchdog
        callbacks = []
        context = mock.Mock()
        context.find_source_by_id.return_value = object()

        def fake_timeout_add(ms, callback):
            callbacks.append((ms, callback))
            return 80 + len(callbacks)

        with mock.patch.object(parent.GLib, "timeout_add", side_effect=fake_timeout_add), \
             mock.patch.object(parent.GLib.MainContext, "default", return_value=context), \
             mock.patch.object(parent.GLib, "source_remove"), \
             mock.patch.object(parent, "log") as log:
            app.controller.set_state(ControlState.INITIALIZING)
            app.controller.set_state(ControlState.PERMISSION_REQUIRED)
            self.assertTrue(app.controller.arm())
            self.assertTrue(app.controller.calibrate(0.5, 0.5, 1.0))
            self.assertTrue(app.controller.activate())
            self.assertTrue(app.controller.emergency_stop("emergency_shortcut"))
            self.assertTrue(app.controller.clear_emergency())
            self.assertTrue(app.controller.arm())
            self.assertTrue(app.controller.calibrate(0.5, 0.5, 1.0))
            self.assertTrue(app.controller.activate())
            deadline = app.controller._active_deadline
            callbacks[0][1]()
            self.assertEqual(app.controller.state, ControlState.ACTIVE)
            self.assertEqual(app.controller._active_deadline, deadline)
            self.assertEqual(app.backend.notify_calls, [])
            app.clock.advance(10.1)
            callbacks[1][1]()
            self.assertEqual(app.controller.state, ControlState.PAUSED)
            self.assertEqual(app.controller.stats.last_reason, "test_timeout")

        timeout_logs = [c for c in log.call_args_list if c.kwargs.get("step") == "pointer_test_timeout" and c.args[0] == "PASS"]
        self.assertEqual(len(timeout_logs), 1)

    def test_glib_cancel_failure_is_observable_and_preserves_emergency_stop(self):
        app = make_app()
        app.controller._schedule_watchdog = app._schedule_watchdog
        app.controller._cancel_watchdog_hook = app._cancel_watchdog
        context = mock.Mock()
        context.find_source_by_id.return_value = object()

        with mock.patch.object(parent.GLib, "timeout_add", return_value=55), \
             mock.patch.object(parent.GLib.MainContext, "default", return_value=context), \
             mock.patch.object(parent.GLib, "source_remove", side_effect=RuntimeError("remove failed")), \
             mock.patch.object(parent, "log") as log:
            app.controller.set_state(ControlState.INITIALIZING)
            app.controller.set_state(ControlState.PERMISSION_REQUIRED)
            self.assertTrue(app.controller.arm())
            self.assertTrue(app.controller.calibrate(0.5, 0.5, 1.0))
            self.assertTrue(app.controller.activate())
            self.assertTrue(app.controller.emergency_stop("emergency_shortcut"))
            self.assertEqual(app.controller.state, ControlState.PAUSED)
            self.assertTrue(app.controller._emergency_latched)
            self.assertEqual(app.controller.stats.last_reason, "emergency_shortcut")
            self.assertIsNone(app.controller._active_deadline)
            self.assertEqual(app.controller.stats.watchdog_cancel_failures, 1)
            app.cleanup()

        self.assertEqual(app.backend.notify_calls, [])
        summaries = [c for c in log.call_args_list if c.kwargs.get("step") == "summary"]
        self.assertEqual(summaries[-1].kwargs["watchdog_cancel_failures"], 1)

    def test_probe_generation_token_stale_callback_and_cleanup_cancel_failure(self):
        unit = probe_module.Probe()
        clock = FakeClock()
        unit.controller._now = clock.now
        callbacks = []
        context = mock.Mock()
        context.find_source_by_id.return_value = object()

        def fake_timeout_add(ms, callback):
            callbacks.append((ms, callback))
            return 120 + len(callbacks)

        with mock.patch.object(probe_module.GLib, "timeout_add", side_effect=fake_timeout_add), \
             mock.patch.object(probe_module.GLib.MainContext, "default", return_value=context), \
             mock.patch.object(probe_module.GLib, "source_remove", side_effect=RuntimeError("remove failed")), \
             mock.patch.object(probe_module, "log") as log:
            unit.controller.set_state(ControlState.INITIALIZING)
            unit.controller.set_state(ControlState.PERMISSION_REQUIRED)
            self.assertTrue(unit.controller.arm())
            self.assertTrue(unit.controller.calibrate(0.5, 0.5, 1.0))
            self.assertTrue(unit.controller.activate())
            self.assertEqual(len(callbacks), 1)
            clock.advance(10.1)
            callbacks[0][1]()
            self.assertEqual(unit.controller.state, ControlState.PAUSED)
            self.assertEqual(unit.controller.stats.last_reason, "test_timeout")
            self.assertTrue(unit.pointer_test_done)
            callbacks[0][1]()
            unit.cleanup()

        timeout_logs = [c for c in log.call_args_list if c.kwargs.get("step") == "pointer_test_timeout" and c.args[0] == "PASS"]
        self.assertEqual(len(timeout_logs), 1)
        self.assertEqual(unit.controller.stats.watchdog_cancel_failures, 1)
        self.assertEqual(unit.controller.stats.dispatch_count, 0)
        self.assertEqual(unit.dispatches, 0)
        unit.backend.close()

    def test_probe_cleanup_cancel_failure_keeps_no_dispatch(self):
        unit = probe_module.Probe()
        clock = FakeClock()
        unit.controller._now = clock.now
        context = mock.Mock()
        context.find_source_by_id.return_value = object()

        with mock.patch.object(probe_module.GLib, "timeout_add", return_value=130), \
             mock.patch.object(probe_module.GLib.MainContext, "default", return_value=context), \
             mock.patch.object(probe_module.GLib, "source_remove", side_effect=RuntimeError("remove failed")):
            unit.controller.set_state(ControlState.INITIALIZING)
            unit.controller.set_state(ControlState.PERMISSION_REQUIRED)
            self.assertTrue(unit.controller.arm())
            self.assertTrue(unit.controller.calibrate(0.5, 0.5, 1.0))
            self.assertTrue(unit.controller.activate())
            unit.cleanup()
            self.assertEqual(unit.controller.state, ControlState.PAUSED)
            self.assertEqual(unit.controller.stats.last_reason, "watchdog_cancelled")
            self.assertIsNone(unit.controller._active_deadline)
            self.assertEqual(unit.controller.stats.watchdog_cancel_failures, 1)
            clock.advance(0.02)
            res = unit.controller.update_landmark(x=0.6, y=0.5, confidence=1.0, timestamp_us=clock.us())
            self.assertFalse(res["dispatched"])
            self.assertEqual(unit.controller.stats.dispatch_count, 0)
            self.assertEqual(unit.dispatches, 0)
        unit.backend.close()


    def test_early_watchdog_reschedule_with_generation_token_wrappers(self):
        app = make_app(max_test_duration_s=0.05)
        app.controller._schedule_watchdog = app._schedule_watchdog
        app.controller._cancel_watchdog_hook = app._cancel_watchdog
        callbacks = []
        context = mock.Mock()
        context.find_source_by_id.return_value = object()

        def fake_timeout_add(ms, callback):
            callbacks.append((ms, callback))
            return 90 + len(callbacks)

        with mock.patch.object(parent.GLib, "timeout_add", side_effect=fake_timeout_add), \
             mock.patch.object(parent.GLib.MainContext, "default", return_value=context), \
             mock.patch.object(parent.GLib, "source_remove") as remove, \
             mock.patch.object(parent, "log") as log:
            app.controller.set_state(ControlState.INITIALIZING)
            app.controller.set_state(ControlState.PERMISSION_REQUIRED)
            self.assertTrue(app.controller.arm())
            self.assertTrue(app.controller.calibrate(0.5, 0.5, 1.0))
            self.assertTrue(app.controller.activate())
            generation = app.controller._watchdog_generation
            self.assertEqual(len(callbacks), 1)

            app.clock.advance(0.02)
            callbacks[0][1]()
            self.assertEqual(app.controller.state, ControlState.ACTIVE)
            self.assertEqual(app.controller._watchdog_generation, generation)
            self.assertEqual(app.controller._watchdog_source_id, 92)
            self.assertEqual(len(callbacks), 2)
            remove.assert_called_with(91)

            app.clock.advance(0.04)
            callbacks[1][1]()
            self.assertEqual(app.controller.state, ControlState.PAUSED)
            self.assertEqual(app.controller.stats.last_reason, "test_timeout")
            self.assertGreater(app.controller._watchdog_generation, generation)

            callbacks[0][1]()
            callbacks[1][1]()
            self.assertEqual(app.controller.state, ControlState.PAUSED)

        timeout_logs = [c for c in log.call_args_list if c.kwargs.get("step") == "pointer_test_timeout" and c.args[0] == "PASS"]
        self.assertEqual(len(timeout_logs), 1)
        self.assertEqual(app.backend.notify_calls, [])

    def test_deadline_fallback_timeout_with_pending_glib_wrapper_logs_once(self):
        app = make_app(max_test_duration_s=0.05)
        app.controller._schedule_watchdog = app._schedule_watchdog
        app.controller._cancel_watchdog_hook = app._cancel_watchdog
        callbacks = []
        context = mock.Mock()
        context.find_source_by_id.return_value = object()

        def fake_timeout_add(ms, callback):
            callbacks.append((ms, callback))
            return 110 + len(callbacks)

        with mock.patch.object(parent.GLib, "timeout_add", side_effect=fake_timeout_add), \
             mock.patch.object(parent.GLib.MainContext, "default", return_value=context), \
             mock.patch.object(parent.GLib, "source_remove"), \
             mock.patch.object(parent, "log") as log:
            app.controller.set_state(ControlState.INITIALIZING)
            app.controller.set_state(ControlState.PERMISSION_REQUIRED)
            self.assertTrue(app.controller.arm())
            self.assertTrue(app.controller.calibrate(0.5, 0.5, 1.0))
            self.assertTrue(app.controller.activate())
            generation = app.controller._watchdog_generation
            self.assertEqual(len(callbacks), 1)

            app.clock.advance(0.06)
            packet = {
                "hands": [{"landmarks": [{"x": 0.52, "y": 0.5}] * 9, "handedness_score": 1.0}],
                "timestamp_us": app.clock.us(),
            }
            app.handle_packet(packet)
            self.assertEqual(app.controller.state, ControlState.PAUSED)
            self.assertEqual(app.controller.stats.last_reason, "test_timeout")
            self.assertGreater(app.controller._watchdog_generation, generation)

            callbacks[0][1]()
            self.assertEqual(app.controller.state, ControlState.PAUSED)

        timeout_logs = [c for c in log.call_args_list if c.kwargs.get("step") == "pointer_test_timeout" and c.args[0] == "PASS"]
        self.assertEqual(len(timeout_logs), 1)
        self.assertEqual(app.backend.notify_calls, [])

    def test_glib_cancel_counter_for_already_destroyed_source_and_exception(self):
        app = make_app()
        app.controller._cancel_watchdog_hook = app._cancel_watchdog
        context = mock.Mock()
        context.find_source_by_id.return_value = None
        with mock.patch.object(parent.GLib.MainContext, "default", return_value=context), \
             mock.patch.object(parent.GLib, "source_remove") as remove:
            app.controller._watchdog_source_id = 4242
            generation = app.controller._watchdog_generation
            self.assertTrue(app.controller._cancel_watchdog())
            self.assertEqual(app.controller.stats.watchdog_cancel_failures, 0)
            self.assertEqual(app.controller._watchdog_generation, generation + 1)
            self.assertIsNone(app.controller._watchdog_source_id)
            remove.assert_not_called()

        app2 = make_app()
        app2.controller._cancel_watchdog_hook = app2._cancel_watchdog
        app2.controller.stats.last_reason = "emergency_shortcut"
        context2 = mock.Mock()
        context2.find_source_by_id.return_value = object()
        with mock.patch.object(parent.GLib.MainContext, "default", return_value=context2), \
             mock.patch.object(parent.GLib, "source_remove", side_effect=RuntimeError("remove failed")) as remove2:
            app2.controller._watchdog_source_id = 4243
            generation2 = app2.controller._watchdog_generation
            self.assertFalse(app2.controller._cancel_watchdog())
            self.assertEqual(app2.controller.stats.watchdog_cancel_failures, 1)
            self.assertEqual(app2.controller.stats.last_reason, "emergency_shortcut")
            self.assertEqual(app2.controller._watchdog_generation, generation2 + 1)
            self.assertIsNone(app2.controller._watchdog_source_id)
            remove2.assert_called_once_with(4243)

    def test_probe_cleanup_logs_backend_close_failure_and_preserves_earlier_exit_code(self):
        unit = probe_module.Probe()
        unit.exit_code = 1
        with mock.patch.object(probe_module, "log") as log, \
             mock.patch.object(unit.backend, "close", side_effect=RuntimeError("close boom")):
            unit.cleanup()

        partial_logs = [c for c in log.call_args_list if c.kwargs.get("step") == "backend_close" and c.args[0] == "PARTIAL"]
        self.assertEqual(len(partial_logs), 1)
        self.assertIn("RuntimeError: close boom", partial_logs[0].kwargs["error"])
        self.assertEqual(partial_logs[0].kwargs["exit_code"], 1)
        summaries = [c for c in log.call_args_list if c.kwargs.get("step") == "summary"]
        self.assertEqual(len(summaries), 1)
        self.assertEqual(summaries[0].kwargs["exit_code"], 1)
        self.assertEqual(summaries[0].kwargs["watchdog_cancel_failures"], 0)

    def make_hand(self, x=0.5, y=0.5, conf=1.0):
        return {"hand_id": 0, "handedness": "Right", "handedness_score": conf, "landmarks": [{"x": x, "y": y, "z": 0.0}] * 21}

    def test_single_empty_hand_packet_does_not_declare_tracking_lost(self):
        app = make_app()
        activate_controller(app, self)
        deadline = app.controller._active_deadline
        with mock.patch.object(parent, "log") as log:
            app.handle_packet(empty_hand_packet(app.clock))
        self.assertEqual(app.controller.state, ControlState.ACTIVE)
        self.assertEqual(app.missed_hand_frames, 1)
        self.assertNotEqual(app.controller.stats.last_reason, "no_hand")
        self.assertEqual(app.controller._active_deadline, deadline)
        self.assertEqual(len([c for c in log.call_args_list if c.kwargs.get("step") == "tracking_lost"]), 0)

    def test_consecutive_empty_hand_packets_declare_tracking_lost_once_at_threshold(self):
        app = make_app(tracking_lost_missed_frames=3)
        activate_controller(app, self)
        deadline = app.controller._active_deadline
        with mock.patch.object(parent, "log") as log:
            for _ in range(2):
                app.handle_packet(empty_hand_packet(app.clock))
            self.assertEqual(app.controller.state, ControlState.ACTIVE)
            app.handle_packet(empty_hand_packet(app.clock))
            app.handle_packet(empty_hand_packet(app.clock))
        self.assertEqual(app.controller.state, ControlState.TRACKING_LOST)
        self.assertEqual(app.missed_hand_frames, 4)
        self.assertEqual(app.controller.stats.last_reason, "no_hand")
        self.assertEqual(app.controller._active_deadline, deadline)
        self.assertEqual(app.controller.stats.dispatch_count, 0)
        loss_logs = [c for c in log.call_args_list if c.kwargs.get("step") == "tracking_lost"]
        self.assertEqual(len(loss_logs), 1)
        self.assertEqual(loss_logs[0].kwargs["missed_frames"], 3)

    def test_valid_hand_packet_resets_missed_frame_counter(self):
        app = make_app()
        activate_controller(app, self)
        app.handle_packet(empty_hand_packet(app.clock))
        self.assertEqual(app.missed_hand_frames, 1)
        app.clock.advance(0.02)
        app.handle_packet(make_hand_packet(app.clock))
        self.assertEqual(app.missed_hand_frames, 0)
        self.assertEqual(app.controller.state, ControlState.ACTIVE)
        self.assertEqual(app.recovery_confirm_frames, 0)

    def test_tracking_recovery_requires_two_confirmed_packets_without_dispatch_or_deadline_extension(self):
        app = make_app()
        activate_controller(app, self)
        deadline = app.controller._active_deadline
        generation = app.controller._watchdog_generation
        source_id = next(iter(app.fake_watchdog.items))
        with mock.patch.object(parent, "log") as log:
            for _ in range(2):
                app.handle_packet(empty_hand_packet(app.clock))
            self.assertEqual(app.controller.state, ControlState.TRACKING_LOST)
            app.clock.advance(0.02)
            app.handle_packet(make_hand_packet(app.clock, x=0.6, y=0.5))
            self.assertEqual(app.controller.state, ControlState.TRACKING_LOST)
            self.assertEqual(app.recovery_confirm_frames, 1)
            self.assertEqual(app.controller.stats.dispatch_count, 0)
            app.clock.advance(0.02)
            app.handle_packet(make_hand_packet(app.clock, x=0.6, y=0.5))
            self.assertEqual(app.controller.state, ControlState.ACTIVE)
            self.assertEqual(app.controller.stats.dispatch_count, 0)
            self.assertEqual(app.recovery_confirm_frames, 0)
            self.assertEqual(app.controller._active_deadline, deadline)
            self.assertEqual(app.controller._watchdog_generation, generation)
            self.assertEqual(list(app.fake_watchdog.items.keys()), [source_id])
            self.assertEqual(app.fake_watchdog.cancelled, [])
            self.assertEqual(app.controller.stats.watchdog_cancel_failures, 0)
            self.assertEqual(app.controller._calibration, (0.4, 0.5))
            self.assertEqual(len([c for c in log.call_args_list if c.kwargs.get("step") == "tracking_recovered"]), 1)
            rebase_logs = [c for c in log.call_args_list if c.kwargs.get("step") == "tracking_rebase"]
            self.assertEqual(len(rebase_logs), 1)
            self.assertEqual((rebase_logs[0].kwargs["raw_x"], rebase_logs[0].kwargs["raw_y"]), (0.6, 0.5))
            self.assertEqual((rebase_logs[0].kwargs["calibration_x"], rebase_logs[0].kwargs["calibration_y"]), (0.4, 0.5))
            app.clock.advance(0.02)
            app.handle_packet(make_hand_packet(app.clock, x=0.62, y=0.5))
        self.assertEqual(app.controller.stats.dispatch_count, 1)
        self.assertEqual(len(app.controller.adapter.moves), 1)
        self.assertLess(app.controller.adapter.moves[0][0], 0.0)
        self.assertLessEqual(app.controller.adapter.moves[0][0], app.config.max_step_px)
        self.assertEqual(app.backend.notify_calls, [])
        self.assertEqual(app.controller._active_deadline, deadline)

    def test_tracking_recovery_rejects_invalid_stale_future_and_low_confidence(self):
        app = make_app()
        activate_controller(app, self)
        for _ in range(2):
            app.handle_packet(empty_hand_packet(app.clock))
        bad_packets = [
            make_hand_packet(app.clock, conf=0.1),
            {"type": "LandmarkPacket", "hands": [self.make_hand(x=2.0)], "timestamp_us": app.clock.us(), "frame_width": 640, "frame_height": 480},
            {"type": "LandmarkPacket", "hands": [self.make_hand(x=0.6)], "timestamp_us": app.clock.us() - 500_000, "frame_width": 640, "frame_height": 480},
            {"type": "LandmarkPacket", "hands": [self.make_hand(x=0.6)], "timestamp_us": app.clock.us() + 500_000, "frame_width": 640, "frame_height": 480},
        ]
        for packet in bad_packets:
            app.clock.advance(0.02)
            app.handle_packet(packet)
            self.assertEqual(app.controller.state, ControlState.TRACKING_LOST)
            self.assertEqual(app.recovery_confirm_frames, 0)
        app.clock.advance(0.02)
        app.handle_packet(make_hand_packet(app.clock, x=0.6))
        self.assertEqual(app.recovery_confirm_frames, 1)
        app.clock.advance(0.02)
        app.handle_packet(make_hand_packet(app.clock, conf=0.1))
        self.assertEqual(app.recovery_confirm_frames, 0)
        app.clock.advance(0.02)
        app.handle_packet(make_hand_packet(app.clock, x=0.6))
        app.clock.advance(0.02)
        app.handle_packet(make_hand_packet(app.clock, x=0.6))
        self.assertEqual(app.controller.state, ControlState.ACTIVE)
        self.assertEqual(app.controller.stats.dispatch_count, 0)
        self.assertEqual(app.controller.stats.rejected_count, 0)

    def test_emergency_stop_while_tracking_lost_blocks_recovery_until_manual_arm(self):
        app = make_app()
        activate_controller(app, self)
        for _ in range(2):
            app.handle_packet(empty_hand_packet(app.clock))
        self.assertEqual(app.controller.state, ControlState.TRACKING_LOST)
        app.controller.emergency_stop()
        self.assertEqual(app.controller.state, ControlState.PAUSED)
        for _ in range(3):
            app.clock.advance(0.02)
            app.handle_packet(make_hand_packet(app.clock, x=0.6))
        self.assertEqual(app.controller.state, ControlState.PAUSED)
        self.assertTrue(app.controller._emergency_latched)
        self.assertEqual(app.controller.stats.dispatch_count, 0)
        self.assertEqual(app.recovery_confirm_frames, 0)
        with mock.patch.object(parent, "log"):
            app.cmd_arm()
        self.assertFalse(app.controller._emergency_latched)
        self.assertEqual(app.controller.state, ControlState.ARMED)

    def test_tracking_recovery_fails_when_activation_deadline_has_expired(self):
        app = make_app()
        activate_controller(app, self)
        for _ in range(2):
            app.handle_packet(empty_hand_packet(app.clock))
        app.clock.advance(10.1)
        with mock.patch.object(parent, "log") as log:
            for _ in range(2):
                app.clock.advance(0.02)
                app.handle_packet(make_hand_packet(app.clock, x=0.6))
        self.assertEqual(app.controller.state, ControlState.PAUSED)
        self.assertEqual(app.controller.stats.last_reason, "test_timeout")
        self.assertEqual(app.controller.stats.dispatch_count, 0)
        self.assertEqual(len([c for c in log.call_args_list if c.kwargs.get("step") == "tracking_recovered"]), 0)

    def make_probe_unit(self, clock):
        unit = probe_module.Probe()
        unit.controller._now = clock.now
        unit.camera = mock.Mock()
        unit.camera.read.return_value = (True, mock.Mock(shape=(480, 640, 3)))
        unit.landmarker = mock.Mock()
        unit._cv2 = mock.Mock()
        unit._mp = mock.Mock()
        unit._last_ts_ms = 0
        unit._frame_count = 0
        unit.latest_tip = (0.5, 0.5, 1.0, clock.us())
        return unit

    def test_probe_tracking_loss_tolerance_and_two_frame_recovery(self):
        clock = FakeClock()
        unit = self.make_probe_unit(clock)
        hands = []

        def fake_parse(result, ts, w, h):
            return {"packet": {"hands": hands[0], "state": "Tracked" if hands[0] else "TrackingLost"}}

        with mock.patch.object(probe_module.GLib, "timeout_add", return_value=140), \
             mock.patch.object(probe_module.time, "monotonic_ns", side_effect=lambda: int(clock.now() * 1_000_000_000)), \
             mock.patch.object(probe_module, "parse_hand_result", side_effect=fake_parse), \
             mock.patch.object(probe_module, "log") as log:
            activate_controller(unit, self)
            deadline = unit.controller._active_deadline
            generation = unit.controller._watchdog_generation
            hands.append([])
            unit.on_frame()
            self.assertEqual(unit.controller.state, ControlState.ACTIVE)
            self.assertEqual(unit.missed_hand_frames, 1)
            hands[:] = [[]]
            unit.on_frame()
            self.assertEqual(unit.controller.state, ControlState.TRACKING_LOST)
            self.assertEqual(len([c for c in log.call_args_list if c.kwargs.get("step") == "tracking_lost"]), 1)
            clock.advance(0.033)
            hands[:] = [[self.make_hand(x=0.6)]]
            unit.on_frame()
            self.assertEqual(unit.controller.state, ControlState.TRACKING_LOST)
            self.assertEqual(unit.recovery_confirm_frames, 1)
            self.assertEqual(unit.dispatches, 0)
            clock.advance(0.033)
            unit.on_frame()
            self.assertEqual(unit.controller.state, ControlState.ACTIVE)
            self.assertEqual(unit.dispatches, 0)
            self.assertEqual(unit.controller._active_deadline, deadline)
            self.assertEqual(unit.controller._watchdog_generation, generation)
            self.assertEqual(unit.controller.stats.watchdog_cancel_failures, 0)
            self.assertEqual(unit.controller._calibration, (0.4, 0.5))
            self.assertEqual(len([c for c in log.call_args_list if c.kwargs.get("step") == "tracking_recovered"]), 1)
            self.assertEqual(len([c for c in log.call_args_list if c.kwargs.get("step") == "tracking_rebase"]), 1)
            clock.advance(0.033)
            hands[:] = [[self.make_hand(x=0.62)]]
            unit.on_frame()
        self.assertEqual(unit.dispatches, 1)
        self.assertEqual(unit.controller.stats.dispatch_count, 1)
        self.assertLess(unit.controller.adapter.moves[0][0], 0.0)
        self.assertLessEqual(unit.controller.adapter.moves[0][0], unit.controller.config.max_step_px)
        unit.backend.close()

    def test_probe_recovery_rejects_invalid_and_emergency_latched(self):
        clock = FakeClock()
        unit = self.make_probe_unit(clock)
        hands = []

        def fake_parse(result, ts, w, h):
            return {"packet": {"hands": hands[0], "state": "Tracked" if hands[0] else "TrackingLost"}}

        with mock.patch.object(probe_module.GLib, "timeout_add", return_value=140), \
             mock.patch.object(probe_module.time, "monotonic_ns", side_effect=lambda: int(clock.now() * 1_000_000_000)), \
             mock.patch.object(probe_module, "parse_hand_result", side_effect=fake_parse), \
             mock.patch.object(probe_module, "log"):
            activate_controller(unit, self)
            hands.append([])
            unit.on_frame()
            unit.on_frame()
            self.assertEqual(unit.controller.state, ControlState.TRACKING_LOST)
            for bad in (self.make_hand(x=0.6, conf=0.1), self.make_hand(x=2.0)):
                clock.advance(0.033)
                hands[:] = [[bad]]
                unit.on_frame()
                self.assertEqual(unit.recovery_confirm_frames, 0)
            clock.advance(0.033)
            hands[:] = [[self.make_hand(x=0.6)]]
            unit.on_frame()
            self.assertEqual(unit.recovery_confirm_frames, 1)
            clock.advance(0.033)
            hands[:] = [[self.make_hand(x=0.6, conf=0.1)]]
            unit.on_frame()
            self.assertEqual(unit.recovery_confirm_frames, 0)
            clock.advance(0.033)
            hands[:] = [[self.make_hand(x=0.6)]]
            unit.on_frame()
            clock.advance(0.033)
            unit.on_frame()
            self.assertEqual(unit.controller.state, ControlState.ACTIVE)
            unit.controller.emergency_stop()
            hands[:] = [[]]
            unit.on_frame()
            for _ in range(3):
                clock.advance(0.033)
                hands[:] = [[self.make_hand(x=0.6)]]
                unit.on_frame()
        self.assertEqual(unit.controller.state, ControlState.PAUSED)
        self.assertTrue(unit.controller._emergency_latched)
        self.assertEqual(unit.dispatches, 0)
        unit.backend.close()

    def test_emergency_stop_and_manual_rearm_start_reset_partial_missed_frames(self):
        app = make_app()
        activate_controller(app, self)
        app.calibrated = True
        app.rd_session = "rd"
        app.handle_packet(empty_hand_packet(app.clock))
        self.assertEqual(app.missed_hand_frames, 1)
        params = mock.Mock()
        params.unpack.return_value = ("gs", "id", 1, {})
        with mock.patch.object(parent.GLib, "idle_add", return_value=1), \
             mock.patch.object(parent, "log"):
            app.on_activated(None, "sender", "/p", "iface", "Activated", params, None)
        self.assertEqual(app.controller.state, ControlState.PAUSED)
        self.assertTrue(app.controller._emergency_latched)
        self.assertEqual(app.missed_hand_frames, 0)
        self.assertEqual(app.recovery_confirm_frames, 0)
        app.handle_packet(make_hand_packet(app.clock, x=0.6))
        self.assertEqual(app.controller.state, ControlState.PAUSED)
        self.assertEqual(app.controller.stats.dispatch_count, 0)
        with mock.patch.object(parent, "log"):
            app.cmd_arm()
        self.assertFalse(app.controller._emergency_latched)
        self.assertEqual(app.controller.state, ControlState.ARMED)
        self.assertEqual(app.missed_hand_frames, 0)
        with mock.patch.object(parent, "log"):
            app.cmd_start()
        self.assertEqual(app.controller.state, ControlState.ACTIVE)
        self.assertEqual(app.missed_hand_frames, 0)
        self.assertEqual(app.recovery_confirm_frames, 0)
        app.handle_packet(empty_hand_packet(app.clock))
        self.assertEqual(app.controller.state, ControlState.ACTIVE)
        self.assertEqual(app.missed_hand_frames, 1)
        app.handle_packet(empty_hand_packet(app.clock))
        self.assertEqual(app.controller.state, ControlState.TRACKING_LOST)

    def test_emergency_stop_resets_partial_recovery_confirmation(self):
        app = make_app()
        activate_controller(app, self)
        app.calibrated = True
        app.rd_session = "rd"
        for _ in range(2):
            app.handle_packet(empty_hand_packet(app.clock))
        self.assertEqual(app.controller.state, ControlState.TRACKING_LOST)
        app.clock.advance(0.02)
        app.handle_packet(make_hand_packet(app.clock, x=0.6))
        self.assertEqual(app.recovery_confirm_frames, 1)
        params = mock.Mock()
        params.unpack.return_value = ("gs", "id", 1, {})
        with mock.patch.object(parent.GLib, "idle_add", return_value=1), \
             mock.patch.object(parent, "log"):
            app.on_activated(None, "sender", "/p", "iface", "Activated", params, None)
        self.assertEqual(app.missed_hand_frames, 0)
        self.assertEqual(app.recovery_confirm_frames, 0)
        with mock.patch.object(parent, "log"):
            app.cmd_arm()
            app.cmd_start()
        self.assertEqual(app.controller.state, ControlState.ACTIVE)
        for _ in range(2):
            app.clock.advance(0.02)
            app.handle_packet(empty_hand_packet(app.clock))
        self.assertEqual(app.controller.state, ControlState.TRACKING_LOST)
        app.clock.advance(0.02)
        app.handle_packet(make_hand_packet(app.clock, x=0.6))
        self.assertEqual(app.recovery_confirm_frames, 1)
        self.assertEqual(app.controller.state, ControlState.TRACKING_LOST)
        app.clock.advance(0.02)
        app.handle_packet(make_hand_packet(app.clock, x=0.6))
        self.assertEqual(app.controller.state, ControlState.ACTIVE)

    def test_error_transitions_reset_both_tracking_counters(self):
        for error_mode in ("ipc_error", "worker_eof"):
            with self.subTest(error_mode=error_mode):
                app = make_app()
                activate_controller(app, self)
                if error_mode == "ipc_error":
                    app.handle_packet(empty_hand_packet(app.clock))
                    self.assertEqual(app.missed_hand_frames, 1)
                    app.stream = mock.Mock()
                    app.stream.recv.side_effect = RuntimeError("boom")
                else:
                    for _ in range(2):
                        app.handle_packet(empty_hand_packet(app.clock))
                    app.clock.advance(0.02)
                    app.handle_packet(make_hand_packet(app.clock, x=0.6))
                    self.assertEqual(app.recovery_confirm_frames, 1)
                    app.stream = mock.Mock()
                    app.stream.recv.return_value = None
                with mock.patch.object(parent, "log"):
                    self.assertFalse(app.on_worker_data(0, None))
                self.assertEqual(app.controller.state, ControlState.ERROR)
                self.assertEqual(app.controller.stats.last_reason, error_mode)
                self.assertEqual(app.missed_hand_frames, 0)
                self.assertEqual(app.recovery_confirm_frames, 0)

    def test_probe_emergency_stop_and_manual_arm_start_reset_counters(self):
        clock = FakeClock()
        unit = self.make_probe_unit(clock)
        hands = []

        def fake_parse(result, ts, w, h):
            return {"packet": {"hands": hands[0], "state": "Tracked" if hands[0] else "TrackingLost"}}

        with mock.patch.object(probe_module.GLib, "timeout_add", return_value=140), \
             mock.patch.object(probe_module.GLib, "idle_add", return_value=1), \
             mock.patch.object(probe_module.time, "monotonic_ns", side_effect=lambda: int(clock.now() * 1_000_000_000)), \
             mock.patch.object(probe_module, "parse_hand_result", side_effect=fake_parse), \
             mock.patch.object(probe_module, "log"):
            activate_controller(unit, self)
            unit.calibrated = True
            hands.append([])
            unit.on_frame()
            self.assertEqual(unit.missed_hand_frames, 1)
            params = mock.Mock()
            params.unpack.return_value = ("gs", "id", 1, {})
            unit.on_gs_activated(None, "sender", "/p", "iface", "Activated", params, None)
            self.assertEqual(unit.controller.state, ControlState.PAUSED)
            self.assertTrue(unit.controller._emergency_latched)
            self.assertEqual(unit.missed_hand_frames, 0)
            self.assertEqual(unit.recovery_confirm_frames, 0)
            hands[:] = [[self.make_hand(x=0.6)]]
            unit.on_frame()
            self.assertEqual(unit.controller.state, ControlState.PAUSED)
            self.assertEqual(unit.dispatches, 0)

            stdin_callbacks = []
            with mock.patch.object(probe_module.GLib, "io_add_watch", side_effect=lambda fd, cond, cb: (stdin_callbacks.append(cb), 150)[1]):
                unit.start_stdin_watch()
            self.assertEqual(len(stdin_callbacks), 1)
            with mock.patch.object(probe_module.sys, "stdin", io.StringIO("arm\n")):
                self.assertTrue(stdin_callbacks[0](0, None))
            self.assertFalse(unit.controller._emergency_latched)
            self.assertEqual(unit.controller.state, ControlState.ARMED)
            self.assertEqual(unit.missed_hand_frames, 0)
            with mock.patch.object(probe_module.sys, "stdin", io.StringIO("start\n")):
                self.assertTrue(stdin_callbacks[0](0, None))
            self.assertEqual(unit.controller.state, ControlState.ACTIVE)
            self.assertEqual(unit.missed_hand_frames, 0)
            self.assertEqual(unit.recovery_confirm_frames, 0)
            hands[:] = [[]]
            unit.on_frame()
            self.assertEqual(unit.controller.state, ControlState.ACTIVE)
            self.assertEqual(unit.missed_hand_frames, 1)
            hands[:] = [[]]
            unit.on_frame()
            self.assertEqual(unit.controller.state, ControlState.TRACKING_LOST)
            clock.advance(0.033)
            hands[:] = [[self.make_hand(x=0.6)]]
            unit.on_frame()
            self.assertEqual(unit.recovery_confirm_frames, 1)
            self.assertEqual(unit.controller.state, ControlState.TRACKING_LOST)
            clock.advance(0.033)
            unit.on_frame()
            self.assertEqual(unit.controller.state, ControlState.ACTIVE)
        unit.backend.close()

    def test_probe_error_transition_resets_both_tracking_counters(self):
        for mode in ("missed", "confirm"):
            with self.subTest(mode=mode):
                clock = FakeClock()
                unit = self.make_probe_unit(clock)
                hands = []

                def fake_parse(result, ts, w, h):
                    return {"packet": {"hands": hands[0], "state": "Tracked" if hands[0] else "TrackingLost"}}

                with mock.patch.object(probe_module.GLib, "timeout_add", return_value=140), \
                     mock.patch.object(probe_module.time, "monotonic_ns", side_effect=lambda: int(clock.now() * 1_000_000_000)), \
                     mock.patch.object(probe_module, "parse_hand_result", side_effect=fake_parse), \
                     mock.patch.object(probe_module, "log"):
                    activate_controller(unit, self)
                    hands.append([])
                    unit.on_frame()
                    if mode == "missed":
                        self.assertEqual(unit.missed_hand_frames, 1)
                    else:
                        unit.on_frame()
                        clock.advance(0.033)
                        hands[:] = [[self.make_hand(x=0.6)]]
                        unit.on_frame()
                        self.assertEqual(unit.recovery_confirm_frames, 1)
                    unit.camera.read.return_value = (False, None)
                    self.assertFalse(unit.on_frame())
                self.assertEqual(unit.controller.state, ControlState.ERROR)
                self.assertEqual(unit.controller.stats.last_reason, "camera_read_failed")
                self.assertEqual(unit.missed_hand_frames, 0)
                self.assertEqual(unit.recovery_confirm_frames, 0)
                unit.backend.close()

    def test_parent_activation_rebase_prevents_stale_calibration_jump(self):
        app = make_app()
        prepare_stale_calibration(app)
        app.latest_tip = (0.6573, 0.6407, 1.0, app.clock.us())
        app.clock.advance(0.3)
        app.latest_tip = (0.6700, 0.6407, 0.95, app.clock.us())
        app.cmd_arm()
        with mock.patch.object(parent, "log") as log:
            app.cmd_start()
        self.assertEqual(app.controller.state, ControlState.ACTIVE)
        self.assertAlmostEqual(app.controller._calibration[0], 0.33)
        self.assertAlmostEqual(app.controller._calibration[1], 0.6407)
        rebase_logs = [c for c in log.call_args_list if c.kwargs.get("step") == "activation_rebase"]
        self.assertEqual(len(rebase_logs), 1)
        self.assertEqual(rebase_logs[0].args[0], "PASS")
        self.assertEqual((rebase_logs[0].kwargs["raw_x"], rebase_logs[0].kwargs["raw_y"]), (0.67, 0.6407))
        self.assertAlmostEqual(rebase_logs[0].kwargs["calibration_x"], 0.33)
        self.assertAlmostEqual(rebase_logs[0].kwargs["calibration_y"], 0.6407)
        self.assertEqual(rebase_logs[0].kwargs["sample_age_us"], 0)
        app.clock.advance(0.02)
        app.handle_packet(make_hand_packet(app.clock, x=0.67, y=0.6407, conf=0.95))
        self.assertEqual(app.controller.stats.dispatch_count, 0)
        self.assertEqual(app.controller.adapter.moves, [])
        app.clock.advance(0.02)
        app.handle_packet(make_hand_packet(app.clock, x=0.69, y=0.6407, conf=0.95))
        self.assertEqual(app.controller.stats.dispatch_count, 1)
        dx, dy = app.controller.adapter.moves[0]
        self.assertLess(dx, 0.0)
        self.assertLessEqual(abs(dx), app.config.max_step_px)
        self.assertEqual(dy, 0.0)
        app.clock.advance(0.02)
        app.handle_packet(make_hand_packet(app.clock, x=0.69, y=0.6407, conf=0.2))
        self.assertEqual(app.controller.stats.rejected_by_reason, {"low_confidence": 1})
        self.assertEqual(app.controller.stats.rejected_count, 1)

    def test_parent_activation_blocked_without_fresh_landmark(self):
        app = make_app()
        prepare_stale_calibration(app)
        app.latest_tip = None
        app.cmd_arm()
        with mock.patch.object(parent, "log") as log:
            app.cmd_start()
        self.assertEqual(app.controller.state, ControlState.ARMED)
        self.assertEqual(app.controller.stats.last_reason, "no_fresh_landmark")
        blocked = [c for c in log.call_args_list if c.kwargs.get("step") == "start" and c.args[0] == "BLOCKED"]
        self.assertEqual(len(blocked), 1)
        self.assertEqual(blocked[0].kwargs["reason"], "no_fresh_landmark")
        self.assertIsNone(blocked[0].kwargs["sample_age_us"])
        app.latest_tip = (0.6, 0.5, 1.0, app.clock.us() - app.config.max_landmark_age_us - 1)
        with mock.patch.object(parent, "log") as log:
            app.cmd_start()
        self.assertEqual(app.controller.state, ControlState.ARMED)
        self.assertEqual(app.controller.stats.last_reason, "no_fresh_landmark")
        blocked = [c for c in log.call_args_list if c.kwargs.get("step") == "start" and c.args[0] == "BLOCKED"]
        self.assertEqual(len(blocked), 1)
        self.assertEqual(blocked[0].kwargs["reason"], "no_fresh_landmark")
        self.assertGreater(blocked[0].kwargs["sample_age_us"], app.config.max_landmark_age_us)

    def test_probe_activation_rebase_and_fresh_landmark_block(self):
        clock = FakeClock()
        unit = self.make_probe_unit(clock)
        prepare_stale_calibration(unit)
        unit.latest_tip = (0.6700, 0.6407, 0.95, clock.us())
        stdin_callbacks = []
        with mock.patch.object(probe_module.GLib, "timeout_add", return_value=140), \
             mock.patch.object(probe_module.GLib, "io_add_watch", side_effect=lambda fd, cond, cb: (stdin_callbacks.append(cb), 150)[1]), \
             mock.patch.object(probe_module, "log") as log:
            unit.start_stdin_watch()
            with mock.patch.object(probe_module.sys, "stdin", io.StringIO("arm\nstart\n")):
                self.assertTrue(stdin_callbacks[0](0, None))
                self.assertTrue(stdin_callbacks[0](0, None))
            self.assertEqual(unit.controller.state, ControlState.ACTIVE)
            self.assertAlmostEqual(unit.controller._calibration[0], 0.33)
            self.assertAlmostEqual(unit.controller._calibration[1], 0.6407)
            rebase_logs = [c for c in log.call_args_list if c.kwargs.get("step") == "activation_rebase"]
            self.assertEqual(len(rebase_logs), 1)
            self.assertEqual((rebase_logs[0].kwargs["raw_x"], rebase_logs[0].kwargs["raw_y"]), (0.67, 0.6407))
            self.assertAlmostEqual(rebase_logs[0].kwargs["calibration_x"], 0.33)
            self.assertAlmostEqual(rebase_logs[0].kwargs["calibration_y"], 0.6407)
            unit.controller.update_landmark(x=0.67, y=0.6407, confidence=0.1, timestamp_us=clock.us() + 1)
            self.assertEqual(unit.controller.stats.rejected_by_reason, {"low_confidence": 1})
            with mock.patch.object(probe_module.sys, "stdin", io.StringIO("status\n")):
                self.assertTrue(stdin_callbacks[0](0, None))
            status_logs = [c for c in log.call_args_list if c.kwargs.get("step") == "status"]
            self.assertEqual(len(status_logs), 1)
            self.assertEqual(status_logs[0].kwargs["rejected_count"], 1)
            self.assertEqual(status_logs[0].kwargs["rejected_by_reason"], {"low_confidence": 1})
        with mock.patch.object(probe_module, "log") as clean_log:
            unit.cleanup()
        summary_logs = [c for c in clean_log.call_args_list if c.kwargs.get("step") == "summary"]
        self.assertEqual(len(summary_logs), 1)
        self.assertEqual(summary_logs[0].kwargs["rejected_count"], 1)
        self.assertEqual(summary_logs[0].kwargs["rejected_by_reason"], {"low_confidence": 1})
        unit.backend.close()

        clock2 = FakeClock()
        unit2 = self.make_probe_unit(clock2)
        prepare_stale_calibration(unit2)
        unit2.latest_tip = (0.6, 0.5, 1.0, clock2.us() - unit2.controller.config.max_landmark_age_us - 1)
        stdin_callbacks2 = []
        with mock.patch.object(probe_module.GLib, "timeout_add", return_value=140), \
             mock.patch.object(probe_module.GLib, "io_add_watch", side_effect=lambda fd, cond, cb: (stdin_callbacks2.append(cb), 150)[1]), \
             mock.patch.object(probe_module, "log") as log:
            unit2.start_stdin_watch()
            with mock.patch.object(probe_module.sys, "stdin", io.StringIO("arm\nstart\n")):
                self.assertTrue(stdin_callbacks2[0](0, None))
                self.assertTrue(stdin_callbacks2[0](0, None))
            self.assertEqual(unit2.controller.state, ControlState.ARMED)
            self.assertEqual(unit2.controller.stats.last_reason, "no_fresh_landmark")
            blocked = [c for c in log.call_args_list if c.kwargs.get("step") == "start_pointer_test" and c.args[0] == "BLOCKED"]
            self.assertEqual(len(blocked), 1)
            self.assertEqual(blocked[0].kwargs["reason"], "no_fresh_landmark")
        unit2.backend.close()

    def test_status_and_summary_expose_grouped_rejections(self):
        app = make_app()
        activate_controller(app, self)
        app.clock.advance(0.02)
        app.handle_packet(make_hand_packet(app.clock, conf=0.2))
        self.assertEqual(app.controller.stats.rejected_by_reason, {"low_confidence": 1})
        with mock.patch.object(parent, "log") as log:
            app.cmd_status()
        status_logs = [c for c in log.call_args_list if c.kwargs.get("step") == "status"]
        self.assertEqual(len(status_logs), 1)
        self.assertEqual(status_logs[0].kwargs["rejected_count"], 1)
        self.assertEqual(status_logs[0].kwargs["rejected_by_reason"], {"low_confidence": 1})
        with mock.patch.object(parent, "log") as log:
            app.cleanup()
        summary_logs = [c for c in log.call_args_list if c.kwargs.get("step") == "summary"]
        self.assertEqual(len(summary_logs), 1)
        self.assertEqual(summary_logs[0].kwargs["rejected_count"], 1)
        self.assertEqual(summary_logs[0].kwargs["rejected_by_reason"], {"low_confidence": 1})

    def test_parent_dispatch_and_rejection_diagnostics_requested_accepted_reason(self):
        app = make_app(dead_zone=0.0, smoothing_alpha=1.0, sensitivity=512.0, max_step_px=35.0, max_cumulative_px=100.0, dispatch_hz_limit=240.0)
        activate_controller(app, self)
        with mock.patch.object(parent, "log") as log:
            for step in range(1, 11):
                app.clock.advance(0.02)
                app.handle_packet(make_hand_packet(app.clock, x=0.5 + step * 0.002, y=0.5, conf=1.0))
            for _ in range(2):
                app.clock.advance(0.02)
                app.handle_packet(make_hand_packet(app.clock, x=0.6, y=0.5, conf=0.2))
            dispatches = [c for c in log.call_args_list if c.kwargs.get("step") == "pointer_dispatch"]
            self.assertEqual(len(dispatches), 1)
            self.assertEqual(dispatches[0].kwargs["dispatch_count"], 10)
            self.assertLess(dispatches[0].kwargs["requested_dx"], 0.0)
            self.assertEqual(dispatches[0].kwargs["requested_dx"], dispatches[0].kwargs["accepted_dx"])
            self.assertEqual(dispatches[0].kwargs["dx"], dispatches[0].kwargs["accepted_dx"])
            self.assertEqual(dispatches[0].kwargs["rejection_reason"], "")
            rejections = [c for c in log.call_args_list if c.kwargs.get("step") == "pointer_rejection"]
            self.assertEqual(len(rejections), 1)
            self.assertEqual(rejections[0].kwargs["rejection_reason"], "low_confidence")
            self.assertEqual(rejections[0].kwargs["requested_dx"], 0.0)
            self.assertEqual(rejections[0].kwargs["accepted_dx"], 0.0)
            self.assertEqual(rejections[0].kwargs["rejected_by_reason"], {"low_confidence": 1})
            app.cmd_status()
        status_logs = [c for c in log.call_args_list if c.kwargs.get("step") == "status"]
        self.assertEqual(len(status_logs), 1)
        self.assertEqual(status_logs[0].kwargs["last_rejection_reason"], "low_confidence")
        self.assertEqual(status_logs[0].kwargs["last_requested_dx"], 0.0)
        with mock.patch.object(parent, "log") as log:
            app.cleanup()
        summary_logs = [c for c in log.call_args_list if c.kwargs.get("step") == "summary"]
        self.assertEqual(len(summary_logs), 1)
        self.assertEqual(summary_logs[0].kwargs["last_rejection_reason"], "low_confidence")

    def test_probe_dispatch_and_rejection_diagnostics_requested_accepted_reason(self):
        clock = FakeClock()
        unit = self.make_probe_unit(clock)
        unit.controller.config = probe_module.PointerConfig(dead_zone=0.0, smoothing_alpha=1.0, sensitivity=512.0, max_step_px=35.0, max_cumulative_px=100.0, dispatch_hz_limit=240.0)
        hands = [[]]

        def fake_parse(result, ts, w, h):
            return {"packet": {"hands": hands[0], "state": "Tracked" if hands[0] else "TrackingLost"}}

        def hand(x, conf):
            return [{"hand_id": 0, "handedness": "Right", "handedness_score": conf, "landmarks": [{"x": x, "y": 0.5, "z": 0.0}] * 21}]

        with mock.patch.object(probe_module.GLib, "timeout_add", return_value=140), \
             mock.patch.object(probe_module.time, "monotonic_ns", side_effect=lambda: int(clock.now() * 1_000_000_000)), \
             mock.patch.object(probe_module, "parse_hand_result", side_effect=fake_parse), \
             mock.patch.object(probe_module, "log") as log:
            activate_controller(unit, self)
            for step in range(1, 11):
                clock.advance(0.02)
                hands[0] = hand(0.5 + step * 0.002, 1.0)
                unit.on_frame()
            for _ in range(2):
                clock.advance(0.02)
                hands[0] = hand(0.6, 0.2)
                unit.on_frame()
            dispatches = [c for c in log.call_args_list if c.kwargs.get("step") == "pointer_dispatch"]
            self.assertEqual(len(dispatches), 1)
            self.assertEqual(dispatches[0].kwargs["dispatch_count"], 10)
            self.assertLess(dispatches[0].kwargs["requested_dx"], 0.0)
            self.assertEqual(dispatches[0].kwargs["requested_dx"], dispatches[0].kwargs["accepted_dx"])
            self.assertEqual(dispatches[0].kwargs["dx"], dispatches[0].kwargs["accepted_dx"])
            self.assertEqual(dispatches[0].kwargs["rejection_reason"], "")
            rejections = [c for c in log.call_args_list if c.kwargs.get("step") == "pointer_rejection"]
            self.assertEqual(len(rejections), 1)
            self.assertEqual(rejections[0].kwargs["rejection_reason"], "low_confidence")
            self.assertEqual(rejections[0].kwargs["requested_dx"], 0.0)
            self.assertEqual(rejections[0].kwargs["accepted_dx"], 0.0)
            self.assertEqual(rejections[0].kwargs["rejected_by_reason"], {"low_confidence": 1})
            stdin_callbacks = []
            with mock.patch.object(probe_module.GLib, "io_add_watch", side_effect=lambda fd, cond, cb: (stdin_callbacks.append(cb), 150)[1]):
                unit.start_stdin_watch()
            with mock.patch.object(probe_module.sys, "stdin", io.StringIO("status\n")):
                self.assertTrue(stdin_callbacks[0](0, None))
        status_logs = [c for c in log.call_args_list if c.kwargs.get("step") == "status"]
        self.assertEqual(len(status_logs), 1)
        self.assertEqual(status_logs[0].kwargs["last_rejection_reason"], "low_confidence")
        self.assertEqual(status_logs[0].kwargs["last_requested_dx"], 0.0)
        with mock.patch.object(probe_module, "log") as clean_log:
            unit.cleanup()
        summary_logs = [c for c in clean_log.call_args_list if c.kwargs.get("step") == "summary"]
        self.assertEqual(len(summary_logs), 1)
        self.assertEqual(summary_logs[0].kwargs["last_rejection_reason"], "low_confidence")
        unit.backend.close()

    def test_supervised_harnesses_use_explicit_600px_budget_and_log_it(self):
        self.assertEqual(parent.PointerConfig().max_cumulative_px, 100.0)
        self.assertEqual(probe_module.PointerConfig().max_cumulative_px, 100.0)
        app = parent.App.__new__(parent.App)
        app.loop = mock.Mock()
        app.backend = FakeBackend()
        app.gs_session = "gs"
        app.rd_session = None
        app.config = parent.PointerConfig(
            max_cumulative_px=parent.DIAGNOSTIC_MAX_CUMULATIVE_PX,
            tracking_lost_missed_frames=2,
        )
        app.clock = FakeClock()
        app.fake_watchdog = FakeWatchdog()
        app.controller = PointerController(
            app.config,
            adapter=NullPointerAdapter(),
            now=app.clock.now,
            schedule_watchdog=app.fake_watchdog.schedule,
            cancel_watchdog=app.fake_watchdog.cancel,
        )
        app.worker = None
        app.listener = None
        app.sock = None
        app.stream = None
        app.frame_watch_id = None
        app.calibration_samples = []
        app.calibrated = False
        app.latest_tip = None
        app.missed_hand_frames = 0
        app.recovery_confirm_frames = 0
        app.exit_code = 0
        app.activated = 0
        app.deactivated = 0
        app.last_packet_us = 0
        app.dispatch_log_every = 10
        app.rejection_log_counts = {}
        with mock.patch.object(parent, "log") as parent_log, \
             mock.patch.object(parent, "PortalBackend", return_value=FakeBackend()), \
             mock.patch.object(parent.GLib, "io_add_watch", return_value=1), \
             mock.patch.object(app, "on_stdin"):
            app.backend = FakeBackend()
            app.backend.connect_private = lambda: ":1.1"
            app.backend.register = lambda: None
            app.backend.create_global_shortcuts_session = lambda: "gs"
            app.backend.subscribe_signal = lambda *a, **k: 1
            app.backend.bind_shortcut = lambda *a, **k: FakePortalResponse(code=0, results={"shortcuts": []})
            app.start()
        start_logs = [c for c in parent_log.call_args_list if c.kwargs.get("step") == "start"]
        self.assertEqual(start_logs[0].kwargs["diagnostic_max_cumulative_px"], 600.0)
        self.assertEqual(start_logs[0].kwargs["max_step_px"], 35.0)
        self.assertEqual(start_logs[0].kwargs["max_test_duration_s"], 10.0)
        self.assertEqual(start_logs[0].kwargs["dispatch_hz_limit"], 60.0)
        self.assertEqual(app.config.max_cumulative_px, 600.0)

        clock = FakeClock()
        unit = self.make_probe_unit(clock)
        unit.controller = PointerController(
            probe_module.PointerConfig(max_cumulative_px=probe_module.DIAGNOSTIC_MAX_CUMULATIVE_PX, tracking_lost_missed_frames=2),
            adapter=unit.adapter,
            now=clock.now,
            schedule_watchdog=lambda s, cb: 1,
            cancel_watchdog=lambda sid: None,
        )
        with mock.patch.object(probe_module, "log") as probe_log, \
             mock.patch.object(probe_module.GLib, "timeout_add", return_value=1):
            unit.backend.connect_private = lambda: ":1.2"
            unit.backend.register = lambda: None
            unit.backend.create_global_shortcuts_session = lambda: "gs2"
            unit.backend.subscribe_signal = lambda *a, **k: 1
            unit.backend.bind_shortcut = lambda *a, **k: FakePortalResponse(code=0, results={"shortcuts": []})
            unit.start()
        diag_logs = [c for c in probe_log.call_args_list if c.kwargs.get("step") == "diagnostic_config"]
        self.assertEqual(diag_logs[0].kwargs["diagnostic_max_cumulative_px"], 600.0)
        self.assertEqual(diag_logs[0].kwargs["max_step_px"], 35.0)
        self.assertEqual(diag_logs[0].kwargs["max_test_duration_s"], 10.0)
        self.assertEqual(diag_logs[0].kwargs["dispatch_hz_limit"], 60.0)
        self.assertEqual(unit.controller.config.max_cumulative_px, 600.0)


if __name__ == "__main__":
    unittest.main()

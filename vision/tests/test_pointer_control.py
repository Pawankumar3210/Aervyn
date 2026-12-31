from dataclasses import FrozenInstanceError
import os
import sys
import unittest
from unittest import mock

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from pointer_control import ControlState, PointerConfig, PointerController, NullPointerAdapter, TRACKING_RECOVERY_CONFIRM_FRAMES, tracking_lost_missed_frames_from_env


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
    def __init__(self, schedule_error=None, handle_override=None, cancel_error=None, cancel_result=None):
        self.items = {}
        self.cancelled = []
        self.next_id = 1
        self.schedule_error = schedule_error
        self.handle_override = handle_override
        self.cancel_error = cancel_error
        self.cancel_result = cancel_result

    def schedule(self, seconds, callback):
        if self.schedule_error is not None:
            raise self.schedule_error
        handle = self.next_id if self.handle_override is None else self.handle_override
        self.next_id += 1
        if type(handle) is int and handle > 0:
            self.items[handle] = (seconds, callback)
        return handle

    def cancel(self, source_id):
        self.cancelled.append(source_id)
        if self.cancel_error is not None:
            raise self.cancel_error
        if self.cancel_result is False:
            return False
        self.items.pop(source_id, None)

    def fire_all(self):
        for handle, (_, callback) in list(self.items.items()):
            self.items.pop(handle, None)
            callback()


class PointerControlTests(unittest.TestCase):
    def make(self, watchdog=None, **kwargs):
        clock = FakeClock()
        kwargs.setdefault("mirror_x", False)
        cfg = PointerConfig(**kwargs)
        adapter = NullPointerAdapter()
        watchdog = watchdog or FakeWatchdog()
        ctl = PointerController(
            config=cfg,
            adapter=adapter,
            now=clock.now,
            schedule_watchdog=watchdog.schedule,
            cancel_watchdog=watchdog.cancel,
        )
        ctl.fake_watchdog = watchdog
        return clock, cfg, adapter, ctl

    def arm_and_activate(self, ctl, x=0.5, y=0.5):
        self.assertTrue(ctl.set_state(ControlState.INITIALIZING))
        self.assertTrue(ctl.set_state(ControlState.PERMISSION_REQUIRED))
        self.assertTrue(ctl.arm())
        self.assertTrue(ctl.calibrate(x, y, 1.0))
        self.assertTrue(ctl.activate())

    def test_default_stopped_and_no_dispatch(self):
        _, _, adapter, ctl = self.make()
        self.assertEqual(ctl.state, ControlState.STOPPED)
        res = ctl.update_landmark(x=0.6, y=0.5, confidence=1.0, timestamp_us=1000)
        self.assertFalse(res["dispatched"])
        self.assertEqual(adapter.moves, [])

    def test_manual_arm_then_activate_required(self):
        clock, _, adapter, ctl = self.make()
        ctl.set_state(ControlState.INITIALIZING)
        ctl.set_state(ControlState.PERMISSION_REQUIRED)
        self.assertTrue(ctl.arm())
        self.assertFalse(ctl.activate())
        self.assertTrue(ctl.calibrate(0.5, 0.5, 1.0))
        self.assertTrue(ctl.activate())
        clock.advance(0.02)
        res = ctl.update_landmark(x=0.52, y=0.5, confidence=1.0, timestamp_us=clock.us())
        self.assertTrue(res["dispatched"])
        self.assertEqual(len(adapter.moves), 1)

    def test_activate_refuses_missing_scheduler(self):
        clock = FakeClock()
        adapter = NullPointerAdapter()
        ctl = PointerController(now=clock.now, adapter=adapter)
        self.assertIsNone(ctl._schedule_watchdog)
        self.assertIsNone(ctl._cancel_watchdog_hook)
        ctl.set_state(ControlState.INITIALIZING)
        ctl.set_state(ControlState.PERMISSION_REQUIRED)
        self.assertTrue(ctl.arm())
        self.assertTrue(ctl.calibrate(0.5, 0.5, 1.0))
        self.assertFalse(ctl.activate())
        self.assertEqual(ctl.stats.last_reason, "watchdog_required")
        self.assertEqual(ctl.state, ControlState.ARMED)
        self.assertIsNone(ctl._active_deadline)
        clock.advance(0.02)
        res = ctl.update_landmark(x=0.6, y=0.5, confidence=1.0, timestamp_us=clock.us())
        self.assertFalse(res["dispatched"])
        self.assertEqual(adapter.moves, [])

    def test_activate_refuses_partial_hooks(self):
        clock, _, adapter, ctl = self.make()
        ctl._schedule_watchdog = None
        ctl.set_state(ControlState.INITIALIZING)
        ctl.set_state(ControlState.PERMISSION_REQUIRED)
        self.assertTrue(ctl.arm())
        self.assertTrue(ctl.calibrate(0.5, 0.5, 1.0))
        self.assertFalse(ctl.activate())
        self.assertEqual(ctl.stats.last_reason, "watchdog_required")
        self.assertEqual(ctl.state, ControlState.ARMED)

        watchdog = FakeWatchdog()
        ctl2 = PointerController(now=clock.now, adapter=adapter, schedule_watchdog=watchdog.schedule)
        ctl2.set_state(ControlState.INITIALIZING)
        ctl2.set_state(ControlState.PERMISSION_REQUIRED)
        ctl2.arm()
        ctl2.calibrate(0.5, 0.5, 1.0)
        self.assertFalse(ctl2.activate())
        self.assertEqual(ctl2.stats.last_reason, "watchdog_required")
        self.assertEqual(ctl2.state, ControlState.ARMED)
        self.assertEqual(adapter.moves, [])

    def test_activate_refuses_scheduling_failure(self):
        clock = FakeClock()
        adapter = NullPointerAdapter()
        watchdog = FakeWatchdog(schedule_error=RuntimeError("boom"))
        ctl = PointerController(now=clock.now, adapter=adapter, schedule_watchdog=watchdog.schedule, cancel_watchdog=watchdog.cancel)
        ctl.set_state(ControlState.INITIALIZING)
        ctl.set_state(ControlState.PERMISSION_REQUIRED)
        self.assertTrue(ctl.arm())
        self.assertTrue(ctl.calibrate(0.5, 0.5, 1.0))
        self.assertFalse(ctl.activate())
        self.assertEqual(ctl.stats.last_reason, "watchdog_schedule_failed")
        self.assertEqual(ctl.state, ControlState.ARMED)
        self.assertIsNone(ctl._active_deadline)
        clock.advance(0.02)
        res = ctl.update_landmark(x=0.6, y=0.5, confidence=1.0, timestamp_us=clock.us())
        self.assertFalse(res["dispatched"])
        self.assertEqual(adapter.moves, [])

    def test_activate_refuses_invalid_timer_handle(self):
        clock = FakeClock()
        adapter = NullPointerAdapter()
        captured = []
        for invalid in (None, 0, -1, True, "id"):
            watchdog = FakeWatchdog()
            ctl = PointerController(
                now=clock.now,
                adapter=adapter,
                schedule_watchdog=lambda seconds, cb, inv=invalid: (captured.append(cb), inv)[1],
                cancel_watchdog=watchdog.cancel,
            )
            ctl.set_state(ControlState.INITIALIZING)
            ctl.set_state(ControlState.PERMISSION_REQUIRED)
            self.assertTrue(ctl.arm())
            self.assertTrue(ctl.calibrate(0.5, 0.5, 1.0))
            self.assertFalse(ctl.activate())
            self.assertEqual(ctl.stats.last_reason, "watchdog_invalid_handle")
            self.assertEqual(ctl.state, ControlState.ARMED)
            self.assertIsNone(ctl._active_deadline)
            clock.advance(0.02)
            res = ctl.update_landmark(x=0.6, y=0.5, confidence=1.0, timestamp_us=clock.us())
            self.assertFalse(res["dispatched"])
        for callback in captured:
            self.assertFalse(callback())
        self.assertEqual(adapter.moves, [])

    def test_successful_activation_with_fake_watchdog(self):
        clock, cfg, adapter, ctl = self.make()
        self.arm_and_activate(ctl)
        self.assertEqual(ctl.state, ControlState.ACTIVE)
        self.assertEqual(ctl._active_deadline, clock.now() + cfg.max_test_duration_s)
        self.assertEqual(len(ctl.fake_watchdog.items), 1)
        self.assertEqual(adapter.moves, [])

    def test_watchdog_expires_without_frames_and_pauses(self):
        clock, _, adapter, ctl = self.make(max_test_duration_s=0.05)
        self.arm_and_activate(ctl)
        clock.advance(0.06)
        ctl.fake_watchdog.fire_all()
        self.assertEqual(ctl.state, ControlState.PAUSED)
        self.assertEqual(ctl.stats.last_reason, "test_timeout")
        self.assertIsNone(ctl._active_deadline)
        self.assertFalse(ctl._emergency_latched)
        self.assertEqual(adapter.moves, [])

    def test_watchdog_early_callback_reschedules_without_pausing(self):
        clock, cfg, _, ctl = self.make(max_test_duration_s=0.05)
        self.arm_and_activate(ctl)
        deadline = ctl._active_deadline
        generation = ctl._watchdog_generation
        clock.advance(0.02)
        ctl.fake_watchdog.fire_all()
        self.assertEqual(ctl.state, ControlState.ACTIVE)
        self.assertEqual(ctl._active_deadline, deadline)
        self.assertEqual(ctl._watchdog_generation, generation)
        self.assertEqual(len(ctl.fake_watchdog.items), 1)
        clock.advance(0.04)
        ctl.fake_watchdog.fire_all()
        self.assertEqual(ctl.state, ControlState.PAUSED)
        self.assertEqual(ctl.stats.last_reason, "test_timeout")
        self.assertEqual(ctl.adapter.moves, [])

    def test_watchdog_deadline_preserved_through_tracking_lost(self):
        clock, _, _, ctl = self.make()
        self.arm_and_activate(ctl)
        deadline = ctl._active_deadline
        generation = ctl._watchdog_generation
        source = ctl._watchdog_source_id
        self.assertTrue(ctl.mark_tracking_lost())
        self.assertEqual(ctl.state, ControlState.TRACKING_LOST)
        self.assertIsNone(ctl._active_since)
        self.assertEqual(ctl._active_deadline, deadline)
        self.assertEqual(ctl._watchdog_generation, generation)
        self.assertIn(source, ctl.fake_watchdog.items)

    def test_watchdog_expires_during_tracking_lost_without_frames(self):
        clock, _, adapter, ctl = self.make(max_test_duration_s=0.05)
        self.arm_and_activate(ctl)
        self.assertTrue(ctl.mark_tracking_lost())
        clock.advance(0.06)
        ctl.fake_watchdog.fire_all()
        self.assertEqual(ctl.state, ControlState.PAUSED)
        self.assertEqual(ctl.stats.last_reason, "test_timeout")
        self.assertIsNone(ctl._active_deadline)
        self.assertEqual(adapter.moves, [])

    def test_watchdog_cancelled_on_pause(self):
        _, _, _, ctl = self.make()
        self.arm_and_activate(ctl)
        source = ctl._watchdog_source_id
        generation = ctl._watchdog_generation
        self.assertTrue(ctl.pause("manual_pause"))
        self.assertEqual(ctl.state, ControlState.PAUSED)
        self.assertIsNone(ctl._active_deadline)
        self.assertGreater(ctl._watchdog_generation, generation)
        self.assertEqual(ctl.fake_watchdog.items, {})
        self.assertIn(source, ctl.fake_watchdog.cancelled)

    def test_watchdog_cancelled_on_stop(self):
        _, _, _, ctl = self.make()
        self.arm_and_activate(ctl)
        source = ctl._watchdog_source_id
        self.assertTrue(ctl.set_state(ControlState.STOPPED))
        self.assertIsNone(ctl._active_deadline)
        self.assertEqual(ctl.fake_watchdog.items, {})
        self.assertIn(source, ctl.fake_watchdog.cancelled)

    def test_watchdog_cancelled_on_emergency_stop(self):
        _, _, _, ctl = self.make()
        self.arm_and_activate(ctl)
        source = ctl._watchdog_source_id
        self.assertTrue(ctl.emergency_stop())
        self.assertEqual(ctl.state, ControlState.PAUSED)
        self.assertTrue(ctl._emergency_latched)
        self.assertIsNone(ctl._active_deadline)
        self.assertEqual(ctl.fake_watchdog.items, {})
        self.assertIn(source, ctl.fake_watchdog.cancelled)

    def test_cancelled_watchdog_from_earlier_session_cannot_pause_new_session(self):
        clock, _, adapter, ctl = self.make()
        stale_callbacks = []
        original_schedule = ctl.fake_watchdog.schedule

        def capturing_schedule(seconds, callback):
            stale_callbacks.append(callback)
            return original_schedule(seconds, callback)

        ctl._schedule_watchdog = capturing_schedule
        self.arm_and_activate(ctl)
        self.assertTrue(ctl.emergency_stop())
        self.assertTrue(ctl.clear_emergency())
        self.assertTrue(ctl.arm())
        self.assertTrue(ctl.calibrate(0.5, 0.5, 1.0))
        self.assertTrue(ctl.activate())
        deadline = ctl._active_deadline
        self.assertFalse(stale_callbacks[0]())
        self.assertEqual(ctl.state, ControlState.ACTIVE)
        self.assertEqual(ctl._active_deadline, deadline)
        self.assertEqual(adapter.moves, [])

    def test_late_watchdog_callback_after_emergency_stop_keeps_latch(self):
        clock, _, adapter, ctl = self.make()
        stale_callbacks = []
        original_schedule = ctl.fake_watchdog.schedule

        def capturing_schedule(seconds, callback):
            stale_callbacks.append(callback)
            return original_schedule(seconds, callback)

        ctl._schedule_watchdog = capturing_schedule
        self.arm_and_activate(ctl)
        self.assertTrue(ctl.emergency_stop())
        self.assertFalse(stale_callbacks[0]())
        self.assertEqual(ctl.state, ControlState.PAUSED)
        self.assertTrue(ctl._emergency_latched)
        self.assertFalse(ctl.arm())
        self.assertEqual(adapter.moves, [])

    def test_emergency_stop_blocks_dispatch_and_requires_manual_recovery(self):
        clock, _, adapter, ctl = self.make()
        self.arm_and_activate(ctl)
        clock.advance(0.02)
        r1 = ctl.update_landmark(x=0.52, y=0.5, confidence=1.0, timestamp_us=clock.us())
        self.assertTrue(r1["dispatched"])
        self.assertTrue(ctl.emergency_stop())
        self.assertEqual(ctl.state, ControlState.PAUSED)
        clock.advance(0.02)
        r2 = ctl.update_landmark(x=0.55, y=0.5, confidence=1.0, timestamp_us=clock.us())
        self.assertFalse(r2["dispatched"])
        self.assertEqual(r2["reason"], "emergency_latched")
        self.assertEqual(ctl.stats.dispatch_count, 1)
        self.assertFalse(ctl.activate())
        self.assertFalse(ctl.arm())
        self.assertTrue(ctl.clear_emergency())
        self.assertTrue(ctl.arm())
        self.assertTrue(ctl.calibrate(0.5, 0.5, 1.0))
        self.assertTrue(ctl.activate())

    def test_emergency_stop_during_tracking_lost_blocks_dispatch_and_requires_manual_recovery(self):
        clock, _, adapter, ctl = self.make()
        self.arm_and_activate(ctl)
        self.assertTrue(ctl.mark_tracking_lost())
        self.assertTrue(ctl.emergency_stop())
        self.assertEqual(ctl.state, ControlState.PAUSED)
        self.assertTrue(ctl._emergency_latched)
        self.assertIsNone(ctl._active_deadline)
        clock.advance(0.02)
        res = ctl.update_landmark(x=0.55, y=0.5, confidence=1.0, timestamp_us=clock.us())
        self.assertFalse(res["dispatched"])
        self.assertEqual(adapter.moves, [])
        self.assertFalse(ctl.arm())
        self.assertFalse(ctl.activate())
        self.assertTrue(ctl.clear_emergency())
        self.assertTrue(ctl.arm())
        self.assertTrue(ctl.calibrate(0.5, 0.5, 1.0))
        self.assertTrue(ctl.activate())

    def test_deactivated_does_not_resume(self):
        _, _, _, ctl = self.make()
        self.arm_and_activate(ctl)
        ctl.emergency_stop("activated")
        self.assertEqual(ctl.state, ControlState.PAUSED)
        self.assertFalse(ctl.activate())

    def test_tracking_loss_freezes(self):
        clock, _, adapter, ctl = self.make()
        self.arm_and_activate(ctl)
        clock.advance(0.02)
        ctl.update_landmark(x=0.52, y=0.5, confidence=1.0, timestamp_us=clock.us())
        self.assertTrue(ctl.mark_tracking_lost())
        clock.advance(0.02)
        r = ctl.update_landmark(x=0.55, y=0.5, confidence=1.0, timestamp_us=clock.us())
        self.assertFalse(r["dispatched"])
        self.assertEqual(len(adapter.moves), 1)

    def test_invalid_landmark_rejected(self):
        clock, _, adapter, ctl = self.make()
        self.arm_and_activate(ctl)
        clock.advance(0.02)
        r = ctl.update_landmark(x=1.5, y=0.5, confidence=1.0, timestamp_us=clock.us())
        self.assertFalse(r["dispatched"])
        self.assertEqual(r["reason"], "invalid_landmark")
        self.assertEqual(adapter.moves, [])

    def test_stale_landmark_rejected(self):
        clock, _, adapter, ctl = self.make()
        self.arm_and_activate(ctl)
        clock.advance(0.02)
        ts1 = clock.us()
        r1 = ctl.update_landmark(x=0.52, y=0.5, confidence=1.0, timestamp_us=ts1)
        self.assertTrue(r1["dispatched"])
        clock.advance(0.02)
        r2 = ctl.update_landmark(x=0.53, y=0.5, confidence=1.0, timestamp_us=ts1 - 1000)
        self.assertFalse(r2["dispatched"])
        self.assertEqual(r2["reason"], "stale_landmark")

    def test_timestamp_rejects_boolean_and_invalid(self):
        clock, _, adapter, ctl = self.make()
        self.arm_and_activate(ctl)
        clock.advance(0.02)
        for bad in (True, False, 1.5, "1000", None):
            res = ctl.update_landmark(x=0.52, y=0.5, confidence=1.0, timestamp_us=bad)
            self.assertFalse(res["dispatched"])
            self.assertEqual(res["reason"], "invalid_timestamp")
        self.assertEqual(adapter.moves, [])

    def test_timestamp_rejects_negative(self):
        clock, _, adapter, ctl = self.make()
        self.arm_and_activate(ctl)
        clock.advance(0.02)
        res = ctl.update_landmark(x=0.52, y=0.5, confidence=1.0, timestamp_us=-1)
        self.assertFalse(res["dispatched"])
        self.assertEqual(res["reason"], "invalid_timestamp")
        self.assertEqual(adapter.moves, [])

    def test_timestamp_rejects_stale_and_future(self):
        clock, _, _, ctl = self.make()
        self.arm_and_activate(ctl)
        clock.advance(0.02)
        stale = ctl.update_landmark(x=0.52, y=0.5, confidence=1.0, timestamp_us=clock.us() - 250_001)
        self.assertFalse(stale["dispatched"])
        self.assertEqual(stale["reason"], "stale_landmark")
        future = ctl.update_landmark(x=0.52, y=0.5, confidence=1.0, timestamp_us=clock.us() + 250_001)
        self.assertFalse(future["dispatched"])
        self.assertEqual(future["reason"], "future_landmark")

    def test_timestamp_rejects_non_monotonic(self):
        clock, _, adapter, ctl = self.make()
        self.arm_and_activate(ctl)
        clock.advance(0.02)
        ts = clock.us()
        self.assertTrue(ctl.update_landmark(x=0.52, y=0.5, confidence=1.0, timestamp_us=ts)["dispatched"])
        clock.advance(0.02)
        same = ctl.update_landmark(x=0.53, y=0.5, confidence=1.0, timestamp_us=ts)
        self.assertFalse(same["dispatched"])
        self.assertEqual(same["reason"], "stale_landmark")
        older = ctl.update_landmark(x=0.53, y=0.5, confidence=1.0, timestamp_us=ts - 1)
        self.assertFalse(older["dispatched"])
        self.assertEqual(older["reason"], "stale_landmark")
        self.assertEqual(len(adapter.moves), 1)

    def test_timestamp_exact_boundary_accepted(self):
        clock, cfg, adapter, ctl = self.make()
        self.arm_and_activate(ctl)
        clock.advance(0.02)
        base = clock.us()
        self.assertTrue(ctl.update_landmark(x=0.52, y=0.5, confidence=1.0, timestamp_us=base)["dispatched"])

        clock2, _, adapter2, ctl2 = self.make()
        self.arm_and_activate(ctl2)
        clock2.advance(0.02)
        exact_old = clock2.us() - cfg.max_landmark_age_us
        self.assertTrue(ctl2.update_landmark(x=0.52, y=0.5, confidence=1.0, timestamp_us=exact_old)["dispatched"])

        clock3, _, adapter3, ctl3 = self.make()
        self.arm_and_activate(ctl3)
        clock3.advance(0.02)
        exact_future = clock3.us() + cfg.max_future_skew_us
        self.assertTrue(ctl3.update_landmark(x=0.52, y=0.5, confidence=1.0, timestamp_us=exact_future)["dispatched"])
        self.assertEqual(len(adapter.moves), 1)
        self.assertEqual(len(adapter2.moves), 1)
        self.assertEqual(len(adapter3.moves), 1)

    def test_dead_zone(self):
        clock, _, adapter, ctl = self.make(dead_zone=0.01, sensitivity=1000.0)
        self.arm_and_activate(ctl)
        clock.advance(0.02)
        r = ctl.update_landmark(x=0.505, y=0.5, confidence=1.0, timestamp_us=clock.us())
        self.assertFalse(r["dispatched"])
        self.assertEqual(adapter.moves, [])

    def test_smoothing_and_max_step(self):
        clock, _, adapter, ctl = self.make(smoothing_alpha=0.5, max_step_px=10.0, sensitivity=1000.0, dead_zone=0.0)
        self.arm_and_activate(ctl)
        clock.advance(0.02)
        r = ctl.update_landmark(x=0.6, y=0.5, confidence=1.0, timestamp_us=clock.us())
        self.assertTrue(r["dispatched"])
        dx, dy = adapter.moves[-1]
        self.assertLessEqual(abs(dx), 10.0)
        self.assertGreater(dx, 0.0)
        self.assertLessEqual(abs(dy), 10.0)

    def test_cumulative_limit_and_timeout(self):
        clock, _, adapter, ctl = self.make(max_cumulative_px=20.0, max_step_px=20.0, sensitivity=1000.0, dead_zone=0.0, smoothing_alpha=1.0, dispatch_hz_limit=240.0)
        self.arm_and_activate(ctl)
        clock.advance(0.02)
        r1 = ctl.update_landmark(x=0.6, y=0.5, confidence=1.0, timestamp_us=clock.us())
        self.assertTrue(r1["dispatched"])
        self.assertLessEqual(abs(ctl.stats.cumulative_dx), 20.0)
        clock.advance(0.02)
        r2 = ctl.update_landmark(x=0.8, y=0.5, confidence=1.0, timestamp_us=clock.us())
        self.assertLessEqual(abs(ctl.stats.cumulative_dx), 20.0)
        self.assertLessEqual(ctl.stats.total_distance_px, 20.0)

    def test_total_distance_budget_exact_boundary_accepted(self):
        clock, _, adapter, ctl = self.make(max_cumulative_px=10.0, max_step_px=10.0, sensitivity=512.0, dead_zone=0.0, smoothing_alpha=1.0, mirror_x=False, mirror_y=False, dispatch_hz_limit=240.0)
        self.arm_and_activate(ctl)
        clock.advance(0.02)
        self.assertTrue(ctl.update_landmark(x=0.5 + 5 / 512, y=0.5, confidence=1.0, timestamp_us=clock.us())["dispatched"])
        clock.advance(0.02)
        self.assertTrue(ctl.update_landmark(x=0.5, y=0.5, confidence=1.0, timestamp_us=clock.us())["dispatched"])
        self.assertEqual(ctl.stats.total_distance_px, 10.0)
        clock.advance(0.02)
        r3 = ctl.update_landmark(x=0.5 + 5 / 512, y=0.5, confidence=1.0, timestamp_us=clock.us())
        self.assertFalse(r3["dispatched"])
        self.assertEqual(r3["reason"], "distance_budget_exhausted")
        self.assertEqual(ctl.stats.total_distance_px, 10.0)
        self.assertEqual(len(adapter.moves), 2)

    def test_total_distance_budget_just_over_boundary_rejected(self):
        clock, _, adapter, ctl = self.make(max_cumulative_px=10.0, max_step_px=10.0, sensitivity=512.0, dead_zone=0.0, smoothing_alpha=1.0, mirror_x=False, mirror_y=False, dispatch_hz_limit=240.0)
        self.arm_and_activate(ctl)
        clock.advance(0.02)
        self.assertTrue(ctl.update_landmark(x=0.5 + 6 / 512, y=0.5, confidence=1.0, timestamp_us=clock.us())["dispatched"])
        self.assertEqual(ctl.stats.total_distance_px, 6.0)
        clock.advance(0.02)
        r2 = ctl.update_landmark(x=0.5 - 6 / 512, y=0.5, confidence=1.0, timestamp_us=clock.us())
        self.assertFalse(r2["dispatched"])
        self.assertEqual(r2["reason"], "distance_budget_exhausted")
        self.assertEqual(ctl.stats.total_distance_px, 6.0)
        self.assertEqual(len(adapter.moves), 1)

    def test_total_distance_budget_diagonal_movement(self):
        clock, _, adapter, ctl = self.make(max_cumulative_px=5.0, max_step_px=10.0, sensitivity=512.0, dead_zone=0.0, smoothing_alpha=1.0, mirror_x=False, mirror_y=False, dispatch_hz_limit=240.0)
        self.arm_and_activate(ctl)
        clock.advance(0.02)
        r1 = ctl.update_landmark(x=0.5 + 3 / 512, y=0.5 + 4 / 512, confidence=1.0, timestamp_us=clock.us())
        self.assertTrue(r1["dispatched"])
        self.assertEqual(adapter.moves[-1], (3.0, 4.0))
        self.assertEqual(ctl.stats.total_distance_px, 5.0)
        clock.advance(0.02)
        r2 = ctl.update_landmark(x=0.5 - 3 / 512, y=0.5 - 4 / 512, confidence=1.0, timestamp_us=clock.us())
        self.assertFalse(r2["dispatched"])
        self.assertEqual(r2["reason"], "distance_budget_exhausted")
        self.assertEqual(ctl.stats.total_distance_px, 5.0)
        self.assertEqual(len(adapter.moves), 1)

    def test_total_distance_budget_repeated_small_movements(self):
        clock, _, adapter, ctl = self.make(max_cumulative_px=1.0, max_step_px=10.0, sensitivity=512.0, dead_zone=0.0, smoothing_alpha=1.0, mirror_x=False, mirror_y=False, dispatch_hz_limit=240.0)
        self.arm_and_activate(ctl)
        delta = 0.125 / 512.0
        for step in range(9):
            clock.advance(0.02)
            x = 0.5 + delta if step % 2 == 0 else 0.5
            res = ctl.update_landmark(x=x, y=0.5, confidence=1.0, timestamp_us=clock.us())
            if step < 8:
                self.assertTrue(res["dispatched"])
            else:
                self.assertFalse(res["dispatched"])
                self.assertEqual(res["reason"], "distance_budget_exhausted")
        self.assertEqual(len(adapter.moves), 8)
        self.assertEqual(ctl.stats.total_distance_px, 1.0)

    def test_per_axis_and_max_step_limits_preserved(self):
        clock, _, adapter, ctl = self.make(max_cumulative_px=20.0, max_step_px=8.0, sensitivity=1000.0, dead_zone=0.0, smoothing_alpha=1.0, mirror_x=False, mirror_y=False, dispatch_hz_limit=240.0)
        self.arm_and_activate(ctl)
        clock.advance(0.02)
        r = ctl.update_landmark(x=0.56, y=0.56, confidence=1.0, timestamp_us=clock.us())
        self.assertTrue(r["dispatched"])
        self.assertEqual(adapter.moves[-1], (8.0, 8.0))
        self.assertLessEqual(abs(ctl.stats.cumulative_dx), 20.0)
        self.assertLessEqual(abs(ctl.stats.cumulative_dy), 20.0)

    def test_calibration_mirror_combinations(self):
        for mirror_x, mirror_y in ((False, False), (True, False), (False, True), (True, True)):
            with self.subTest(mirror_x=mirror_x, mirror_y=mirror_y):
                clock, _, adapter, ctl = self.make(
                    mirror_x=mirror_x,
                    mirror_y=mirror_y,
                    sensitivity=500.0,
                    max_step_px=100.0,
                    max_cumulative_px=100.0,
                    dead_zone=0.0,
                    smoothing_alpha=1.0,
                    dispatch_hz_limit=240.0,
                )
                ctl.set_state(ControlState.INITIALIZING)
                ctl.set_state(ControlState.PERMISSION_REQUIRED)
                self.assertTrue(ctl.arm())
                self.assertTrue(ctl.calibrate(0.4, 0.4, 1.0))
                self.assertEqual(ctl._calibration, (0.6 if mirror_x else 0.4, 0.6 if mirror_y else 0.4))
                self.assertTrue(ctl.activate())
                clock.advance(0.02)
                r = ctl.update_landmark(x=0.5, y=0.5, confidence=1.0, timestamp_us=clock.us())
                self.assertTrue(r["dispatched"])
                expected_dx = -50.0 if mirror_x else 50.0
                expected_dy = -50.0 if mirror_y else 50.0
                self.assertAlmostEqual(adapter.moves[-1][0], expected_dx)
                self.assertAlmostEqual(adapter.moves[-1][1], expected_dy)

    def test_timeout_pauses(self):
        clock, _, adapter, ctl = self.make(max_test_duration_s=0.05, sensitivity=1000.0, dead_zone=0.0, smoothing_alpha=1.0)
        self.arm_and_activate(ctl)
        clock.advance(0.02)
        r1 = ctl.update_landmark(x=0.52, y=0.5, confidence=1.0, timestamp_us=clock.us())
        self.assertTrue(r1["dispatched"])
        clock.advance(0.05)
        r2 = ctl.update_landmark(x=0.54, y=0.5, confidence=1.0, timestamp_us=clock.us())
        self.assertFalse(r2["dispatched"])
        self.assertEqual(ctl.state, ControlState.PAUSED)
        self.assertEqual(ctl.stats.last_reason, "test_timeout")

    def test_default_pointer_config_mirrors_and_budget(self):
        cfg = PointerConfig()
        self.assertTrue(cfg.mirror_x)
        self.assertFalse(cfg.mirror_y)
        self.assertEqual(cfg.max_cumulative_px, 100.0)

    def test_max_cumulative_px_absolute_ceiling(self):
        self.assertEqual(PointerConfig().max_cumulative_px, 100.0)
        PointerConfig(max_cumulative_px=100.0).validate()
        PointerConfig(max_cumulative_px=600.0).validate()
        for bad in (600.0001, 1000.0):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                PointerConfig(max_cumulative_px=bad).validate()
        with self.assertRaises(ValueError):
            self.make(max_cumulative_px=601.0)

    def test_cancel_hook_failure_is_observable_and_preserves_emergency_stop(self):
        clock = FakeClock()
        watchdog = FakeWatchdog(cancel_error=RuntimeError("cancel boom"))
        adapter = NullPointerAdapter()
        ctl = PointerController(
            config=PointerConfig(),
            adapter=adapter,
            now=clock.now,
            schedule_watchdog=watchdog.schedule,
            cancel_watchdog=watchdog.cancel,
        )
        ctl.set_state(ControlState.INITIALIZING)
        ctl.set_state(ControlState.PERMISSION_REQUIRED)
        self.assertTrue(ctl.arm())
        self.assertTrue(ctl.calibrate(0.5, 0.5, 1.0))
        self.assertTrue(ctl.activate())
        source = ctl._watchdog_source_id
        generation = ctl._watchdog_generation

        self.assertTrue(ctl.emergency_stop("emergency_shortcut"))
        self.assertEqual(ctl.state, ControlState.PAUSED)
        self.assertTrue(ctl._emergency_latched)
        self.assertEqual(ctl.stats.last_reason, "emergency_shortcut")
        self.assertIsNone(ctl._active_deadline)
        self.assertGreater(ctl._watchdog_generation, generation)
        self.assertEqual(ctl.stats.watchdog_cancel_failures, 1)
        self.assertIn(source, watchdog.cancelled)
        self.assertIn(source, watchdog.items)
        for callback in [cb for _, cb in watchdog.items.values()]:
            self.assertFalse(callback())

        clock.advance(0.02)
        res = ctl.update_landmark(x=0.6, y=0.5, confidence=1.0, timestamp_us=clock.us())
        self.assertFalse(res["dispatched"])
        self.assertEqual(res["reason"], "emergency_latched")
        self.assertEqual(adapter.moves, [])
        self.assertFalse(ctl.arm())
        self.assertTrue(ctl.clear_emergency())
        self.assertTrue(ctl.arm())
        self.assertTrue(ctl.calibrate(0.5, 0.5, 1.0))
        self.assertTrue(ctl.activate())
        clock.advance(0.02)
        self.assertTrue(ctl.update_landmark(x=0.52, y=0.5, confidence=1.0, timestamp_us=clock.us())["dispatched"])
        self.assertEqual(len(adapter.moves), 1)

    def test_reschedule_failure_during_early_watchdog_pauses_without_frames(self):
        clock, _, adapter, ctl = self.make(max_test_duration_s=0.05)
        self.arm_and_activate(ctl)
        generation = ctl._watchdog_generation
        clock.advance(0.02)
        ctl.fake_watchdog.schedule_error = RuntimeError("reschedule boom")
        ctl.fake_watchdog.fire_all()
        self.assertEqual(ctl.state, ControlState.PAUSED)
        self.assertEqual(ctl.stats.last_reason, "test_timeout")
        self.assertIsNone(ctl._active_deadline)
        self.assertGreater(ctl._watchdog_generation, generation)
        self.assertEqual(ctl.fake_watchdog.items, {})
        self.assertEqual(adapter.moves, [])

        clock2, _, adapter2, ctl2 = self.make(max_test_duration_s=0.05)
        self.arm_and_activate(ctl2)
        ctl2.fake_watchdog.handle_override = 0
        clock2.advance(0.02)
        ctl2.fake_watchdog.fire_all()
        self.assertEqual(ctl2.state, ControlState.PAUSED)
        self.assertEqual(ctl2.stats.last_reason, "test_timeout")
        self.assertIsNone(ctl2._active_deadline)
        self.assertEqual(ctl2.fake_watchdog.items, {})
        self.assertEqual(adapter2.moves, [])

    def test_removal_failure_before_reschedule_fails_safe(self):
        clock = FakeClock()
        watchdog = FakeWatchdog(cancel_error=RuntimeError("cancel boom"))
        adapter = NullPointerAdapter()
        captured = []
        original_schedule = watchdog.schedule

        def capturing_schedule(seconds, callback):
            captured.append((seconds, callback))
            return original_schedule(seconds, callback)

        ctl = PointerController(
            config=PointerConfig(max_test_duration_s=0.05),
            adapter=adapter,
            now=clock.now,
            schedule_watchdog=capturing_schedule,
            cancel_watchdog=watchdog.cancel,
        )
        ctl.set_state(ControlState.INITIALIZING)
        ctl.set_state(ControlState.PERMISSION_REQUIRED)
        self.assertTrue(ctl.arm())
        self.assertTrue(ctl.calibrate(0.5, 0.5, 1.0))
        self.assertTrue(ctl.activate())
        generation = ctl._watchdog_generation
        self.assertEqual(len(captured), 1)
        clock.advance(0.02)
        watchdog.fire_all()
        self.assertEqual(len(captured), 1)
        self.assertEqual(ctl.state, ControlState.PAUSED)
        self.assertEqual(ctl.stats.last_reason, "test_timeout")
        self.assertIsNone(ctl._active_deadline)
        self.assertGreater(ctl._watchdog_generation, generation)
        self.assertEqual(ctl.stats.watchdog_cancel_failures, 1)
        self.assertEqual(watchdog.items, {})
        self.assertEqual(adapter.moves, [])
        self.assertFalse(captured[0][1]())

    def test_public_cancel_watchdog_pauses_active_and_records_cancel_failure(self):
        clock = FakeClock()
        watchdog = FakeWatchdog(cancel_result=False)
        adapter = NullPointerAdapter()
        ctl = PointerController(
            config=PointerConfig(),
            adapter=adapter,
            now=clock.now,
            schedule_watchdog=watchdog.schedule,
            cancel_watchdog=watchdog.cancel,
        )
        ctl.set_state(ControlState.INITIALIZING)
        ctl.set_state(ControlState.PERMISSION_REQUIRED)
        self.assertTrue(ctl.arm())
        self.assertTrue(ctl.calibrate(0.5, 0.5, 1.0))
        self.assertTrue(ctl.activate())
        source = ctl._watchdog_source_id
        ctl.cancel_watchdog()
        self.assertEqual(ctl.state, ControlState.PAUSED)
        self.assertEqual(ctl.stats.last_reason, "watchdog_cancelled")
        self.assertIsNone(ctl._active_deadline)
        self.assertEqual(ctl.stats.watchdog_cancel_failures, 1)
        self.assertIn(source, watchdog.cancelled)
        self.assertIn(source, watchdog.items)
        clock.advance(0.02)
        self.assertFalse(ctl.update_landmark(x=0.6, y=0.5, confidence=1.0, timestamp_us=clock.us())["dispatched"])
        ctl.cancel_watchdog()
        self.assertEqual(ctl.stats.watchdog_cancel_failures, 1)
        self.assertEqual(adapter.moves, [])

    def test_pointer_config_is_frozen_and_cannot_bypass_ceiling(self):
        clock, cfg, adapter, ctl = self.make(
            max_cumulative_px=100.0,
            max_step_px=100.0,
            sensitivity=512.0,
            dead_zone=0.0,
            smoothing_alpha=1.0,
            mirror_x=False,
            mirror_y=False,
            dispatch_hz_limit=240.0,
        )
        with self.assertRaises(FrozenInstanceError):
            cfg.max_cumulative_px = 500.0
        with self.assertRaises(FrozenInstanceError):
            ctl.config.max_cumulative_px = 500.0
        self.assertEqual(ctl.config.max_cumulative_px, 100.0)
        self.arm_and_activate(ctl)
        delta = 50.0 / 512.0
        clock.advance(0.02)
        self.assertTrue(ctl.update_landmark(x=0.5 + delta, y=0.5, confidence=1.0, timestamp_us=clock.us())["dispatched"])
        clock.advance(0.02)
        self.assertTrue(ctl.update_landmark(x=0.5, y=0.5, confidence=1.0, timestamp_us=clock.us())["dispatched"])
        self.assertEqual(ctl.stats.total_distance_px, 100.0)
        clock.advance(0.02)
        res = ctl.update_landmark(x=0.5 + delta, y=0.5, confidence=1.0, timestamp_us=clock.us())
        self.assertFalse(res["dispatched"])
        self.assertEqual(res["reason"], "distance_budget_exhausted")
        self.assertEqual(ctl.stats.total_distance_px, 100.0)
        self.assertEqual(len(adapter.moves), 2)

    def test_clamps_invalid_config(self):
        with self.assertRaises(ValueError):
            PointerConfig(sensitivity=0).validate()
        with self.assertRaises(ValueError):
            PointerConfig(max_future_skew_us=-1).validate()
        with self.assertRaises(ValueError):
            PointerConfig(dead_zone=0.02, sensitivity=1800.0, max_step_px=35.0).validate()
        cfg = PointerConfig(dead_zone=35.0 / 1800.0, sensitivity=1800.0, max_step_px=35.0)
        cfg.validate()

    def test_tracking_lost_missed_frames_validation_and_env(self):
        self.assertEqual(PointerConfig().tracking_lost_missed_frames, 2)
        for value in (1, 2, 10):
            self.assertEqual(PointerConfig(tracking_lost_missed_frames=value).tracking_lost_missed_frames, value)
        for value in (0, -1, 11, True, 2.5, "2"):
            with self.assertRaises(ValueError):
                PointerConfig(tracking_lost_missed_frames=value).validate()
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("AERVYN_TRACKING_LOST_MISSED_FRAMES", None)
            self.assertEqual(tracking_lost_missed_frames_from_env(), 2)
        with mock.patch.dict(os.environ, {"AERVYN_TRACKING_LOST_MISSED_FRAMES": "4"}):
            self.assertEqual(tracking_lost_missed_frames_from_env(), 4)
        for bad in ("0", "11", "2.5", "abc", "True"):
            with mock.patch.dict(os.environ, {"AERVYN_TRACKING_LOST_MISSED_FRAMES": bad}):
                with self.assertRaises(ValueError):
                    tracking_lost_missed_frames_from_env()

    def test_is_valid_active_landmark_and_resume_preserve_deadline(self):
        clock, cfg, adapter, ctl = self.make()
        self.arm_and_activate(ctl)
        self.assertTrue(ctl.mark_tracking_lost("no_hand"))
        deadline = ctl._active_deadline
        generation = ctl._watchdog_generation
        source_id = next(iter(ctl.fake_watchdog.items))
        self.assertEqual(TRACKING_RECOVERY_CONFIRM_FRAMES, 2)

        self.assertTrue(ctl.is_valid_active_landmark(x=0.5, y=0.5, confidence=1.0, timestamp_us=clock.us()))
        clock.advance(0.02)
        self.assertTrue(ctl.is_valid_active_landmark(x=0.6, y=0.5, confidence=1.0, timestamp_us=clock.us()))
        self.assertFalse(ctl.is_valid_active_landmark(x=0.5, y=0.5, confidence=cfg.min_confidence - 0.01, timestamp_us=clock.us()))
        self.assertFalse(ctl.is_valid_active_landmark(x=2.0, y=0.5, confidence=1.0, timestamp_us=clock.us()))
        self.assertFalse(ctl.is_valid_active_landmark(x=0.5, y=0.5, confidence=1.0, timestamp_us=clock.us() - cfg.max_landmark_age_us - 1))
        self.assertFalse(ctl.is_valid_active_landmark(x=0.5, y=0.5, confidence=1.0, timestamp_us=clock.us() + cfg.max_future_skew_us + 1))
        self.assertFalse(ctl.is_valid_active_landmark(x=0.5, y=0.5, confidence=1.0, timestamp_us=True))
        self.assertFalse(ctl.is_valid_active_landmark(x=0.5, y=0.5, confidence=1.0, timestamp_us=clock.us(), frame_width=0))
        self.assertEqual(ctl.stats.rejected_count, 0)
        self.assertEqual(ctl.stats.dispatch_count, 0)

        self.assertTrue(ctl.resume_from_tracking_lost(timestamp_us=clock.us()))
        self.assertEqual(ctl.state, ControlState.ACTIVE)
        self.assertEqual(ctl.stats.last_reason, "tracking_recovered")
        self.assertEqual(ctl._active_deadline, deadline)
        self.assertEqual(ctl._watchdog_generation, generation)
        self.assertEqual(list(ctl.fake_watchdog.items.keys()), [source_id])
        self.assertEqual(ctl._smoothed, ctl._calibration)
        self.assertEqual((ctl._pending_dx_norm, ctl._pending_dy_norm), (0.0, 0.0))
        clock.advance(0.02)
        stationary = ctl.update_landmark(x=0.5, y=0.5, confidence=1.0, timestamp_us=clock.us())
        self.assertFalse(stationary["dispatched"])
        self.assertEqual(ctl.stats.dispatch_count, 0)
        self.assertFalse(ctl.resume_from_tracking_lost())

    def test_resume_from_tracking_lost_guards_latch_and_deadline(self):
        clock, cfg, adapter, ctl = self.make()
        self.arm_and_activate(ctl)
        self.assertTrue(ctl.mark_tracking_lost("no_hand"))
        ctl.emergency_stop()
        clock.advance(0.02)
        self.assertFalse(ctl.is_valid_active_landmark(x=0.5, y=0.5, confidence=1.0, timestamp_us=clock.us()))
        self.assertFalse(ctl.resume_from_tracking_lost(timestamp_us=clock.us()))
        self.assertEqual(ctl.state, ControlState.PAUSED)
        self.assertTrue(ctl.clear_emergency())
        self.assertTrue(ctl.arm())
        self.assertEqual(ctl.state, ControlState.ARMED)
        self.assertTrue(ctl.activate())

        self.assertTrue(ctl.mark_tracking_lost("no_hand"))
        self.assertFalse(ctl.resume_from_tracking_lost(timestamp_us=clock.us() + cfg.max_future_skew_us + 1))
        self.assertEqual(ctl.state, ControlState.TRACKING_LOST)
        self.assertEqual(ctl.stats.last_reason, "invalid_recovery_timestamp")
        clock.advance(10.1)
        self.assertFalse(ctl.resume_from_tracking_lost(timestamp_us=clock.us()))
        self.assertEqual(ctl.state, ControlState.PAUSED)
        self.assertEqual(ctl.stats.last_reason, "test_timeout")

    def test_activate_resets_per_session_stats_and_preserves_watchdog_cancel_failures(self):
        clock, _, adapter, ctl = self.make()
        self.arm_and_activate(ctl)
        clock.advance(0.03)
        ctl.update_landmark(x=0.6, y=0.5, confidence=1.0, timestamp_us=clock.us())
        clock.advance(0.03)
        ctl.update_landmark(x=0.61, y=0.5, confidence=0.2, timestamp_us=clock.us())
        self.assertEqual(ctl.stats.dispatch_count, 1)
        self.assertEqual(ctl.stats.rejected_by_reason, {"low_confidence": 1})
        old_deadline = ctl._active_deadline
        ctl.stats.watchdog_cancel_failures = 3
        self.assertTrue(ctl.pause("manual_pause"))
        self.assertTrue(ctl.arm())
        self.assertTrue(ctl.activate())
        self.assertEqual(ctl.stats.dispatch_count, 0)
        self.assertEqual(ctl.stats.rejected_count, 0)
        self.assertEqual(ctl.stats.rejected_by_reason, {})
        self.assertEqual(ctl.stats.last_dx, 0.0)
        self.assertEqual(ctl.stats.last_dy, 0.0)
        self.assertEqual(ctl.stats.cumulative_dx, 0.0)
        self.assertEqual(ctl.stats.cumulative_dy, 0.0)
        self.assertEqual(ctl.stats.total_distance_px, 0.0)
        self.assertEqual(ctl.stats.last_dispatch_monotonic, 0.0)
        self.assertEqual(ctl.stats.last_reason, "manual_activate")
        self.assertEqual(ctl.stats.watchdog_cancel_failures, 3)
        self.assertGreater(ctl._active_deadline, old_deadline)

    def test_rejections_grouped_by_reason(self):
        clock, cfg, _, ctl = self.make()
        self.arm_and_activate(ctl)
        self.assertEqual(ctl.update_landmark(x=0.5, y=0.5, confidence=0.2, timestamp_us=clock.us())["reason"], "low_confidence")
        self.assertEqual(ctl.update_landmark(x=0.5, y=0.5, confidence=1.0, timestamp_us=clock.us() - cfg.max_landmark_age_us - 1)["reason"], "stale_landmark")
        self.assertEqual(ctl.update_landmark(x=0.5, y=0.5, confidence=1.0, timestamp_us=True)["reason"], "invalid_timestamp")
        self.assertEqual(ctl.update_landmark(x=0.5, y=0.5, confidence=1.0, timestamp_us=clock.us(), frame_width=0)["reason"], "invalid_frame")
        self.assertEqual(ctl.stats.rejected_count, 4)
        self.assertEqual(ctl.stats.rejected_count, sum(ctl.stats.rejected_by_reason.values()))
        self.assertEqual(ctl.stats.rejected_by_reason, {
            "low_confidence": 1,
            "stale_landmark": 1,
            "invalid_timestamp": 1,
            "invalid_frame": 1,
        })
        clock2, _, _, ctl2 = self.make(max_cumulative_px=10.0, max_step_px=10.0, sensitivity=512.0, dead_zone=0.0, smoothing_alpha=1.0, dispatch_hz_limit=240.0)
        self.arm_and_activate(ctl2)
        clock2.advance(0.02)
        self.assertTrue(ctl2.update_landmark(x=0.5 + 6 / 512, y=0.5, confidence=1.0, timestamp_us=clock2.us())["dispatched"])
        clock2.advance(0.02)
        self.assertEqual(ctl2.update_landmark(x=0.5 - 6 / 512, y=0.5, confidence=1.0, timestamp_us=clock2.us())["reason"], "distance_budget_exhausted")
        self.assertEqual(ctl2.stats.rejected_count, 1)
        self.assertEqual(ctl2.stats.rejected_by_reason, {"distance_budget_exhausted": 1})

    def test_is_valid_fresh_landmark_and_rebase_calibration_guards(self):
        clock, cfg, adapter, ctl = self.make()
        ctl.set_state(ControlState.INITIALIZING)
        ctl.set_state(ControlState.PERMISSION_REQUIRED)
        self.assertTrue(ctl.arm())
        self.assertTrue(ctl.calibrate(0.2, 0.2, 1.0))
        now = clock.us()
        self.assertTrue(ctl.is_valid_fresh_landmark(x=0.657, y=0.64, confidence=0.9, timestamp_us=now, now_us=now))
        self.assertFalse(ctl.is_valid_fresh_landmark(x=0.657, y=0.64, confidence=cfg.min_confidence - 0.01, timestamp_us=now, now_us=now))
        self.assertFalse(ctl.is_valid_fresh_landmark(x=1.2, y=0.64, confidence=0.9, timestamp_us=now, now_us=now))
        self.assertFalse(ctl.is_valid_fresh_landmark(x=0.657, y=0.64, confidence=0.9, timestamp_us=now - cfg.max_landmark_age_us - 1, now_us=now))
        self.assertFalse(ctl.is_valid_fresh_landmark(x=0.657, y=0.64, confidence=0.9, timestamp_us=now + 1, now_us=now))
        self.assertFalse(ctl.is_valid_fresh_landmark(x=0.657, y=0.64, confidence=0.9, timestamp_us=True, now_us=now))
        self.assertTrue(ctl.rebase_calibration(x=0.657, y=0.64, confidence=0.9, timestamp_us=now, now_us=now))
        self.assertEqual(ctl._calibration, (0.657, 0.64))
        self.assertTrue(ctl.activate())
        clock.advance(0.02)
        res = ctl.update_landmark(x=0.657, y=0.64, confidence=0.9, timestamp_us=clock.us())
        self.assertFalse(res["dispatched"])
        self.assertEqual(adapter.moves, [])
        clock.advance(0.02)
        res = ctl.update_landmark(x=0.68, y=0.64, confidence=0.9, timestamp_us=clock.us())
        self.assertTrue(res["dispatched"])
        self.assertGreater(res["dx"], 0.0)
        self.assertLessEqual(res["dx"], cfg.max_step_px)
        ctl.emergency_stop()
        self.assertFalse(ctl.rebase_calibration(x=0.657, y=0.64, confidence=0.9, timestamp_us=clock.us(), now_us=clock.us()))
        self.assertEqual(ctl.stats.last_reason, "emergency_latched")
        self.assertTrue(ctl.clear_emergency())
        self.assertTrue(ctl.arm())
        self.assertFalse(ctl.rebase_calibration(x=0.657, y=0.64, confidence=0.9, timestamp_us=clock.us() - cfg.max_landmark_age_us - 1, now_us=clock.us()))
        self.assertEqual(ctl.stats.last_reason, "no_fresh_landmark")
        self.assertTrue(ctl.mark_error("boom"))
        self.assertFalse(ctl.rebase_calibration(x=0.657, y=0.64, confidence=0.9, timestamp_us=clock.us(), now_us=clock.us()))
        self.assertEqual(ctl.stats.last_reason, "invalid_rebase_state:ERROR")
        self.assertTrue(ctl.set_state(ControlState.STOPPED))
        self.assertFalse(ctl.rebase_calibration(x=0.657, y=0.64, confidence=0.9, timestamp_us=clock.us(), now_us=clock.us()))
        self.assertEqual(ctl.stats.last_reason, "invalid_rebase_state:STOPPED")

    def test_stationary_offset_never_dispatches_repeatedly(self):
        clock, _, adapter, ctl = self.make(dead_zone=0.0, smoothing_alpha=1.0, sensitivity=512.0, max_step_px=35.0, max_cumulative_px=100.0, dispatch_hz_limit=240.0)
        self.arm_and_activate(ctl, x=0.6, y=0.5)
        for _ in range(60):
            clock.advance(0.02)
            res = ctl.update_landmark(x=0.6, y=0.5, confidence=1.0, timestamp_us=clock.us())
            self.assertFalse(res["dispatched"])
        self.assertEqual(adapter.moves, [])
        self.assertEqual(ctl.stats.total_distance_px, 0.0)
        clock.advance(0.02)
        res = ctl.update_landmark(x=0.62, y=0.5, confidence=1.0, timestamp_us=clock.us())
        self.assertTrue(res["dispatched"])
        self.assertGreater(res["dx"], 0.0)
        first_count = ctl.stats.dispatch_count
        for _ in range(60):
            clock.advance(0.02)
            res = ctl.update_landmark(x=0.62, y=0.5, confidence=1.0, timestamp_us=clock.us())
            self.assertFalse(res["dispatched"])
        self.assertEqual(ctl.stats.dispatch_count, first_count)
        self.assertEqual(len(adapter.moves), 1)
        self.assertEqual(ctl.stats.total_distance_px, adapter.moves[0][0])

    def test_incremental_rightward_and_leftward_displacement(self):
        clock, _, adapter, ctl = self.make(dead_zone=0.0, smoothing_alpha=1.0, sensitivity=512.0, max_step_px=100.0, max_cumulative_px=100.0, dispatch_hz_limit=240.0)
        self.arm_and_activate(ctl)
        for x in (0.52, 0.54, 0.52, 0.5):
            clock.advance(0.02)
            res = ctl.update_landmark(x=x, y=0.5, confidence=1.0, timestamp_us=clock.us())
            self.assertTrue(res["dispatched"])
            self.assertEqual(res["requested_dx"], res["accepted_dx"])
            self.assertEqual(res["requested_dy"], 0.0)
        self.assertEqual(len(adapter.moves), 4)
        for actual, expected in zip([dx for dx, _ in adapter.moves], [10.24, 10.24, -10.24, -10.24]):
            self.assertAlmostEqual(actual, expected)
        self.assertAlmostEqual(ctl.stats.cumulative_dx, 0.0)
        self.assertAlmostEqual(ctl.stats.total_distance_px, 40.96)

    def test_vertical_and_diagonal_incremental_movement(self):
        clock, _, adapter, ctl = self.make(dead_zone=0.0, smoothing_alpha=1.0, sensitivity=512.0, max_step_px=100.0, max_cumulative_px=100.0, dispatch_hz_limit=240.0)
        self.arm_and_activate(ctl)
        clock.advance(0.02)
        r1 = ctl.update_landmark(x=0.5, y=0.52, confidence=1.0, timestamp_us=clock.us())
        clock.advance(0.02)
        r2 = ctl.update_landmark(x=0.52, y=0.54, confidence=1.0, timestamp_us=clock.us())
        self.assertTrue(r1["dispatched"])
        self.assertTrue(r2["dispatched"])
        self.assertAlmostEqual(r1["dx"], 0.0)
        self.assertAlmostEqual(r1["dy"], 10.24)
        self.assertAlmostEqual(r2["dx"], 10.24)
        self.assertAlmostEqual(r2["dy"], 10.24)
        self.assertEqual(len(adapter.moves), 2)
        for actual, expected in zip(adapter.moves, [(0.0, 10.24), (10.24, 10.24)]):
            self.assertAlmostEqual(actual[0], expected[0])
            self.assertAlmostEqual(actual[1], expected[1])

    def test_stationary_hand_does_not_exhaust_budget(self):
        clock, _, adapter, ctl = self.make(dead_zone=0.0, smoothing_alpha=1.0, sensitivity=512.0, max_step_px=35.0, max_cumulative_px=100.0, dispatch_hz_limit=240.0)
        self.arm_and_activate(ctl, x=0.7, y=0.7)
        for _ in range(200):
            clock.advance(0.02)
            res = ctl.update_landmark(x=0.7, y=0.7, confidence=1.0, timestamp_us=clock.us())
            self.assertFalse(res["dispatched"])
        self.assertEqual(adapter.moves, [])
        self.assertEqual(ctl.stats.dispatch_count, 0)
        self.assertEqual(ctl.stats.total_distance_px, 0.0)
        self.assertEqual(ctl.stats.rejected_by_reason.get("distance_budget_exhausted", 0), 0)

    def test_rate_limited_movement_is_bounded_and_not_lost(self):
        clock, _, adapter, ctl = self.make(dead_zone=0.0, smoothing_alpha=1.0, sensitivity=512.0, max_step_px=35.0, max_cumulative_px=100.0, dispatch_hz_limit=60.0)
        self.arm_and_activate(ctl)
        clock.advance(0.02)
        r0 = ctl.update_landmark(x=0.51, y=0.5, confidence=1.0, timestamp_us=clock.us())
        self.assertTrue(r0["dispatched"])
        for x in (0.52, 0.53, 0.54, 0.55, 0.56, 0.57, 0.58):
            clock.advance(0.002)
            res = ctl.update_landmark(x=x, y=0.5, confidence=1.0, timestamp_us=clock.us())
            self.assertFalse(res["dispatched"])
            self.assertEqual(res["reason"], "rate_limited")
            self.assertLessEqual(res["requested_dx"], 35.0)
        clock.advance(0.02)
        res = ctl.update_landmark(x=0.58, y=0.5, confidence=1.0, timestamp_us=clock.us())
        self.assertTrue(res["dispatched"])
        self.assertEqual(res["requested_dx"], 35.0)
        self.assertEqual(res["accepted_dx"], 35.0)
        self.assertEqual((ctl._pending_dx_norm, ctl._pending_dy_norm), (0.0, 0.0))
        clock.advance(0.02)
        res = ctl.update_landmark(x=0.58, y=0.5, confidence=1.0, timestamp_us=clock.us())
        self.assertFalse(res["dispatched"])
        self.assertEqual(len(adapter.moves), 2)

    def test_activation_seeds_reference_without_initial_jump(self):
        clock, _, adapter, ctl = self.make(dead_zone=0.0, smoothing_alpha=1.0, sensitivity=512.0, max_step_px=35.0, max_cumulative_px=100.0, dispatch_hz_limit=240.0)
        self.arm_and_activate(ctl, x=0.6, y=0.5)
        self.assertEqual(ctl._smoothed, ctl._calibration)
        self.assertEqual((ctl._pending_dx_norm, ctl._pending_dy_norm), (0.0, 0.0))
        clock.advance(0.02)
        res = ctl.update_landmark(x=0.6, y=0.5, confidence=0.95, timestamp_us=clock.us())
        self.assertFalse(res["dispatched"])
        self.assertEqual(adapter.moves, [])
        clock.advance(0.02)
        res = ctl.update_landmark(x=0.62, y=0.5, confidence=0.95, timestamp_us=clock.us())
        self.assertTrue(res["dispatched"])
        self.assertGreater(res["dx"], 0.0)

    def test_tracking_loss_discards_pending_and_recovery_has_no_jump(self):
        clock, _, adapter, ctl = self.make(dead_zone=0.0, smoothing_alpha=1.0, sensitivity=512.0, max_step_px=35.0, max_cumulative_px=100.0, dispatch_hz_limit=60.0)
        self.arm_and_activate(ctl)
        clock.advance(0.02)
        self.assertTrue(ctl.update_landmark(x=0.51, y=0.5, confidence=1.0, timestamp_us=clock.us())["dispatched"])
        clock.advance(0.002)
        r = ctl.update_landmark(x=0.53, y=0.5, confidence=1.0, timestamp_us=clock.us())
        self.assertEqual(r["reason"], "rate_limited")
        self.assertGreater(r["requested_dx"], 0.0)
        self.assertTrue(ctl.mark_tracking_lost("test_loss"))
        self.assertIsNone(ctl._smoothed)
        self.assertEqual((ctl._pending_dx_norm, ctl._pending_dy_norm), (0.0, 0.0))
        clock.advance(0.02)
        self.assertTrue(ctl.rebase_calibration(x=0.8, y=0.2, confidence=0.9, timestamp_us=clock.us(), now_us=clock.us()))
        self.assertTrue(ctl.resume_from_tracking_lost(timestamp_us=clock.us()))
        self.assertEqual(ctl._smoothed, ctl._calibration)
        count = ctl.stats.dispatch_count
        clock.advance(0.02)
        res = ctl.update_landmark(x=0.8, y=0.2, confidence=0.9, timestamp_us=clock.us())
        self.assertFalse(res["dispatched"])
        self.assertEqual(ctl.stats.dispatch_count, count)
        clock.advance(0.02)
        res = ctl.update_landmark(x=0.82, y=0.2, confidence=0.9, timestamp_us=clock.us())
        self.assertTrue(res["dispatched"])
        self.assertGreater(res["dx"], 0.0)
        self.assertEqual(res["dy"], 0.0)

    def test_invalid_stale_and_low_confidence_packets_cannot_generate_movement(self):
        clock, _, adapter, ctl = self.make(dead_zone=0.0, smoothing_alpha=1.0, sensitivity=512.0, max_step_px=35.0, max_cumulative_px=100.0, dispatch_hz_limit=240.0)
        self.arm_and_activate(ctl)
        clock.advance(0.02)
        valid_ts = clock.us()
        base = ctl.update_landmark(x=0.5, y=0.5, confidence=1.0, timestamp_us=valid_ts)
        self.assertFalse(base["dispatched"])
        clock.advance(0.6)
        cases = [
            (0.6, 0.5, 0.1, valid_ts + 1000, "low_confidence"),
            (0.6, 0.5, 1.0, valid_ts - 1000, "stale_landmark"),
            (0.6, 0.5, 1.0, valid_ts, "stale_landmark"),
            (0.6, 0.5, 1.0, clock.us() + 1_000_000_000, "future_landmark"),
            (0.6, 0.5, 1.0, True, "invalid_timestamp"),
            (0.6, 0.5, 1.0, valid_ts + 1000, "stale_landmark"),
            (float("nan"), 0.5, 1.0, clock.us() + 2_000_000, "invalid_landmark"),
        ]
        for x, y, conf, ts, expected in cases:
            res = ctl.update_landmark(x=x, y=y, confidence=conf, timestamp_us=ts)
            self.assertFalse(res["dispatched"])
            self.assertEqual(res["reason"], expected)
            self.assertEqual(res["rejection_reason"], expected)
        self.assertEqual(adapter.moves, [])
        self.assertEqual(ctl.stats.dispatch_count, 0)
        for reason in {"invalid_landmark", "low_confidence", "stale_landmark", "future_landmark", "invalid_timestamp"}:
            self.assertGreaterEqual(ctl.stats.rejected_by_reason.get(reason, 0), 1)

    def test_emergency_stop_clears_pending_and_blocks_dispatch(self):
        clock, _, adapter, ctl = self.make(dead_zone=0.0, smoothing_alpha=1.0, sensitivity=512.0, max_step_px=35.0, max_cumulative_px=100.0, dispatch_hz_limit=60.0)
        self.arm_and_activate(ctl)
        clock.advance(0.02)
        self.assertTrue(ctl.update_landmark(x=0.51, y=0.5, confidence=1.0, timestamp_us=clock.us())["dispatched"])
        clock.advance(0.002)
        self.assertEqual(ctl.update_landmark(x=0.53, y=0.5, confidence=1.0, timestamp_us=clock.us())["reason"], "rate_limited")
        self.assertTrue(ctl.emergency_stop())
        self.assertIsNone(ctl._smoothed)
        self.assertEqual((ctl._pending_dx_norm, ctl._pending_dy_norm), (0.0, 0.0))
        clock.advance(0.02)
        res = ctl.update_landmark(x=0.53, y=0.5, confidence=1.0, timestamp_us=clock.us())
        self.assertFalse(res["dispatched"])
        self.assertEqual(res["reason"], "emergency_latched")
        self.assertEqual(len(adapter.moves), 1)
        self.assertAlmostEqual(adapter.moves[0][0], 5.12)
        self.assertAlmostEqual(adapter.moves[0][1], 0.0)

    def test_diagnostics_include_requested_accepted_and_rejection_reason(self):
        clock, _, _, ctl = self.make(dead_zone=0.004, smoothing_alpha=0.35, sensitivity=512.0, max_step_px=35.0, max_cumulative_px=100.0, dispatch_hz_limit=240.0)
        self.arm_and_activate(ctl)
        clock.advance(0.02)
        small = ctl.update_landmark(x=0.502, y=0.5, confidence=1.0, timestamp_us=clock.us())
        self.assertFalse(small["dispatched"])
        self.assertEqual(small["reason"], "dead_zone_or_limit")
        self.assertEqual(small["rejection_reason"], "dead_zone_or_limit")
        self.assertEqual(ctl.stats.last_rejection_reason, "dead_zone_or_limit")
        clock.advance(0.02)
        moved = ctl.update_landmark(x=0.52, y=0.5, confidence=1.0, timestamp_us=clock.us())
        self.assertTrue(moved["dispatched"])
        self.assertEqual(moved["rejection_reason"], "")
        self.assertEqual(moved["requested_dx"], moved["accepted_dx"])
        self.assertEqual(moved["dx"], moved["accepted_dx"])
        self.assertGreater(moved["dx"], 0.0)
        self.assertLess(moved["dx"], 10.24)
        self.assertEqual(ctl.stats.last_rejection_reason, "")
        self.assertEqual(ctl.stats.last_requested_dx, moved["requested_dx"])

    def test_slow_accumulated_movement_below_dead_zone_eventually_dispatches(self):
        clock, _, adapter, ctl = self.make(dead_zone=0.004, smoothing_alpha=0.35, sensitivity=1800.0, max_step_px=35.0, max_cumulative_px=100.0, dispatch_hz_limit=240.0)
        self.arm_and_activate(ctl, x=0.5, y=0.5)
        x = 0.5
        dispatches = 0
        for _ in range(60):
            clock.advance(0.02)
            x += 0.0005
            res = ctl.update_landmark(x=x, y=0.5, confidence=1.0, timestamp_us=clock.us())
            if res["dispatched"]:
                dispatches += 1
                self.assertGreaterEqual(res["requested_dx"], 0.004 * 1800.0)
                self.assertEqual(res["requested_dx"], res["accepted_dx"])
                self.assertGreater(res["dx"], 0.0)
                self.assertEqual(res["dy"], 0.0)
        self.assertGreaterEqual(dispatches, 1)
        self.assertLessEqual(dispatches, 10)
        self.assertLessEqual(ctl.stats.total_distance_px, 100.0)
        self.assertEqual(len(adapter.moves), dispatches)

    def test_sub_dead_zone_accumulation_without_dispatch(self):
        clock, _, adapter, ctl = self.make(dead_zone=0.004, smoothing_alpha=0.35, sensitivity=1800.0, max_step_px=35.0, max_cumulative_px=100.0, dispatch_hz_limit=240.0)
        self.arm_and_activate(ctl, x=0.5, y=0.5)
        x = 0.5
        for _ in range(40):
            clock.advance(0.02)
            x += 0.0001
            res = ctl.update_landmark(x=x, y=0.5, confidence=1.0, timestamp_us=clock.us())
            self.assertFalse(res["dispatched"])
            self.assertEqual(res["reason"], "dead_zone_or_limit")
            self.assertEqual(res["requested_dx"], 0.0)
        self.assertGreater(ctl._pending_dx_norm, 0.0)
        self.assertLess(ctl._pending_dx_norm, 0.004)
        self.assertEqual(ctl._pending_dy_norm, 0.0)
        self.assertEqual(adapter.moves, [])
        self.assertEqual(ctl.stats.total_distance_px, 0.0)

    def test_direction_reversal_cancels_pending_movement(self):
        clock, _, adapter, ctl = self.make(dead_zone=0.004, smoothing_alpha=1.0, sensitivity=1000.0, max_step_px=35.0, max_cumulative_px=100.0, dispatch_hz_limit=60.0)
        self.arm_and_activate(ctl)
        clock.advance(0.02)
        first = ctl.update_landmark(x=0.508, y=0.5, confidence=1.0, timestamp_us=clock.us())
        self.assertTrue(first["dispatched"])
        self.assertAlmostEqual(first["dx"], 8.0)
        clock.advance(0.002)
        limited = ctl.update_landmark(x=0.512, y=0.5, confidence=1.0, timestamp_us=clock.us())
        self.assertEqual(limited["reason"], "rate_limited")
        self.assertAlmostEqual(ctl._pending_dx_norm, 0.004)
        clock.advance(0.002)
        cancelled = ctl.update_landmark(x=0.508, y=0.5, confidence=1.0, timestamp_us=clock.us())
        self.assertFalse(cancelled["dispatched"])
        self.assertEqual(cancelled["reason"], "dead_zone_or_limit")
        self.assertAlmostEqual(ctl._pending_dx_norm, 0.0)
        clock.advance(0.002)
        left1 = ctl.update_landmark(x=0.504, y=0.5, confidence=1.0, timestamp_us=clock.us())
        self.assertEqual(left1["reason"], "rate_limited")
        clock.advance(0.002)
        left2 = ctl.update_landmark(x=0.500, y=0.5, confidence=1.0, timestamp_us=clock.us())
        self.assertEqual(left2["reason"], "rate_limited")
        self.assertAlmostEqual(ctl._pending_dx_norm, -0.008)
        clock.advance(0.02)
        final = ctl.update_landmark(x=0.500, y=0.5, confidence=1.0, timestamp_us=clock.us())
        self.assertTrue(final["dispatched"])
        self.assertAlmostEqual(final["dx"], -8.0)
        self.assertEqual(len(adapter.moves), 2)
        self.assertAlmostEqual(ctl.stats.cumulative_dx, 0.0)
        self.assertAlmostEqual(ctl.stats.total_distance_px, 16.0)

    def test_stationary_frames_do_not_dispatch_with_production_dead_zone(self):
        clock, _, adapter, ctl = self.make(dead_zone=0.004, smoothing_alpha=0.35, sensitivity=1800.0, max_step_px=35.0, max_cumulative_px=100.0, dispatch_hz_limit=60.0)
        self.arm_and_activate(ctl, x=0.6, y=0.4)
        for _ in range(120):
            clock.advance(0.02)
            res = ctl.update_landmark(x=0.6, y=0.4, confidence=1.0, timestamp_us=clock.us())
            self.assertFalse(res["dispatched"])
            self.assertEqual(res["reason"], "dead_zone_or_limit")
        self.assertEqual(adapter.moves, [])
        self.assertEqual(ctl.stats.total_distance_px, 0.0)
        self.assertEqual((ctl._pending_dx_norm, ctl._pending_dy_norm), (0.0, 0.0))

    def test_slow_rate_limited_accumulation_is_bounded_and_not_lost(self):
        clock, _, adapter, ctl = self.make(dead_zone=0.004, smoothing_alpha=0.35, sensitivity=1800.0, max_step_px=35.0, max_cumulative_px=100.0, dispatch_hz_limit=60.0)
        self.arm_and_activate(ctl)
        clock.advance(0.02)
        self.assertTrue(ctl.update_landmark(x=0.515, y=0.5, confidence=1.0, timestamp_us=clock.us())["dispatched"])
        max_norm = 35.0 / 1800.0
        for x in (0.55, 0.60, 0.65):
            clock.advance(0.002)
            res = ctl.update_landmark(x=x, y=0.5, confidence=1.0, timestamp_us=clock.us())
            self.assertFalse(res["dispatched"])
            self.assertEqual(res["reason"], "rate_limited")
            self.assertLessEqual(res["requested_dx"], 35.0)
            self.assertLessEqual(ctl._pending_dx_norm, max_norm)
        clock.advance(0.02)
        res = ctl.update_landmark(x=0.65, y=0.5, confidence=1.0, timestamp_us=clock.us())
        self.assertTrue(res["dispatched"])
        self.assertAlmostEqual(res["requested_dx"], 35.0)
        self.assertAlmostEqual(res["accepted_dx"], 35.0)
        self.assertEqual((ctl._pending_dx_norm, ctl._pending_dy_norm), (0.0, 0.0))
        self.assertEqual(len(adapter.moves), 2)

    def test_slow_accumulation_respects_max_step_and_cumulative_limits(self):
        clock, _, adapter, ctl = self.make(dead_zone=0.004, smoothing_alpha=1.0, sensitivity=1800.0, max_step_px=35.0, max_cumulative_px=100.0, dispatch_hz_limit=240.0)
        self.arm_and_activate(ctl)
        clock.advance(0.02)
        r1 = ctl.update_landmark(x=0.58, y=0.5, confidence=1.0, timestamp_us=clock.us())
        self.assertTrue(r1["dispatched"])
        self.assertAlmostEqual(r1["dx"], 35.0)
        clock.advance(0.02)
        r2 = ctl.update_landmark(x=0.42, y=0.5, confidence=1.0, timestamp_us=clock.us())
        self.assertTrue(r2["dispatched"])
        self.assertAlmostEqual(r2["dx"], -35.0)
        clock.advance(0.02)
        r3 = ctl.update_landmark(x=0.58, y=0.5, confidence=1.0, timestamp_us=clock.us())
        self.assertFalse(r3["dispatched"])
        self.assertEqual(r3["reason"], "distance_budget_exhausted")
        self.assertEqual(len(adapter.moves), 2)
        self.assertEqual(ctl.stats.total_distance_px, 70.0)
        self.assertLessEqual(ctl.stats.total_distance_px, 100.0)
        self.assertEqual((ctl._pending_dx_norm, ctl._pending_dy_norm), (0.0, 0.0))

    def test_pending_accumulation_cleared_on_tracking_loss_and_emergency_stop(self):
        clock, _, adapter, ctl = self.make(dead_zone=0.004, smoothing_alpha=0.35, sensitivity=1800.0, max_step_px=35.0, max_cumulative_px=100.0, dispatch_hz_limit=60.0)
        self.arm_and_activate(ctl)
        x = 0.5
        for _ in range(40):
            clock.advance(0.02)
            x += 0.0001
            res = ctl.update_landmark(x=x, y=0.5, confidence=1.0, timestamp_us=clock.us())
            self.assertFalse(res["dispatched"])
        self.assertGreater(ctl._pending_dx_norm, 0.0)
        self.assertTrue(ctl.mark_tracking_lost("test_loss"))
        self.assertIsNone(ctl._smoothed)
        self.assertEqual((ctl._pending_dx_norm, ctl._pending_dy_norm), (0.0, 0.0))
        clock.advance(0.02)
        self.assertTrue(ctl.rebase_calibration(x=0.7, y=0.4, confidence=0.9, timestamp_us=clock.us(), now_us=clock.us()))
        self.assertTrue(ctl.resume_from_tracking_lost(timestamp_us=clock.us()))
        self.assertEqual(ctl._smoothed, ctl._calibration)
        clock.advance(0.02)
        res = ctl.update_landmark(x=0.7, y=0.4, confidence=0.9, timestamp_us=clock.us())
        self.assertFalse(res["dispatched"])
        self.assertEqual(adapter.moves, [])
        x = 0.7
        for _ in range(40):
            clock.advance(0.02)
            x += 0.0001
            res = ctl.update_landmark(x=x, y=0.4, confidence=0.9, timestamp_us=clock.us())
            self.assertFalse(res["dispatched"])
        self.assertGreater(ctl._pending_dx_norm, 0.0)
        self.assertTrue(ctl.emergency_stop())
        self.assertIsNone(ctl._smoothed)
        self.assertEqual((ctl._pending_dx_norm, ctl._pending_dy_norm), (0.0, 0.0))
        clock.advance(0.02)
        res = ctl.update_landmark(x=x, y=0.4, confidence=0.9, timestamp_us=clock.us())
        self.assertFalse(res["dispatched"])
        self.assertEqual(res["reason"], "emergency_latched")

    def test_first_dispatch_at_zero_monotonic_still_rate_limited(self):
        clock = FakeClock(start=0.0)
        watchdog = FakeWatchdog()
        adapter = NullPointerAdapter()
        ctl = PointerController(
            config=PointerConfig(dead_zone=0.0, smoothing_alpha=1.0, sensitivity=1000.0, max_step_px=35.0, max_cumulative_px=100.0, dispatch_hz_limit=60.0),
            adapter=adapter,
            now=clock.now,
            schedule_watchdog=watchdog.schedule,
            cancel_watchdog=watchdog.cancel,
        )
        self.arm_and_activate(ctl)
        first = ctl.update_landmark(x=0.51, y=0.5, confidence=1.0, timestamp_us=clock.us())
        self.assertTrue(first["dispatched"])
        self.assertEqual(ctl.stats.last_dispatch_monotonic, 0.0)
        clock.advance(0.001)
        limited = ctl.update_landmark(x=0.52, y=0.5, confidence=1.0, timestamp_us=clock.us())
        self.assertFalse(limited["dispatched"])
        self.assertEqual(limited["reason"], "rate_limited")
        clock.advance(0.02)
        resumed = ctl.update_landmark(x=0.52, y=0.5, confidence=1.0, timestamp_us=clock.us())
        self.assertTrue(resumed["dispatched"])
        self.assertEqual(len(adapter.moves), 2)

    def test_stationary_zero_mean_jitter_does_not_drift_or_dispatch(self):
        clock, _, adapter, ctl = self.make(dead_zone=0.004, smoothing_alpha=0.35, sensitivity=1800.0, max_step_px=35.0, max_cumulative_px=100.0, dispatch_hz_limit=60.0, max_test_duration_s=20.0)
        self.arm_and_activate(ctl, x=0.6, y=0.4)
        pattern = [0.0008, -0.0008, 0.0012, -0.0012, 0.0004, -0.0004]
        for i in range(600):
            clock.advance(0.02)
            jitter = pattern[i % len(pattern)]
            res = ctl.update_landmark(x=0.6 + jitter, y=0.4 - jitter, confidence=1.0, timestamp_us=clock.us())
            self.assertFalse(res["dispatched"])
            self.assertEqual(res["reason"], "dead_zone_or_limit")
        self.assertEqual(adapter.moves, [])
        self.assertEqual(ctl.stats.dispatch_count, 0)
        self.assertEqual(ctl.stats.total_distance_px, 0.0)
        self.assertLessEqual(abs(ctl._pending_dx_norm), ctl.config.dead_zone)
        self.assertLessEqual(abs(ctl._pending_dy_norm), ctl.config.dead_zone)

    def test_low_frequency_stationary_jitter_does_not_accumulate(self):
        clock, _, adapter, ctl = self.make(dead_zone=0.004, smoothing_alpha=0.35, sensitivity=1800.0, max_step_px=35.0, max_cumulative_px=100.0, dispatch_hz_limit=60.0, max_test_duration_s=20.0)
        self.arm_and_activate(ctl, x=0.5, y=0.5)
        pattern = [0.0015, 0.0015, -0.0015, -0.0015, 0.0010, -0.0010]
        for i in range(400):
            clock.advance(0.02)
            jitter = pattern[i % len(pattern)]
            res = ctl.update_landmark(x=0.5 + jitter, y=0.5, confidence=1.0, timestamp_us=clock.us())
            self.assertFalse(res["dispatched"])
            self.assertIn(res["reason"], {"dead_zone_or_limit", "rate_limited"})
        self.assertEqual(adapter.moves, [])
        self.assertEqual(ctl.stats.total_distance_px, 0.0)
        self.assertLess(ctl._pending_dx_norm, ctl.config.dead_zone)

    def test_sudden_jump_is_rejected_and_hold_does_not_dispatch(self):
        clock, _, adapter, ctl = self.make(dead_zone=0.004, smoothing_alpha=0.35, sensitivity=1800.0, max_step_px=35.0, max_cumulative_px=100.0, dispatch_hz_limit=60.0)
        self.arm_and_activate(ctl, x=0.5, y=0.5)
        clock.advance(0.02)
        jump = ctl.update_landmark(x=0.75, y=0.5, confidence=1.0, timestamp_us=clock.us())
        self.assertFalse(jump["dispatched"])
        self.assertEqual(jump["reason"], "jump_rejected")
        self.assertEqual(jump["rejection_reason"], "jump_rejected")
        self.assertEqual(ctl.stats.rejected_by_reason, {"jump_rejected": 1})
        self.assertEqual((ctl._pending_dx_norm, ctl._pending_dy_norm), (0.0, 0.0))
        for _ in range(60):
            clock.advance(0.02)
            res = ctl.update_landmark(x=0.75, y=0.5, confidence=1.0, timestamp_us=clock.us())
            self.assertFalse(res["dispatched"])
            self.assertEqual(res["reason"], "dead_zone_or_limit")
        self.assertEqual(adapter.moves, [])
        self.assertEqual(ctl.stats.total_distance_px, 0.0)
        clock.advance(0.02)
        recover = ctl.update_landmark(x=0.77, y=0.5, confidence=1.0, timestamp_us=clock.us())
        self.assertTrue(recover["dispatched"])
        self.assertGreater(recover["dx"], 0.0)

    def test_gradual_intentional_movement_still_dispatches_with_dead_zone(self):
        clock, _, adapter, ctl = self.make(dead_zone=0.004, smoothing_alpha=0.35, sensitivity=1800.0, max_step_px=35.0, max_cumulative_px=100.0, dispatch_hz_limit=60.0)
        self.arm_and_activate(ctl, x=0.5, y=0.5)
        x = 0.5
        for _ in range(30):
            clock.advance(0.02)
            x += 0.001
            ctl.update_landmark(x=x, y=0.5, confidence=1.0, timestamp_us=clock.us())
        self.assertGreater(len(adapter.moves), 0)
        self.assertGreater(ctl.stats.total_distance_px, 0.0)
        self.assertLess(ctl.stats.total_distance_px, 100.0)
        clock.advance(0.02)
        left = ctl.update_landmark(x=x - 0.02, y=0.5, confidence=1.0, timestamp_us=clock.us())
        if not left["dispatched"]:
            clock.advance(0.02)
            left = ctl.update_landmark(x=x - 0.02, y=0.5, confidence=1.0, timestamp_us=clock.us())
        self.assertTrue(left["dispatched"])
        self.assertLess(left["dx"], 0.0)

    def test_config_rejects_dead_zone_that_exceeds_dispatch_capacity(self):
        with self.assertRaises(ValueError):
            PointerConfig(dead_zone=0.02, max_step_px=35.0, sensitivity=1800.0).validate()
        PointerConfig(dead_zone=35.0 / 1800.0, max_step_px=35.0, sensitivity=1800.0).validate()
        with self.assertRaises(ValueError):
            PointerConfig(dead_zone=35.0001 / 1800.0, max_step_px=35.0, sensitivity=1800.0).validate()

    def test_supervised_diagnostic_budget_config_is_explicit_and_bounded(self):
        cfg = PointerConfig(max_cumulative_px=600.0, max_step_px=35.0, max_test_duration_s=10.0, dispatch_hz_limit=60.0)
        cfg.validate()
        self.assertEqual(PointerConfig().max_cumulative_px, 100.0)
        self.assertEqual(cfg.max_cumulative_px, 600.0)
        self.assertEqual(cfg.max_step_px, 35.0)
        self.assertEqual(cfg.max_test_duration_s, 10.0)
        self.assertEqual(cfg.dispatch_hz_limit, 60.0)


if __name__ == "__main__":
    unittest.main()

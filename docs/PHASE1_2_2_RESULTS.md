# AERVYN Phase 1.2.2 Results (Controlled Pointer Proof-of-Concept)

Status date: 2026-03-13 (local workspace)
Scope: safe implementation + automated checks only. **No real pointer movement executed by agent. No clicks/drag/scroll/keyboard/uinput/EIS.**

## Summary (PASS/FAIL/PARTIAL/BLOCKED/NOT TESTED)

| Item | Result | Evidence / note |
|---|---|---|
| Emergency shortcut registration (GlobalShortcuts v1) | PASS (owner-verified manual) | Phase 1.2.1 owner report: Register/CreateSession/BindShortcuts PASS, 6 Activated/Deactivated, state->PAUSED, works unfocused (Chrome). Agent did not re-run consent flow. |
| Emergency shortcut works unfocused | PASS (owner-verified manual) | Owner-reported Phase 1.2.1 result. |
| RemoteDesktop session created / consent obtained | NOT TESTED (manual) | RD portal v2 present (`AvailableDeviceTypes=7`); no RemoteDesktop session started by agent (consent required; pointer movement not authorized to run autonomously). |
| Pointer capability confirmed (pointer-only) | NOT TESTED (manual) | Code requests pointer-only (`types=2`); requires live consent/start response. |
| Actual fingertip coordinates consumed | PASS (code path) / NOT TESTED (live) | `phase12_pointer_parent.py` consumes worker `LandmarkPacket` index fingertip (lm[8]) via existing vision pipeline; live manual run pending. |
| Actual desktop pointer moves | NOT TESTED (manual, owner-run only) | `NotifyPointerMotion` implemented behind full safety gates; agent did not dispatch real motion. |
| Pointer movement bounded | PASS (automated) | Config limits: max step 35px, absolute 100px total path-distance ceiling (`max_cumulative_px <= 100.0` enforced in validation) plus per-axis safeguards, mandatory independent 10s watchdog, dead zone/smoothing/rate limit; unit tests pass. |
| Tracking loss freezes movement | PASS (automated) | Controller transitions to TRACKING_LOST and rejects dispatch; test passes. |
| Emergency stop pauses movement immediately | PASS (automated/code) / owner-verified signal path | Latches PAUSED, discards dispatch path, requires manual clear+arm; tests pass. Real portal signal path owner-verified in 1.2.1. |
| Movement remains stopped after emergency activation | PASS (automated) | Emergency latch blocks activate/arm until manual clear; deactivated does not resume. |
| Manual recovery required | PASS (automated) | `clear_emergency()` + manual arm/start required. |
| No clicks or keyboard injection | PASS (code inspection) | Only `NotifyPointerMotion` used; no NotifyPointerButton/keyboard/touch/EIS/uinput. |
| Camera shuts down cleanly | PARTIAL (code) / NOT TESTED (live pointer run) | Worker/parent cleanup paths present; prior vision runs closed cleanly. |
| Portal sessions close cleanly | PASS (probe evidence) / PARTIAL | Prior GS probe closed session; new code closes RD/GS sessions on cleanup. Live RD close not tested. |
| Network isolation retained | PASS | No sandbox/network changes; existing bwrap worker unchanged. |
| No camera footage stored | PASS | No frame save added. |

## Implementation (minimal, preserves Phase 0/1/1.1)

- `vision/pointer_control.py` — pure control/state machine: states (`STOPPED/INITIALIZING/PERMISSION_REQUIRED/ARMED/ACTIVE/PAUSED/TRACKING_LOST/ERROR`), calibration, smoothing, dead zone, sensitivity, max-step, max-cumulative (default 100px), 10s test timeout, stale/invalid landmark rejection, emergency latch (no auto-resume on deactivated), rate limit. No portal/camera deps.
- `vision/portal_backend.py` — dedicated private session D-Bus connection (`Gio.DBusConnection.new_for_address_sync`, not `Gio.bus_get_sync`). Enforces **Registry.Register first** on that connection; same connection used for Registry + GlobalShortcuts + RemoteDesktop. Pointer-only select (`DEVICE_POINTER=2`), `NotifyPointerMotion` only. No button/keyboard/touch/EIS.
- `vision/phase12_pointer_parent.py` — manual operator harness (stdin commands): verifies GS preflight activation, then allows camera start (existing sandboxed worker), RemoteDesktop pointer-only request/consent, calibrate, arm, start bounded test. Emergency activation latches PAUSED and stops dispatch.
- `vision/phase12_pointer_probe.py` — standalone probe variant (camera+portal) for manual live test; same safety gates.
- `vision/tests/test_pointer_control.py` — mocked-adapter automated tests (no real pointer dispatch).
- Existing preserved: `vision/worker.py`, `vision/parent.py`, `vision/protocol.py`, `vision/sandbox.py`, `vision/parsing.py`, `vision/gesture_core.py`, Rust core, Phase 0 docs.

## Portal behavior (observed)

- `org.freedesktop.portal.GlobalShortcuts` v1: present. Register/CreateSession/BindShortcuts worked on private connection when app identity resolved (`com.example.AervynDev` user-local desktop entry). Bind requires native consent; non-interactive run returned code=2 ended.
- `org.freedesktop.portal.RemoteDesktop` v2: present, `AvailableDeviceTypes=7` (keyboard/pointer/touch bits available). Not exercised live by agent.
- Registry: `org.freedesktop.host.portal.Registry.Register` v1 present; must be first portal call on connection.

## Safety model

- Default STOPPED; camera/portal do not activate movement.
- Explicit user sequence: preflight emergency shortcut -> camera -> portal consent (pointer-only) -> calibrate -> arm -> start.
- Emergency shortcut callback: `ACTIVE/ARMED/... -> PAUSED` latched, clears active movement; deactivated does not resume. Manual clear + arm required.
- Tracking loss / invalid landmark / IPC error / timeout -> freeze/stop.
- Bounded movement: absolute 100px total cumulative path-distance ceiling (`max_cumulative_px <= 100.0` enforced in `PointerConfig.validate()`, `total_distance_px`), per-axis safeguards, 35px/step, mandatory independent 10s watchdog (configurable/conservative).
- No real pointer movement in automated tests (NullPointerAdapter).

## Automated tests

Command: `cd vision && python3 -m unittest discover -s tests -v`
Initial implementation result: 21 tests OK. Final hardened suite result: **72 tests OK** (see hardening sections below).

## Performance / metrics (not re-benchmarked in this phase)

Previous Phase 1.1 measurements retained (not re-run): Balanced ~21.3 FPS / 40.6ms mean infer / 44.4ms e2e; Performance ~14.2 FPS / 31.5ms infer / 67.7ms e2e (same conditions not re-established here). No vision backend/dependency changes. Phase 1.2.2 adds no new FPS claim.

## Manual test procedure (owner-run, required before PASS)

Run in logged-in GNOME Wayland session (system Python with gi; not the vision venv):
```bash
/usr/bin/python3 /home/pawankumarg/Projects/Aervyn/vision/phase12_pointer_parent.py
```
Then: press Ctrl+Shift+Escape once (preflight) -> `camera` -> `portal` (approve pointer-only dialog) -> hold index finger still for calibration -> `arm` -> `start` -> move finger slowly (bounded 100px/10s) -> press Ctrl+Shift+Escape during movement (must stop immediately) -> move hand (must not move pointer) -> `quit`.

Expected: pointer moves only during ACTIVE bounded test; emergency stop pauses immediately and stays paused; no clicks/keyboard injection.

## Known limitations / blockers

- Real RemoteDesktop pointer session + consent + actual pointer motion: **NOT TESTED** (manual, interactive). 
- Agent did not execute any real pointer movement.
- Global shortcut preflight in this phase relies on owner-verified Phase 1.2.1 evidence; live re-test recommended in the same session as pointer test.
- No GUI/Tauri packaging; harness is CLI-operated for controlled proof.
- Absolute-to-screen mapping is represented as bounded relative deltas for first RD proof (per spec).
- Batch 3 / libei / uinput / click/drag/keyboard / Phase 2: out of scope.

## Final verdict

**PARTIAL (implementation + automated safety tests PASS; real pointer movement BLOCKED pending owner manual run).** Do not claim desktop input support beyond Linux GNOME Wayland after manual verification passes.

## Safety fix: emergency-stop latch preserved during RemoteDesktop permission setup

**Root cause:** `vision/phase12_pointer_parent.py` `cmd_portal()` unconditionally called `self.controller.set_state(ControlState.PERMISSION_REQUIRED, "remote_desktop")` after preflight, overwriting `PAUSED` when the emergency latch was active. Same pattern existed in `vision/phase12_pointer_probe.py`.

**Before:** emergency stop (latched PAUSED) -> `portal` command -> state forced to `PERMISSION_REQUIRED` (unsafe overwrite).
**After:** if `_emergency_latched` is true, permission setup does not transition state; controller remains `PAUSED` for the whole permission/session setup and after success. Emergency latch is never cleared by permission setup/deactivation. Manual recovery remains explicit (`arm` command clears latch intentionally, then arms).

**Files changed (minimal):**
- `vision/phase12_pointer_parent.py` — guard `PERMISSION_REQUIRED` transition when emergency-latched; keep PAUSED; log latch state.
- `vision/phase12_pointer_probe.py` — same guard.
- `vision/tests/test_phase12_pointer_parent.py` — regression tests (no camera/portal/pointer motion; mocked backend).
- `docs/PHASE1_2_2_RESULTS.md` — this note.

**Regression tests added:** emergency stop + permission setup remains PAUSED; latch remains active after permission granted and after deactivated signal; controller `arm()` cannot bypass latch without explicit recovery; explicit manual recovery (`cmd_arm`) then armed works; normal permission setup without latch still transitions to PERMISSION_REQUIRED; dispatch count remains 0.

**Verification:** `cd vision && python3 -m unittest discover -s tests -v` => 32 tests OK. No webcam, no real RemoteDesktop session, no pointer movement.

## Safety hardening: mandatory watchdog, strict distance budget, mirrored calibration, timestamp validation

**Scope:** controller/mocked test hardening only. **No camera launch, no real portal session, no real pointer movement, no interactive harness execution, no dependency install, no sudo, no system-setting changes, no Git operations.**

**Implemented safety changes:**
- `vision/pointer_control.py`:
  - Mandatory independent watchdog: `PointerController.activate()` refuses activation without callable `schedule_watchdog`/`cancel_watchdog`, refuses scheduler exceptions (`watchdog_schedule_failed`) and invalid/non-positive/non-int/boolean timer handles (`watchdog_invalid_handle`). State remains `ARMED` (non-ACTIVE), `_active_deadline=None`, `can_dispatch()==False`.
  - Independent `_active_deadline` set from `now + max_test_duration_s` only after successful watchdog scheduling; preserved on `ACTIVE -> TRACKING_LOST`; cleared on `PAUSED`, `STOPPED`, `ERROR`, `ARMED`, emergency stop, error, and cleanup. Watchdog checks `_active_deadline`, never `_active_since`.
  - Generation IDs (`_watchdog_generation`) invalidate callbacks after cancellation, emergency stop, pause, stop, or session end; early callbacks reschedule remaining time with same generation; late/cancelled callbacks cannot affect a later session.
  - Strict total path-distance budget: rejects any proposed step where `total_distance_px + math.hypot(dx, dy) > max_cumulative_px` (`distance_budget_exhausted`) before adapter dispatch; no silent clamp or post-overshoot overwrite. Per-axis `max_cumulative_px` and `max_step_px` safeguards retained.
  - Consistent mirrored calibration: `_transform(x, y)` applied identically in `calibrate()` and `update_landmark()`.
  - Complete timestamp validation against host `CLOCK_MONOTONIC` (confirmed `worker.py:94-97`, `phase12_pointer_parent.py:272`, `phase12_pointer_probe.py:296`, `sandbox.py` has no time-namespace unshare): explicit boolean rejection, invalid/negative, non-monotonic, future (`max_future_skew_us=250_000`), stale (`max_landmark_age_us=250_000`); removed both `pass` placeholders.
  - Early `can_dispatch()` guard; emergency stop cancels watchdog, clears deadline, latches `PAUSED` until explicit manual recovery. Watchdog expiry pauses (`test_timeout`) but does **not** set emergency latch.
- `vision/phase12_pointer_parent.py` and `vision/phase12_pointer_probe.py`: inject GLib watchdog hooks (`GLib.timeout_add`/`GLib.source_remove`), cancel watchdog in `cleanup()`, log `pointer_test_timeout` without frames, include `total_distance_px` in dispatch/status/summary logs.
- `vision/tests/test_pointer_control.py` and `vision/tests/test_phase12_pointer_parent.py`: local deterministic `FakeWatchdog`/`FakeClock` helpers (no cross-test imports), mocked `NullPointerAdapter`/`FakeBackend` only; covered missing/partial scheduler, scheduling failure, invalid handles, successful fake scheduling, watchdog expiry without frames, early reschedule, deadline preservation and expiry during tracking loss, cancellation on pause/stop/emergency, stale callbacks across sessions, exact/just-over/diagonal/repeated-small total-distance boundaries, per-axis/max-step, all 4 mirror combinations, boolean/invalid/negative/stale/future/non-monotonic/exact-boundary timestamps, emergency stop during tracking loss, and GLib hook wiring/cancel with mocked GLib.

**Verification commands and exact results:**
- `cd /home/pawankumarg/Projects/Aervyn && python3 -m py_compile vision/pointer_control.py vision/phase12_pointer_parent.py vision/phase12_pointer_probe.py vision/tests/test_pointer_control.py vision/tests/test_phase12_pointer_parent.py` → `PY_COMPILE_OK` (exit 0).
- `cd /home/pawankumarg/Projects/Aervyn/vision && python3 -m unittest discover -s tests -v` → **Ran 77 tests in 0.041s; OK** (77 passed, 0 failed, 0 errors).

**Verified vs NOT verified:**
- **Automated/mocked PASS only:** state machine, watchdog lifecycle/cancellation, distance budget, mirrored calibration, timestamp validation, emergency-stop precedence, and GLib hook wiring (mocked GLib/time).
- **NOT TESTED by agent (real-world):** live GNOME RemoteDesktop consent and pointer capability, real `NotifyPointerMotion` delivery, live global-shortcut activation/unfocused behavior, live camera/landmark stream through the harnesses, and real desktop pointer safety. Passing mocked tests does **not** prove real pointer safety; interactive owner verification remains required before any live pointer use.

## Absolute distance ceiling and generation-token watchdog callbacks

**Scope:** controller/harness/test/documentation hardening only. **No camera launch, no real portal session, no real pointer movement, no interactive harness execution, no dependency install, no sudo, no system-setting changes, no Git operations.**

**Implemented changes:**
- `vision/pointer_control.py`:
  - Absolute ceiling: `PointerConfig.validate()` now requires `0.0 < max_cumulative_px <= 100.0` (was `<= 1000.0`); per-axis cumulative checks (`vision/pointer_control.py:428-435`), total path-distance check (`vision/pointer_control.py:441-445`), and `max_step_px` validation/limits retained unchanged.
  - Observable cancellation failures: added `PointerStats.watchdog_cancel_failures`; `_remove_watchdog_source()` returns `bool` and increments the counter on cancel-hook exception, non-callable hook, or `False` result, without modifying state or `last_reason` (so emergency-stop state/reason are never overwritten). Both harnesses include `watchdog_cancel_failures` in `summary` and `pointer_test_timeout` logs.
  - Fail-safe early rescheduling: `_on_watchdog()` checks `_remove_watchdog_source()` before scheduling a replacement; on failure it cancels (bumps generation), clears deadline, and pauses with `test_timeout` without creating a second same-generation watchdog source. Schedule exceptions/invalid handles on reschedule still fail safe.
  - `_cancel_watchdog()`, `emergency_stop()` latch, manual `clear_emergency()` recovery, and `can_dispatch()` precedence unchanged.
- `vision/phase12_pointer_parent.py` and `vision/phase12_pointer_probe.py`:
  - `_schedule_watchdog()` captures `self.controller._watchdog_generation` at scheduling time; before invoking the callback the wrapper returns `False` as a no-op if the captured generation no longer matches. `pointer_test_timeout` PASS (and `pointer_test_done` in the probe) is emitted only when a current callback transitions the controller into `PAUSED` with `last_reason == "test_timeout"`, preventing duplicate logs from stale callbacks while preserving exactly one legitimate timeout log.
- `vision/tests/test_pointer_control.py` and `vision/tests/test_phase12_pointer_parent.py`: added absolute-ceiling validation tests, `FakeWatchdog.cancel_error`/`cancel_result`, cancel-failure observability with emergency precedence, early-reschedule removal/schedule failure, public cancel/cleanup with cancel failure, and GLib generation-token stale/duplicate-log/cancel-failure tests for parent and probe; updated mirror-combination test to stay within 100px.

**Verification commands and exact results:**
- `cd /home/pawankumarg/Projects/Aervyn && python3 -m py_compile vision/pointer_control.py vision/phase12_pointer_parent.py vision/phase12_pointer_probe.py vision/tests/test_pointer_control.py vision/tests/test_phase12_pointer_parent.py` → `PY_COMPILE_OK` (exit 0).
- `cd /home/pawankumarg/Projects/Aervyn/vision && python3 -m unittest discover -s tests -v` → **Ran 77 tests in 0.041s; OK** (77 passed, 0 failed, 0 errors).

**Verified vs NOT verified:**
- **Automated/mocked PASS only:** absolute distance ceiling, cancellation-failure counters without emergency-reason overwrite, fail-safe early rescheduling, generation-token callback currency, single legitimate timeout log, stale callback no-ops, cleanup/cancel failure handling, plus all previously verified controller logic (mocked GLib/time/adapter/backend only).
- **NOT TESTED by agent (real-world):** live GNOME RemoteDesktop consent and pointer capability, real `NotifyPointerMotion` delivery, live global-shortcut activation/unfocused behavior, live camera/landmark stream through the harnesses, and real desktop pointer safety. Passing mocked tests does **not** prove real pointer safety; interactive owner verification remains required before any live pointer use.

## Low-risk hardening follow-up

**Scope:** narrowly scoped cleanup, config immutability, documentation line-reference corrections, and focused mocked tests only. **No interactive harness execution, no camera launch, no real portal session, no real pointer movement, no microphone, no dependency install, no sudo, no system-setting changes, no Git operations.**

**Implemented changes:**
- `vision/phase12_pointer_probe.py:403-406`: `backend.close()` is now wrapped in `try/except Exception`; failures are logged as `PARTIAL` `step="backend_close"` with `error`, `state`, and `exit_code` (preserving earlier failure information without overwriting `exit_code`), then `summary` at `:407` is always logged. Watchdog is still cancelled first at `:374`.
- `vision/pointer_control.py:38`: `PointerConfig` is now `@dataclass(frozen=True)`, eliminating post-construction mutation bypass of `max_cumulative_px <= 100.0` without per-frame validation overhead; constructor arguments, defaults, validation bounds, per-axis/total/per-step checks, and emergency-stop behavior are unchanged. Trade-off: external code assigning to a `PointerConfig` instance now raises `FrozenInstanceError`.
- `docs/PHASE1_2_2_RESULTS.md`: corrected stale source line references (`:111`, `:130`) and updated final verification results to the exact 77-test run.
- `vision/tests/test_pointer_control.py` and `vision/tests/test_phase12_pointer_parent.py`: added frozen-config mutation/100px-ceiling test; early reschedule with generation-token wrappers (stale callbacks ignored, exactly one timeout PASS); deadline-fallback timeout with pending GLib wrapper (no duplicate log); probe `backend.close()` failure logging with preserved earlier `exit_code`; and `watchdog_cancel_failures` counter behavior for already-destroyed GLib source (no increment) vs `source_remove` exception (increment once, `last_reason` untouched).

**Verification commands and exact results:**
- `cd /home/pawankumarg/Projects/Aervyn && python3 -m py_compile vision/pointer_control.py vision/phase12_pointer_parent.py vision/phase12_pointer_probe.py vision/tests/test_pointer_control.py vision/tests/test_phase12_pointer_parent.py` → `PY_COMPILE_OK` (exit 0).
- `cd /home/pawankumarg/Projects/Aervyn/vision && python3 -m unittest discover -s tests -v` → **Ran 77 tests in 0.041s; OK** (77 passed, 0 failed, 0 errors, 5 `DeprecationWarning` lines: 1 `/usr/lib/python3/dist-packages/gi/events.py:803` `asyncio.AbstractEventLoopPolicy` and 4 `/usr/lib/python3/dist-packages/gi/events.py:890` `asyncio.get_event_loop_policy`, with their 5 source lines echoed; no other warnings).

**Verified vs NOT verified:**
- **Automated/mocked PASS only:** frozen config ceiling, guarded/logged probe backend close, generation-token early-reschedule and deadline-fallback single-log behavior, GLib cancel-failure counter semantics, and all previously verified controller logic (mocked GLib/time/adapter/backend only).
- **NOT TESTED by agent (real-world):** live GNOME RemoteDesktop consent and pointer capability, real `NotifyPointerMotion` delivery, live global-shortcut activation/unfocused behavior, live camera/landmark stream through the harnesses, and real desktop pointer safety. Passing mocked tests does **not** prove real pointer safety; interactive owner verification remains required before any live pointer use.

## Tracking-loss tolerance and explicit recovery

**Root cause addressed:** in the first real pointer test, a single `LandmarkPacket` with `hands == []` immediately called `mark_tracking_lost("no_hand")` in the parent (`vision/phase12_pointer_parent.py:281-285`, now `:294-304`), bypassing the worker's 2-frame no-hand streak (`vision/worker.py:277-278`) and preventing any later `TRACKING_LOST -> ACTIVE` transition (`vision/pointer_control.py:232-241`, `TRACKING_LOST` at `:239`) until the 10-second watchdog expired.

**Implemented changes:**
- `vision/pointer_control.py:10-24,52,75-76`: added `TRACKING_LOST_MISSED_FRAMES_DEFAULT = 2`, `TRACKING_RECOVERY_CONFIRM_FRAMES = 2`, `tracking_lost_missed_frames_from_env()` for optional `AERVYN_TRACKING_LOST_MISSED_FRAMES` override (invalid explicit values raise `ValueError`; unset/empty uses `2`), frozen `PointerConfig.tracking_lost_missed_frames` field, and strict validation (`int`, non-bool, `1..10`).
- `vision/pointer_control.py:343-394`: added `_valid_landmark_timestamp()`, `is_valid_active_landmark()` (non-dispatching validity check), and `resume_from_tracking_lost()`. Recovery rejects emergency-latched, non-`TRACKING_LOST`, uncalibrated, expired-deadline, and invalid-timestamp conditions; on expired deadline it fails safe via `_on_watchdog(self._watchdog_generation)`. Successful recovery sets `ACTIVE`, clears `_smoothed`, and preserves `_active_deadline`, `_watchdog_generation`, and watchdog source ID.
- `vision/phase12_pointer_parent.py:48,263,289-340,384` and `vision/phase12_pointer_probe.py:48,294-371,407`: both harnesses now require `tracking_lost_missed_frames` consecutive empty-hand frames before `tracking_lost`, then require 2 consecutive valid, fresh, sufficiently confident hand packets before `tracking_recovered`; invalid/stale/future/low-confidence packets reset the confirmation counter; no dispatch occurs on missing-hand frames or during the confirmation period. Both `summary` logs (`parent:384`, `probe:407`) include `missed_hand_frames`, `recovery_confirm_frames`, `tracking_lost_missed_frames`, `rejected_count`, and `reason`; parent `cmd_status` (`:263`) also logs the missed/recovery counters and `tracking_lost_missed_frames` but not `rejected_count`. Portal backend and all movement, timestamp, confidence, calibration, budget, watchdog, and emergency-stop gates are unchanged.
- `vision/phase12_pointer_parent.py:69-71,134,238,258,276,281` and `vision/phase12_pointer_probe.py:69-71,156,226,239,302`: `_reset_tracking_counters()` clears both counters on emergency stop, explicit manual re-arm, new pointer-test activation, and error transitions (`ipc_error`/`worker_eof` in parent, `camera_read_failed` in probe), preventing partial counts from carrying across sessions.
- `vision/tests/test_pointer_control.py`, `vision/tests/test_phase12_pointer_parent.py`: added 17 tests covering config/env validation, candidate validity and recovery guards, deadline/generation/source preservation, single vs threshold empty frames, valid-frame counter reset, two-frame confirmation without dispatch, invalid/stale/future/low-confidence rejection, expired-deadline recovery failure, emergency-latch blocking recovery until manual arm, probe parity, and counter resets across emergency stop/manual restart, activation, and error transitions.

**Verification commands and exact results:**
- `cd /home/pawankumarg/Projects/Aervyn/vision && python3 -m py_compile pointer_control.py phase12_pointer_parent.py phase12_pointer_probe.py tests/test_pointer_control.py tests/test_phase12_pointer_parent.py` → `PY_COMPILE_OK` (exit 0).
- Before the counter-reset/documentation corrections: `cd /home/pawankumarg/Projects/Aervyn/vision && python3 -m unittest discover -s tests -v` → **Ran 89 tests in 0.073s; OK** (89 passed, 0 failed, 0 errors, 5 `DeprecationWarning` lines: 1 `/usr/lib/python3/dist-packages/gi/events.py:803` `asyncio.AbstractEventLoopPolicy` and 4 `/usr/lib/python3/dist-packages/gi/events.py:890` `asyncio.get_event_loop_policy`, with their 5 source lines echoed; no other warnings).
- After the counter-reset/documentation corrections: `cd /home/pawankumarg/Projects/Aervyn/vision && python3 -m py_compile pointer_control.py phase12_pointer_parent.py phase12_pointer_probe.py tests/test_pointer_control.py tests/test_phase12_pointer_parent.py` → `PY_COMPILE_OK` (exit 0); `cd /home/pawankumarg/Projects/Aervyn/vision && python3 -m unittest discover -s tests -v` → **Ran 94 tests in 0.063s; OK** (94 passed, 0 failed, 0 errors, 5 `DeprecationWarning` lines: 1 `AbstractEventLoopPolicy` and 4 `get_event_loop_policy`, with their 5 source lines echoed; no other warnings).

**Verified vs NOT verified:**
- **Automated/mocked PASS only:** tracking-loss tolerance, explicit bounded recovery, deadline/watchdog preservation, invalid-packet rejection, emergency-latch blocking, probe parity, and all previously verified controller/harness logic (mocked GLib/time/camera/parser/adapter/backend only).
- **NOT TESTED by agent (real-world):** live GNOME RemoteDesktop consent and pointer capability, real `NotifyPointerMotion` delivery, live global-shortcut activation/unfocused behavior, live camera/landmark stream through the harnesses, and real desktop pointer safety. Passing mocked tests does **not** prove real pointer safety; interactive owner verification remains required before any live pointer use.

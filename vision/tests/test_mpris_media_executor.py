from __future__ import annotations

import os
import sys
import unittest
from contextlib import contextmanager
from dataclasses import dataclass
from unittest.mock import MagicMock, patch

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from gesture_action_engine import (
    ActionEngineState,
    ActionIntent,
    ActionProfile,
    ActionResult,
    ActionSpec,
    GestureActionEngine,
    GestureBinding,
    GestureTrigger,
    ProfileSet,
    RecordingActionExecutor,
    SafetyGateConfig,
    starter_profiles,
)
from mpris_media_executor import (
    IFACE_DBUS,
    IFACE_PLAYER,
    IFACE_PROPS,
    IFACE_ROOT,
    MPRIS_OBJ,
    MprisBackend,
    MprisBackendError,
    MprisCapabilityReport,
    MprisDisconnectedError,
    MprisExecutorConfig,
    MprisFatalBackendError,
    MprisMediaExecutor,
    MprisPermissionDeniedError,
    MprisSessionInvalidatedError,
)

_IO_QUARK = 1001
_DBUS_QUARK = 1002
_IO_CODES = {
    "FAILED": 0,
    "CLOSED": 18,
    "PERMISSION_DENIED": 14,
    "BROKEN_PIPE": 44,
    "NOT_CONNECTED": 45,
}
_DBUS_CODES = {
    "FAILED": 0,
    "SERVICE_UNKNOWN": 2,
    "NAME_HAS_NO_OWNER": 3,
    "NO_REPLY": 4,
    "ACCESS_DENIED": 9,
    "NO_SERVER": 11,
    "TIMEOUT": 12,
    "DISCONNECTED": 15,
    "TIMED_OUT": 20,
}


class FakeGlibError(RuntimeError):
    def __init__(self, message: str, domain: int, code: int, *, remote_name: str | None = None) -> None:
        super().__init__(message)
        self.domain = domain
        self.code = code
        self.remote_name = remote_name
        self.match_calls: list[tuple[int, int]] = []

    def matches(self, domain: int, code: int) -> bool:
        self.match_calls.append((domain, code))
        return self.domain == domain and self.code == int(code)


def remote_dbus_error(name: str, message: str = "remote failure") -> FakeGlibError:
    return FakeGlibError(f"GDBus.Error:{name}: {message}", _DBUS_QUARK, 0, remote_name=name)


def local_gio_error(quark: int, code: int, message: str = "local failure") -> FakeGlibError:
    return FakeGlibError(message, quark, code)


def wire_mocked_player(
    conn,
    bus: str = "org.mpris.MediaPlayer2.a",
    *,
    dispatch_error: Exception | None = None,
) -> None:
    props = {
        (IFACE_ROOT, "Identity"): "Test Player",
        (IFACE_ROOT, "DesktopEntry"): "test-player",
        (IFACE_PLAYER, "PlaybackStatus"): "Playing",
        (IFACE_PLAYER, "CanControl"): True,
        (IFACE_PLAYER, "CanPlay"): True,
        (IFACE_PLAYER, "CanPause"): True,
        (IFACE_PLAYER, "CanGoNext"): True,
        (IFACE_PLAYER, "CanGoPrevious"): True,
        (IFACE_PLAYER, "Volume"): 0.5,
    }

    def call_sync(_destination, _path, _interface, method, params=None, *_args, **_kwargs):
        if method == "ListNames":
            return MagicMock(unpack=lambda: ([bus],))
        if method == "NameHasOwner":
            return MagicMock(unpack=lambda: (True,))
        if method == "Get":
            key = (params[1][0], params[1][1])
            return MagicMock(unpack=lambda: (props[key],))
        if dispatch_error is not None and method in ("PlayPause", "Next", "Previous"):
            raise dispatch_error
        return MagicMock(unpack=lambda: ((),))

    conn.call_sync.side_effect = call_sync


class FakeClock:
    def __init__(self, start_s: float = 1000.0) -> None:
        self.t = start_s

    def now(self) -> float:
        return self.t

    def us(self) -> int:
        return int(self.t * 1_000_000)

    def advance(self, seconds: float) -> None:
        self.t += seconds


def make_trigger(command: str = "play_pause", *, timestamp_us: int = 1_000_000_000) -> GestureTrigger:
    return GestureTrigger(
        gesture="SwipeRight",
        category="Dynamic",
        state="Completed",
        hand_id=0,
        handedness="Right",
        hand_count=1,
        confidence=0.99,
        timestamp_us=timestamp_us,
        duration_us=10_000,
        reason="test",
        source="test",
    )


def make_intent(command: str) -> ActionIntent:
    return ActionIntent(
        profile="media",
        binding_id=f"b_{command}",
        action=ActionSpec.media_command(command),
        trigger=make_trigger(command),
    )


def make_engine(executor, clock: FakeClock | None = None) -> GestureActionEngine:
    clk = clock or FakeClock()
    return GestureActionEngine(
        starter_profiles(),
        executor=executor,
        gate_config=SafetyGateConfig(global_min_interval_us=0, resume_guard_us=0),
        now=clk.now,
        timestamp_now_us=clk.us,
    )


def make_media_engine(
    executor,
    clock: FakeClock | None = None,
    command: str = "play_pause",
    gesture: str = "SwipeRight",
) -> GestureActionEngine:
    clk = clock or FakeClock()
    ps = ProfileSet(
        active_profile="media",
        profiles=(
            ActionProfile(name="default", bindings=()),
            ActionProfile(
                name="media",
                bindings=(
                    GestureBinding(
                        binding_id="m1",
                        gesture=gesture,
                        action=ActionSpec.media_command(command),
                        cooldown_us=0,
                        min_confidence=0.0,
                    ),
                ),
            ),
        ),
    )
    return GestureActionEngine(
        ps,
        executor=executor,
        gate_config=SafetyGateConfig(
            global_min_interval_us=0,
            resume_guard_us=0,
            max_event_age_us=5_000_000,
            max_future_skew_us=5_000_000,
        ),
        now=clk.now,
        timestamp_now_us=clk.us,
    )


@contextmanager
def mocked_gio():
    conn = MagicMock()
    conn.is_closed.return_value = False
    gio = MagicMock()
    gio.bus_get_sync.return_value = conn
    gio.io_error_quark.return_value = _IO_QUARK
    gio.dbus_error_quark.return_value = _DBUS_QUARK
    for name, code in _IO_CODES.items():
        setattr(gio.IOErrorEnum, name, code)
    for name, code in _DBUS_CODES.items():
        setattr(gio.DBusError, name, code)
    gio.DBusError.is_remote_error.side_effect = lambda exc: bool(getattr(exc, "remote_name", None))
    gio.DBusError.get_remote_error.side_effect = lambda exc: getattr(exc, "remote_name", None)
    gio.dbus_error_is_remote_error.side_effect = gio.DBusError.is_remote_error.side_effect
    gio.dbus_error_get_remote_error.side_effect = gio.DBusError.get_remote_error.side_effect
    glib = MagicMock()
    glib.Variant.side_effect = lambda signature, value: (signature, value)
    repo = MagicMock()
    repo.Gio = gio
    repo.GLib = glib
    gi_mod = MagicMock()
    gi_mod.repository = repo
    modules = {
        "gi": gi_mod,
        "gi.repository": repo,
        "gi.repository.Gio": gio,
        "gi.repository.GLib": glib,
    }
    with patch.dict(sys.modules, modules):
        yield conn, gio, glib


@dataclass
class FakeCall:
    kind: str
    name: str
    interface: str = ""
    prop: str = ""
    value: object = None
    signature: str = ""


class FakeMprisBackend:
    def __init__(self) -> None:
        self.connected = False
        self.closed = False
        self.names: list[str] = []
        self.owners: dict[str, bool] = {}
        self.props: dict[tuple[str, str, str], object] = {}
        self.calls: list[FakeCall] = []
        self.raise_on_connect: Exception | None = None
        self.raise_on_list_names: Exception | None = None
        self.raise_on_name_has_owner: Exception | None = None
        self.raise_on_get: dict[tuple[str, str, str], Exception] = {}
        self.raise_on_set: dict[tuple[str, str, str], Exception] = {}
        self.raise_on_call: dict[tuple[str, str], Exception] = {}

    def connect(self) -> None:
        if self.closed:
            raise MprisSessionInvalidatedError("backend_session_invalidated")
        if self.raise_on_connect:
            raise self.raise_on_connect
        self.connected = True

    def close(self) -> None:
        self.closed = True
        self.connected = False

    def is_connected(self) -> bool:
        return self.connected and not self.closed

    def list_names(self) -> list[str]:
        self.calls.append(FakeCall("list_names", ""))
        if self.raise_on_list_names:
            raise self.raise_on_list_names
        if not self.is_connected():
            raise MprisDisconnectedError("dbus_disconnected")
        return list(self.names)

    def name_has_owner(self, bus_name: str) -> bool:
        self.calls.append(FakeCall("name_has_owner", bus_name))
        if self.raise_on_name_has_owner:
            raise self.raise_on_name_has_owner
        if not self.is_connected():
            raise MprisDisconnectedError("dbus_disconnected")
        return bool(self.owners.get(bus_name, False))

    def get_property(self, bus_name: str, interface: str, prop: str) -> object:
        self.calls.append(FakeCall("get_property", bus_name, interface=interface, prop=prop))
        key = (bus_name, interface, prop)
        if key in self.raise_on_get:
            raise self.raise_on_get[key]
        if not self.is_connected():
            raise MprisDisconnectedError("dbus_disconnected")
        if key not in self.props:
            raise RuntimeError(f"missing property {key}")
        return self.props[key]

    def set_property(self, bus_name: str, interface: str, prop: str, value: object, signature: str) -> None:
        self.calls.append(FakeCall("set_property", bus_name, interface=interface, prop=prop, value=value, signature=signature))
        key = (bus_name, interface, prop)
        if key in self.raise_on_set:
            raise self.raise_on_set[key]
        if not self.is_connected():
            raise MprisDisconnectedError("dbus_disconnected")
        self.props[key] = value

    def call_player_method(self, bus_name: str, method: str) -> None:
        self.calls.append(FakeCall("call_player_method", bus_name, prop=method))
        key = (bus_name, method)
        if key in self.raise_on_call:
            raise self.raise_on_call[key]
        if not self.is_connected():
            raise MprisDisconnectedError("dbus_disconnected")


def add_player(
    backend: FakeMprisBackend,
    bus_name: str,
    *,
    identity: str = "Player",
    desktop_entry: str = "player",
    playback_status: str = "Playing",
    can_control: bool = True,
    can_play: bool = True,
    can_pause: bool = True,
    can_go_next: bool = True,
    can_go_previous: bool = True,
    volume: float | None = 0.5,
) -> None:
    backend.names.append(bus_name)
    backend.owners[bus_name] = True
    backend.props[(bus_name, IFACE_ROOT, "Identity")] = identity
    backend.props[(bus_name, IFACE_ROOT, "DesktopEntry")] = desktop_entry
    backend.props[(bus_name, IFACE_PLAYER, "PlaybackStatus")] = playback_status
    backend.props[(bus_name, IFACE_PLAYER, "CanControl")] = can_control
    backend.props[(bus_name, IFACE_PLAYER, "CanPlay")] = can_play
    backend.props[(bus_name, IFACE_PLAYER, "CanPause")] = can_pause
    backend.props[(bus_name, IFACE_PLAYER, "CanGoNext")] = can_go_next
    backend.props[(bus_name, IFACE_PLAYER, "CanGoPrevious")] = can_go_previous
    if volume is not None:
        backend.props[(bus_name, IFACE_PLAYER, "Volume")] = volume


class MprisExecutorTests(unittest.TestCase):
    def test_default_engine_uses_recording_executor(self) -> None:
        engine = GestureActionEngine(starter_profiles())
        self.assertIsInstance(engine.executor, RecordingActionExecutor)

    def test_mpris_disabled_by_default(self) -> None:
        backend = FakeMprisBackend()
        ex = MprisMediaExecutor(MprisExecutorConfig(), backend=backend)
        self.assertEqual(ex.capabilities(), frozenset())
        report = ex.capability_report()
        self.assertFalse(report.executor_enabled)
        self.assertEqual(report.selection_state, "disabled")
        self.assertIn("mute", report.unsupported_commands)
        self.assertEqual(backend.calls, [])

    def test_real_requires_explicit_enabled_opt_in(self) -> None:
        backend = FakeMprisBackend()
        add_player(backend, "org.mpris.MediaPlayer2.player1")
        ex = MprisMediaExecutor(MprisExecutorConfig(enabled=False, simulate=False), backend=backend)
        ex.refresh_capabilities()
        self.assertEqual(ex.capabilities(), frozenset())
        res = ex.execute(make_intent("play_pause"))
        self.assertFalse(res.ok)
        self.assertEqual(res.detail, "executor_disabled")
        self.assertFalse(any(c.kind == "call_player_method" for c in backend.calls))

    def test_recording_default_not_changed(self) -> None:
        rec = RecordingActionExecutor()
        trig = make_trigger()
        res = rec.execute(make_intent("play_pause"))
        self.assertTrue(res.ok)
        self.assertTrue(res.simulated)
        self.assertEqual(rec.total_count, 1)
        self.assertEqual(rec.records[0].trigger.gesture, trig.gesture)

    def test_property_interface_routing_root_identity_desktopentry(self) -> None:
        backend = FakeMprisBackend()
        add_player(backend, "org.mpris.MediaPlayer2.player1", identity="Spotify", desktop_entry="spotify")
        ex = MprisMediaExecutor(MprisExecutorConfig(enabled=True, simulate=True), backend=backend)
        ex.refresh_capabilities()
        root_gets = [(c.name, c.interface, c.prop) for c in backend.calls if c.kind == "get_property" and c.prop in ("Identity", "DesktopEntry")]
        self.assertIn(("org.mpris.MediaPlayer2.player1", IFACE_ROOT, "Identity"), root_gets)
        self.assertIn(("org.mpris.MediaPlayer2.player1", IFACE_ROOT, "DesktopEntry"), root_gets)
        self.assertFalse(any(c.interface == IFACE_PLAYER and c.prop in ("Identity", "DesktopEntry") for c in backend.calls))

    def test_property_interface_routing_player_status_caps_volume(self) -> None:
        backend = FakeMprisBackend()
        add_player(backend, "org.mpris.MediaPlayer2.player1")
        ex = MprisMediaExecutor(MprisExecutorConfig(enabled=True, simulate=True), backend=backend)
        ex.refresh_capabilities()
        player_props = {c.prop for c in backend.calls if c.kind == "get_property" and c.interface == IFACE_PLAYER}
        for prop in ("PlaybackStatus", "CanControl", "CanPlay", "CanPause", "CanGoNext", "CanGoPrevious", "Volume"):
            self.assertIn(prop, player_props)
        self.assertFalse(any(c.kind == "get_property" and c.interface == IFACE_ROOT and c.prop == "PlaybackStatus" for c in backend.calls))

    def test_set_property_uses_player_interface_for_volume(self) -> None:
        backend = FakeMprisBackend()
        add_player(backend, "org.mpris.MediaPlayer2.player1", volume=0.3)
        ex = MprisMediaExecutor(MprisExecutorConfig(enabled=True, simulate=False), backend=backend)
        ex.refresh_capabilities()
        res = ex.execute(make_intent("volume_up"))
        self.assertTrue(res.ok)
        sets = [c for c in backend.calls if c.kind == "set_property"]
        self.assertEqual(len(sets), 1)
        self.assertEqual(sets[0].interface, IFACE_PLAYER)
        self.assertEqual(sets[0].prop, "Volume")
        self.assertEqual(sets[0].signature, "d")

    def test_capabilities_returns_cached_snapshot_no_dbus_calls(self) -> None:
        backend = FakeMprisBackend()
        add_player(backend, "org.mpris.MediaPlayer2.player1")
        ex = MprisMediaExecutor(MprisExecutorConfig(enabled=True, simulate=True), backend=backend)
        ex.refresh_capabilities()
        calls_after_refresh = len(backend.calls)
        caps1 = ex.capabilities()
        caps2 = ex.capabilities()
        _ = ex.capability_report()
        self.assertEqual(caps1, frozenset({"media.command"}))
        self.assertEqual(caps2, caps1)
        self.assertEqual(len(backend.calls), calls_after_refresh)

    def test_refresh_capabilities_populates_snapshot_explicitly(self) -> None:
        backend = FakeMprisBackend()
        add_player(backend, "org.mpris.MediaPlayer2.player1")
        ex = MprisMediaExecutor(MprisExecutorConfig(enabled=True, simulate=True), backend=backend)
        self.assertEqual(ex.capabilities(), frozenset())
        report = ex.refresh_capabilities()
        self.assertEqual(ex.capabilities(), frozenset({"media.command"}))
        self.assertEqual(report.selection_state, "selected")
        self.assertTrue(any(c.kind == "list_names" for c in backend.calls))

    def test_stale_snapshot_does_not_skip_execute_revalidation(self) -> None:
        backend = FakeMprisBackend()
        add_player(backend, "org.mpris.MediaPlayer2.player1", playback_status="Playing", can_pause=True)
        ex = MprisMediaExecutor(MprisExecutorConfig(enabled=True, simulate=False), backend=backend)
        ex.refresh_capabilities()
        # Change state after snapshot refresh; execute must revalidate.
        backend.props[("org.mpris.MediaPlayer2.player1", IFACE_PLAYER, "PlaybackStatus")] = "Playing"
        backend.props[("org.mpris.MediaPlayer2.player1", IFACE_PLAYER, "CanPause")] = False
        calls_before = len(backend.calls)
        res = ex.execute(make_intent("play_pause"))
        self.assertFalse(res.ok)
        self.assertIn("unsupported_command:play_pause:can_pause_false", res.detail)
        self.assertFalse(any(c.kind == "call_player_method" for c in backend.calls[calls_before:]))

    def test_one_eligible_player_auto_selected(self) -> None:
        backend = FakeMprisBackend()
        add_player(backend, "org.mpris.MediaPlayer2.only", identity="Only")
        ex = MprisMediaExecutor(MprisExecutorConfig(enabled=True, simulate=True), backend=backend)
        report = ex.refresh_capabilities()
        self.assertEqual(report.selection_state, "selected")
        assert report.selected_player is not None
        self.assertEqual(report.selected_player.bus_name, "org.mpris.MediaPlayer2.only")

    def test_list_players_accepts_missing_desktop_entry(self) -> None:
        bus = "org.mpris.MediaPlayer2.chromium.instance1836121"
        with mocked_gio() as (conn, _gio, _glib):
            backend = MprisBackend(MprisExecutorConfig(enabled=True, simulate=False))
            backend.connect()
            conn.call_sync.side_effect = remote_dbus_error("org.freedesktop.DBus.Error.UnknownProperty")
            with self.assertRaises(MprisBackendError) as ctx:
                backend.get_property(bus, IFACE_ROOT, "DesktopEntry")
            self.assertNotIsInstance(ctx.exception, MprisFatalBackendError)
            unknown_property_error = ctx.exception

        for error in (unknown_property_error, MprisBackendError("dbus_error:GLib.Error")):
            with self.subTest(error=str(error)):
                fake = FakeMprisBackend()
                add_player(
                    fake,
                    bus,
                    identity="Chrome",
                    playback_status="Paused",
                    can_play=True,
                    can_pause=True,
                    can_go_next=False,
                    can_go_previous=False,
                    volume=1.0,
                )
                fake.props.pop((bus, IFACE_ROOT, "DesktopEntry"))
                fake.raise_on_get[(bus, IFACE_ROOT, "DesktopEntry")] = error
                ex = MprisMediaExecutor(MprisExecutorConfig(enabled=True, simulate=True), backend=fake)
                players = ex.list_players()
                self.assertEqual(len(players), 1)
                self.assertEqual(players[0].bus_name, bus)
                self.assertEqual(players[0].identity, "Chrome")
                self.assertEqual(players[0].desktop_entry, "")
                self.assertEqual(players[0].playback_status, "Paused")
                self.assertTrue(players[0].can_control)
                self.assertTrue(players[0].can_play)

    def test_refresh_capabilities_selects_player_when_desktop_entry_missing(self) -> None:
        bus = "org.mpris.MediaPlayer2.chromium.instance1836121"
        fake = FakeMprisBackend()
        add_player(
            fake,
            bus,
            identity="Chrome",
            playback_status="Paused",
            can_play=True,
            can_pause=True,
            can_go_next=False,
            can_go_previous=False,
            volume=1.0,
        )
        fake.props.pop((bus, IFACE_ROOT, "DesktopEntry"))
        fake.raise_on_get[(bus, IFACE_ROOT, "DesktopEntry")] = MprisBackendError("dbus_error:GLib.Error")
        ex = MprisMediaExecutor(MprisExecutorConfig(enabled=True, simulate=True), backend=fake)
        report = ex.refresh_capabilities()
        self.assertTrue(report.connected)
        self.assertEqual(report.selection_state, "selected")
        assert report.selected_player is not None
        self.assertEqual(report.selected_player.bus_name, bus)
        self.assertEqual(report.selected_player.desktop_entry, "")
        self.assertIn("play_pause", report.supported_commands)
        self.assertIn("mute", report.unsupported_commands)

    def test_missing_desktop_entry_does_not_mask_fatal_backend_error(self) -> None:
        bus = "org.mpris.MediaPlayer2.chromium.instance1836121"
        for fatal in (
            MprisSessionInvalidatedError("backend_session_invalidated"),
            MprisDisconnectedError("dbus_disconnected"),
            MprisPermissionDeniedError("permission_denied"),
        ):
            with self.subTest(error=type(fatal).__name__):
                fake = FakeMprisBackend()
                add_player(fake, bus, identity="Chrome", playback_status="Paused")
                fake.props.pop((bus, IFACE_ROOT, "DesktopEntry"))
                fake.raise_on_get[(bus, IFACE_ROOT, "DesktopEntry")] = fatal
                ex = MprisMediaExecutor(MprisExecutorConfig(enabled=True, simulate=True), backend=fake)
                with self.assertRaises(type(fatal)):
                    ex.refresh_capabilities()

        fake = FakeMprisBackend()
        add_player(fake, bus, identity="Chrome", playback_status="Paused")
        fake.props.pop((bus, IFACE_ROOT, "DesktopEntry"))
        fake.raise_on_get[(bus, IFACE_ROOT, "DesktopEntry")] = MprisBackendError("dbus_error:GLib.Error")
        fake.raise_on_get[(bus, IFACE_ROOT, "Identity")] = MprisBackendError("dbus_error:GLib.Error")
        ex = MprisMediaExecutor(MprisExecutorConfig(enabled=True, simulate=True), backend=fake)
        self.assertEqual(ex.list_players(), ())

    def test_missing_identity_still_omits_player(self) -> None:
        bus = "org.mpris.MediaPlayer2.chromium.instance1836121"
        fake = FakeMprisBackend()
        add_player(fake, bus, identity="Chrome", playback_status="Paused")
        fake.props.pop((bus, IFACE_ROOT, "Identity"))
        fake.raise_on_get[(bus, IFACE_ROOT, "Identity")] = MprisBackendError(
            "unknown_property:org.freedesktop.DBus.Error.UnknownProperty"
        )
        ex = MprisMediaExecutor(MprisExecutorConfig(enabled=True, simulate=True), backend=fake)
        self.assertEqual(ex.list_players(), ())
        report = ex.refresh_capabilities()
        self.assertTrue(report.connected)
        self.assertEqual(report.selection_state, "no_player")

    def test_multiple_eligible_players_without_preference_is_ambiguous_no_dispatch(self) -> None:
        backend = FakeMprisBackend()
        add_player(backend, "org.mpris.MediaPlayer2.a", identity="A")
        add_player(backend, "org.mpris.MediaPlayer2.b", identity="B")
        ex = MprisMediaExecutor(MprisExecutorConfig(enabled=True, simulate=True), backend=backend)
        report = ex.refresh_capabilities()
        self.assertIsNone(report.selected_player)
        self.assertEqual(report.selection_state, "ambiguous")
        self.assertEqual(ex.capabilities(), frozenset())
        res = ex.execute(make_intent("next"))
        self.assertFalse(res.ok)
        self.assertEqual(res.detail, "ambiguous")
        self.assertFalse(any(c.kind == "call_player_method" for c in backend.calls))

    def test_multiple_eligible_players_with_preferred_bus_selects(self) -> None:
        backend = FakeMprisBackend()
        add_player(backend, "org.mpris.MediaPlayer2.a", identity="A")
        add_player(backend, "org.mpris.MediaPlayer2.b", identity="B")
        ex = MprisMediaExecutor(MprisExecutorConfig(enabled=True, simulate=True, preferred_bus_name="org.mpris.MediaPlayer2.b"), backend=backend)
        report = ex.refresh_capabilities()
        self.assertEqual(report.selection_state, "selected")
        assert report.selected_player is not None
        self.assertEqual(report.selected_player.bus_name, "org.mpris.MediaPlayer2.b")

    def test_multiple_eligible_players_with_preferred_identity_selects_casefold(self) -> None:
        backend = FakeMprisBackend()
        add_player(backend, "org.mpris.MediaPlayer2.a", identity="VLC media player")
        add_player(backend, "org.mpris.MediaPlayer2.b", identity="Spotify")
        ex = MprisMediaExecutor(MprisExecutorConfig(enabled=True, simulate=True, preferred_identity="spotify"), backend=backend)
        report = ex.refresh_capabilities()
        self.assertEqual(report.selection_state, "selected")
        assert report.selected_player is not None
        self.assertEqual(report.selected_player.bus_name, "org.mpris.MediaPlayer2.b")

    def test_preferred_player_missing_no_dispatch(self) -> None:
        backend = FakeMprisBackend()
        add_player(backend, "org.mpris.MediaPlayer2.a", identity="A")
        ex = MprisMediaExecutor(MprisExecutorConfig(enabled=True, simulate=True, preferred_bus_name="org.mpris.MediaPlayer2.missing"), backend=backend)
        report = ex.refresh_capabilities()
        self.assertEqual(report.selection_state, "preferred_player_missing")
        res = ex.execute(make_intent("play_pause"))
        self.assertFalse(res.ok)
        self.assertEqual(res.detail, "preferred_player_missing")

    def test_conflicting_bus_and_identity_preferences_return_conflict_no_dispatch(self) -> None:
        backend = FakeMprisBackend()
        add_player(backend, "org.mpris.MediaPlayer2.a", identity="Alpha")
        add_player(backend, "org.mpris.MediaPlayer2.b", identity="Beta")
        ex = MprisMediaExecutor(
            MprisExecutorConfig(
                enabled=True,
                simulate=False,
                preferred_bus_name="org.mpris.MediaPlayer2.a",
                preferred_identity="Beta",
            ),
            backend=backend,
        )
        report = ex.refresh_capabilities()
        self.assertEqual(report.selection_state, "preferred_player_conflict")
        self.assertIsNone(report.selected_player)
        res = ex.execute(make_intent("play_pause"))
        self.assertFalse(res.ok)
        self.assertEqual(res.detail, "preferred_player_conflict")
        self.assertFalse(any(c.kind == "call_player_method" for c in backend.calls))
        self.assertFalse(any(c.kind == "set_property" for c in backend.calls))

    def test_revalidate_ownership_before_dispatch_player_disappeared(self) -> None:
        backend = FakeMprisBackend()
        add_player(backend, "org.mpris.MediaPlayer2.a", identity="A")
        ex = MprisMediaExecutor(MprisExecutorConfig(enabled=True, simulate=False), backend=backend)
        ex.refresh_capabilities()
        # Disappear after selection/refresh.
        backend.owners["org.mpris.MediaPlayer2.a"] = False
        backend.names = []
        res = ex.execute(make_intent("next"))
        self.assertFalse(res.ok)
        self.assertIn(res.detail, ("player_disappeared", "no_player"))
        self.assertFalse(any(c.kind == "call_player_method" for c in backend.calls if c.name == "org.mpris.MediaPlayer2.a"))

    def test_revalidate_capabilities_before_dispatch(self) -> None:
        backend = FakeMprisBackend()
        add_player(backend, "org.mpris.MediaPlayer2.a", can_go_next=True)
        ex = MprisMediaExecutor(MprisExecutorConfig(enabled=True, simulate=False), backend=backend)
        ex.refresh_capabilities()
        backend.props[("org.mpris.MediaPlayer2.a", IFACE_PLAYER, "CanGoNext")] = False
        res = ex.execute(make_intent("next"))
        self.assertFalse(res.ok)
        self.assertIn("unsupported_command:next:cango_next_false", res.detail)
        self.assertFalse(any(c.kind == "call_player_method" and c.prop == "Next" for c in backend.calls))

    def test_playpause_playing_requires_can_pause(self) -> None:
        backend = FakeMprisBackend()
        add_player(backend, "org.mpris.MediaPlayer2.a", playback_status="Playing", can_pause=False, can_play=True)
        ex = MprisMediaExecutor(MprisExecutorConfig(enabled=True, simulate=False), backend=backend)
        ex.refresh_capabilities()
        res = ex.execute(make_intent("play_pause"))
        self.assertFalse(res.ok)
        self.assertIn("can_pause_false", res.detail)
        self.assertFalse(any(c.kind == "call_player_method" for c in backend.calls))

    def test_playpause_paused_requires_can_play(self) -> None:
        backend = FakeMprisBackend()
        add_player(backend, "org.mpris.MediaPlayer2.a", playback_status="Paused", can_pause=True, can_play=False)
        ex = MprisMediaExecutor(MprisExecutorConfig(enabled=True, simulate=False), backend=backend)
        ex.refresh_capabilities()
        res = ex.execute(make_intent("play_pause"))
        self.assertFalse(res.ok)
        self.assertIn("can_play_false", res.detail)

    def test_playpause_stopped_requires_can_play(self) -> None:
        backend = FakeMprisBackend()
        add_player(backend, "org.mpris.MediaPlayer2.a", playback_status="Stopped", can_pause=True, can_play=False)
        ex = MprisMediaExecutor(MprisExecutorConfig(enabled=True, simulate=False), backend=backend)
        ex.refresh_capabilities()
        res = ex.execute(make_intent("play_pause"))
        self.assertFalse(res.ok)
        self.assertIn("can_play_false", res.detail)

    def test_playpause_unknown_playback_status_rejected_safely(self) -> None:
        backend = FakeMprisBackend()
        add_player(backend, "org.mpris.MediaPlayer2.a", playback_status="Buffering", can_pause=True, can_play=True)
        ex = MprisMediaExecutor(MprisExecutorConfig(enabled=True, simulate=False), backend=backend)
        ex.refresh_capabilities()
        res = ex.execute(make_intent("play_pause"))
        self.assertFalse(res.ok)
        self.assertIn("unknown_playback_status", res.detail)
        self.assertFalse(any(c.kind == "call_player_method" for c in backend.calls))

    def test_playpause_revalidates_status_and_caps_immediately_before_dispatch(self) -> None:
        backend = FakeMprisBackend()
        add_player(backend, "org.mpris.MediaPlayer2.a", playback_status="Paused", can_play=True)
        ex = MprisMediaExecutor(MprisExecutorConfig(enabled=True, simulate=False), backend=backend)
        ex.refresh_capabilities()
        # Flip to Playing but CanPause false right before execute.
        backend.props[("org.mpris.MediaPlayer2.a", IFACE_PLAYER, "PlaybackStatus")] = "Playing"
        backend.props[("org.mpris.MediaPlayer2.a", IFACE_PLAYER, "CanPause")] = False
        res = ex.execute(make_intent("play_pause"))
        self.assertFalse(res.ok)
        self.assertIn("can_pause_false", res.detail)
        self.assertFalse(any(c.kind == "call_player_method" for c in backend.calls))

    def test_volume_up_increments_and_clamps_to_configured_max(self) -> None:
        backend = FakeMprisBackend()
        add_player(backend, "org.mpris.MediaPlayer2.a", volume=0.96)
        ex = MprisMediaExecutor(MprisExecutorConfig(enabled=True, simulate=False, volume_step=0.05, max_volume=1.0), backend=backend)
        ex.refresh_capabilities()
        res = ex.execute(make_intent("volume_up"))
        self.assertTrue(res.ok)
        sets = [c for c in backend.calls if c.kind == "set_property" and c.prop == "Volume"]
        self.assertEqual(len(sets), 1)
        self.assertAlmostEqual(float(sets[0].value), 1.0, places=6)

    def test_volume_up_does_not_raise_when_current_at_or_above_max(self) -> None:
        backend = FakeMprisBackend()
        add_player(backend, "org.mpris.MediaPlayer2.a", volume=1.0)
        ex = MprisMediaExecutor(MprisExecutorConfig(enabled=True, simulate=False, volume_step=0.05, max_volume=1.0), backend=backend)
        ex.refresh_capabilities()
        res = ex.execute(make_intent("volume_up"))
        self.assertFalse(res.ok)
        self.assertIn("volume_at_or_above_configured_max", res.detail)
        self.assertFalse(any(c.kind == "set_property" for c in backend.calls))

    def test_volume_down_preserves_incremental_decrease_when_current_above_max(self) -> None:
        backend = FakeMprisBackend()
        add_player(backend, "org.mpris.MediaPlayer2.a", volume=1.5)
        ex = MprisMediaExecutor(MprisExecutorConfig(enabled=True, simulate=False, volume_step=0.05, max_volume=1.0), backend=backend)
        ex.refresh_capabilities()
        res = ex.execute(make_intent("volume_down"))
        self.assertTrue(res.ok)
        sets = [c for c in backend.calls if c.kind == "set_property" and c.prop == "Volume"]
        self.assertEqual(len(sets), 1)
        self.assertAlmostEqual(float(sets[0].value), 1.45, places=6)

    def test_volume_down_clamps_only_at_min(self) -> None:
        backend = FakeMprisBackend()
        add_player(backend, "org.mpris.MediaPlayer2.a", volume=0.02)
        ex = MprisMediaExecutor(MprisExecutorConfig(enabled=True, simulate=False, volume_step=0.05, min_volume=0.0), backend=backend)
        ex.refresh_capabilities()
        res = ex.execute(make_intent("volume_down"))
        self.assertTrue(res.ok)
        sets = [c for c in backend.calls if c.kind == "set_property" and c.prop == "Volume"]
        self.assertAlmostEqual(float(sets[0].value), 0.0, places=6)

    def test_volume_never_raises_above_configured_max(self) -> None:
        backend = FakeMprisBackend()
        add_player(backend, "org.mpris.MediaPlayer2.a", volume=1.2)
        ex = MprisMediaExecutor(MprisExecutorConfig(enabled=True, simulate=False, volume_step=0.05, max_volume=1.0), backend=backend)
        ex.refresh_capabilities()
        res = ex.execute(make_intent("volume_up"))
        self.assertFalse(res.ok)
        self.assertFalse(any(c.kind == "set_property" for c in backend.calls))

    def test_volume_revalidates_before_dispatch_and_requires_writable_property(self) -> None:
        backend = FakeMprisBackend()
        add_player(backend, "org.mpris.MediaPlayer2.a", volume=0.3)
        ex = MprisMediaExecutor(MprisExecutorConfig(enabled=True, simulate=False), backend=backend)
        ex.refresh_capabilities()
        # Remove volume before execute to simulate missing/unreadable property.
        del backend.props[("org.mpris.MediaPlayer2.a", IFACE_PLAYER, "Volume")]
        res = ex.execute(make_intent("volume_up"))
        self.assertFalse(res.ok)
        self.assertIn("volume_property_missing", res.detail)
        self.assertFalse(any(c.kind == "set_property" for c in backend.calls))

    def test_volume_targets_application_volume_property_only(self) -> None:
        backend = FakeMprisBackend()
        add_player(backend, "org.mpris.MediaPlayer2.a", volume=0.3)
        ex = MprisMediaExecutor(MprisExecutorConfig(enabled=True, simulate=False), backend=backend)
        ex.refresh_capabilities()
        res = ex.execute(make_intent("volume_up"))
        self.assertTrue(res.ok)
        prop_calls = [c for c in backend.calls if c.kind in ("get_property", "set_property")]
        self.assertTrue(prop_calls)
        self.assertTrue(all(c.prop == "Volume" or c.prop in ("Identity", "DesktopEntry", "PlaybackStatus", "CanControl", "CanPlay", "CanPause", "CanGoNext", "CanGoPrevious") for c in prop_calls))
        self.assertTrue(any(c.kind == "set_property" and c.interface == IFACE_PLAYER and c.prop == "Volume" for c in prop_calls))
        # no system/master mixer calls exist in backend surface; only MPRIS Player.Volume
        self.assertFalse(any("Master" in str(c.prop) or "System" in str(c.prop) for c in prop_calls))

    def test_next_previous_require_cango_flags(self) -> None:
        backend = FakeMprisBackend()
        add_player(backend, "org.mpris.MediaPlayer2.a", can_go_next=False, can_go_previous=False)
        ex = MprisMediaExecutor(MprisExecutorConfig(enabled=True, simulate=False), backend=backend)
        ex.refresh_capabilities()
        res_next = ex.execute(make_intent("next"))
        res_prev = ex.execute(make_intent("previous"))
        self.assertFalse(res_next.ok)
        self.assertFalse(res_prev.ok)
        self.assertIn("cango_next_false", res_next.detail)
        self.assertIn("cango_previous_false", res_prev.detail)
        self.assertFalse(any(c.kind == "call_player_method" for c in backend.calls))

    def test_mute_is_unsupported_and_never_calls_dbus(self) -> None:
        backend = FakeMprisBackend()
        add_player(backend, "org.mpris.MediaPlayer2.a")
        ex = MprisMediaExecutor(MprisExecutorConfig(enabled=True, simulate=False), backend=backend)
        ex.refresh_capabilities()
        report = ex.capability_report()
        self.assertIn("mute", report.unsupported_commands)
        res = ex.execute(make_intent("mute"))
        self.assertFalse(res.ok)
        self.assertIn("unsupported_command:mute:not_supported_by_mpris_standard", res.detail)
        self.assertFalse(any(c.kind == "call_player_method" for c in backend.calls))
        self.assertFalse(any(c.kind == "set_property" for c in backend.calls))

    def test_invalid_intent_or_non_media_action_rejected(self) -> None:
        backend = FakeMprisBackend()
        add_player(backend, "org.mpris.MediaPlayer2.a")
        ex = MprisMediaExecutor(MprisExecutorConfig(enabled=True, simulate=False), backend=backend)
        ex.refresh_capabilities()
        res = ex.execute("bad")  # type: ignore[arg-type]
        self.assertFalse(res.ok)
        self.assertEqual(res.detail, "invalid_intent")

        bad_intent = ActionIntent(
            profile="media",
            binding_id="b1",
            action=ActionSpec.key_combo(("a",)),
            trigger=make_trigger(),
        )
        res2 = ex.execute(bad_intent)
        self.assertFalse(res2.ok)
        self.assertEqual(res2.detail, "unsupported_action_type")
        self.assertFalse(any(c.kind == "call_player_method" for c in backend.calls))

    def test_ordinary_unsupported_returns_actionresult_false_no_pause(self) -> None:
        backend = FakeMprisBackend()
        add_player(backend, "org.mpris.MediaPlayer2.a", can_go_next=False)
        ex = MprisMediaExecutor(MprisExecutorConfig(enabled=True, simulate=False), backend=backend)
        ex.refresh_capabilities()
        clk = FakeClock()
        engine = make_media_engine(ex, clock=clk, command="next")
        self.assertTrue(engine.arm())
        self.assertTrue(engine.activate())
        decisions = engine.process_events([make_trigger("SwipeRight", timestamp_us=clk.us())])
        self.assertTrue(
            any(
                d.outcome == "rejected"
                and d.reason == "executor_refused"
                and "unsupported_command:next" in d.detail
                for d in decisions
            )
        )
        self.assertEqual(engine.state, ActionEngineState.ACTIVE)
        self.assertFalse(any(c.kind == "call_player_method" for c in backend.calls))

    def test_player_disappeared_returns_actionresult_false_no_pause(self) -> None:
        backend = FakeMprisBackend()
        add_player(backend, "org.mpris.MediaPlayer2.a")
        ex = MprisMediaExecutor(MprisExecutorConfig(enabled=True, simulate=False), backend=backend)
        ex.refresh_capabilities()
        backend.owners["org.mpris.MediaPlayer2.a"] = False
        clk = FakeClock()
        engine = make_media_engine(ex, clock=clk, command="play_pause")
        self.assertTrue(engine.arm())
        self.assertTrue(engine.activate())
        decisions = engine.process_events([make_trigger("SwipeRight", timestamp_us=clk.us())])
        self.assertTrue(
            any(
                d.outcome == "rejected"
                and d.reason == "executor_refused"
                and d.detail in ("player_disappeared", "no_player")
                for d in decisions
            )
        )
        self.assertEqual(engine.state, ActionEngineState.ACTIVE)
        self.assertFalse(any(c.kind == "call_player_method" for c in backend.calls))

    def test_fatal_dbus_disconnection_raises_and_engine_pauses(self) -> None:
        backend = FakeMprisBackend()
        add_player(backend, "org.mpris.MediaPlayer2.a")
        ex = MprisMediaExecutor(MprisExecutorConfig(enabled=True, simulate=False), backend=backend)
        ex.refresh_capabilities()
        backend.raise_on_call[("org.mpris.MediaPlayer2.a", "PlayPause")] = MprisDisconnectedError("dbus_disconnected")
        clk = FakeClock()
        engine = make_media_engine(ex, clock=clk, command="play_pause")
        self.assertTrue(engine.arm())
        self.assertTrue(engine.activate())
        decisions = engine.process_events([make_trigger("SwipeRight", timestamp_us=clk.us())])
        self.assertEqual(engine.state, ActionEngineState.PAUSED)
        self.assertTrue(
            any(
                d.outcome == "rejected"
                and d.reason == "executor_error"
                and d.detail == "MprisDisconnectedError"
                for d in decisions
            )
        )

    def test_fatal_permission_denied_raises_and_engine_pauses(self) -> None:
        backend = FakeMprisBackend()
        add_player(backend, "org.mpris.MediaPlayer2.a")
        ex = MprisMediaExecutor(MprisExecutorConfig(enabled=True, simulate=False), backend=backend)
        ex.refresh_capabilities()
        backend.raise_on_call[("org.mpris.MediaPlayer2.a", "PlayPause")] = MprisPermissionDeniedError("permission_denied")
        clk = FakeClock()
        engine = make_media_engine(ex, clock=clk, command="play_pause")
        self.assertTrue(engine.arm())
        self.assertTrue(engine.activate())
        decisions = engine.process_events([make_trigger("SwipeRight", timestamp_us=clk.us())])
        self.assertEqual(engine.state, ActionEngineState.PAUSED)
        self.assertTrue(
            any(
                d.outcome == "rejected"
                and d.reason == "executor_error"
                and d.detail == "MprisPermissionDeniedError"
                for d in decisions
            )
        )

    def test_fatal_invalidated_session_raises_and_engine_pauses(self) -> None:
        backend = FakeMprisBackend()
        add_player(backend, "org.mpris.MediaPlayer2.a")
        ex = MprisMediaExecutor(MprisExecutorConfig(enabled=True, simulate=False), backend=backend)
        ex.refresh_capabilities()
        backend.close()
        clk = FakeClock()
        engine = make_media_engine(ex, clock=clk, command="play_pause")
        self.assertTrue(engine.arm())
        self.assertTrue(engine.activate())
        decisions = engine.process_events([make_trigger("SwipeRight", timestamp_us=clk.us())])
        self.assertEqual(engine.state, ActionEngineState.PAUSED)
        self.assertTrue(
            any(
                d.outcome == "rejected"
                and d.reason == "executor_error"
                and d.detail == "MprisSessionInvalidatedError"
                for d in decisions
            )
        )

    def test_simulated_mode_does_not_mutate_player(self) -> None:
        backend = FakeMprisBackend()
        add_player(backend, "org.mpris.MediaPlayer2.a", volume=0.3)
        ex = MprisMediaExecutor(MprisExecutorConfig(enabled=True, simulate=True), backend=backend)
        ex.refresh_capabilities()
        res = ex.execute(make_intent("volume_up"))
        self.assertTrue(res.ok)
        self.assertTrue(res.simulated)
        self.assertFalse(any(c.kind == "call_player_method" for c in backend.calls))
        self.assertFalse(any(c.kind == "set_property" for c in backend.calls))

    def test_capability_report_reflects_selection_and_unsupported_mute(self) -> None:
        backend = FakeMprisBackend()
        add_player(backend, "org.mpris.MediaPlayer2.a", can_go_next=False)
        ex = MprisMediaExecutor(MprisExecutorConfig(enabled=True, simulate=True), backend=backend)
        report = ex.refresh_capabilities()
        self.assertIn("mute", report.unsupported_commands)
        self.assertIn("next", report.unsupported_commands)
        self.assertIn("play_pause", report.supported_commands)
        self.assertEqual(report.selection_state, "selected")

    def test_close_idempotent_and_invalidates_session(self) -> None:
        backend = FakeMprisBackend()
        add_player(backend, "org.mpris.MediaPlayer2.a")
        ex = MprisMediaExecutor(MprisExecutorConfig(enabled=True, simulate=False), backend=backend)
        ex.refresh_capabilities()
        ex.close()
        ex.close()
        self.assertTrue(backend.closed)
        with self.assertRaises(MprisSessionInvalidatedError):
            ex.refresh_capabilities()

    def test_config_validation_defaults_and_valid_edges(self) -> None:
        cfg = MprisExecutorConfig()
        self.assertFalse(cfg.enabled)
        self.assertTrue(cfg.simulate)
        self.assertFalse(cfg.real_execution)
        self.assertEqual(cfg.volume_step, 0.05)
        self.assertEqual(cfg.min_volume, 0.0)
        self.assertEqual(cfg.max_volume, 1.0)
        self.assertEqual(cfg.call_timeout_ms, 1500)
        valid = MprisExecutorConfig(
            enabled=True,
            simulate=False,
            volume_step=1.0,
            min_volume=0.0,
            max_volume=1.0,
            call_timeout_ms=1,
        )
        self.assertTrue(valid.real_execution)
        self.assertEqual(MprisExecutorConfig(call_timeout_ms=30000).call_timeout_ms, 30000)

    def test_config_validation_rejects_invalid_fields(self) -> None:
        bad_kwargs = (
            {"enabled": 1},
            {"enabled": "true"},
            {"simulate": 0},
            {"simulate": None},
            {"preferred_bus_name": "not.mpris"},
            {"preferred_bus_name": "org.mpris.MediaPlayer2."},
            {"preferred_bus_name": 123},
            {"preferred_bus_name": "a" * 257},
            {"preferred_bus_name": "org.mpris.MediaPlayer2.a\x00"},
            {"preferred_identity": None},
            {"preferred_identity": "a" * 257},
            {"preferred_identity": "a\x00"},
            {"volume_step": 0.0},
            {"volume_step": -0.05},
            {"volume_step": 1.01},
            {"volume_step": float("nan")},
            {"volume_step": float("inf")},
            {"volume_step": float("-inf")},
            {"volume_step": "0.05"},
            {"volume_step": True},
            {"min_volume": -0.1},
            {"min_volume": float("nan")},
            {"min_volume": float("inf")},
            {"max_volume": 1.01},
            {"max_volume": float("nan")},
            {"max_volume": float("-inf")},
            {"min_volume": 0.8, "max_volume": 0.2},
            {"call_timeout_ms": 0},
            {"call_timeout_ms": 30001},
            {"call_timeout_ms": 1.5},
            {"call_timeout_ms": True},
            {"call_timeout_ms": "100"},
        )
        for kwargs in bad_kwargs:
            with self.subTest(kwargs=kwargs):
                with self.assertRaises(ValueError):
                    MprisExecutorConfig(**kwargs)

    def test_unexpected_internal_exception_falls_back_to_actionresult(self) -> None:
        backend = FakeMprisBackend()
        add_player(backend, "org.mpris.MediaPlayer2.a")
        ex = MprisMediaExecutor(MprisExecutorConfig(enabled=True, simulate=False), backend=backend)
        ex.refresh_capabilities()
        backend.raise_on_call[("org.mpris.MediaPlayer2.a", "PlayPause")] = ValueError("unexpected internal failure")
        clk = FakeClock()
        engine = make_media_engine(ex, clock=clk, command="play_pause")
        self.assertTrue(engine.arm())
        self.assertTrue(engine.activate())
        decisions = engine.process_events([make_trigger("SwipeRight", timestamp_us=clk.us())])
        self.assertTrue(
            any(
                d.outcome == "rejected"
                and d.reason == "executor_refused"
                and d.detail == "executor_internal_error:ValueError"
                for d in decisions
            )
        )
        self.assertEqual(engine.state, ActionEngineState.ACTIVE)

    def test_backend_service_unknown_maps_to_nonfatal_error(self) -> None:
        bus = "org.mpris.MediaPlayer2.a"
        with mocked_gio() as (conn, _gio, _glib):
            backend = MprisBackend(MprisExecutorConfig(enabled=True, simulate=False))
            backend.connect()
            conn.call_sync.return_value.unpack.return_value = ["Playing"]
            for name in (
                "org.freedesktop.DBus.Error.ServiceUnknown",
                "org.freedesktop.DBus.Error.NameHasNoOwner",
            ):
                with self.subTest(name=name):
                    conn.call_sync.side_effect = remote_dbus_error(name)
                    with self.assertRaises(MprisBackendError) as ctx:
                        backend.get_property(bus, IFACE_PLAYER, "PlaybackStatus")
                    self.assertNotIsInstance(ctx.exception, MprisFatalBackendError)
                    self.assertIn("service_unknown:get_property:", str(ctx.exception))
                    self.assertIn(name, str(ctx.exception))
                    conn.call_sync.side_effect = None
                    self.assertFalse(backend.name_has_owner(bus))
                    conn.call_sync.side_effect = remote_dbus_error(name)

    def test_backend_permission_denied_maps_to_fatal_error(self) -> None:
        bus = "org.mpris.MediaPlayer2.a"
        with mocked_gio() as (conn, _gio, _glib):
            backend = MprisBackend(MprisExecutorConfig(enabled=True, simulate=False))
            backend.connect()
            conn.call_sync.side_effect = remote_dbus_error("org.freedesktop.DBus.Error.AccessDenied")
            with self.assertRaises(MprisPermissionDeniedError) as ctx:
                backend.call_player_method(bus, "PlayPause")
            self.assertIn("permission_denied:call_player_method:", str(ctx.exception))
            self.assertIn("org.freedesktop.DBus.Error.AccessDenied", str(ctx.exception))

    def test_backend_disconnect_maps_to_fatal_error(self) -> None:
        with mocked_gio() as (conn, _gio, _glib):
            backend = MprisBackend(MprisExecutorConfig(enabled=True, simulate=False))
            backend.connect()
            conn.call_sync.side_effect = remote_dbus_error("org.freedesktop.DBus.Error.Disconnected")
            with self.assertRaises(MprisDisconnectedError) as ctx:
                backend.list_names()
            self.assertIn("dbus_disconnected:list_names", str(ctx.exception))
            self.assertIn("org.freedesktop.DBus.Error.Disconnected", str(ctx.exception))
            conn.call_sync.side_effect = None
            conn.is_closed.return_value = True
            with self.assertRaises(MprisDisconnectedError):
                backend.list_names()

    def test_backend_invalidated_session_maps_to_fatal_error(self) -> None:
        bus = "org.mpris.MediaPlayer2.a"
        with mocked_gio() as (conn, _gio, _glib):
            backend = MprisBackend(MprisExecutorConfig(enabled=True, simulate=False))
            backend.connect()

            def fail_after_close(*_args, **_kwargs):
                backend.close()
                raise RuntimeError("unexpected internal failure")

            conn.call_sync.side_effect = fail_after_close
            with self.assertRaises(MprisSessionInvalidatedError) as ctx:
                backend.get_property(bus, IFACE_ROOT, "Identity")
            self.assertIn("session_invalidated:get_property:", str(ctx.exception))

    def test_backend_unknown_error_and_closed_lifecycle(self) -> None:
        bus = "org.mpris.MediaPlayer2.a"
        with mocked_gio() as (conn, _gio, _glib):
            backend = MprisBackend(MprisExecutorConfig(enabled=True, simulate=False))
            backend.connect()
            conn.call_sync.side_effect = RuntimeError("unexpected dbus reply")
            with self.assertRaises(MprisBackendError) as ctx:
                backend.call_player_method(bus, "Next")
            self.assertNotIsInstance(ctx.exception, MprisFatalBackendError)
            self.assertEqual(str(ctx.exception), "dbus_error:RuntimeError")
            backend.close()
            self.assertFalse(backend.is_connected())
            with self.assertRaises(MprisSessionInvalidatedError):
                backend.list_names()
            with self.assertRaises(MprisSessionInvalidatedError):
                backend.connect()

    def test_backend_connect_unavailable_gi_and_null_bus(self) -> None:
        with patch.dict(sys.modules, {"gi": None}):
            backend = MprisBackend(MprisExecutorConfig(enabled=True, simulate=False))
            with self.assertRaises(MprisDisconnectedError) as ctx:
                backend.connect()
            self.assertIn("gio_unavailable:", str(ctx.exception))
        with mocked_gio() as (conn, gio, _glib):
            gio.bus_get_sync.return_value = None
            backend = MprisBackend(MprisExecutorConfig(enabled=True, simulate=False))
            with self.assertRaises(MprisDisconnectedError):
                backend.connect()
            gio.bus_get_sync.return_value = conn
            backend.connect()
            self.assertTrue(backend.is_connected())

    def test_backend_explicit_interface_routing_with_mocked_gio(self) -> None:
        bus = "org.mpris.MediaPlayer2.a"
        with mocked_gio() as (conn, gio, _glib):
            backend = MprisBackend(MprisExecutorConfig(enabled=True, simulate=False))
            backend.connect()
            gio.bus_get_sync.assert_called_once_with(gio.BusType.SESSION, None)

            conn.call_sync.return_value.unpack.return_value = ["Playing"]
            backend.get_property(bus, IFACE_ROOT, "Identity")
            args = conn.call_sync.call_args.args
            self.assertEqual(args[0:4], (bus, MPRIS_OBJ, IFACE_PROPS, "Get"))
            self.assertEqual(args[4][1], (IFACE_ROOT, "Identity"))

            conn.call_sync.reset_mock()
            conn.call_sync.return_value.unpack.return_value = [True]
            self.assertTrue(backend.name_has_owner(bus))
            args = conn.call_sync.call_args.args
            self.assertEqual(
                args[0:4], (IFACE_DBUS, "/org/freedesktop/DBus", IFACE_DBUS, "NameHasOwner")
            )
            self.assertEqual(args[4][1], (bus,))

            conn.call_sync.reset_mock()
            conn.call_sync.return_value.unpack.return_value = [[bus]]
            self.assertEqual(backend.list_names(), [bus])
            self.assertEqual(
                conn.call_sync.call_args.args[0:4],
                (IFACE_DBUS, "/org/freedesktop/DBus", IFACE_DBUS, "ListNames"),
            )

            conn.call_sync.reset_mock()
            backend.set_property(bus, IFACE_PLAYER, "Volume", 0.55, "d")
            args = conn.call_sync.call_args.args
            self.assertEqual(args[0:4], (bus, MPRIS_OBJ, IFACE_PROPS, "Set"))
            self.assertEqual(args[4][1], (IFACE_PLAYER, "Volume", ("d", 0.55)))

            conn.call_sync.reset_mock()
            backend.call_player_method(bus, "PlayPause")
            self.assertEqual(
                conn.call_sync.call_args.args[0:4], (bus, MPRIS_OBJ, IFACE_PLAYER, "PlayPause")
            )

    def test_backend_remote_disappearance_is_ordinary_refusal(self) -> None:
        bus = "org.mpris.MediaPlayer2.a"
        for name in (
            "org.freedesktop.DBus.Error.ServiceUnknown",
            "org.freedesktop.DBus.Error.NameHasNoOwner",
        ):
            with self.subTest(name=name), mocked_gio() as (conn, _gio, _glib):
                backend = MprisBackend(MprisExecutorConfig(enabled=True, simulate=False))
                backend.connect()
                conn.call_sync.side_effect = remote_dbus_error(name)
                with self.assertRaises(MprisBackendError) as ctx:
                    backend.list_names()
                self.assertNotIsInstance(ctx.exception, MprisFatalBackendError)
                self.assertIn(f"service_unknown:list_names:{name}", str(ctx.exception))
                self.assertFalse(backend.name_has_owner(bus))

    def test_backend_remote_disconnection_errors_are_fatal(self) -> None:
        names = (
            "org.freedesktop.DBus.Error.Disconnected",
            "org.freedesktop.DBus.Error.NoReply",
            "org.freedesktop.DBus.Error.NoServer",
            "org.freedesktop.DBus.Error.Timeout",
            "org.freedesktop.DBus.Error.TimedOut",
        )
        for name in names:
            with self.subTest(name=name), mocked_gio() as (conn, _gio, _glib):
                backend = MprisBackend(MprisExecutorConfig(enabled=True, simulate=False))
                backend.connect()
                conn.call_sync.side_effect = remote_dbus_error(name)
                with self.assertRaises(MprisDisconnectedError) as ctx:
                    backend.list_names()
                self.assertIn(f"dbus_disconnected:list_names:{name}", str(ctx.exception))
        with mocked_gio() as (conn, gio, _glib):
            gio.bus_get_sync.side_effect = remote_dbus_error("org.freedesktop.DBus.Error.NoServer")
            backend = MprisBackend(MprisExecutorConfig(enabled=True, simulate=False))
            with self.assertRaises(MprisDisconnectedError) as ctx:
                backend.connect()
            self.assertIn("org.freedesktop.DBus.Error.NoServer", str(ctx.exception))
            gio.bus_get_sync.side_effect = None
            conn.call_sync.side_effect = remote_dbus_error("org.freedesktop.DBus.Error.AccessDenied")
            backend = MprisBackend(MprisExecutorConfig(enabled=True, simulate=False))
            backend.connect()
            with self.assertRaises(MprisPermissionDeniedError):
                backend.name_has_owner("org.mpris.MediaPlayer2.a")

    def test_backend_local_gio_disconnect_errors_use_glib_matches(self) -> None:
        bus = "org.mpris.MediaPlayer2.a"
        cases = [(_IO_QUARK, _IO_CODES[name]) for name in ("CLOSED", "BROKEN_PIPE", "NOT_CONNECTED")]
        cases += [
            (_DBUS_QUARK, _DBUS_CODES[name])
            for name in ("DISCONNECTED", "NO_REPLY", "NO_SERVER", "TIMEOUT", "TIMED_OUT")
        ]
        for quark, code in cases:
            with self.subTest(quark=quark, code=code), mocked_gio() as (conn, _gio, _glib):
                err = local_gio_error(quark, code)
                backend = MprisBackend(MprisExecutorConfig(enabled=True, simulate=False))
                backend.connect()
                conn.call_sync.side_effect = err
                with self.assertRaises(MprisDisconnectedError) as ctx:
                    backend.call_player_method(bus, "PlayPause")
                self.assertIn("dbus_disconnected:call_player_method:PlayPause", str(ctx.exception))
                self.assertTrue(err.match_calls)
                self.assertIn((quark, code), err.match_calls)

    def test_backend_local_permission_denied_uses_glib_matches(self) -> None:
        bus = "org.mpris.MediaPlayer2.a"
        cases = (
            (_IO_QUARK, _IO_CODES["PERMISSION_DENIED"]),
            (_DBUS_QUARK, _DBUS_CODES["ACCESS_DENIED"]),
        )
        for quark, code in cases:
            with self.subTest(quark=quark, code=code), mocked_gio() as (conn, _gio, _glib):
                err = local_gio_error(quark, code)
                backend = MprisBackend(MprisExecutorConfig(enabled=True, simulate=False))
                backend.connect()
                conn.call_sync.side_effect = err
                with self.assertRaises(MprisPermissionDeniedError) as ctx:
                    backend.call_player_method(bus, "PlayPause")
                self.assertIn("permission_denied:call_player_method:PlayPause", str(ctx.exception))
                self.assertIn((quark, code), err.match_calls)

    def test_backend_local_disappearance_uses_glib_matches(self) -> None:
        bus = "org.mpris.MediaPlayer2.a"
        for name in ("SERVICE_UNKNOWN", "NAME_HAS_NO_OWNER"):
            code = _DBUS_CODES[name]
            with self.subTest(name=name), mocked_gio() as (conn, _gio, _glib):
                err = local_gio_error(_DBUS_QUARK, code)
                backend = MprisBackend(MprisExecutorConfig(enabled=True, simulate=False))
                backend.connect()
                conn.call_sync.side_effect = err
                with self.assertRaises(MprisBackendError) as ctx:
                    backend.get_property(bus, IFACE_PLAYER, "PlaybackStatus")
                self.assertNotIsInstance(ctx.exception, MprisFatalBackendError)
                self.assertIn("service_unknown:get_property:", str(ctx.exception))
                self.assertIn((_DBUS_QUARK, code), err.match_calls)
                self.assertFalse(backend.name_has_owner(bus))

    def test_backend_unclassified_errors_are_not_fatal(self) -> None:
        bus = "org.mpris.MediaPlayer2.a"
        cases = (
            RuntimeError("org.freedesktop.DBus.Error.Disconnected: permission denied: The connection is closed"),
            local_gio_error(_IO_QUARK, _IO_CODES["FAILED"]),
            local_gio_error(9999, _IO_CODES["BROKEN_PIPE"]),
            remote_dbus_error("org.freedesktop.DBus.Error.UnknownMethod"),
        )
        for err in cases:
            with self.subTest(err=type(err).__name__), mocked_gio() as (conn, _gio, _glib):
                backend = MprisBackend(MprisExecutorConfig(enabled=True, simulate=False))
                backend.connect()
                conn.call_sync.side_effect = err
                with self.assertRaises(MprisBackendError) as ctx:
                    backend.call_player_method(bus, "Next")
                self.assertNotIsInstance(ctx.exception, MprisFatalBackendError)
                self.assertEqual(str(ctx.exception), f"dbus_error:{type(err).__name__}")

    def test_backend_recognizes_module_level_dbus_error_functions(self) -> None:
        bus = "org.mpris.MediaPlayer2.a"
        with mocked_gio() as (conn, gio, _glib):
            gio.DBusError.is_remote_error = None
            gio.DBusError.get_remote_error = None
            backend = MprisBackend(MprisExecutorConfig(enabled=True, simulate=False))
            backend.connect()
            conn.call_sync.side_effect = remote_dbus_error("org.freedesktop.DBus.Error.AccessDenied")
            with self.assertRaises(MprisPermissionDeniedError) as ctx:
                backend.call_player_method(bus, "PlayPause")
            self.assertIn("org.freedesktop.DBus.Error.AccessDenied", str(ctx.exception))

    def test_structured_errors_preserve_engine_pause_behaviour(self) -> None:
        bus = "org.mpris.MediaPlayer2.a"
        with mocked_gio() as (conn, _gio, _glib):
            for name, expected_detail in (
                ("org.freedesktop.DBus.Error.Disconnected", "MprisDisconnectedError"),
                ("org.freedesktop.DBus.Error.AccessDenied", "MprisPermissionDeniedError"),
            ):
                with self.subTest(name=name):
                    backend = MprisBackend(MprisExecutorConfig(enabled=True, simulate=False))
                    ex = MprisMediaExecutor(
                        MprisExecutorConfig(enabled=True, simulate=False), backend=backend
                    )
                    wire_mocked_player(conn, bus, dispatch_error=remote_dbus_error(name))
                    ex.refresh_capabilities()
                    self.assertIn("media.command", ex.capabilities())
                    clk = FakeClock()
                    engine = make_media_engine(ex, clock=clk, command="play_pause")
                    self.assertTrue(engine.arm())
                    self.assertTrue(engine.activate())
                    decisions = engine.process_events(
                        [make_trigger("SwipeRight", timestamp_us=clk.us())]
                    )
                    self.assertTrue(
                        any(
                            d.outcome == "rejected"
                            and d.reason == "executor_error"
                            and d.detail == expected_detail
                            for d in decisions
                        )
                    )
                    self.assertEqual(engine.state, ActionEngineState.PAUSED)
                    self.assertTrue(ex.backend_invalidated)
                    self.assertEqual(ex.capabilities(), frozenset())

            with self.subTest(name="org.freedesktop.DBus.Error.ServiceUnknown"):
                backend = MprisBackend(MprisExecutorConfig(enabled=True, simulate=False))
                ex = MprisMediaExecutor(
                    MprisExecutorConfig(enabled=True, simulate=False), backend=backend
                )
                wire_mocked_player(
                    conn, bus, dispatch_error=remote_dbus_error("org.freedesktop.DBus.Error.ServiceUnknown")
                )
                ex.refresh_capabilities()
                self.assertIn("media.command", ex.capabilities())
                clk = FakeClock()
                engine = make_media_engine(ex, clock=clk, command="play_pause")
                self.assertTrue(engine.arm())
                self.assertTrue(engine.activate())
                decisions = engine.process_events([make_trigger("SwipeRight", timestamp_us=clk.us())])
                self.assertTrue(
                    any(
                        d.outcome == "rejected"
                        and d.reason == "executor_refused"
                        and d.detail == "player_disappeared"
                        for d in decisions
                    )
                )
                self.assertEqual(engine.state, ActionEngineState.ACTIVE)

    def test_refresh_capabilities_propagates_fatal_dbus_errors(self) -> None:
        bus = "org.mpris.MediaPlayer2.a"
        backend = FakeMprisBackend()
        add_player(backend, bus)
        ex = MprisMediaExecutor(MprisExecutorConfig(enabled=True, simulate=True), backend=backend)

        backend.raise_on_connect = MprisDisconnectedError("dbus_disconnected")
        with self.assertRaises(MprisDisconnectedError):
            ex.refresh_capabilities()
        self.assertEqual(ex.capabilities(), frozenset())
        self.assertEqual(ex.capability_report().selection_state, "not_connected")
        self.assertFalse(ex.capability_report().connected)

        backend.raise_on_connect = None
        backend.raise_on_list_names = MprisPermissionDeniedError("permission_denied")
        with self.assertRaises(MprisPermissionDeniedError):
            ex.refresh_capabilities()
        self.assertEqual(ex.capabilities(), frozenset())
        self.assertEqual(ex.capability_report().reason, "dbus_disconnected")

        backend.raise_on_list_names = None
        backend.raise_on_name_has_owner = MprisSessionInvalidatedError("session_invalidated")
        with self.assertRaises(MprisSessionInvalidatedError):
            ex.refresh_capabilities()
        self.assertEqual(ex.capabilities(), frozenset())

        ex.close()
        with self.assertRaises(MprisSessionInvalidatedError):
            ex.refresh_capabilities()

    def test_positive_dispatch_play_pause_next_previous(self) -> None:
        bus = "org.mpris.MediaPlayer2.a"
        backend = FakeMprisBackend()
        add_player(
            backend,
            bus,
            playback_status="Playing",
            can_pause=True,
            can_play=True,
            can_go_next=True,
            can_go_previous=True,
        )
        ex = MprisMediaExecutor(MprisExecutorConfig(enabled=True, simulate=False), backend=backend)
        ex.refresh_capabilities()
        for command, method in (("play_pause", "PlayPause"), ("next", "Next"), ("previous", "Previous")):
            with self.subTest(command=command):
                backend.calls.clear()
                res = ex.execute(make_intent(command))
                self.assertTrue(res.ok)
                self.assertFalse(res.simulated)
                self.assertEqual(res.detail, f"mpris:{bus}:{command}")
                calls = [c for c in backend.calls if c.kind == "call_player_method"]
                self.assertEqual([(c.name, c.prop) for c in calls], [(bus, method)])

    def test_positive_dispatch_play_pause_paused_and_stopped(self) -> None:
        bus = "org.mpris.MediaPlayer2.a"
        for status in ("Paused", "Stopped"):
            with self.subTest(status=status):
                backend = FakeMprisBackend()
                add_player(backend, bus, playback_status=status, can_play=True, can_pause=False)
                ex = MprisMediaExecutor(MprisExecutorConfig(enabled=True, simulate=False), backend=backend)
                ex.refresh_capabilities()
                backend.calls.clear()
                res = ex.execute(make_intent("play_pause"))
                self.assertTrue(res.ok)
                self.assertFalse(res.simulated)
                calls = [c for c in backend.calls if c.kind == "call_player_method"]
                self.assertEqual([(c.name, c.prop) for c in calls], [(bus, "PlayPause")])


if __name__ == "__main__":
    unittest.main()

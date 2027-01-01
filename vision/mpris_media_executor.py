from __future__ import annotations

"""MPRIS media executor for Aervyn (Phase 2D).

Scope: Linux session D-Bus MPRIS media control only (Ubuntu GNOME Wayland target).
This module uses the existing Gio/GLib D-Bus stack pattern but does not depend on
xdg-desktop-portal.

Volume semantics: MPRIS Player.Volume controls the selected player's application
volume, not GNOME system/master volume.

Safety:
- Real execution is explicit opt-in only (config.enabled=True and simulate=False).
- capabilities() returns a cached snapshot only (no D-Bus calls). Refresh explicitly.
- execute() always revalidates ownership/capabilities immediately before dispatch.
- Ordinary unsupported/refusal conditions return ActionResult(ok=False).
- Fatal D-Bus disconnection/permission denial/invalidated session raise
  MprisFatalBackendError subclasses so the existing GestureActionEngine pauses.
- Future camera integration must not block the gesture-processing loop with
  synchronous D-Bus calls; refresh/dispatch must run off the hot gesture path.
"""

from dataclasses import dataclass
import math
from typing import Any

from gesture_action_engine import ActionExecutor, ActionIntent, ActionResult

MPRIS_BUS_PREFIX = "org.mpris.MediaPlayer2."
MPRIS_OBJ = "/org/mpris/MediaPlayer2"
IFACE_ROOT = "org.mpris.MediaPlayer2"
IFACE_PLAYER = "org.mpris.MediaPlayer2.Player"
IFACE_PROPS = "org.freedesktop.DBus.Properties"
IFACE_DBUS = "org.freedesktop.DBus"

SUPPORTED_MPRIS_COMMANDS = frozenset(
    {"play_pause", "next", "previous", "volume_up", "volume_down"}
)
UNSUPPORTED_MPRIS_COMMANDS = frozenset({"mute"})  # schema-allowed, no standard MPRIS mute
ALL_MEDIA_COMMANDS = SUPPORTED_MPRIS_COMMANDS | UNSUPPORTED_MPRIS_COMMANDS

_KNOWN_PLAYBACK_STATUSES = frozenset({"Playing", "Paused", "Stopped"})

_VOLUME_EPSILON = 1e-9

_REMOTE_PLAYER_DISAPPEARED = frozenset(
    {
        "org.freedesktop.DBus.Error.ServiceUnknown",
        "org.freedesktop.DBus.Error.NameHasNoOwner",
    }
)
_REMOTE_PERMISSION_DENIED = frozenset({"org.freedesktop.DBus.Error.AccessDenied"})
_REMOTE_DISCONNECTED = frozenset(
    {
        "org.freedesktop.DBus.Error.Disconnected",
        "org.freedesktop.DBus.Error.NoReply",
        "org.freedesktop.DBus.Error.NoServer",
        "org.freedesktop.DBus.Error.Timeout",
        "org.freedesktop.DBus.Error.TimedOut",
    }
)

_LOCAL_DISAPPEARED_CODES = (
    ("dbus_error_quark", "DBusError", ("SERVICE_UNKNOWN", "NAME_HAS_NO_OWNER")),
)
_LOCAL_PERMISSION_CODES = (
    ("io_error_quark", "IOErrorEnum", ("PERMISSION_DENIED",)),
    ("dbus_error_quark", "DBusError", ("ACCESS_DENIED",)),
)
_LOCAL_DISCONNECTED_CODES = (
    ("io_error_quark", "IOErrorEnum", ("CLOSED", "BROKEN_PIPE", "NOT_CONNECTED")),
    (
        "dbus_error_quark",
        "DBusError",
        ("DISCONNECTED", "NO_REPLY", "NO_SERVER", "TIMEOUT", "TIMED_OUT"),
    ),
)


class MprisBackendError(RuntimeError):
    """Base MPRIS backend error."""


class MprisFatalBackendError(MprisBackendError):
    """Fatal backend error; execute() propagates so GestureActionEngine pauses."""


class MprisDisconnectedError(MprisFatalBackendError):
    """D-Bus/session bus disconnected or unusable."""


class MprisPermissionDeniedError(MprisFatalBackendError):
    """D-Bus permission/policy denied."""


class MprisSessionInvalidatedError(MprisFatalBackendError):
    """Executor/backend session closed or invalidated."""


def _is_bool(value: Any) -> bool:
    return type(value) is bool


def _is_finite_number(value: Any) -> bool:
    return type(value) in (int, float) and math.isfinite(float(value))


def _safe_str(value: Any, max_len: int = 256) -> str:
    if type(value) is not str:
        return ""
    cleaned = "".join(ch for ch in value if 32 <= ord(ch) < 127)
    return cleaned[:max_len]


def _safe_bool(value: Any) -> bool:
    if type(value) is bool:
        return value
    return False


def _callable_attr(obj: Any, name: str) -> Any:
    fn = getattr(obj, name, None)
    return fn if callable(fn) else None


def _dbus_error_fn(gio: Any, name: str) -> Any:
    dbus_error = getattr(gio, "DBusError", None)
    return _callable_attr(dbus_error, name) or _callable_attr(gio, f"dbus_error_{name}")


def _local_error_matches(exc: Exception, gio: Any, specs: tuple[tuple[str, str, tuple[str, ...]], ...]) -> bool:
    matches = _callable_attr(exc, "matches")
    if matches is None:
        return False
    for quark_name, enum_name, code_names in specs:
        quark_fn = _callable_attr(gio, quark_name)
        enum_cls = getattr(gio, enum_name, None)
        if quark_fn is None or enum_cls is None:
            continue
        try:
            quark = quark_fn()
        except Exception:
            continue
        for code_name in code_names:
            code = getattr(enum_cls, code_name, None)
            if code is None:
                continue
            try:
                if matches(quark, int(code)):
                    return True
            except Exception:
                continue
    return False


def _is_mpris_name(name: Any) -> bool:
    return type(name) is str and name.startswith(MPRIS_BUS_PREFIX) and len(name) > len(
        MPRIS_BUS_PREFIX
    )


def _clamp_volume(value: float, min_volume: float, max_volume: float) -> float:
    return max(min_volume, min(max_volume, value))


@dataclass(frozen=True)
class MprisExecutorConfig:
    enabled: bool = False      # explicit opt-in gate
    simulate: bool = True      # real call only when enabled==True and simulate==False
    preferred_bus_name: str = ""
    preferred_identity: str = ""
    volume_step: float = 0.05  # 0 < step <= 1.0
    min_volume: float = 0.0
    max_volume: float = 1.0    # configured max; never raise above this
    call_timeout_ms: int = 1500

    def __post_init__(self) -> None:
        for name in ("enabled", "simulate"):
            if type(getattr(self, name)) is not bool:
                raise ValueError(f"MprisExecutorConfig.{name} must be bool")
        for name in ("preferred_bus_name", "preferred_identity"):
            val = getattr(self, name)
            if type(val) is not str or len(val) > 256 or "\x00" in val:
                raise ValueError(f"MprisExecutorConfig.{name} invalid")
        if self.preferred_bus_name and not _is_mpris_name(self.preferred_bus_name):
            raise ValueError("preferred_bus_name must be an org.mpris.MediaPlayer2.* bus name")
        for name in ("volume_step", "min_volume", "max_volume"):
            val = getattr(self, name)
            if not _is_finite_number(val):
                raise ValueError(f"MprisExecutorConfig.{name} must be finite number")
        if not (0.0 < float(self.volume_step) <= 1.0):
            raise ValueError("volume_step must be within (0, 1]")
        if not (0.0 <= float(self.min_volume) <= float(self.max_volume) <= 1.0):
            raise ValueError("volume bounds must satisfy 0 <= min_volume <= max_volume <= 1")
        if type(self.call_timeout_ms) is not int or not (1 <= self.call_timeout_ms <= 30000):
            raise ValueError("call_timeout_ms out of range")

    @property
    def real_execution(self) -> bool:
        return self.enabled is True and self.simulate is False


@dataclass(frozen=True)
class MprisPlayerRef:
    bus_name: str
    identity: str
    desktop_entry: str
    playback_status: str
    can_control: bool
    can_play: bool
    can_pause: bool
    can_go_next: bool
    can_go_previous: bool
    has_volume_property: bool


@dataclass(frozen=True)
class MprisCapabilityReport:
    executor_enabled: bool
    connected: bool
    selected_player: MprisPlayerRef | None
    selection_state: str
    supported_commands: frozenset[str]
    unsupported_commands: frozenset[str]
    reason: str


def _empty_report(config: MprisExecutorConfig, *, connected: bool = False, reason: str = "disabled") -> MprisCapabilityReport:
    return MprisCapabilityReport(
        executor_enabled=config.enabled,
        connected=connected,
        selected_player=None,
        selection_state="disabled" if not config.enabled else ("not_connected" if not connected else "none"),
        supported_commands=frozenset(),
        unsupported_commands=frozenset(ALL_MEDIA_COMMANDS),
        reason=reason,
    )


class MprisBackend:
    """Thin Gio session-bus wrapper for MPRIS. All D-Bus calls are injectable/mocked in tests."""

    def __init__(self, config: MprisExecutorConfig) -> None:
        self._config = config
        self._connection: Any = None
        self._closed = False

    def connect(self) -> None:
        if self._closed:
            raise MprisSessionInvalidatedError("backend_session_invalidated")
        if self._connection is not None:
            return
        try:
            import gi

            gi.require_version("Gio", "2.0")
            gi.require_version("GLib", "2.0")
            from gi.repository import Gio  # type: ignore
        except Exception as exc:
            raise MprisDisconnectedError(f"gio_unavailable:{type(exc).__name__}") from exc
        try:
            bus = Gio.bus_get_sync(Gio.BusType.SESSION, None)
        except Exception as exc:
            self._raise_mapped(exc, "connect")
        if bus is None:
            raise MprisDisconnectedError("session_bus_unavailable")
        self._connection = bus

    def close(self) -> None:
        self._closed = True
        conn = self._connection
        self._connection = None
        if conn is not None:
            try:
                close_sync = getattr(conn, "close_sync", None)
                if callable(close_sync):
                    close_sync(None)
            except Exception:
                pass

    def is_connected(self) -> bool:
        conn = self._connection
        if self._closed or conn is None:
            return False
        try:
            closed = getattr(conn, "is_closed", None)
            if callable(closed) and closed():
                return False
        except Exception:
            return False
        return True

    def _require_connection(self) -> Any:
        if self._closed:
            raise MprisSessionInvalidatedError("backend_session_invalidated")
        if self._connection is None:
            raise MprisDisconnectedError("dbus_not_connected")
        if not self.is_connected():
            self._connection = None
            raise MprisDisconnectedError("dbus_disconnected")
        return self._connection

    def _raise_mapped(self, exc: Exception, context: str) -> None:
        if isinstance(exc, MprisFatalBackendError):
            raise exc
        try:
            from gi.repository import Gio  # type: ignore
        except Exception:
            Gio = None
        remote_name = ""
        if Gio is not None:
            is_remote = _dbus_error_fn(Gio, "is_remote_error")
            get_remote = _dbus_error_fn(Gio, "get_remote_error")
            if is_remote is not None and get_remote is not None:
                try:
                    if is_remote(exc):
                        candidate = get_remote(exc)
                        if type(candidate) is str:
                            remote_name = candidate
                except Exception:
                    remote_name = ""
        if remote_name:
            detail = _safe_str(remote_name, 128) or "unknown"
            if remote_name in _REMOTE_PLAYER_DISAPPEARED:
                raise MprisBackendError(f"service_unknown:{context}:{detail}") from exc
            if remote_name in _REMOTE_PERMISSION_DENIED:
                raise MprisPermissionDeniedError(f"permission_denied:{context}:{detail}") from exc
            if remote_name in _REMOTE_DISCONNECTED:
                raise MprisDisconnectedError(f"dbus_disconnected:{context}:{detail}") from exc
        if Gio is not None:
            if _local_error_matches(exc, Gio, _LOCAL_DISAPPEARED_CODES):
                raise MprisBackendError(f"service_unknown:{context}") from exc
            if _local_error_matches(exc, Gio, _LOCAL_PERMISSION_CODES):
                raise MprisPermissionDeniedError(f"permission_denied:{context}") from exc
            if _local_error_matches(exc, Gio, _LOCAL_DISCONNECTED_CODES):
                raise MprisDisconnectedError(f"dbus_disconnected:{context}") from exc
        if self._closed or self._connection is None:
            raise MprisSessionInvalidatedError(f"session_invalidated:{context}") from exc
        raise MprisBackendError(f"dbus_error:{_safe_str(type(exc).__name__, 64) or 'Exception'}") from exc

    def list_names(self) -> list[str]:
        conn = self._require_connection()
        try:
            result = conn.call_sync(
                IFACE_DBUS,
                "/org/freedesktop/DBus",
                IFACE_DBUS,
                "ListNames",
                None,
                None,
                0,
                self._config.call_timeout_ms,
                None,
            )
            names = result.unpack()[0]
        except Exception as exc:
            self._raise_mapped(exc, "list_names")
            raise AssertionError("unreachable")
        if not isinstance(names, (list, tuple)):
            raise MprisBackendError("invalid_list_names")
        out: list[str] = []
        for name in names:
            if type(name) is str:
                out.append(name)
        return out

    def name_has_owner(self, bus_name: str) -> bool:
        conn = self._require_connection()
        if not _is_mpris_name(bus_name):
            return False
        try:
            from gi.repository import GLib  # type: ignore

            arg = GLib.Variant("(s)", (bus_name,))
            result = conn.call_sync(
                IFACE_DBUS,
                "/org/freedesktop/DBus",
                IFACE_DBUS,
                "NameHasOwner",
                arg,
                None,
                0,
                self._config.call_timeout_ms,
                None,
            )
            owned = result.unpack()[0]
        except Exception as exc:
            # Fatal bus/session issues must propagate; missing name is not fatal.
            try:
                self._raise_mapped(exc, "name_has_owner")
            except MprisBackendError as mapped:
                if isinstance(mapped, MprisFatalBackendError):
                    raise
                return False
            return False
        return bool(owned) if type(owned) is bool else False

    def get_property(self, bus_name: str, interface: str, prop: str) -> Any:
        conn = self._require_connection()
        if not _is_mpris_name(bus_name):
            raise MprisBackendError("invalid_bus_name")
        if type(interface) is not str or type(prop) is not str:
            raise MprisBackendError("invalid_property_request")
        try:
            from gi.repository import GLib  # type: ignore

            arg = GLib.Variant("(ss)", (interface, prop))
            result = conn.call_sync(
                bus_name,
                MPRIS_OBJ,
                IFACE_PROPS,
                "Get",
                arg,
                None,
                0,
                self._config.call_timeout_ms,
                None,
            )
            value = result.unpack()[0]
        except Exception as exc:
            self._raise_mapped(exc, f"get_property:{interface}.{prop}")
            raise AssertionError("unreachable")
        # GLib.Variant may be unpacked or wrapped depending on binding; handle both.
        if hasattr(value, "unpack") and callable(getattr(value, "unpack")):
            try:
                return value.unpack()
            except Exception:
                return value
        return value

    def set_property(self, bus_name: str, interface: str, prop: str, value: Any, signature: str) -> None:
        conn = self._require_connection()
        if not _is_mpris_name(bus_name):
            raise MprisBackendError("invalid_bus_name")
        if type(interface) is not str or type(prop) is not str or type(signature) is not str:
            raise MprisBackendError("invalid_property_request")
        try:
            from gi.repository import GLib  # type: ignore

            inner = GLib.Variant(signature, value)
            arg = GLib.Variant("(ssv)", (interface, prop, inner))
            conn.call_sync(
                bus_name,
                MPRIS_OBJ,
                IFACE_PROPS,
                "Set",
                arg,
                None,
                0,
                self._config.call_timeout_ms,
                None,
            )
        except Exception as exc:
            self._raise_mapped(exc, f"set_property:{interface}.{prop}")
            raise AssertionError("unreachable")

    def call_player_method(self, bus_name: str, method: str) -> None:
        conn = self._require_connection()
        if not _is_mpris_name(bus_name):
            raise MprisBackendError("invalid_bus_name")
        if type(method) is not str or not method:
            raise MprisBackendError("invalid_method")
        try:
            conn.call_sync(
                bus_name,
                MPRIS_OBJ,
                IFACE_PLAYER,
                method,
                None,
                None,
                0,
                self._config.call_timeout_ms,
                None,
            )
        except Exception as exc:
            self._raise_mapped(exc, f"call_player_method:{method}")
            raise AssertionError("unreachable")


class MprisMediaExecutor(ActionExecutor):
    """MPRIS ActionExecutor with explicit opt-in, cached capability snapshot, and safe dispatch.

    - capabilities() returns cached snapshot only (NO D-Bus calls).
    - refresh_capabilities() performs explicit discovery and updates snapshot/report.
    - execute() always revalidates ownership/capabilities immediately before dispatch.
    - Ordinary unsupported/refusals return ActionResult(ok=False).
    - Fatal disconnect/permission/invalidated session errors propagate as
      MprisFatalBackendError so GestureActionEngine pauses.
    """

    def __init__(self, config: MprisExecutorConfig | None = None, backend: MprisBackend | None = None) -> None:
        self._config = config if config is not None else MprisExecutorConfig()
        if type(self._config) is not MprisExecutorConfig:
            raise ValueError("config must be MprisExecutorConfig")
        self._backend = backend if backend is not None else MprisBackend(self._config)
        self._closed = False
        self._backend_invalidated = False
        self._caps_snapshot: frozenset[str] = frozenset()
        self._last_report = _empty_report(self._config)

    @property
    def config(self) -> MprisExecutorConfig:
        return self._config

    @property
    def backend(self) -> MprisBackend:
        return self._backend

    @property
    def backend_invalidated(self) -> bool:
        return self._backend_invalidated

    def _set_snapshot(self, report: MprisCapabilityReport) -> MprisCapabilityReport:
        caps: set[str] = set()
        if (
            report.executor_enabled
            and report.connected
            and report.selected_player is not None
            and report.selection_state == "selected"
        ):
            for cmd in SUPPORTED_MPRIS_COMMANDS:
                if cmd in report.supported_commands:
                    caps.add("media.command")
                    break
        # No MPRIS command is dispatchable unless selected/eligible; keep conservative.
        self._caps_snapshot = frozenset(caps)
        self._last_report = report
        return report

    def capabilities(self) -> frozenset[str]:
        if self._backend_invalidated:
            return frozenset()
        return self._caps_snapshot

    def capability_report(self) -> MprisCapabilityReport:
        # Cached report only. No D-Bus discovery/property calls.
        return self._last_report

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self._backend_invalidated = True
        self._caps_snapshot = frozenset()
        self._last_report = _empty_report(self._config, reason="session_invalidated")
        try:
            self._backend.close()
        except Exception:
            pass

    def _ensure_ready_for_refresh(self) -> None:
        if self._closed:
            raise MprisSessionInvalidatedError("backend_session_invalidated")
        if not self._config.enabled:
            return
        self._backend.connect()

    def refresh_capabilities(self) -> MprisCapabilityReport:
        if self._closed:
            self._set_snapshot(_empty_report(self._config, reason="session_invalidated"))
            raise MprisSessionInvalidatedError("backend_session_invalidated")
        if not self._config.enabled:
            return self._set_snapshot(_empty_report(self._config, reason="disabled"))
        try:
            try:
                self._backend.connect()
            except MprisFatalBackendError:
                self._set_snapshot(
                    _empty_report(self._config, connected=False, reason="not_connected")
                )
                raise
            try:
                players = self.list_players()
            except MprisFatalBackendError:
                self._set_snapshot(
                    _empty_report(
                        self._config,
                        connected=self._backend.is_connected(),
                        reason="dbus_disconnected",
                    )
                )
                raise
            except MprisBackendError:
                report = self._set_snapshot(
                    MprisCapabilityReport(
                        executor_enabled=True,
                        connected=self._backend.is_connected(),
                        selected_player=None,
                        selection_state="none",
                        supported_commands=frozenset(),
                        unsupported_commands=frozenset(ALL_MEDIA_COMMANDS),
                        reason="discovery_error",
                    )
                )
                self._backend_invalidated = False
                return report

            player, selection_state = self._select_from_players(players)
            connected = self._backend.is_connected()
            if player is None:
                report = MprisCapabilityReport(
                    executor_enabled=True,
                    connected=connected,
                    selected_player=None,
                    selection_state=selection_state,
                    supported_commands=frozenset(),
                    unsupported_commands=frozenset(ALL_MEDIA_COMMANDS),
                    reason=selection_state,
                )
            else:
                supported: set[str] = set()
                unsupported: set[str] = set(UNSUPPORTED_MPRIS_COMMANDS)
                for cmd in sorted(SUPPORTED_MPRIS_COMMANDS):
                    ok, _reason = self._player_supports(player, cmd)
                    (supported if ok else unsupported).add(cmd)
                report = MprisCapabilityReport(
                    executor_enabled=True,
                    connected=connected,
                    selected_player=player,
                    selection_state=selection_state,
                    supported_commands=frozenset(supported),
                    unsupported_commands=frozenset(unsupported),
                    reason="ok" if supported else "no_supported_commands",
                )
        except MprisFatalBackendError:
            self._backend_invalidated = True
            self._caps_snapshot = frozenset()
            raise
        self._backend_invalidated = False
        return self._set_snapshot(report)

    def list_players(self) -> tuple[MprisPlayerRef, ...]:
        """Explicit discovery call (not used by capabilities())."""
        if self._closed:
            raise MprisSessionInvalidatedError("backend_session_invalidated")
        if not self._config.enabled:
            return ()
        self._backend.connect()
        names = self._backend.list_names()
        players: list[MprisPlayerRef] = []
        for name in names:
            if not _is_mpris_name(name):
                continue
            ref = self._read_player_ref(name)
            if ref is not None:
                players.append(ref)
        players.sort(key=lambda p: p.bus_name)
        return tuple(players)

    def _read_player_ref(self, bus_name: str) -> MprisPlayerRef | None:
        if not self._backend.name_has_owner(bus_name):
            return None
        try:
            identity = _safe_str(self._backend.get_property(bus_name, IFACE_ROOT, "Identity"))
            try:
                desktop_entry = _safe_str(self._backend.get_property(bus_name, IFACE_ROOT, "DesktopEntry"))
            except MprisFatalBackendError:
                raise
            except MprisBackendError as exc:
                if str(exc).startswith(("invalid_bus_name", "invalid_property_request")):
                    raise
                desktop_entry = ""
            playback_status = _safe_str(self._backend.get_property(bus_name, IFACE_PLAYER, "PlaybackStatus"))
            can_control = _safe_bool(self._backend.get_property(bus_name, IFACE_PLAYER, "CanControl"))
            can_play = _safe_bool(self._backend.get_property(bus_name, IFACE_PLAYER, "CanPlay"))
            can_pause = _safe_bool(self._backend.get_property(bus_name, IFACE_PLAYER, "CanPause"))
            can_go_next = _safe_bool(self._backend.get_property(bus_name, IFACE_PLAYER, "CanGoNext"))
            can_go_previous = _safe_bool(self._backend.get_property(bus_name, IFACE_PLAYER, "CanGoPrevious"))
            has_volume = False
            try:
                vol = self._backend.get_property(bus_name, IFACE_PLAYER, "Volume")
                has_volume = _is_finite_number(vol)
            except MprisFatalBackendError:
                raise
            except Exception:
                has_volume = False
        except MprisFatalBackendError:
            raise
        except Exception:
            return None
        return MprisPlayerRef(
            bus_name=bus_name,
            identity=identity,
            desktop_entry=desktop_entry,
            playback_status=playback_status,
            can_control=can_control,
            can_play=can_play,
            can_pause=can_pause,
            can_go_next=can_go_next,
            can_go_previous=can_go_previous,
            has_volume_property=has_volume,
        )

    def _select_from_players(self, players: tuple[MprisPlayerRef, ...] | list[MprisPlayerRef]) -> tuple[MprisPlayerRef | None, str]:
        eligible = [p for p in players if p.can_control]
        if not eligible:
            return None, "no_player"

        preferred_bus = self._config.preferred_bus_name
        preferred_identity = self._config.preferred_identity.casefold() if self._config.preferred_identity else ""

        bus_match = None
        if preferred_bus:
            bus_matches = [p for p in eligible if p.bus_name == preferred_bus]
            if len(bus_matches) == 1:
                bus_match = bus_matches[0]
            elif len(bus_matches) == 0:
                bus_match = None
            else:
                return None, "preferred_player_conflict"

        identity_match = None
        if preferred_identity:
            identity_matches = [p for p in eligible if p.identity.casefold() == preferred_identity]
            if len(identity_matches) == 1:
                identity_match = identity_matches[0]
            elif len(identity_matches) == 0:
                identity_match = None
            else:
                return None, "ambiguous"

        if preferred_bus and preferred_identity:
            if bus_match is None or identity_match is None:
                # one or both missing/invalid
                if bus_match is None and identity_match is None:
                    return None, "preferred_player_missing"
                return None, "preferred_player_conflict"
            if bus_match.bus_name != identity_match.bus_name:
                return None, "preferred_player_conflict"
            return bus_match, "selected"

        if preferred_bus:
            if bus_match is None:
                return None, "preferred_player_missing"
            return bus_match, "selected"

        if preferred_identity:
            if identity_match is None:
                return None, "preferred_player_missing"
            return identity_match, "selected"

        if len(eligible) == 1:
            return eligible[0], "selected"
        return None, "ambiguous"

    def select_player(self) -> tuple[MprisPlayerRef | None, str]:
        players = self.list_players()
        return self._select_from_players(players)

    def _resolve_target(self) -> tuple[MprisPlayerRef | None, str]:
        # Explicit discovery for execution path.
        try:
            players = self.list_players()
        except MprisFatalBackendError:
            raise
        except MprisBackendError:
            return None, "no_player"
        return self._select_from_players(players)


    def _revalidate_player(self, bus_name: str) -> MprisPlayerRef | None:
        if not _is_mpris_name(bus_name):
            return None
        if not self._backend.name_has_owner(bus_name):
            return None
        # Fresh property reads via explicit interfaces.
        try:
            return self._read_player_ref(bus_name)
        except MprisFatalBackendError:
            raise
        except MprisBackendError:
            return None

    def _playpause_supported(self, player: MprisPlayerRef) -> tuple[bool, str]:
        if not player.can_control:
            return False, "not_controllable"
        status = player.playback_status
        if status == "Playing":
            if player.can_pause:
                return True, "ok"
            return False, "can_pause_false"
        if status in ("Paused", "Stopped"):
            if player.can_play:
                return True, "ok"
            return False, "can_play_false"
        return False, "unknown_playback_status"

    def _player_supports(self, player: MprisPlayerRef, command: str) -> tuple[bool, str]:
        if command in UNSUPPORTED_MPRIS_COMMANDS:
            return False, "not_supported_by_mpris_standard"
        if command not in SUPPORTED_MPRIS_COMMANDS:
            return False, "unknown_command"
        if not player.can_control:
            return False, "not_controllable"
        if command == "play_pause":
            return self._playpause_supported(player)
        if command == "next":
            return (True, "ok") if player.can_go_next else (False, "cango_next_false")
        if command == "previous":
            return (True, "ok") if player.can_go_previous else (False, "cango_previous_false")
        if command in ("volume_up", "volume_down"):
            if not player.has_volume_property:
                return False, "volume_property_missing"
            return True, "ok"
        return False, "unknown_command"

    def _compute_volume(self, command: str, current: float) -> tuple[float | None, str]:
        if not _is_finite_number(current):
            return None, "invalid_current_volume"
        cur = float(current)
        step = float(self._config.volume_step)
        min_v = float(self._config.min_volume)
        max_v = float(self._config.max_volume)
        if command == "volume_up":
            if cur >= max_v - _VOLUME_EPSILON:
                return None, "volume_at_or_above_configured_max"
            target = min(cur + step, max_v)
            # Never raise above configured max.
            if target > max_v:
                target = max_v
            if target <= cur + _VOLUME_EPSILON:
                return None, "volume_at_or_above_configured_max"
            return target, "ok"
        if command == "volume_down":
            if cur <= min_v + _VOLUME_EPSILON:
                return None, "volume_at_min"
            # Preserve incremental decrease; do NOT clamp current down to max first.
            target = max(min_v, cur - step)
            if target >= cur - _VOLUME_EPSILON:
                return None, "volume_at_min"
            return target, "ok"
        return None, "unknown_command"

    def _dispatch(self, player: MprisPlayerRef, command: str) -> ActionResult:
        # Revalidation happens in execute() before this call.
        if command in UNSUPPORTED_MPRIS_COMMANDS:
            return ActionResult(ok=False, simulated=not self._config.real_execution, detail=f"unsupported_command:{command}:not_supported_by_mpris_standard")
        ok, reason = self._player_supports(player, command)
        if not ok:
            return ActionResult(ok=False, simulated=not self._config.real_execution, detail=f"unsupported_command:{command}:{reason}")

        if self._config.simulate:
            return ActionResult(ok=True, simulated=True, detail=f"simulated:mpris:{player.bus_name}:{command}")

        # Real execution path (explicit opt-in only)
        if command == "play_pause":
            self._backend.call_player_method(player.bus_name, "PlayPause")
            return ActionResult(ok=True, simulated=False, detail=f"mpris:{player.bus_name}:play_pause")
        if command == "next":
            self._backend.call_player_method(player.bus_name, "Next")
            return ActionResult(ok=True, simulated=False, detail=f"mpris:{player.bus_name}:next")
        if command == "previous":
            self._backend.call_player_method(player.bus_name, "Previous")
            return ActionResult(ok=True, simulated=False, detail=f"mpris:{player.bus_name}:previous")
        if command in ("volume_up", "volume_down"):
            raw = self._backend.get_property(player.bus_name, IFACE_PLAYER, "Volume")
            if not _is_finite_number(raw):
                return ActionResult(ok=False, simulated=False, detail=f"unsupported_command:{command}:invalid_current_volume")
            target, v_reason = self._compute_volume(command, float(raw))
            if target is None:
                return ActionResult(ok=False, simulated=False, detail=f"unsupported_command:{command}:{v_reason}")
            self._backend.set_property(player.bus_name, IFACE_PLAYER, "Volume", float(target), "d")
            return ActionResult(ok=True, simulated=False, detail=f"mpris:{player.bus_name}:{command}")
        return ActionResult(ok=False, simulated=False, detail=f"unsupported_command:{command}:unknown_command")

    def execute(self, intent: ActionIntent) -> ActionResult:
        if self._closed or self._backend_invalidated:
            raise MprisSessionInvalidatedError("backend_session_invalidated")
        if type(intent) is not ActionIntent:
            return ActionResult(ok=False, simulated=not self._config.real_execution, detail="invalid_intent")

        action = getattr(intent, "action", None)
        action_type = getattr(getattr(action, "action_type", None), "value", None)
        if action_type != "media.command":
            return ActionResult(ok=False, simulated=not self._config.real_execution, detail="unsupported_action_type")

        command = getattr(action, "media", None)
        if type(command) is not str or command not in ALL_MEDIA_COMMANDS:
            return ActionResult(ok=False, simulated=not self._config.real_execution, detail="invalid_media_command")

        if command in UNSUPPORTED_MPRIS_COMMANDS:
            return ActionResult(
                ok=False,
                simulated=not self._config.real_execution,
                detail=f"unsupported_command:{command}:not_supported_by_mpris_standard",
            )

        if not self._config.enabled:
            return ActionResult(ok=False, simulated=True, detail="executor_disabled")

        try:
            self._backend.connect()
            if not self._backend.is_connected():
                raise MprisDisconnectedError("dbus_disconnected")

            player, selection_state = self._resolve_target()
            if player is None:
                return ActionResult(ok=False, simulated=not self._config.real_execution, detail=selection_state)

            if not self._backend.name_has_owner(player.bus_name):
                return ActionResult(ok=False, simulated=not self._config.real_execution, detail="player_disappeared")

            fresh = self._revalidate_player(player.bus_name)
            if fresh is None:
                if not self._backend.name_has_owner(player.bus_name):
                    return ActionResult(ok=False, simulated=not self._config.real_execution, detail="player_disappeared")
                return ActionResult(ok=False, simulated=not self._config.real_execution, detail="player_unavailable")

            supported, reason = self._player_supports(fresh, command)
            if not supported:
                return ActionResult(ok=False, simulated=not self._config.real_execution, detail=f"unsupported_command:{command}:{reason}")

            if self._config.simulate:
                return ActionResult(ok=True, simulated=True, detail=f"simulated:mpris:{fresh.bus_name}:{command}")

            if not self._backend.name_has_owner(fresh.bus_name):
                return ActionResult(ok=False, simulated=False, detail="player_disappeared")

            try:
                return self._dispatch(fresh, command)
            except MprisFatalBackendError:
                raise
            except MprisBackendError as exc:
                msg = str(exc)
                if "service_unknown" in msg or "player_disappeared" in msg:
                    return ActionResult(ok=False, simulated=False, detail="player_disappeared")
                return ActionResult(ok=False, simulated=False, detail=f"executor_backend_error:{type(exc).__name__}")
            except Exception as exc:
                return ActionResult(ok=False, simulated=False, detail=f"executor_internal_error:{type(exc).__name__}")
        except MprisFatalBackendError:
            self._backend_invalidated = True
            self._caps_snapshot = frozenset()
            raise

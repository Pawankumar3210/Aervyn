from __future__ import annotations

import json
import uuid
from dataclasses import dataclass, field
from typing import Any

import gi

gi.require_version("Gio", "2.0")
gi.require_version("GLib", "2.0")
from gi.repository import Gio, GLib  # noqa: E402

BUS_NAME = "org.freedesktop.portal.Desktop"
PORTAL_PATH = "/org/freedesktop/portal/desktop"
REGISTRY_IFACE = "org.freedesktop.host.portal.Registry"
GS_IFACE = "org.freedesktop.portal.GlobalShortcuts"
RD_IFACE = "org.freedesktop.portal.RemoteDesktop"
REQUEST_IFACE = "org.freedesktop.portal.Request"
SESSION_IFACE = "org.freedesktop.portal.Session"

DEVICE_KEYBOARD = 1
DEVICE_POINTER = 2
DEVICE_TOUCH = 4


def _token(prefix: str) -> str:
    return f"aervyn_{prefix}_{uuid.uuid4().hex[:10]}"


def _sender_token(connection: Gio.DBusConnection) -> str:
    name = connection.get_unique_name()
    if not name:
        raise RuntimeError("private D-Bus connection has no unique name")
    return name.lstrip(":").replace(".", "_")


def _request_path(connection: Gio.DBusConnection, token: str) -> str:
    return f"{PORTAL_PATH}/request/{_sender_token(connection)}/{token}"


def _session_path(connection: Gio.DBusConnection, token: str) -> str:
    return f"{PORTAL_PATH}/session/{_sender_token(connection)}/{token}"


class PortalError(RuntimeError):
    pass


@dataclass
class PortalResponse:
    code: int
    results: dict[str, Any]


@dataclass
class PortalSession:
    handle: str
    kind: str


@dataclass
class RemoteDesktopState:
    available_device_types: int = 0
    version: int = 0
    selected_devices: int = 0
    devices: int = 0
    pointer_allowed: bool = False


class PortalBackend:
    """Portal client bound to one dedicated private session-bus connection.

    Registry.Register must be the first portal API method on this connection.
    """

    def __init__(self, app_id: str) -> None:
        self.app_id = app_id
        self.connection: Gio.DBusConnection | None = None
        self.unique_name: str | None = None
        self._registry_registered = False
        self._portal_calls = 0
        self.subscriptions: list[int] = []
        self.remote_state = RemoteDesktopState()

    def connect_private(self) -> str:
        if self.connection is not None:
            return self.unique_name or ""
        address = Gio.dbus_address_get_for_bus_sync(Gio.BusType.SESSION, None)
        self.connection = Gio.DBusConnection.new_for_address_sync(
            address,
            Gio.DBusConnectionFlags.AUTHENTICATION_CLIENT | Gio.DBusConnectionFlags.MESSAGE_BUS_CONNECTION,
            None,
            None,
        )
        self.unique_name = self.connection.get_unique_name()
        return self.unique_name or ""

    def close(self) -> None:
        if self.connection is None:
            return
        for sub in self.subscriptions:
            try:
                self.connection.signal_unsubscribe(sub)
            except Exception:
                pass
        self.subscriptions.clear()
        try:
            self.connection.close_sync(None)
        except Exception:
            pass
        self.connection = None

    def _ensure_connection(self) -> Gio.DBusConnection:
        if self.connection is None or self.connection.is_closed():
            raise PortalError("portal connection is not open")
        return self.connection

    def _call(self, bus: str, path: str, iface: str, method: str, params: GLib.Variant, timeout_ms: int = 10000) -> GLib.Variant:
        conn = self._ensure_connection()
        # enforce Registry-first on portal destination/path
        if bus == BUS_NAME and path == PORTAL_PATH and iface != REGISTRY_IFACE and not self._registry_registered:
            raise PortalError("Registry.Register must be called before other portal methods on this connection")
        self._portal_calls += 1
        return conn.call_sync(bus, path, iface, method, params, None, Gio.DBusCallFlags.NONE, timeout_ms, None)

    def register(self) -> None:
        conn = self._ensure_connection()
        if self._registry_registered:
            raise PortalError("Registry.Register already called on this connection")
        if self._portal_calls != 0:
            raise PortalError("another portal call was already made on this connection")
        conn.call_sync(
            BUS_NAME,
            PORTAL_PATH,
            REGISTRY_IFACE,
            "Register",
            GLib.Variant("(sa{sv})", (self.app_id, {})),
            None,
            Gio.DBusCallFlags.NONE,
            10000,
            None,
        )
        self._registry_registered = True

    def subscribe_signal(self, iface: str, signal: str, object_path: str, callback) -> int:
        conn = self._ensure_connection()
        sub = conn.signal_subscribe(BUS_NAME, iface, signal, object_path, None, Gio.DBusSignalFlags.NO_MATCH_RULE, callback, None)
        self.subscriptions.append(sub)
        return sub

    def _unsubscribe(self, sub_id: int) -> None:
        conn = self.connection
        if conn is not None:
            try:
                conn.signal_unsubscribe(sub_id)
            except Exception:
                pass
        try:
            self.subscriptions.remove(sub_id)
        except ValueError:
            pass

    def _call_request(self, iface: str, method: str, params_builder, timeout_ms: int = 30000) -> PortalResponse:
        conn = self._ensure_connection()
        handle_token = _token("req")
        req_path = _request_path(conn, handle_token)
        params = params_builder(handle_token)

        loop = GLib.MainLoop()
        box: dict[str, Any] = {}
        timeout = {"id": None}

        def on_response(connection, sender_name, object_path, interface_name, signal_name, parameters, user_data) -> None:
            code, results = parameters.unpack()
            box["response"] = PortalResponse(code=code, results=results)
            if loop.is_running():
                loop.quit()

        # Subscribe BEFORE issuing the portal method call to avoid request-response races.
        sub = self.subscribe_signal(REQUEST_IFACE, "Response", req_path, on_response)
        try:
            self._call(BUS_NAME, PORTAL_PATH, iface, method, params, timeout_ms=10000)

            # The response may already have been dispatched during call_sync() or be queued.
            context = GLib.MainContext.default()
            while "response" not in box and context.iteration(False):
                pass

            if "response" not in box:
                def on_timeout() -> bool:
                    timeout["id"] = None
                    if loop.is_running():
                        loop.quit()
                    return False

                timeout["id"] = GLib.timeout_add(timeout_ms, on_timeout)
                if "response" not in box:
                    loop.run()
        finally:
            if timeout["id"] is not None:
                source_id = timeout["id"]
                timeout["id"] = None
                if GLib.MainContext.default().find_source_by_id(source_id) is not None:
                    GLib.source_remove(source_id)
            self._unsubscribe(sub)

        if "response" not in box:
            raise PortalError(f"portal request timed out: {req_path}")
        return box["response"]

    # ---- GlobalShortcuts ----
    def create_global_shortcuts_session(self) -> str:
        conn = self._ensure_connection()
        session_token = _token("gssess")
        expected_session = _session_path(conn, session_token)

        def build(handle_token: str) -> GLib.Variant:
            opts = {
                "handle_token": GLib.Variant("s", handle_token),
                "session_handle_token": GLib.Variant("s", session_token),
            }
            return GLib.Variant("(a{sv})", (opts,))

        resp = self._call_request(GS_IFACE, "CreateSession", build)
        if resp.code != 0:
            raise PortalError(f"GlobalShortcuts.CreateSession failed: code={resp.code} results={resp.results}")
        session = resp.results.get("session_handle", expected_session)
        return str(session)

    def bind_shortcut(self, session_handle: str, shortcut_id: str, description: str, preferred_trigger: str) -> PortalResponse:
        def build(handle_token: str) -> GLib.Variant:
            opts = {"handle_token": GLib.Variant("s", handle_token)}
            shortcuts = [
                (
                    shortcut_id,
                    {
                        "description": GLib.Variant("s", description),
                        "preferred_trigger": GLib.Variant("s", preferred_trigger),
                    },
                )
            ]
            return GLib.Variant("(oa(sa{sv})sa{sv})", (session_handle, shortcuts, "", opts))

        return self._call_request(GS_IFACE, "BindShortcuts", build, timeout_ms=120000)

    def list_shortcuts(self, session_handle: str) -> PortalResponse:
        def build(handle_token: str) -> GLib.Variant:
            opts = {"handle_token": GLib.Variant("s", handle_token)}
            return GLib.Variant("(oa{sv})", (session_handle, opts))

        return self._call_request(GS_IFACE, "ListShortcuts", build, timeout_ms=30000)

    # ---- RemoteDesktop ----
    def get_remote_desktop_properties(self) -> RemoteDesktopState:
        conn = self._ensure_connection()
        # Use Properties.Get on same connection (after Register).
        for prop, field_name in (("version", "version"), ("AvailableDeviceTypes", "available_device_types")):
            res = self._call(
                BUS_NAME,
                PORTAL_PATH,
                "org.freedesktop.DBus.Properties",
                "Get",
                GLib.Variant("(ss)", (RD_IFACE, prop)),
                timeout_ms=10000,
            )
            value = res.unpack()[0]
            setattr(self.remote_state, field_name, int(value))
        return self.remote_state

    def create_remote_desktop_session(self) -> str:
        conn = self._ensure_connection()
        session_token = _token("rdsess")
        expected_session = _session_path(conn, session_token)

        def build(handle_token: str) -> GLib.Variant:
            opts = {
                "handle_token": GLib.Variant("s", handle_token),
                "session_handle_token": GLib.Variant("s", session_token),
            }
            return GLib.Variant("(a{sv})", (opts,))

        resp = self._call_request(RD_IFACE, "CreateSession", build)
        if resp.code != 0:
            raise PortalError(f"RemoteDesktop.CreateSession failed: code={resp.code} results={resp.results}")
        return str(resp.results.get("session_handle", expected_session))

    def select_pointer_devices(self, session_handle: str) -> PortalResponse:
        def build(handle_token: str) -> GLib.Variant:
            opts = {
                "handle_token": GLib.Variant("s", handle_token),
                "types": GLib.Variant("u", DEVICE_POINTER),
                "persist_mode": GLib.Variant("u", 0),
            }
            return GLib.Variant("(oa{sv})", (session_handle, opts))

        resp = self._call_request(RD_IFACE, "SelectDevices", build)
        return resp

    def start_remote_desktop(self, session_handle: str, parent_window: str = "") -> PortalResponse:
        def build(handle_token: str) -> GLib.Variant:
            opts = {"handle_token": GLib.Variant("s", handle_token)}
            return GLib.Variant("(osa{sv})", (session_handle, parent_window, opts))

        resp = self._call_request(RD_IFACE, "Start", build, timeout_ms=120000)
        if resp.code == 0:
            devices = int(resp.results.get("devices", 0))
            self.remote_state.devices = devices
            self.remote_state.pointer_allowed = bool(devices & DEVICE_POINTER)
        return resp

    def notify_pointer_motion(self, session_handle: str, dx: float, dy: float) -> None:
        # Allowed only after Register and successful pointer session start.
        if not self.remote_state.pointer_allowed:
            raise PortalError("pointer capability not granted")
        self._call(
            BUS_NAME,
            PORTAL_PATH,
            RD_IFACE,
            "NotifyPointerMotion",
            GLib.Variant("(oa{sv}dd)", (session_handle, {}, float(dx), float(dy))),
            timeout_ms=10000,
        )

    def close_session(self, session_handle: str) -> None:
        self._call(BUS_NAME, session_handle, SESSION_IFACE, "Close", None, timeout_ms=5000)

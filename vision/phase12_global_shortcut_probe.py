#!/usr/bin/env python3
from __future__ import annotations

import json
import os
import signal
import sys
import uuid

import gi

gi.require_version("Gio", "2.0")
gi.require_version("GLib", "2.0")
from gi.repository import Gio, GLib  # noqa: E402

BUS_NAME = "org.freedesktop.portal.Desktop"
PORTAL_PATH = "/org/freedesktop/portal/desktop"
REGISTRY_IFACE = "org.freedesktop.host.portal.Registry"
GS_IFACE = "org.freedesktop.portal.GlobalShortcuts"
REQUEST_IFACE = "org.freedesktop.portal.Request"
SESSION_IFACE = "org.freedesktop.portal.Session"
APP_ID = "com.example.AervynDev"
DEFAULT_SHORTCUT = "CTRL+SHIFT+Escape"


def log(status: str, **fields: object) -> None:
    print(json.dumps({"status": status, **fields}, sort_keys=True), flush=True)


def make_token(prefix: str) -> str:
    return f"aervyn_{prefix}_{uuid.uuid4().hex[:10]}"


def sender_token(connection: Gio.DBusConnection) -> str:
    name = connection.get_unique_name()
    if not name:
        raise RuntimeError("no unique bus name for private connection")
    return name.lstrip(":").replace(".", "_")


def request_path(connection: Gio.DBusConnection, token: str) -> str:
    return f"{PORTAL_PATH}/request/{sender_token(connection)}/{token}"


def session_path(connection: Gio.DBusConnection, token: str) -> str:
    return f"{PORTAL_PATH}/session/{sender_token(connection)}/{token}"


def call_sync(connection: Gio.DBusConnection, iface: str, method: str, params: GLib.Variant, timeout_ms: int = 10000) -> GLib.Variant:
    return connection.call_sync(
        BUS_NAME,
        PORTAL_PATH,
        iface,
        method,
        params,
        None,
        Gio.DBusCallFlags.NONE,
        timeout_ms,
        None,
    )


class Probe:
    def __init__(self) -> None:
        self.loop = GLib.MainLoop()
        self.state = "STOPPED"
        self.session_handle: str | None = None
        self.bind_request_path: str | None = None
        self.create_request_path: str | None = None
        self.activated = 0
        self.deactivated = 0
        self.connection: Gio.DBusConnection | None = None
        self.subscriptions: list[int] = []

    def quit(self, code: int = 0) -> None:
        self.exit_code = code
        if self.loop.is_running():
            self.loop.quit()

    def subscribe_request(self, path: str, callback) -> int:
        assert self.connection is not None
        sub = self.connection.signal_subscribe(
            BUS_NAME,
            REQUEST_IFACE,
            "Response",
            path,
            None,
            Gio.DBusSignalFlags.NO_MATCH_RULE,
            callback,
            None,
        )
        self.subscriptions.append(sub)
        return sub

    def run(self) -> int:
        self.exit_code = 0
        timeout_s = int(os.environ.get("AERVYN_GS_PROBE_TIMEOUT_S", "120"))
        GLib.timeout_add(timeout_s * 1000, self.on_timeout)
        signal.signal(signal.SIGINT, lambda *_: self.quit(130))
        signal.signal(signal.SIGTERM, lambda *_: self.quit(143))
        try:
            self.start()
            self.loop.run()
        except Exception as exc:
            log("FAIL", step="exception", error=f"{type(exc).__name__}: {exc}", state=self.state)
            self.exit_code = 1
        finally:
            self.cleanup()
        return self.exit_code

    def on_timeout(self) -> bool:
        log("BLOCKED", step="timeout", state=self.state, activated=self.activated, deactivated=self.deactivated)
        self.exit_code = 2
        self.quit(2)
        return False

    def start(self) -> None:
        # Fresh dedicated private session-bus connection. No Gio.bus_get_sync().
        address = Gio.dbus_address_get_for_bus_sync(Gio.BusType.SESSION, None)
        self.connection = Gio.DBusConnection.new_for_address_sync(
            address,
            Gio.DBusConnectionFlags.AUTHENTICATION_CLIENT | Gio.DBusConnectionFlags.MESSAGE_BUS_CONNECTION,
            None,
            None,
        )
        unique = self.connection.get_unique_name()
        log("PASS", step="private_connection", unique_name=unique)

        # CRITICAL: Registry.Register must be first portal API method called on this connection.
        try:
            self.connection.call_sync(
                BUS_NAME,
                PORTAL_PATH,
                REGISTRY_IFACE,
                "Register",
                GLib.Variant("(sa{sv})", (APP_ID, {})),
                None,
                Gio.DBusCallFlags.NONE,
                10000,
                None,
            )
            log("PASS", step="registry_register", app_id=APP_ID, connection=unique)
        except Exception as exc:
            log("FAIL", step="registry_register", app_id=APP_ID, connection=unique, error=f"{type(exc).__name__}: {exc}")
            raise

        # CreateSession on SAME connection.
        self.create_session()

    def create_session(self) -> None:
        assert self.connection is not None
        handle_token = make_token("req")
        session_token = make_token("sess")
        expected_request = request_path(self.connection, handle_token)
        expected_session = session_path(self.connection, session_token)
        self.create_request_path = expected_request
        opts = {
            "handle_token": GLib.Variant("s", handle_token),
            "session_handle_token": GLib.Variant("s", session_token),
        }
        self.subscribe_request(expected_request, self.on_create_session_response)
        try:
            res = self.connection.call_sync(
                BUS_NAME,
                PORTAL_PATH,
                GS_IFACE,
                "CreateSession",
                GLib.Variant("(a{sv})", (opts,)),
                None,
                Gio.DBusCallFlags.NONE,
                10000,
                None,
            )
            returned = res.unpack()[0]
            log("INFO", step="create_session_called", request_handle=returned, expected_request=expected_request, expected_session=expected_session)
        except Exception as exc:
            log("FAIL", step="create_session_call", error=f"{type(exc).__name__}: {exc}")
            raise

    def on_create_session_response(self, connection, sender_name, object_path, interface_name, signal_name, parameters, user_data) -> None:
        code, results = parameters.unpack()
        session_handle = results.get("session_handle")
        if code == 0 and session_handle:
            self.session_handle = session_handle
            log("PASS", step="create_session_response", code=code, session_handle=session_handle)
            self.bind_shortcuts()
        else:
            log("FAIL" if code != 1 else "BLOCKED", step="create_session_response", code=code, results=results)
            self.quit(1)

    def bind_shortcuts(self) -> None:
        assert self.connection is not None
        assert self.session_handle is not None
        handle_token = make_token("bind")
        expected_request = request_path(self.connection, handle_token)
        self.bind_request_path = expected_request
        opts = {"handle_token": GLib.Variant("s", handle_token)}
        shortcuts = [
            (
                "aervyn_emergency_stop",
                {
                    "description": GLib.Variant("s", "AERVYN emergency stop (sets PAUSED state only)"),
                    "preferred_trigger": GLib.Variant("s", DEFAULT_SHORTCUT),
                },
            )
        ]
        self.subscribe_request(expected_request, self.on_bind_response)
        # subscribe to Activated/Deactivated on SAME connection
        self.subscriptions.append(
            self.connection.signal_subscribe(
                BUS_NAME,
                GS_IFACE,
                "Activated",
                PORTAL_PATH,
                None,
                Gio.DBusSignalFlags.NONE,
                self.on_activated,
                None,
            )
        )
        self.subscriptions.append(
            self.connection.signal_subscribe(
                BUS_NAME,
                GS_IFACE,
                "Deactivated",
                PORTAL_PATH,
                None,
                Gio.DBusSignalFlags.NONE,
                self.on_deactivated,
                None,
            )
        )
        try:
            res = self.connection.call_sync(
                BUS_NAME,
                PORTAL_PATH,
                GS_IFACE,
                "BindShortcuts",
                GLib.Variant("(oa(sa{sv})sa{sv})", (self.session_handle, shortcuts, "", opts)),
                None,
                Gio.DBusCallFlags.NONE,
                10000,
                None,
            )
            returned = res.unpack()[0]
            log("INFO", step="bind_shortcuts_called", request_handle=returned, expected_request=expected_request, shortcut=DEFAULT_SHORTCUT)
            log("INFO", step="awaiting_user_consent_or_portal_response", note="No input actions will be executed; callback only sets PAUSED state")
        except Exception as exc:
            log("FAIL", step="bind_shortcuts_call", error=f"{type(exc).__name__}: {exc}")
            raise

    def on_bind_response(self, connection, sender_name, object_path, interface_name, signal_name, parameters, user_data) -> None:
        code, results = parameters.unpack()
        # results may contain 'shortcuts'
        shortcuts = results.get("shortcuts")
        if code == 0:
            log("PASS", step="bind_shortcuts_response", code=code, shortcuts=shortcuts)
            log("INFO", step="waiting_for_activation", note="Press Ctrl+Shift+Escape to test. Waiting for Activated/Deactivated signals.")
            # keep running for activation signals
        elif code == 1:
            log("BLOCKED", step="bind_shortcuts_response_user_cancelled", code=code, results=results)
            self.quit(3)
        elif code == 2:
            log("BLOCKED", step="bind_shortcuts_response_ended", code=code, results=results)
            self.quit(3)
        else:
            log("FAIL", step="bind_shortcuts_response", code=code, results=results)
            self.quit(1)

    def on_activated(self, connection, sender_name, object_path, interface_name, signal_name, parameters, user_data) -> None:
        session_handle, shortcut_id, timestamp, options = parameters.unpack()
        self.activated += 1
        old_state = self.state
        self.state = "PAUSED"
        log(
            "PASS",
            step="activated",
            shortcut_id=shortcut_id,
            timestamp=timestamp,
            session_handle=session_handle,
            options=options,
            previous_state=old_state,
            new_state=self.state,
            activated_count=self.activated,
            note="Emergency-stop state transition only; no pointer/input action executed",
        )

    def on_deactivated(self, connection, sender_name, object_path, interface_name, signal_name, parameters, user_data) -> None:
        session_handle, shortcut_id, timestamp, options = parameters.unpack()
        self.deactivated += 1
        log(
            "PASS",
            step="deactivated",
            shortcut_id=shortcut_id,
            timestamp=timestamp,
            session_handle=session_handle,
            options=options,
            state=self.state,
            deactivated_count=self.deactivated,
        )

    def cleanup(self) -> None:
        if self.connection is not None:
            for sub in self.subscriptions:
                try:
                    self.connection.signal_unsubscribe(sub)
                except Exception:
                    pass
            self.subscriptions.clear()
            if self.session_handle:
                try:
                    self.connection.call_sync(
                        BUS_NAME,
                        self.session_handle,
                        SESSION_IFACE,
                        "Close",
                        None,
                        None,
                        Gio.DBusCallFlags.NONE,
                        5000,
                        None,
                    )
                    log("PASS", step="session_close", session_handle=self.session_handle)
                except Exception as exc:
                    log("PARTIAL", step="session_close", session_handle=self.session_handle, error=f"{type(exc).__name__}: {exc}")
            try:
                self.connection.close_sync(None)
                log("PASS", step="connection_close")
            except Exception as exc:
                log("PARTIAL", step="connection_close", error=f"{type(exc).__name__}: {exc}")
        log("INFO", step="summary", final_state=self.state, activated=self.activated, deactivated=self.deactivated, exit_code=getattr(self, "exit_code", None))


if __name__ == "__main__":
    raise SystemExit(Probe().run())

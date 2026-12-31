import os
import sys
import unittest
from unittest import mock

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

import gi

gi.require_version("Gio", "2.0")
gi.require_version("GLib", "2.0")
from gi.repository import GLib  # noqa: E402

import portal_backend as pb


class FakeConnection:
    def __init__(self) -> None:
        self.unique = ":1.999"
        self.closed = False
        self.signal_calls = []
        self.unsubscribed = []
        self.calls = []
        self.pending = []  # (callback, args)

    def get_unique_name(self):
        return self.unique

    def is_closed(self):
        return self.closed

    def close_sync(self, _cancellable):
        self.closed = True

    def signal_subscribe(self, bus, iface, signal, path, arg0, flags, callback, user_data):
        sub_id = 100 + len(self.signal_calls) + 1
        self.signal_calls.append(
            {
                "id": sub_id,
                "bus": bus,
                "iface": iface,
                "signal": signal,
                "path": path,
                "callback": callback,
                "user_data": user_data,
            }
        )
        return sub_id

    def signal_unsubscribe(self, sub_id):
        self.unsubscribed.append(sub_id)

    def call_sync(self, bus, path, iface, method, params, reply_type, flags, timeout_ms, cancellable):
        self.calls.append({"bus": bus, "path": path, "iface": iface, "method": method, "params": params})
        return mock.Mock(unpack=lambda: ("/unused",))

    def emit_response(self, code=0, results=None):
        # emit to the most recent matching subscription
        if results is None:
            results = {}
        sub = self.signal_calls[-1]
        params = GLib.Variant("(ua{sv})", (code, results))
        sub["callback"](self, "sender", sub["path"], sub["iface"], sub["signal"], params, sub["user_data"])


class PortalBackendTests(unittest.TestCase):
    def make_backend(self):
        backend = pb.PortalBackend("com.example.AervynDev")
        conn = FakeConnection()
        backend.connection = conn
        backend.unique_name = conn.unique
        backend._registry_registered = True
        return backend, conn

    def test_call_request_subscribes_before_method_call(self):
        backend, conn = self.make_backend()
        order = []
        real_subscribe = conn.signal_subscribe

        def tracked_subscribe(*args, **kwargs):
            order.append("subscribe")
            return real_subscribe(*args, **kwargs)

        def tracked_call(*args, **kwargs):
            order.append("call")
            # simulate portal responding while method call is in flight / before wait loop
            conn.emit_response(code=0, results={"session_handle": GLib.Variant("s", "s1")})
            return mock.Mock(unpack=lambda: ("/unused",))

        conn.signal_subscribe = tracked_subscribe
        conn.call_sync = tracked_call

        resp = backend._call_request(
            pb.GS_IFACE,
            "CreateSession",
            lambda token: GLib.Variant("(a{sv})", ({"handle_token": GLib.Variant("s", token)},)),
            timeout_ms=100,
        )

        self.assertEqual(order[0], "subscribe")
        self.assertIn("call", order)
        self.assertLess(order.index("subscribe"), order.index("call"))
        self.assertEqual(resp.code, 0)
        self.assertEqual(str(resp.results["session_handle"]), "s1")
        self.assertEqual(conn.unsubscribed, [conn.signal_calls[-1]["id"]])
        self.assertEqual(backend.subscriptions, [])

    def test_response_before_loop_run_returns_immediately(self):
        backend, conn = self.make_backend()

        def tracked_call(*args, **kwargs):
            conn.emit_response(code=0, results={"ok": GLib.Variant('b', True)})
            return mock.Mock(unpack=lambda: ("/unused",))

        conn.call_sync = tracked_call
        run_called = {"count": 0}
        real_run = GLib.MainLoop.run

        def tracked_run(self_loop):
            run_called["count"] += 1
            return real_run(self_loop)

        with mock.patch.object(GLib.MainLoop, "run", tracked_run):
            resp = backend._call_request(pb.GS_IFACE, "CreateSession", lambda token: GLib.Variant("(a{sv})", ({},)), timeout_ms=100)

        self.assertEqual(bool(resp.results["ok"]), True)
        self.assertEqual(run_called["count"], 0)

    def test_delayed_response_uses_loop(self):
        backend, conn = self.make_backend()

        def tracked_call(*args, **kwargs):
            GLib.timeout_add(10, lambda: (conn.emit_response(code=0, results={"delayed": GLib.Variant('b', True)}) or False))
            return mock.Mock(unpack=lambda: ("/unused",))

        conn.call_sync = tracked_call
        run_called = {"count": 0}
        real_run = GLib.MainLoop.run

        def tracked_run(self_loop):
            run_called["count"] += 1
            return real_run(self_loop)

        with mock.patch.object(GLib.MainLoop, "run", tracked_run):
            resp = backend._call_request(pb.RD_IFACE, "SelectDevices", lambda token: GLib.Variant("(a{sv})", ({},)), timeout_ms=200)

        self.assertEqual(bool(resp.results["delayed"]), True)
        self.assertEqual(run_called["count"], 1)
        self.assertEqual(conn.unsubscribed, [conn.signal_calls[-1]["id"]])

    def test_timeout_cleans_up_subscription_and_source(self):
        backend, conn = self.make_backend()
        warnings = []

        real_source_remove = GLib.source_remove
        real_timeout_add = GLib.timeout_add

        def tracked_remove(source_id):
            try:
                return real_source_remove(source_id)
            except Exception as exc:
                warnings.append(str(exc))
                raise

        with mock.patch.object(GLib, "source_remove", side_effect=tracked_remove):
            with mock.patch.object(pb.GLib, "timeout_add", side_effect=lambda _ms, cb: real_timeout_add(10, cb)):
                with self.assertRaises(pb.PortalError) as ctx:
                    backend._call_request(pb.GS_IFACE, "CreateSession", lambda token: GLib.Variant("(a{sv})", ({},)), timeout_ms=10)

        self.assertIn("timed out", str(ctx.exception))
        self.assertEqual(conn.unsubscribed, [conn.signal_calls[-1]["id"]])
        self.assertEqual(backend.subscriptions, [])
        self.assertFalse(any("Source ID" in w for w in warnings))

    def test_public_methods_use_safe_call_request(self):
        backend, _conn = self.make_backend()
        calls = []

        def fake_call_request(iface, method, params_builder, timeout_ms=30000):
            calls.append((iface, method, timeout_ms))
            params = params_builder("tok")
            self.assertIsNotNone(params)
            if method == "Start":
                return pb.PortalResponse(code=0, results={"devices": 2})
            return pb.PortalResponse(code=0, results={"session_handle": "sess"})

        backend._call_request = fake_call_request  # type: ignore[assignment]
        backend._call = mock.Mock(return_value=mock.Mock(unpack=lambda: ("/unused",)))  # type: ignore[assignment]

        self.assertEqual(backend.create_global_shortcuts_session(), "sess")
        backend.bind_shortcut("/org/freedesktop/portal/desktop/session/1_1/sess", "id", "desc", "CTRL+SHIFT+Escape")
        backend.list_shortcuts("/org/freedesktop/portal/desktop/session/1_1/sess")
        self.assertEqual(backend.create_remote_desktop_session(), "sess")
        backend.select_pointer_devices("/org/freedesktop/portal/desktop/session/1_1/sess")
        start = backend.start_remote_desktop("/org/freedesktop/portal/desktop/session/1_1/sess")

        self.assertEqual(
            calls,
            [
                (pb.GS_IFACE, "CreateSession", 30000),
                (pb.GS_IFACE, "BindShortcuts", 120000),
                (pb.GS_IFACE, "ListShortcuts", 30000),
                (pb.RD_IFACE, "CreateSession", 30000),
                (pb.RD_IFACE, "SelectDevices", 30000),
                (pb.RD_IFACE, "Start", 120000),
            ],
        )
        self.assertTrue(backend.remote_state.pointer_allowed)
        self.assertEqual(start.results["devices"], 2)

    def test_register_still_required_before_portal_calls(self):
        backend = pb.PortalBackend("com.example.AervynDev")
        backend.connection = FakeConnection()
        backend.unique_name = backend.connection.unique
        with self.assertRaises(pb.PortalError):
            backend._call(pb.BUS_NAME, pb.PORTAL_PATH, pb.GS_IFACE, "CreateSession", GLib.Variant("(a{sv})", ({},)))


if __name__ == "__main__":
    unittest.main()

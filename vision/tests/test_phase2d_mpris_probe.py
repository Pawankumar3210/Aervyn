import ast
import io
import json
import os
import sys
import unittest
from contextlib import contextmanager, redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import MagicMock, patch

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

import phase2d_mpris_probe as probe
from gesture_action_engine import RecordingActionExecutor
from mpris_media_executor import (
    IFACE_PLAYER,
    IFACE_ROOT,
    MprisBackend,
    MprisMediaExecutor,
)


@contextmanager
def mocked_gio():
    conn = MagicMock()
    conn.is_closed.return_value = False
    gio = MagicMock()
    gio.bus_get_sync.return_value = conn
    gio.io_error_quark.return_value = 1001
    gio.dbus_error_quark.return_value = 1002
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


def wire_read_only_conn(conn, players=("org.mpris.MediaPlayer2.a",), identity_by_bus=None):
    props = {
        (IFACE_ROOT, "DesktopEntry"): "test-player",
        (IFACE_PLAYER, "PlaybackStatus"): "Playing",
        (IFACE_PLAYER, "CanControl"): True,
        (IFACE_PLAYER, "CanPlay"): True,
        (IFACE_PLAYER, "CanPause"): True,
        (IFACE_PLAYER, "CanGoNext"): True,
        (IFACE_PLAYER, "CanGoPrevious"): True,
        (IFACE_PLAYER, "Volume"): 0.5,
    }

    def call_sync(destination, _path, _interface, method, params=None, *_args, **_kwargs):
        if method == "ListNames":
            return MagicMock(unpack=lambda: (list(players),))
        if method == "NameHasOwner":
            queried = params[1][0]
            return MagicMock(unpack=lambda: (queried in players,))
        if method == "Get":
            interface, prop = params[1]
            if prop == "Identity":
                value = (identity_by_bus or {}).get(destination, "Test Player")
            else:
                value = props[(interface, prop)]
            return MagicMock(unpack=lambda: (value,))
        raise AssertionError(f"unexpected mutating or non-read D-Bus call: {method}")

    conn.call_sync.side_effect = call_sync
    return conn


def run_main_json(argv):
    out = io.StringIO()
    with redirect_stdout(out):
        code = probe.main(argv)
    return code, json.loads(out.getvalue())


class Phase2dMprisProbeCliTests(unittest.TestCase):
    def test_default_executor_is_recording(self) -> None:
        with patch.dict(sys.modules, {"gi": None}):
            args = probe.parse_args([])
            self.assertEqual(args.executor, "recording")
            self.assertFalse(args.real_mpris)
            self.assertFalse(args.discover)
            self.assertIsNone(args.command)
            executor, meta = probe.build_executor(args)
            self.assertIsInstance(executor, RecordingActionExecutor)
            self.assertTrue(meta["simulated_only"])
            self.assertFalse(meta["real_execution_opt_in"])
            result = executor.execute(probe.build_intent(probe.DEFAULT_COMMAND))
            self.assertTrue(result.ok)
            self.assertTrue(result.simulated)

    def test_default_main_records_only_without_dbus(self) -> None:
        with patch.dict(sys.modules, {"gi": None}):
            code, payload = run_main_json([])
            self.assertEqual(code, 0)
            self.assertEqual(payload["executor"], "recording")
            self.assertTrue(payload["simulated_only"])
            self.assertFalse(payload["real_execution_opt_in"])
            self.assertTrue(payload["result"]["ok"])
            self.assertTrue(payload["result"]["simulated"])
            self.assertEqual(payload["result"]["detail"], "recorded")
            self.assertNotIn("execute_error", payload)

    def test_mpris_without_real_mpris_cannot_execute_real_calls(self) -> None:
        with patch.dict(sys.modules, {"gi": None}):
            args = probe.parse_args(["--executor", "mpris"])
            executor, meta = probe.build_executor(args)
            self.assertIsInstance(executor, MprisMediaExecutor)
            self.assertFalse(executor.config.enabled)
            self.assertTrue(executor.config.simulate)
            self.assertFalse(executor.config.real_execution)
            self.assertTrue(meta["simulated_only"])
            self.assertFalse(meta["real_execution_opt_in"])
            self.assertFalse(executor.backend.is_connected())
            result = executor.execute(probe.build_intent("play_pause"))
            self.assertFalse(result.ok)
            self.assertTrue(result.simulated)
            self.assertEqual(result.detail, "executor_disabled")

    def test_mpris_main_without_real_mpris_does_not_touch_dbus(self) -> None:
        with patch.dict(sys.modules, {"gi": None}):
            code, payload = run_main_json(["--executor", "mpris"])
            self.assertEqual(code, 0)
            self.assertEqual(payload["executor"], "mpris")
            self.assertFalse(payload["mpris_enabled"])
            self.assertTrue(payload["mpris_simulate"])
            self.assertFalse(payload["result"]["ok"])
            self.assertEqual(payload["result"]["detail"], "executor_disabled")
            self.assertEqual(payload["capability_report"]["selection_state"], "disabled")
            self.assertNotIn("execute_error", payload)
            self.assertNotIn("capability_report_error", payload)

    def test_real_mpris_requires_executor_mpris(self) -> None:
        with redirect_stderr(io.StringIO()):
            for argv in (
                ["--real-mpris", "--command", "play_pause"],
                ["--executor", "recording", "--real-mpris", "--command", "play_pause"],
            ):
                with self.subTest(argv=argv):
                    with self.assertRaises(SystemExit) as ctx:
                        probe.parse_args(argv)
                    self.assertEqual(ctx.exception.code, 2)

    def test_real_mpris_sets_both_execution_opt_ins(self) -> None:
        with patch.dict(sys.modules, {"gi": None}):
            args = probe.parse_args(
                [
                    "--executor",
                    "mpris",
                    "--real-mpris",
                    "--command",
                    "play_pause",
                    "--mpris-player-bus",
                    "org.mpris.MediaPlayer2.a",
                    "--mpris-volume-step",
                    "0.1",
                ]
            )
            executor, meta = probe.build_executor(args)
            self.assertTrue(executor.config.enabled)
            self.assertFalse(executor.config.simulate)
            self.assertTrue(executor.config.real_execution)
            self.assertEqual(executor.config.preferred_bus_name, "org.mpris.MediaPlayer2.a")
            self.assertEqual(executor.config.volume_step, 0.1)
            self.assertFalse(meta["simulated_only"])
            self.assertTrue(meta["real_execution_opt_in"])
            self.assertEqual(meta["mode"], "execute")

    def test_probe_imports_exclude_camera_worker_and_portal(self) -> None:
        tree = ast.parse(Path(probe.__file__).read_text())
        modules: set[str] = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                modules.update(alias.name for alias in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module:
                modules.add(node.module)
        self.assertEqual(
            modules,
            {
                "__future__",
                "argparse",
                "json",
                "sys",
                "typing",
                "gesture_action_engine",
                "mpris_media_executor",
            },
        )

    def test_discover_requires_executor_mpris(self) -> None:
        with redirect_stderr(io.StringIO()):
            for argv in (["--discover"], ["--executor", "recording", "--discover"]):
                with self.subTest(argv=argv):
                    with self.assertRaises(SystemExit) as ctx:
                        probe.parse_args(argv)
                    self.assertEqual(ctx.exception.code, 2)

    def test_discover_rejects_real_execution_and_command(self) -> None:
        with redirect_stderr(io.StringIO()):
            for argv in (
                ["--executor", "mpris", "--discover", "--real-mpris", "--command", "play_pause"],
                ["--executor", "mpris", "--discover", "--command", "play_pause"],
            ):
                with self.subTest(argv=argv):
                    with self.assertRaises(SystemExit) as ctx:
                        probe.parse_args(argv)
                    self.assertEqual(ctx.exception.code, 2)

    def test_real_mpris_requires_explicit_command_and_rejects_discovery_flags(self) -> None:
        with redirect_stderr(io.StringIO()):
            for argv in (
                ["--executor", "mpris", "--real-mpris"],
                ["--executor", "mpris", "--real-mpris", "--list-players", "--command", "play_pause"],
                ["--executor", "mpris", "--real-mpris", "--refresh-capabilities", "--command", "play_pause"],
                ["--executor", "mpris", "--list-players", "--refresh-capabilities"],
                ["--list-players"],
                ["--refresh-capabilities"],
            ):
                with self.subTest(argv=argv):
                    with self.assertRaises(SystemExit) as ctx:
                        probe.parse_args(argv)
                    self.assertEqual(ctx.exception.code, 2)

    def test_discover_builds_read_only_simulated_config(self) -> None:
        args = probe.parse_args(["--executor", "mpris", "--discover"])
        executor, meta = probe.build_executor(args)
        self.assertIsInstance(executor, MprisMediaExecutor)
        self.assertTrue(executor.config.enabled)
        self.assertTrue(executor.config.simulate)
        self.assertFalse(executor.config.real_execution)
        self.assertTrue(meta["discovery_only"])
        self.assertFalse(meta["real_execution_opt_in"])
        self.assertTrue(meta["simulated_only"])
        self.assertEqual(meta["mode"], "discover")

    def test_discover_never_executes_and_never_mutates_with_mocked_gio(self) -> None:
        with mocked_gio() as (conn, _gio, _glib):
            wire_read_only_conn(conn)
            with (
                patch.object(probe.MprisMediaExecutor, "execute", side_effect=AssertionError("execute must not be called")),
                patch.object(MprisBackend, "set_property", side_effect=AssertionError("no property writes")),
                patch.object(MprisBackend, "call_player_method", side_effect=AssertionError("no player methods")),
            ):
                code, payload = run_main_json(["--executor", "mpris", "--discover", "--json"])
        self.assertEqual(code, 0)
        self.assertEqual(payload["mode"], "discover")
        self.assertTrue(payload["discovery_only"])
        self.assertFalse(payload["real_execution_opt_in"])
        self.assertTrue(payload["simulated_only"])
        self.assertTrue(payload["mpris_simulate"])
        for forbidden in ("intent", "result", "execute_error", "engine_pause_expected", "capability_report_error", "players_error"):
            self.assertNotIn(forbidden, payload)
        self.assertEqual(
            sorted({call.args[3] for call in conn.call_sync.call_args_list}),
            ["Get", "ListNames", "NameHasOwner"],
        )
        self.assertEqual(payload["players"][0]["bus_name"], "org.mpris.MediaPlayer2.a")
        self.assertEqual(payload["capability_report"]["selection_state"], "selected")
        self.assertEqual(payload["capability_report"]["reason"], "ok")
        self.assertIn("play_pause", payload["capability_report"]["supported_commands"])

    def test_discover_honours_explicit_selection_and_reports_ambiguity(self) -> None:
        identities = {
            "org.mpris.MediaPlayer2.a": "Alpha Player",
            "org.mpris.MediaPlayer2.b": "Beta Player",
        }
        with mocked_gio() as (conn, _gio, _glib):
            wire_read_only_conn(conn, players=tuple(identities), identity_by_bus=identities)
            code, ambiguous = run_main_json(["--executor", "mpris", "--discover", "--json"])
            self.assertEqual(code, 0)
            self.assertEqual(len(ambiguous["players"]), 2)
            self.assertEqual(ambiguous["capability_report"]["selection_state"], "ambiguous")
            self.assertIsNone(ambiguous["capability_report"]["selected_player"])
            self.assertNotIn("result", ambiguous)

            code, selected = run_main_json(
                [
                    "--executor",
                    "mpris",
                    "--discover",
                    "--mpris-player-bus",
                    "org.mpris.MediaPlayer2.a",
                    "--mpris-player-identity",
                    "Alpha Player",
                    "--json",
                ]
            )
            self.assertEqual(code, 0)
            self.assertEqual(selected["capability_report"]["selection_state"], "selected")
            self.assertEqual(selected["capability_report"]["selected_player"]["bus_name"], "org.mpris.MediaPlayer2.a")
            self.assertEqual(selected["capability_report"]["selected_player"]["identity"], "Alpha Player")
            self.assertNotIn("result", selected)


if __name__ == "__main__":
    unittest.main()

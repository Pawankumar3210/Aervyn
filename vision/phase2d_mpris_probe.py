#!/usr/bin/env python3
from __future__ import annotations

"""Focused Phase 2D MPRIS executor probe.

Controlled ActionIntent inputs only. No camera, no recognizers, no worker,
no process_worker_message, no Phase 2C tracking/recognition loop.
"""

import argparse
import json
import sys
from typing import Any

from gesture_action_engine import (
    ActionIntent,
    ActionSpec,
    GestureTrigger,
    RecordingActionExecutor,
)
from mpris_media_executor import MprisExecutorConfig, MprisMediaExecutor

NOTE = "Focused MPRIS executor probe. Controlled ActionIntent inputs only; no camera/recognition loop."
DEFAULT_COMMAND = "play_pause"


def _synthetic_trigger(command: str) -> GestureTrigger:
    # Minimal synthetic trigger only to satisfy ActionIntent shape.
    return GestureTrigger(
        gesture="OpenPalm",
        category="Static",
        state="Recognized",
        hand_id=0,
        handedness="Right",
        hand_count=1,
        confidence=1.0,
        timestamp_us=0,
        duration_us=0,
        reason="phase2d_controlled_probe",
        source="phase2d_probe",
    )


def build_intent(command: str) -> ActionIntent:
    spec = ActionSpec.media_command(command)
    return ActionIntent(
        profile="media",
        binding_id=f"probe_{command}",
        action=spec,
        trigger=_synthetic_trigger(command),
    )


def _report_dict(report: Any) -> dict[str, Any]:
    player = report.selected_player
    return {
        "executor_enabled": report.executor_enabled,
        "connected": report.connected,
        "selection_state": report.selection_state,
        "reason": report.reason,
        "supported_commands": sorted(report.supported_commands),
        "unsupported_commands": sorted(report.unsupported_commands),
        "selected_player": None
        if player is None
        else {
            "bus_name": player.bus_name,
            "identity": player.identity,
            "desktop_entry": player.desktop_entry,
            "playback_status": player.playback_status,
            "can_control": player.can_control,
            "can_play": player.can_play,
            "can_pause": player.can_pause,
            "can_go_next": player.can_go_next,
            "can_go_previous": player.can_go_previous,
            "has_volume_property": player.has_volume_property,
        },
    }


def build_executor(args: argparse.Namespace) -> tuple[Any, dict[str, Any]]:
    if args.executor == "recording":
        return RecordingActionExecutor(), {
            "executor": "recording",
            "mode": "recorded",
            "simulated_only": True,
            "real_execution_opt_in": False,
        }

    discovery = bool(args.discover)
    real = bool(args.real_mpris)
    config = MprisExecutorConfig(
        enabled=discovery or real,
        simulate=not real,
        preferred_bus_name=args.mpris_player_bus or "",
        preferred_identity=args.mpris_player_identity or "",
        volume_step=args.mpris_volume_step,
    )
    executor = MprisMediaExecutor(config=config)
    return executor, {
        "executor": "mpris",
        "mode": "discover" if discovery else ("execute" if real else "simulated"),
        "discovery_only": discovery,
        "simulated_only": not real,
        "real_execution_opt_in": real,
        "mpris_enabled": config.enabled,
        "mpris_simulate": config.simulate,
        "preferred_bus_name": config.preferred_bus_name,
        "preferred_identity": config.preferred_identity,
        "volume_step": config.volume_step,
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=NOTE)
    parser.add_argument("--executor", choices=["recording", "mpris"], default="recording")
    parser.add_argument("--real-mpris", action="store_true", help="Explicit opt-in for real MPRIS calls (requires --executor mpris and explicit --command)")
    parser.add_argument("--discover", action="store_true", help="Read-only MPRIS discovery; never executes commands")
    parser.add_argument("--mpris-player-bus", default="")
    parser.add_argument("--mpris-player-identity", default="")
    parser.add_argument("--mpris-volume-step", type=float, default=0.05)
    parser.add_argument("--list-players", action="store_true")
    parser.add_argument("--refresh-capabilities", action="store_true")
    parser.add_argument("--command", default=None, choices=["play_pause", "next", "previous", "volume_up", "volume_down", "mute"])
    parser.add_argument("--json", action="store_true", help="Emit JSON lines")
    args = parser.parse_args(argv)
    if args.real_mpris and args.executor != "mpris":
        parser.error("--real-mpris requires --executor mpris")
    if args.discover and args.executor != "mpris":
        parser.error("--discover requires --executor mpris")
    if args.discover and args.real_mpris:
        parser.error("--discover cannot be combined with --real-mpris")
    if args.discover and args.command is not None:
        parser.error("--discover cannot be combined with --command")
    if args.real_mpris and args.command is None:
        parser.error("--real-mpris requires an explicit --command")
    if args.real_mpris and (args.list_players or args.refresh_capabilities):
        parser.error("--list-players and --refresh-capabilities cannot be combined with --real-mpris; use --discover")
    if (args.list_players or args.refresh_capabilities) and not args.discover:
        parser.error("--list-players and --refresh-capabilities require --discover with --executor mpris")
    return args


def _emit(obj: dict[str, Any], as_json: bool) -> None:
    if as_json:
        print(json.dumps(obj, sort_keys=True))
    else:
        print(json.dumps(obj, sort_keys=True, indent=2))


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    executor, meta = build_executor(args)
    payload: dict[str, Any] = {"note": NOTE, **meta}
    try:
        if args.discover:
            try:
                report = executor.refresh_capabilities()
                payload["capability_report"] = _report_dict(report)
            except Exception as exc:
                payload["capability_report_error"] = {
                    "type": type(exc).__name__,
                    "detail": str(exc),
                }
            try:
                players = executor.list_players()
                payload["players"] = [
                    {
                        "bus_name": p.bus_name,
                        "identity": p.identity,
                        "desktop_entry": p.desktop_entry,
                        "playback_status": p.playback_status,
                        "can_control": p.can_control,
                        "can_play": p.can_play,
                        "can_pause": p.can_pause,
                        "can_go_next": p.can_go_next,
                        "can_go_previous": p.can_go_previous,
                        "has_volume_property": p.has_volume_property,
                    }
                    for p in players
                ]
            except Exception as exc:
                payload["players_error"] = {"type": type(exc).__name__, "detail": str(exc)}
            _emit(payload, bool(args.json))
            return 0

        if isinstance(executor, MprisMediaExecutor):
            if args.real_mpris:
                try:
                    report = executor.refresh_capabilities()
                    payload["capability_report"] = _report_dict(report)
                except Exception as exc:
                    payload["capability_report_error"] = {
                        "type": type(exc).__name__,
                        "detail": str(exc),
                    }
            else:
                payload["capability_report"] = _report_dict(executor.capability_report())
                payload["capability_report_note"] = "cached snapshot only; use --discover for explicit D-Bus discovery"

        effective_command = args.command or DEFAULT_COMMAND
        intent = build_intent(effective_command)
        try:
            result = executor.execute(intent)
            payload["intent"] = {
                "profile": intent.profile,
                "binding_id": intent.binding_id,
                "action": intent.action.to_dict(),
                "command": effective_command,
            }
            payload["result"] = {
                "ok": result.ok,
                "simulated": result.simulated,
                "detail": result.detail,
            }
        except Exception as exc:
            # Fatal executor errors are visible to caller; engine would pause on this path.
            payload["execute_error"] = {"type": type(exc).__name__, "detail": str(exc)}
            payload["engine_pause_expected"] = True

        if isinstance(executor, MprisMediaExecutor):
            payload["capabilities_snapshot"] = sorted(executor.capabilities())
            payload["capability_report_after"] = _report_dict(executor.capability_report())

        _emit(payload, bool(args.json))
        return 0
    finally:
        try:
            executor.close()
        except Exception:
            pass


if __name__ == "__main__":
    raise SystemExit(main())

from __future__ import annotations

import os
import re
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
VISION_DIR = PROJECT_ROOT / "vision"
VENV_DIR = PROJECT_ROOT / ".venv-vision"
MODEL_DIR = PROJECT_ROOT / "models"
ALLOWED_VIDEO_DEVICES = frozenset({"/dev/video0"})
FORWARDED_ENV = frozenset(
    {
        "AERVYN_MODE",
        "AERVYN_DIAGNOSTIC",
        "AERVYN_MAX_FRAMES",
        "AERVYN_NUM_HANDS",
        "AERVYN_MIN_HAND_DETECTION_CONFIDENCE",
        "AERVYN_MIN_HAND_PRESENCE_CONFIDENCE",
        "AERVYN_MIN_TRACKING_CONFIDENCE",
        "AERVYN_FRAME_WIDTH",
        "AERVYN_FRAME_HEIGHT",
        "AERVYN_CAMERA_FPS_TARGET",
        "AERVYN_STATIC_CONFIRM_FRAMES",
        "AERVYN_STATIC_MIN_CONFIDENCE",
        "AERVYN_STATIC_PINCH_THRESHOLD",
        "AERVYN_STATIC_COOLDOWN_US",
        "AERVYN_SWIPE_MIN_SAMPLES",
        "AERVYN_SWIPE_WINDOW_US",
        "AERVYN_SWIPE_MIN_DISTANCE",
        "AERVYN_SWIPE_MIN_DURATION_US",
        "AERVYN_SWIPE_MAX_DURATION_US",
        "AERVYN_SWIPE_AXIS_RATIO",
        "AERVYN_SWIPE_MIN_CONFIDENCE",
        "AERVYN_SWIPE_COOLDOWN_US",
        "AERVYN_TRACKING_LOST_GRACE_US",
    }
)
SAFE_VALUE = re.compile(r"^[A-Za-z0-9_.:-]{1,64}$")


def build_command(
    ipc_host_dir: Path,
    video_device: str = "/dev/video0",
    env_overrides: dict[str, str] | None = None,
) -> list[str]:
    if video_device not in ALLOWED_VIDEO_DEVICES:
        raise ValueError(f"unauthorized video device: {video_device}")
    if not ipc_host_dir.is_dir() or (ipc_host_dir.stat().st_mode & 0o077):
        raise ValueError("IPC host directory must exist with mode 0700")
    if not os.access(str(VENV_DIR / "bin" / "python"), os.X_OK):
        raise ValueError("vision venv python missing")
    if not (MODEL_DIR / "hand_landmarker.task").is_file():
        raise ValueError("approved model missing")
    forwarded = []
    for key, value in (env_overrides or {}).items():
        if key not in FORWARDED_ENV or not SAFE_VALUE.fullmatch(value):
            raise ValueError(f"unauthorized forwarded env value: {key}")
        forwarded.append(f"{key}={value}")
    return [
        "bwrap",
        "--unshare-net",
        "--unshare-pid",
        "--unshare-ipc",
        "--unshare-uts",
        "--die-with-parent",
        "--dir", "/etc",
        "--dir", "/run",
        "--size", "67108864",
        "--tmpfs", "/tmp",
        "--ro-bind", "/usr", "/usr",
        "--ro-bind", "/lib", "/lib",
        "--ro-bind", "/lib64", "/lib64",
        "--ro-bind", "/etc/ld.so.cache", "/etc/ld.so.cache",
        "--ro-bind", "/etc/ld.so.conf", "/etc/ld.so.conf",
        "--ro-bind", "/etc/ld.so.conf.d", "/etc/ld.so.conf.d",
        "--ro-bind", "/etc/passwd", "/etc/passwd",
        "--ro-bind", "/etc/group", "/etc/group",
        "--ro-bind", "/etc/localtime", "/etc/localtime",
        "--ro-bind", str(VENV_DIR), str(VENV_DIR),
        "--ro-bind", str(MODEL_DIR), str(MODEL_DIR),
        "--ro-bind", str(VISION_DIR), "/opt/aervyn-vision",
        "--bind", str(ipc_host_dir), "/run/aervyn-ipc",
        "--proc", "/proc",
        "--dev", "/dev",
        "--size", "16777216",
        "--tmpfs", "/dev/shm",
        "--dev-bind", video_device, video_device,
        "env",
        "-i",
        "PATH=/usr/bin:/bin",
        "HOME=/tmp",
        "TMPDIR=/tmp",
        "AERVYN_VISION_SOCKET=/run/aervyn-ipc/aervyn.sock",
        f"AERVYN_MODEL_PATH={MODEL_DIR / 'hand_landmarker.task'}",
        *forwarded,
        str(VENV_DIR / "bin" / "python"),
        "/opt/aervyn-vision/worker.py",
    ]

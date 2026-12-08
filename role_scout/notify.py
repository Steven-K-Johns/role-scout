"""Native macOS notification helper (terminal-notifier with click-to-open, osascript fallback)."""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path


def _escape_applescript(text: str) -> str:
    return text.replace("\\", "\\\\").replace('"', '\\"').replace("\n", " ")


def send_macos_notification(
    title: str,
    subtitle: str,
    message: str,
    open_path: Path | None = None,
) -> bool:
    """Display a native macOS notification banner.

    Uses `terminal-notifier` when installed so clicking the banner opens `open_path`,
    falling back to `/usr/bin/osascript` otherwise.
    """
    if sys.platform != "darwin":
        return False

    notifier = shutil.which("terminal-notifier")
    if notifier:
        cmd = [
            notifier,
            "-title",
            title,
            "-subtitle",
            subtitle,
            "-message",
            message,
            "-group",
            "com.example.rolescout",
        ]
        if open_path is not None:
            cmd.extend(["-open", open_path.resolve().as_uri()])
        result = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if result.returncode == 0:
            return True

    script = (
        f'display notification "{_escape_applescript(message)}" '
        f'with title "{_escape_applescript(title)}" '
        f'subtitle "{_escape_applescript(subtitle)}"'
    )
    result = subprocess.run(
        ["/usr/bin/osascript", "-e", script],
        capture_output=True,
        text=True,
        check=False,
    )
    return result.returncode == 0

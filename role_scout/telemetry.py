"""Optional Agent Virtual Office (`agent_vo`) telemetry integration.

Wraps `agent_vo.track_agent` with a fail-open no-op fallback so Role Scout
continues working cleanly even if `agent-vo` is not installed, disabled via
`AGENT_VO_ENABLED=0`, or the local Agent Virtual Office server is offline.
"""

from __future__ import annotations

import os
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

try:
    from agent_vo import AgentOfficeClient, AgentSession
    from agent_vo import track_agent as _vo_track_agent

    AGENT_VO_AVAILABLE = True
except (ImportError, OSError):
    AgentOfficeClient = None  # type: ignore[assignment]
    AgentSession = Any  # type: ignore[assignment,misc]
    _vo_track_agent = None
    AGENT_VO_AVAILABLE = False

DEFAULT_PROJECT_NAME = "role_scout"
DEFAULT_PROJECT_PATH = str(Path(__file__).resolve().parent.parent)


class NoOpAgentSession:
    """Drop-in no-op replacement for `agent_vo.AgentSession`."""

    def start(self, summary: str = "") -> bool:
        return False

    def thinking(self, summary: str, payload: dict[str, Any] | None = None) -> bool:
        return False

    def log(
        self,
        summary: str,
        payload: dict[str, Any] | None = None,
        status: str = "working",
    ) -> bool:
        return False

    def waiting(self, summary: str) -> bool:
        return False

    def error(self, message: str, payload: dict[str, Any] | None = None) -> bool:
        return False

    def stop(self, summary: str = "") -> bool:
        return False

    @contextmanager
    def tool(
        self,
        tool_name: str,
        args: dict[str, Any] | None = None,
        summary: str | None = None,
    ) -> Iterator[None]:
        yield


def is_vo_enabled(enabled: bool = True) -> bool:
    """Return True if Agent Virtual Office reporting is enabled and available."""
    if not enabled or not AGENT_VO_AVAILABLE:
        return False
    env_flag = os.environ.get("AGENT_VO_ENABLED", "1").strip().lower()
    return env_flag not in {"0", "false", "no", "off"}


@contextmanager
def track_job_agent(
    name: str,
    *,
    model: str | None = None,
    project: str = DEFAULT_PROJECT_NAME,
    project_path: str | None = None,
    agent_id: str | None = None,
    client: Any | None = None,
    metadata: dict[str, Any] | None = None,
    enabled: bool = True,
) -> Iterator[Any]:
    """Context manager yielding an `AgentSession` (or `NoOpAgentSession` if unavailable)."""
    if not is_vo_enabled(enabled) or _vo_track_agent is None:
        yield NoOpAgentSession()
        return

    with _vo_track_agent(
        name=name,
        project=project,
        project_path=project_path or DEFAULT_PROJECT_PATH,
        model=model,
        agent_id=agent_id,
        client=client,
        metadata=metadata,
    ) as session:
        yield session

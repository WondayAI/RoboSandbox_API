"""The four model-facing tools, their JSON schemas and their call trace."""

from __future__ import annotations

import time
from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class ToolSpec:
    """Model-visible JSON-schema declaration for one Robot Harness tool."""

    name: str
    description: str
    input_schema: dict[str, Any]


@dataclass
class ToolOutput:
    """Structured result returned by executing one Robot Harness tool."""

    tool_name: str
    ok: bool
    data: dict[str, Any]
    images: list[bytes] = field(default_factory=list)
    latency_ms: float = 0.0


class RobotHarnessTools(ABC):
    """Implement the robot operations in an adapter. The harness owns finish()."""

    def __init__(self) -> None:
        self.step_count = 0
        self.env_done: bool = False
        self.agent_finished: bool = False
        self.finish_status: str | None = None
        self.finish_summary: str = ""
        self.step_rewards: list[float] = []
        self._tool_trace: list[dict[str, Any]] = []

    @abstractmethod
    def describe_robot(self) -> ToolOutput: ...

    @abstractmethod
    def observe(self, *, cameras: Sequence[str] | None = None) -> ToolOutput: ...

    @abstractmethod
    def act(
        self,
        *,
        action: Mapping[str, Sequence[float]] | None = None,
        delta: Mapping[str, Sequence[float]] | None = None,
        steps: int = 1,
    ) -> ToolOutput: ...

    @property
    def tool_trace(self) -> list[dict[str, Any]]:
        return list(self._tool_trace)

    def declarations(self) -> tuple[ToolSpec, ...]:
        """Return model-visible tool declarations for the 4 basic robot tools."""
        return (
            ToolSpec(
                name="describe_robot",
                description=(
                    "Inspect the robot embodiment, available cameras, action mode (ee/joint), "
                    "action and observation signatures with units and frames, and current state."
                ),
                input_schema={
                    "type": "object",
                    "properties": {},
                    "required": [],
                },
            ),
            ToolSpec(
                name="observe",
                description=(
                    "Capture the latest RGB camera views and proprioceptive robot state from "
                    "the environment."
                ),
                input_schema={
                    "type": "object",
                    "properties": {
                        "cameras": {
                            "type": "array",
                            "items": {"type": "string"},
                            "description": "Optional list of camera names to include.",
                        }
                    },
                    "required": [],
                },
            ),
            ToolSpec(
                name="act",
                description=(
                    "Execute a robot control action in the environment. Provide either `delta` "
                    "(relative change added to current state, recommended for small adjustments) "
                    "or `action` (absolute target values) keyed by the robot's action keys "
                    "from describe_robot(). Omitted keys hold their current values."
                ),
                input_schema={
                    "type": "object",
                    "properties": {
                        "delta": {
                            "type": "object",
                            "description": (
                                "Mapping of action key -> list of float offsets added to current state."
                            ),
                        },
                        "action": {
                            "type": "object",
                            "description": (
                                "Mapping of action key -> list of absolute float target values."
                            ),
                        },
                        "steps": {
                            "type": "integer",
                            "description": "Number of consecutive control steps to execute (1-8).",
                            "default": 1,
                        },
                    },
                    "required": [],
                },
            ),
            ToolSpec(
                name="finish",
                description=(
                    "Declare that the task is finished (or cannot proceed) and stop the episode."
                ),
                input_schema={
                    "type": "object",
                    "properties": {
                        "status": {
                            "type": "string",
                            "enum": ["completed", "failed"],
                            "description": "Whether the agent believes the task succeeded.",
                            "default": "completed",
                        },
                        "summary": {
                            "type": "string",
                            "description": "Brief summary of what was accomplished.",
                            "default": "",
                        },
                    },
                    "required": ["status"],
                },
            ),
        )

    def finish(self, *, status: str = "completed", summary: str = "") -> ToolOutput:
        t0 = time.perf_counter()
        self.agent_finished = True
        self.finish_status = str(status or "completed")
        self.finish_summary = str(summary or "")
        return ToolOutput(
            tool_name="finish",
            ok=True,
            data={
                "accepted": True,
                "status": self.finish_status,
                "summary": self.finish_summary,
                "step_count": self.step_count,
            },
            latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
        )

    def execute(self, name: str, arguments: Mapping[str, Any] | None = None) -> ToolOutput:
        """Dispatch a tool call by name and record structured trace telemetry."""
        args = dict(arguments or {})
        if name == "describe_robot":
            out = self.describe_robot()
        elif name == "observe":
            out = self.observe(cameras=args.get("cameras"))
        elif name == "act":
            out = self.act(
                action=args.get("action"),
                delta=args.get("delta"),
                steps=args.get("steps", 1),
            )
        elif name == "finish":
            out = self.finish(
                status=str(args.get("status", "completed")),
                summary=str(args.get("summary", "")),
            )
        else:
            out = ToolOutput(
                tool_name=name,
                ok=False,
                data={
                    "error": (
                        f"Unknown tool {name!r}. Available tools: "
                        "describe_robot, observe, act, finish."
                    )
                },
            )
        self._tool_trace.append(
            {
                "tool": name,
                "args": args,
                "ok": out.ok,
                "num_images": len(out.images),
                "latency_ms": out.latency_ms,
                "error": out.data.get("error") if not out.ok else None,
            }
        )
        return out

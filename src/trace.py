"""Tool-call trace recording for CrewAI agent runs."""

import json

from crewai.events.event_bus import crewai_event_bus
from crewai.events.types.tool_usage_events import ToolUsageFinishedEvent


class ToolTrace:
    """Collect one case's CrewAI tool calls with a stable schema.

    One instance per case, so no module-level state is needed.
    """

    def __init__(self):
        self.steps: list[dict] = []

    def record_event(self, event: ToolUsageFinishedEvent) -> None:
        """Append one finished tool call from a ToolUsageFinishedEvent."""
        args = event.tool_args
        if not isinstance(args, str):
            args = json.dumps(args, default=str)
        self.steps.append(
            {
                "step": len(self.steps),
                "tool": event.tool_name,
                "args": args,
                "result": str(event.output),
            }
        )

    def as_json(self) -> str:
        """Serialise recorded steps for the response CSV."""
        return json.dumps(self.steps, default=str)

    def __len__(self) -> int:
        return len(self.steps)


CURRENT_TRACE: ToolTrace | None = None


def set_current_trace(trace: ToolTrace) -> None:
    """Set the trace that the event bus handler records into."""
    global CURRENT_TRACE
    CURRENT_TRACE = trace


def _on_tool_finished(source, event: ToolUsageFinishedEvent) -> None:
    """Event-bus handler: route finished tool calls to the active trace."""
    if CURRENT_TRACE is not None:
        CURRENT_TRACE.record_event(event)


def register_trace_listener() -> None:
    """Register the tool-usage listener on the shared bus. Call once per process."""
    crewai_event_bus.register_handler(ToolUsageFinishedEvent, _on_tool_finished)

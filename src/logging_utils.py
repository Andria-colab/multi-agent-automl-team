"""Run logging for the agent pipeline.

The assignment asks for an *execution log showing the conversation / thought
process of the agents*. ``RunLogger`` is that artifact generator: every agent
thought, tool call, tool result, and handoff is mirrored to the console (so a
human watching the run sees the "conversation") and appended to a Markdown
transcript at ``outputs/execution_log.md``.
"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any


def _stamp() -> str:
    return datetime.now().strftime("%H:%M:%S")


def _short(value: Any, limit: int = 1500) -> str:
    """Render a tool result compactly for the log."""
    if isinstance(value, (dict, list)):
        text = json.dumps(value, indent=2, default=str)
    else:
        text = str(value)
    if len(text) > limit:
        text = text[:limit] + f"\n... [truncated, {len(text)} chars total]"
    return text


class RunLogger:
    def __init__(self, log_path: Path):
        self.log_path = log_path
        self.lines: list[str] = []
        self._write_header()

    # --- internal helpers --------------------------------------------------
    def _emit(self, console: str, markdown: str) -> None:
        print(console)
        self.lines.append(markdown)
        # Flush eagerly so a crash mid-run still leaves a usable transcript.
        self.log_path.write_text("\n".join(self.lines) + "\n", encoding="utf-8")

    def _write_header(self) -> None:
        self.lines.append("# Execution Log — Multi-Agent AutoML Team\n")
        self.lines.append(
            f"_Run started {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}_\n"
        )

    # --- public API --------------------------------------------------------
    def banner(self, agent: str, role: str) -> None:
        self._emit(
            console=f"\n{'='*70}\n  {agent} — {role}\n{'='*70}",
            markdown=f"\n---\n\n## {agent} — {role}\n",
        )

    def info(self, message: str) -> None:
        self._emit(console=f"[{_stamp()}] {message}", markdown=f"> {message}\n")

    def thought(self, agent: str, text: str) -> None:
        text = text.strip()
        if not text:
            return
        self._emit(
            console=f"\n💭 [{agent}] {text}",
            markdown=f"**💭 {agent} (reasoning):** {text}\n",
        )

    def tool_call(self, agent: str, name: str, args: dict) -> None:
        arg_str = ", ".join(f"{k}={v!r}" for k, v in args.items()) if args else ""
        self._emit(
            console=f"  🔧 [{agent}] call → {name}({arg_str})",
            markdown=f"- **🔧 tool call** `{name}({arg_str})`",
        )

    def tool_result(self, agent: str, name: str, result: Any) -> None:
        rendered = _short(result)
        self._emit(
            console=f"  📤 [{agent}] {name} → {rendered}",
            markdown=f"  - **📤 result:**\n\n    ```json\n    "
            + rendered.replace("\n", "\n    ")
            + "\n    ```\n",
        )

    def final(self, agent: str, summary: str) -> None:
        self._emit(
            console=f"\n📋 [{agent}] HANDOFF SUMMARY:\n{summary}\n",
            markdown=f"\n**📋 {agent} — handoff summary:**\n\n{summary}\n",
        )

    def error(self, message: str) -> None:
        self._emit(console=f"❌ {message}", markdown=f"> ❌ **{message}**\n")

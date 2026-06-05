"""Shared, mutable DataFrame state passed between tools.

The LLM never holds the DataFrame itself — it only references columns by name
and chooses strategies. The actual data lives here, in a ``DataState`` object
that the tool functions read from and write to. Each agent owns one
``DataState``; the orchestrator hands the saved CSV from one agent to the next.

``DataState`` also keeps an ``audit`` trail: a human-readable list of the
concrete operations that were applied. The final report is built from these.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd


class DataState:
    def __init__(self, df: pd.DataFrame):
        self.df = df
        self.audit: list[str] = []

    @classmethod
    def from_csv(cls, path: Path) -> "DataState":
        return cls(pd.read_csv(path))

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self.df.to_csv(path, index=False)

    def record(self, message: str) -> None:
        """Append a concrete operation to the audit trail."""
        self.audit.append(message)

    # --- convenience views -------------------------------------------------
    @property
    def shape(self) -> tuple[int, int]:
        return self.df.shape

    @property
    def columns(self) -> list[str]:
        return list(self.df.columns)

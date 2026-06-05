"""Final report generator: Raw Data -> Final Model Metrics.

Renders a single Markdown document summarising the whole pipeline run: the raw
input, what each agent decided, and the final model performance. Built from the
``PipelineContext`` accumulated by ``main.py``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path


@dataclass
class StageRecord:
    summary: str = ""
    audit: list[str] = field(default_factory=list)
    shape: tuple[int, int] = (0, 0)
    columns: list[str] = field(default_factory=list)


@dataclass
class PipelineContext:
    mode: str = ""
    model_name: str = ""
    target: str = ""
    raw_shape: tuple[int, int] = (0, 0)
    raw_columns: list[str] = field(default_factory=list)
    cleaner: StageRecord = field(default_factory=StageRecord)
    engineer: StageRecord = field(default_factory=StageRecord)
    trainer_summary: str = ""
    executions: list[dict] = field(default_factory=list)


def _shape(s: tuple[int, int]) -> str:
    return f"{s[0]} rows × {s[1]} columns"


def _bullets(items: list[str]) -> str:
    return "\n".join(f"- {x}" for x in items) if items else "_(none)_"


def _metrics_table(executions: list[dict]) -> str:
    runs = [e for e in executions if e.get("metrics")]
    if not runs:
        return "_No metrics were captured._"
    keys = ["accuracy", "precision", "recall", "f1"]
    header = "| Iteration | " + " | ".join(k.title() for k in keys) + " | Code |"
    sep = "|" + "---|" * (len(keys) + 2)
    rows = []
    for e in runs:
        m = e["metrics"]
        cells = " | ".join(str(m.get(k, "—")) for k in keys)
        rows.append(f"| {e['step']} | {cells} | `{e.get('code_path','')}` |")
    return "\n".join([header, sep, *rows])


def generate(ctx: PipelineContext, out_path: Path) -> None:
    runs = [e for e in ctx.executions if e.get("metrics")]
    best = max(runs, key=lambda e: e["metrics"].get("accuracy", 0), default=None)
    best_line = (
        f"**Best model — accuracy {best['metrics'].get('accuracy')}, "
        f"F1 {best['metrics'].get('f1')}** (iteration {best['step']})."
        if best
        else "_No successful training run captured._"
    )

    doc = f"""# Final Report — Multi-Agent AutoML Team

_Generated {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}_

**Decision engine:** {ctx.mode}
**Target label:** `{ctx.target}`

This dataset was processed by a sequential team of three autonomous LLM agents.
Each agent reasoned about the data using its own tools and handed a structured
report to the next.

---

## 0. Raw Data

- **Shape:** {_shape(ctx.raw_shape)}
- **Columns:** {', '.join(f'`{c}`' for c in ctx.raw_columns)}

---

## 1. The Auditor — Data Cleaner

**Operations applied:**
{_bullets(ctx.cleaner.audit)}

**Result:** {_shape(ctx.cleaner.shape)} → `clean_data.csv`

> {ctx.cleaner.summary.strip().replace(chr(10), chr(10) + '> ')}

---

## 2. The Architect — Feature Engineer

**Operations applied:**
{_bullets(ctx.engineer.audit)}

**Result:** {_shape(ctx.engineer.shape)} → `engineered_data.csv`
**Final features:** {', '.join(f'`{c}`' for c in ctx.engineer.columns)}

> {ctx.engineer.summary.strip().replace(chr(10), chr(10) + '> ')}

---

## 3. The Coder — Model Trainer (XGBoost + feedback loop)

The trainer generated and executed Python code, read the metrics, and iterated
on the hyperparameters.

{_metrics_table(ctx.executions)}

{best_line}

> {ctx.trainer_summary.strip().replace(chr(10), chr(10) + '> ')}

---

## Summary: Raw → Final

| Stage | Shape | Artifact |
|---|---|---|
| Raw data | {_shape(ctx.raw_shape)} | `data/raw_data.csv` |
| After cleaning | {_shape(ctx.cleaner.shape)} | `outputs/clean_data.csv` |
| After feature engineering | {_shape(ctx.engineer.shape)} | `outputs/engineered_data.csv` |
| Final model | — | {best_line} |

_Full agent conversation: see `outputs/execution_log.md`._
"""
    out_path.write_text(doc, encoding="utf-8")

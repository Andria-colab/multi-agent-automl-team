"""Tool implementations and their Gemini function declarations.

Each agent is given a focused toolbox:

* The Data Cleaner gets ``inspect_metadata``, ``get_column_stats``,
  ``impute_missing`` and ``drop_column``.
* The Feature Engineer gets ``create_interaction``, ``encode_categorical``,
  ``correlation_analysis`` and ``select_top_features``.
* The Model Trainer gets ``execute_python_code``.

All data tools operate on a shared :class:`~src.data_state.DataState`; the LLM
only ever passes column names, strategies and expressions — never the data
itself. Every tool returns a JSON-serialisable value that is fed straight back
into the model so it can decide what to do next.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from google.genai import types

from . import config
from .agent_core import ToolSpec
from .data_state import DataState


# --- schema helpers ---------------------------------------------------------
def _obj(properties: dict, required: list[str] | None = None) -> types.Schema:
    return types.Schema(
        type=types.Type.OBJECT, properties=properties, required=required or []
    )


def _str(desc: str, enum: list[str] | None = None) -> types.Schema:
    return types.Schema(type=types.Type.STRING, description=desc, enum=enum)


def _int(desc: str) -> types.Schema:
    return types.Schema(type=types.Type.INTEGER, description=desc)


def _decl(
    name: str, description: str, parameters: types.Schema | None = None
) -> types.FunctionDeclaration:
    # parameters=None declares a no-argument tool (preferred over an empty
    # object schema, which some Gemini versions reject).
    return types.FunctionDeclaration(
        name=name, description=description, parameters=parameters
    )


def _is_numeric(series: pd.Series) -> bool:
    return pd.api.types.is_numeric_dtype(series)


# ===========================================================================
# Agent 1 — The Data Cleaner ("The Auditor")
# ===========================================================================
def build_cleaner_tools(state: DataState) -> list[ToolSpec]:
    def inspect_metadata() -> dict:
        """Return shape, dtypes and null counts for the whole frame."""
        df = state.df
        n = len(df)
        return {
            "shape": {"rows": int(df.shape[0]), "columns": int(df.shape[1])},
            "columns": list(df.columns),
            "dtypes": {c: str(t) for c, t in df.dtypes.items()},
            "null_counts": {c: int(df[c].isna().sum()) for c in df.columns},
            "null_pct": {
                c: round(float(df[c].isna().mean() * 100), 1) for c in df.columns
            },
            "n_duplicate_rows": int(df.duplicated().sum()),
        }

    def get_column_stats(col: str) -> dict:
        """Return distribution / unique-value stats for one column."""
        df = state.df
        if col not in df.columns:
            return {"error": f"column '{col}' not found"}
        s = df[col]
        n = len(s)
        n_unique = int(s.nunique(dropna=True))
        out: dict[str, Any] = {
            "column": col,
            "dtype": str(s.dtype),
            "missing": int(s.isna().sum()),
            "missing_pct": round(float(s.isna().mean() * 100), 1),
            "n_unique": n_unique,
            "cardinality_ratio": round(n_unique / n, 3) if n else 0.0,
            "high_cardinality": bool(n and n_unique / n > 0.5),
        }
        if _is_numeric(s):
            out["kind"] = "numeric"
            desc = s.describe()
            out["stats"] = {
                k: round(float(v), 3) for k, v in desc.to_dict().items()
            }
            out["median"] = round(float(s.median()), 3)
        else:
            out["kind"] = "categorical"
            out["top_values"] = {
                str(k): int(v) for k, v in s.value_counts().head(10).items()
            }
        return out

    def impute_missing(col: str, strategy: str) -> dict:
        """Fill missing values in ``col`` using mean, median or mode."""
        df = state.df
        if col not in df.columns:
            return {"error": f"column '{col}' not found"}
        strategy = strategy.lower().strip()
        before = int(df[col].isna().sum())
        if before == 0:
            return {"info": f"'{col}' has no missing values; nothing to impute."}
        if strategy in ("mean", "median") and not _is_numeric(df[col]):
            return {
                "error": f"strategy '{strategy}' requires a numeric column; "
                f"'{col}' is {df[col].dtype}. Use 'mode' instead."
            }
        if strategy == "mean":
            value = float(df[col].mean())
        elif strategy == "median":
            value = float(df[col].median())
        elif strategy == "mode":
            value = df[col].mode(dropna=True).iloc[0]
            value = value.item() if hasattr(value, "item") else value  # JSON-safe
        else:
            return {"error": f"unknown strategy '{strategy}' (use mean/median/mode)"}
        df[col] = df[col].fillna(value)
        msg = f"Imputed {before} missing value(s) in '{col}' with {strategy} ({value})."
        state.record(msg)
        return {"filled": before, "fill_value": value, "message": msg}

    def drop_column(col: str) -> dict:
        """Remove an unusable column from the frame."""
        df = state.df
        if col not in df.columns:
            return {"error": f"column '{col}' not found"}
        state.df = df.drop(columns=[col])
        msg = f"Dropped column '{col}'."
        state.record(msg)
        return {"dropped": col, "remaining_columns": list(state.df.columns)}

    return [
        ToolSpec(
            "inspect_metadata",
            _decl(
                "inspect_metadata",
                "Inspect the dataset: returns shape, per-column dtypes, null "
                "counts, null percentages and duplicate-row count. Call this "
                "first to audit data quality.",
            ),
            inspect_metadata,
        ),
        ToolSpec(
            "get_column_stats",
            _decl(
                "get_column_stats",
                "Return distribution or unique-value statistics for a single "
                "column (mean/median/std/min/max for numeric; top value counts "
                "and cardinality for categorical).",
                _obj({"col": _str("the column to profile")}, ["col"]),
            ),
            get_column_stats,
        ),
        ToolSpec(
            "impute_missing",
            _decl(
                "impute_missing",
                "Fill missing (NaN) values in a column using a strategy of "
                "'mean', 'median' or 'mode'.",
                _obj(
                    {
                        "col": _str("the column to impute"),
                        "strategy": _str(
                            "imputation strategy", enum=["mean", "median", "mode"]
                        ),
                    },
                    ["col", "strategy"],
                ),
            ),
            impute_missing,
        ),
        ToolSpec(
            "drop_column",
            _decl(
                "drop_column",
                "Permanently remove a column that is unusable (e.g. an ID, "
                "free text, or a column that is mostly missing).",
                _obj({"col": _str("the column to drop")}, ["col"]),
            ),
            drop_column,
        ),
    ]


# ===========================================================================
# Agent 2 — The Feature Engineer ("The Architect")
# ===========================================================================
def build_engineer_tools(state: DataState, target: str) -> list[ToolSpec]:
    def create_interaction(new_column: str, expression: str) -> dict:
        """Create ``new_column`` from an arithmetic ``expression`` over existing
        columns, e.g. expression='Fare / (SibSp + Parch + 1)'."""
        df = state.df
        try:
            series = df.eval(expression, engine="python")
        except Exception as exc:
            return {"error": f"could not evaluate expression: {type(exc).__name__}: {exc}"}
        series = pd.Series(series, index=df.index).replace([np.inf, -np.inf], np.nan)
        n_bad = int(series.isna().sum())
        if n_bad:
            # Repair artefacts (e.g. divide-by-zero) with the column median so a
            # single edge case does not poison the new feature.
            series = series.fillna(series.median())
        df[new_column] = series
        msg = f"Created feature '{new_column}' = {expression}"
        if n_bad:
            msg += f" (repaired {n_bad} inf/NaN value(s) with the median)"
        state.record(msg)
        return {
            "new_column": new_column,
            "expression": expression,
            "sample": [round(float(v), 3) for v in series.head(5).tolist()],
            "message": msg,
        }

    def encode_categorical(col: str, method: str) -> dict:
        """One-hot or label encode a categorical column."""
        df = state.df
        if col not in df.columns:
            return {"error": f"column '{col}' not found"}
        method = method.lower().strip()
        if method in ("onehot", "one-hot", "one_hot"):
            dummies = pd.get_dummies(df[col], prefix=col, drop_first=True).astype(int)
            state.df = pd.concat([df.drop(columns=[col]), dummies], axis=1)
            new_cols = list(dummies.columns)
            msg = (
                f"One-hot encoded '{col}' into {new_cols} "
                f"(drop_first=True to avoid collinearity)."
            )
            state.record(msg)
            return {"method": "onehot", "new_columns": new_cols, "message": msg}
        elif method == "label":
            codes = df[col].astype("category")
            mapping = dict(enumerate(codes.cat.categories))
            df[col] = codes.cat.codes
            msg = f"Label-encoded '{col}' (codes {mapping})."
            state.record(msg)
            return {"method": "label", "mapping": {int(k): str(v) for k, v in mapping.items()}, "message": msg}
        return {"error": f"unknown method '{method}' (use 'onehot' or 'label')"}

    def correlation_analysis(target_col: str | None = None) -> dict:
        """Report absolute correlation of every numeric feature with the target."""
        df = state.df
        tgt = target_col or target
        if tgt not in df.columns:
            return {"error": f"target '{tgt}' not found"}
        numeric = df.select_dtypes(include=[np.number])
        if tgt not in numeric.columns:
            return {"error": f"target '{tgt}' is not numeric; encode it first."}
        corr = numeric.corr()[tgt].drop(tgt).abs().fillna(0.0).sort_values(ascending=False)
        non_numeric = [c for c in df.columns if c not in numeric.columns]
        return {
            "target": tgt,
            "abs_correlation": {c: round(float(v), 4) for c, v in corr.items()},
            "non_numeric_excluded": non_numeric,
            "note": "Non-numeric columns are excluded; encode them to include them.",
        }

    def select_top_features(k: int, target_col: str | None = None) -> dict:
        """Keep only the ``k`` features most correlated with the target (plus the
        target itself); drop the rest."""
        df = state.df
        tgt = target_col or target
        k = int(k)
        if tgt not in df.columns:
            return {"error": f"target '{tgt}' not found"}
        numeric = df.select_dtypes(include=[np.number])
        if tgt not in numeric.columns:
            return {"error": f"target '{tgt}' is not numeric; encode it first."}
        corr = numeric.corr()[tgt].drop(tgt).abs().fillna(0.0).sort_values(ascending=False)
        keep = list(corr.head(k).index) + [tgt]
        dropped = [c for c in df.columns if c not in keep]
        state.df = df[keep]
        msg = f"Selected top {k} features {list(corr.head(k).index)}; dropped {dropped}."
        state.record(msg)
        return {
            "kept": keep,
            "dropped": dropped,
            "ranking": {c: round(float(v), 4) for c, v in corr.head(k).items()},
            "message": msg,
        }

    return [
        ToolSpec(
            "create_interaction",
            _decl(
                "create_interaction",
                "Create a new engineered feature from an arithmetic expression "
                "over existing numeric columns. Provide the new column name and "
                "the expression, e.g. new_column='FarePerPerson', "
                "expression='Fare / (SibSp + Parch + 1)'.",
                _obj(
                    {
                        "new_column": _str("name of the feature to create"),
                        "expression": _str(
                            "arithmetic expression over existing column names"
                        ),
                    },
                    ["new_column", "expression"],
                ),
            ),
            create_interaction,
        ),
        ToolSpec(
            "encode_categorical",
            _decl(
                "encode_categorical",
                "Encode a categorical column. method='onehot' creates dummy "
                "columns (good for nominal categories); method='label' maps "
                "categories to integers (good for ordinal/high-cardinality).",
                _obj(
                    {
                        "col": _str("the categorical column to encode"),
                        "method": _str("encoding method", enum=["onehot", "label"]),
                    },
                    ["col", "method"],
                ),
            ),
            encode_categorical,
        ),
        ToolSpec(
            "correlation_analysis",
            _decl(
                "correlation_analysis",
                "Compute the absolute correlation of each numeric feature with "
                "the target label, to see which features carry signal.",
                _obj({"target_col": _str("target column (optional; defaults to the dataset label)")}),
            ),
            correlation_analysis,
        ),
        ToolSpec(
            "select_top_features",
            _decl(
                "select_top_features",
                "Reduce the feature set to the k columns most correlated with "
                "the target (plus the target). Removes redundant / weak features.",
                _obj(
                    {
                        "k": _int("number of features to keep"),
                        "target_col": _str("target column (optional)"),
                    },
                    ["k"],
                ),
            ),
            select_top_features,
        ),
    ]


# ===========================================================================
# Agent 3 — The Model Trainer ("The Coder")
# ===========================================================================
class ExecutionRecorder:
    """Runs LLM-generated Python in a subprocess and records each execution.

    The generated code is expected to print a line ``METRICS: {json}`` so the
    agent (and the report) can read the model's performance back.
    """

    def __init__(self, code_dir: Path):
        self.code_dir = code_dir
        self.code_dir.mkdir(parents=True, exist_ok=True)
        self.executions: list[dict] = []

    @staticmethod
    def _parse_metrics(stdout: str) -> dict | None:
        metrics = None
        for line in stdout.splitlines():
            line = line.strip()
            if line.startswith("METRICS:"):
                try:
                    metrics = json.loads(line[len("METRICS:"):].strip())
                except json.JSONDecodeError:
                    pass
        return metrics

    def execute_python_code(self, code: str) -> dict:
        step = len(self.executions) + 1
        path = self.code_dir / f"train_step_{step}.py"
        path.write_text(code, encoding="utf-8")
        try:
            proc = subprocess.run(
                [sys.executable, str(path)],
                capture_output=True,
                text=True,
                cwd=str(config.BASE_DIR),
                timeout=240,
            )
            stdout, stderr, rc = proc.stdout, proc.stderr, proc.returncode
        except subprocess.TimeoutExpired:
            stdout, stderr, rc = "", "Execution timed out after 240s.", -1

        metrics = self._parse_metrics(stdout)
        record = {
            "step": step,
            "code_path": str(path.relative_to(config.BASE_DIR)),
            "code": code,
            "returncode": rc,
            "stdout": stdout,
            "stderr": stderr,
            "metrics": metrics,
        }
        self.executions.append(record)
        # Return a compact view to the model (full code already in its history).
        return {
            "step": step,
            "returncode": rc,
            "stdout": stdout[-4000:],
            "stderr": stderr[-2000:],
            "parsed_metrics": metrics,
        }


def build_trainer_tools(recorder: ExecutionRecorder) -> list[ToolSpec]:
    return [
        ToolSpec(
            "execute_python_code",
            _decl(
                "execute_python_code",
                "Execute a string of Python code and return its stdout, stderr "
                "and exit code. Use this to train and evaluate the model. Your "
                "code MUST print a line exactly like "
                "'METRICS: {\"accuracy\": 0.81, \"f1\": 0.78, \"recall\": 0.74}' "
                "so the results can be read back.",
                _obj({"code": _str("the Python source code to run")}, ["code"]),
            ),
            recorder.execute_python_code,
        )
    ]

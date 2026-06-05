"""Agent definitions: system prompts and offline (no-API-key) policies.

The system prompts are what give each agent its personality and *creative
control*: they describe the role and the available tools, but they deliberately
do NOT hardcode the decisions ("always drop X", "always use 100 trees"). The
model must inspect the data with its tools and decide for itself.

The offline policies mirror the same behaviour deterministically so the whole
pipeline can be demonstrated without a Gemini API key. They branch on the real
tool outputs already in the conversation history, so even the offline run is
data-reactive rather than a blind replay.
"""

from __future__ import annotations

from typing import Callable

import pandas as pd

from . import config
from .agent_core import LLMResponse, ToolCall
from .data_state import DataState
from .tools import ExecutionRecorder


# ===========================================================================
# System prompts (used by the real Gemini brain)
# ===========================================================================
CLEANER_PROMPT = """\
You are THE AUDITOR, the Data Cleaner on an autonomous data-science team.

Your job: make a raw CSV technically sound before any modelling. You decide
what to do — nothing is pre-scripted. Reason about the data you actually see.

Workflow:
1. ALWAYS call inspect_metadata first to see shape, dtypes and null counts.
2. Use get_column_stats on suspicious columns to judge cardinality, type
   correctness and distribution.
3. Then act with your judgement:
   - drop_column for unusable columns (unique IDs, free text, columns that are
     overwhelmingly missing).
   - impute_missing for columns worth keeping that have NaNs. Pick mean, median
     or mode based on the column's type and distribution (median resists
     outliers; mode suits categoricals).
   Do NOT impute or drop blindly — justify each choice from the stats.
4. Never drop or alter the target label column '{target}'.

When the data is clean, STOP calling tools and reply with a short plain-text
summary of exactly what you changed and why (e.g. "I dropped Cabin because it
was 77% missing, and imputed Age with the median"). That summary is your
handoff to the Feature Engineer.
"""

ENGINEER_PROMPT = """\
You are THE ARCHITECT, the Feature Engineer on an autonomous data-science team.

You receive a cleaned dataset. Your job: maximise information density so the
model has the strongest possible signal. The target label is '{target}'.

Tools and how to think:
- create_interaction: invent NEW features from arithmetic on existing columns
  using domain logic (e.g. a ratio, a sum, a per-capita figure). Create at
  least one genuinely useful feature.
- encode_categorical: turn text categories into numbers. Use 'onehot' for
  nominal categories and 'label' for ordinal or high-cardinality ones. The
  model and the correlation tool only understand numbers, so encode before
  analysing correlation.
- correlation_analysis: see which features actually relate to the target.
- select_top_features: drop weak/redundant features and keep the k most
  predictive ones (plus the target). Choose k sensibly given how many useful
  features exist.

Decide the strategy yourself. When finished, STOP calling tools and reply with
a short plain-text summary of your strategy — which features you engineered,
how you encoded, and which you kept/removed and why. That is your handoff to
the Model Trainer.
"""

TRAINER_PROMPT = """\
You are THE CODER, the Model Trainer on an autonomous data-science team.

You do NOT have data tools — you WRITE Python and run it with
execute_python_code. The engineered dataset is a CSV at:
    {data_path}
The target label column is '{target}'. All feature columns are numeric.

Your loop (this feedback loop is the point of your role):
1. Write Python that: loads the CSV, splits into train/test, trains an XGBoost
   classifier (xgboost.XGBClassifier), evaluates on the test set, and prints a
   line EXACTLY of the form:
       METRICS: {{"accuracy": 0.0, "precision": 0.0, "recall": 0.0, "f1": 0.0}}
   Run it with execute_python_code.
2. READ the metrics from stdout. Decide: is this good enough? Judge it yourself
   from the numbers and the difficulty of the data.
3. If NOT good enough, write NEW code with different hyperparameters
   (e.g. max_depth, learning_rate, n_estimators, subsample) and run again.
   Iterate until the metrics plateau or are satisfactory (do at least one
   improvement attempt). Watch out for errors in stderr and fix your code.
4. When satisfied, STOP calling tools and reply with a short plain-text summary:
   the final metrics, how many iterations you ran, and what you tuned.

Always print the METRICS line so the results can be captured.
"""


# ===========================================================================
# Offline policy helpers
# ===========================================================================
def _count_model_turns(history: list[dict]) -> int:
    return sum(1 for e in history if e["role"] == "model")


def _collect_results(history: list[dict], tool_name: str) -> list[dict]:
    """Return every recorded result for ``tool_name``, oldest first."""
    out = []
    for event in history:
        if event["role"] == "tool":
            for r in event["results"]:
                if r["name"] == tool_name:
                    out.append(r["result"])
    return out


# ===========================================================================
# Offline policy: Data Cleaner
# ===========================================================================
def make_cleaner_policy(state: DataState) -> Callable[[list[dict]], LLMResponse]:
    target = config.TARGET_COLUMN

    def policy(history: list[dict]) -> LLMResponse:
        turn = _count_model_turns(history)

        if turn == 0:
            return LLMResponse(
                "Auditing the raw dataset before touching anything — I need the "
                "shape, dtypes and null counts first.",
                [ToolCall("inspect_metadata", {})],
            )

        if turn == 1:
            meta = _collect_results(history, "inspect_metadata")[-1]
            cols = meta["columns"]
            return LLMResponse(
                "Profiling every column to judge cardinality, type and "
                "missingness before deciding what to drop or impute.",
                [ToolCall("get_column_stats", {"col": c}) for c in cols],
            )

        if turn == 2:
            stats = {r["column"]: r for r in _collect_results(history, "get_column_stats")}
            calls: list[ToolCall] = []
            for col, st in stats.items():
                if col == target:
                    continue
                if st.get("missing_pct", 0) > 40:
                    calls.append(ToolCall("drop_column", {"col": col}))  # too empty
                elif st.get("high_cardinality"):
                    calls.append(ToolCall("drop_column", {"col": col}))  # ID / free text
                elif st.get("missing", 0) > 0:
                    strategy = "median" if st.get("kind") == "numeric" else "mode"
                    calls.append(
                        ToolCall("impute_missing", {"col": col, "strategy": strategy})
                    )
            return LLMResponse(
                "From the audit: dropping ID-like and mostly-empty columns, and "
                "imputing the salvageable ones (median for numeric, mode for "
                "categorical).",
                calls,
            )

        summary = (
            "Data audit complete. Actions taken:\n"
            + "\n".join(f"- {a}" for a in state.audit)
            + f"\nClean dataset shape: {state.shape[0]} rows x {state.shape[1]} columns. "
            "Handing the clean data to the Feature Engineer."
        )
        return LLMResponse(summary, [])

    return policy


# ===========================================================================
# Offline policy: Feature Engineer
# ===========================================================================
def make_engineer_policy(state: DataState, target: str) -> Callable[[list[dict]], LLMResponse]:
    def policy(history: list[dict]) -> LLMResponse:
        turn = _count_model_turns(history)
        df = state.df
        cols = set(df.columns)

        if turn == 0:
            calls: list[ToolCall] = []
            # Engineer interaction features where the inputs exist (Titanic logic).
            if {"SibSp", "Parch"} <= cols:
                calls.append(
                    ToolCall(
                        "create_interaction",
                        {"new_column": "FamilySize", "expression": "SibSp + Parch + 1"},
                    )
                )
            if {"Fare", "SibSp", "Parch"} <= cols:
                calls.append(
                    ToolCall(
                        "create_interaction",
                        {
                            "new_column": "FarePerPerson",
                            "expression": "Fare / (SibSp + Parch + 1)",
                        },
                    )
                )
            # Encode any remaining text columns (other than the target).
            for col in df.columns:
                if col == target:
                    continue
                if not pd.api.types.is_numeric_dtype(df[col]):
                    calls.append(
                        ToolCall("encode_categorical", {"col": col, "method": "onehot"})
                    )
            return LLMResponse(
                "Strategy: build domain ratios (family size and fare-per-person) "
                "and one-hot encode the nominal categoricals so every column is "
                "numeric and model-ready.",
                calls,
            )

        if turn == 1:
            return LLMResponse(
                "Checking how each engineered feature correlates with the target "
                "to find the real signal.",
                [ToolCall("correlation_analysis", {"target_col": target})],
            )

        if turn == 2:
            n_features = max(1, state.df.shape[1] - 1)
            k = min(8, n_features)
            return LLMResponse(
                f"Keeping the {k} most predictive features and dropping the rest "
                "to cut redundancy.",
                [ToolCall("select_top_features", {"k": k, "target_col": target})],
            )

        summary = (
            "Feature engineering complete. Strategy executed:\n"
            + "\n".join(f"- {a}" for a in state.audit)
            + f"\nFinal feature set ({state.shape[1]} columns): {state.columns}. "
            "Handing the engineered data to the Model Trainer."
        )
        return LLMResponse(summary, [])

    return policy


# ===========================================================================
# Offline policy: Model Trainer (with the feedback loop)
# ===========================================================================
def _training_code(target: str, params: dict) -> str:
    """Render a self-contained training script the offline trainer 'writes'."""
    param_str = ", ".join(f"{k}={v!r}" for k, v in params.items())
    return f'''\
import json, warnings
warnings.filterwarnings("ignore")
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import (accuracy_score, precision_score,
                             recall_score, f1_score)
from xgboost import XGBClassifier

df = pd.read_csv("outputs/engineered_data.csv")
TARGET = "{target}"
X = df.drop(columns=[TARGET])
y = df[TARGET]
avg = "binary" if y.nunique() == 2 else "macro"

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y)

model = XGBClassifier({param_str}, eval_metric="logloss", random_state=42)
model.fit(X_train, y_train)
pred = model.predict(X_test)

metrics = {{
    "accuracy": round(float(accuracy_score(y_test, pred)), 4),
    "precision": round(float(precision_score(y_test, pred, average=avg, zero_division=0)), 4),
    "recall": round(float(recall_score(y_test, pred, average=avg, zero_division=0)), 4),
    "f1": round(float(f1_score(y_test, pred, average=avg, zero_division=0)), 4),
}}
print("Trained XGBoost with params: {param_str}")
print("METRICS:", json.dumps(metrics))
'''


def make_trainer_policy(recorder: ExecutionRecorder, target: str) -> Callable[[list[dict]], LLMResponse]:
    baseline = {"n_estimators": 100, "max_depth": 3, "learning_rate": 0.1}
    tuned = {
        "n_estimators": 400,
        "max_depth": 4,
        "learning_rate": 0.05,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
    }

    def _latest_metrics() -> dict | None:
        for rec in reversed(recorder.executions):
            if rec.get("metrics"):
                return rec["metrics"]
        return None

    def policy(history: list[dict]) -> LLMResponse:
        turn = _count_model_turns(history)

        if turn == 0:
            return LLMResponse(
                "Writing a baseline XGBoost model with conservative defaults to "
                "establish a reference score.",
                [ToolCall("execute_python_code", {"code": _training_code(target, baseline)})],
            )

        if turn == 1:
            m = _latest_metrics() or {}
            acc = m.get("accuracy", 0.0)
            # Feedback decision: react to the baseline score.
            if acc >= 0.85:
                return LLMResponse(
                    f"Baseline accuracy is {acc} — already strong, so I'll stop "
                    "here.",
                    [],
                )
            return LLMResponse(
                f"Baseline accuracy is {acc}. Not satisfied — retraining with a "
                "deeper, regularised, lower-learning-rate model (more trees, "
                "subsampling) to try to improve.",
                [ToolCall("execute_python_code", {"code": _training_code(target, tuned)})],
            )

        # Final decision turn: compare the runs and report.
        runs = [r["metrics"] for r in recorder.executions if r.get("metrics")]
        best = max(runs, key=lambda d: d.get("accuracy", 0)) if runs else {}
        lines = [
            f"Iteration {i+1}: {r['metrics']}"
            for i, r in enumerate(recorder.executions)
            if r.get("metrics")
        ]
        summary = (
            "Model training complete after "
            f"{len(recorder.executions)} iteration(s) of the feedback loop.\n"
            + "\n".join(lines)
            + f"\nBest metrics: {best}. This is satisfactory for this dataset; "
            "terminating."
        )
        return LLMResponse(summary, [])

    return policy

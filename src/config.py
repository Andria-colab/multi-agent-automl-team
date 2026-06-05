"""Central configuration for the Multi-Agent AutoML Team.

Holds filesystem paths, the target column, the LLM model name, and the factory
that builds a Google Gemini client from an API key. Everything that the rest of
the system needs to know about *where things live* and *how to reach the LLM*
lives here so the agents themselves stay focused on reasoning.
"""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

# Load a local .env (if present) so GEMINI_API_KEY can be supplied without
# exporting it into the shell. Safe to call when no .env exists.
load_dotenv()

# --- Filesystem layout -----------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
OUTPUTS_DIR = BASE_DIR / "outputs"

RAW_CSV = DATA_DIR / "raw_data.csv"
CLEAN_CSV = OUTPUTS_DIR / "clean_data.csv"
ENGINEERED_CSV = OUTPUTS_DIR / "engineered_data.csv"

EXECUTION_LOG = OUTPUTS_DIR / "execution_log.md"
FINAL_REPORT = OUTPUTS_DIR / "final_report.md"
GENERATED_CODE_DIR = OUTPUTS_DIR / "generated_code"

# The supervised-learning label. It is an *input* to the system (a given), not
# a creative decision, so it is configurable but defaults to the Titanic label.
TARGET_COLUMN = os.environ.get("TARGET_COLUMN", "Survived")

# --- LLM configuration -----------------------------------------------------
# gemini-2.5-flash supports function calling and is fast/cheap, which suits an
# agent loop that makes many tool calls. Override with GEMINI_MODEL if desired.
MODEL_NAME = os.environ.get("GEMINI_MODEL", "gemini-2.5-flash")

# Slightly creative so the agents genuinely *reason* rather than echo a script,
# but low enough to stay grounded in the tool outputs they see.
TEMPERATURE = float(os.environ.get("GEMINI_TEMPERATURE", "0.4"))

# Safety rail on the agentic loop: how many model<->tool round trips an agent
# may take before we force it to stop.
MAX_STEPS = int(os.environ.get("AGENT_MAX_STEPS", "25"))


def get_api_key() -> str | None:
    """Return the Gemini API key from the environment, or None if absent."""
    return os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")


def make_client():
    """Build a google.genai Client, or return None when no API key is set.

    Returning None (instead of raising) lets the pipeline fall back to the
    offline deterministic brain so the system stays runnable for testing.
    """
    api_key = get_api_key()
    if not api_key:
        return None
    from google import genai  # imported lazily so offline runs need no network

    return genai.Client(api_key=api_key)


def ensure_dirs() -> None:
    """Create the output directories used across the pipeline."""
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    GENERATED_CODE_DIR.mkdir(parents=True, exist_ok=True)

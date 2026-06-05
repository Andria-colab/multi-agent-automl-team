"""Multi-Agent AutoML Team — orchestrator.

Runs the sequential handoff pipeline:

    raw_data.csv
        -> Agent 1 (The Auditor / Data Cleaner)   -> clean_data.csv
        -> Agent 2 (The Architect / Feature Eng.)  -> engineered_data.csv
        -> Agent 3 (The Coder / Model Trainer)     -> XGBoost + metrics
        -> final_report.md

If a GEMINI_API_KEY (or GOOGLE_API_KEY) is available the agents are driven by
Google Gemini and make their own decisions via function calling. Otherwise the
pipeline runs with the offline deterministic brain so it stays demonstrable.

Usage:
    python main.py                 # Gemini if a key is set, else offline
    python main.py --offline       # force the offline deterministic brain
    python main.py --target Survived
"""

from __future__ import annotations

import argparse

from src import agents, config, report
from src.agent_core import Agent, FakeBrain, GeminiBrain
from src.data_state import DataState
from src.logging_utils import RunLogger
from src.report import PipelineContext, StageRecord
from src.tools import (
    ExecutionRecorder,
    build_cleaner_tools,
    build_engineer_tools,
    build_trainer_tools,
)


def _make_brain(client, model_name, temperature, offline_policy):
    if client is not None:
        return GeminiBrain(client, model_name, temperature)
    return FakeBrain(offline_policy)


def main() -> None:
    parser = argparse.ArgumentParser(description="Multi-Agent AutoML Team")
    parser.add_argument("--offline", action="store_true", help="force offline brain")
    parser.add_argument("--target", default=config.TARGET_COLUMN, help="target label column")
    parser.add_argument("--model", default=config.MODEL_NAME, help="Gemini model id")
    args = parser.parse_args()

    target = args.target
    config.TARGET_COLUMN = target  # keep the shared default in sync
    config.ensure_dirs()

    client = None if args.offline else config.make_client()
    if client is not None:
        mode = f"Google Gemini function calling ({args.model})"
    else:
        reason = "forced via --offline" if args.offline else "no GEMINI_API_KEY found"
        mode = f"Offline deterministic brain ({reason})"

    logger = RunLogger(config.EXECUTION_LOG)
    logger.info(f"Decision engine: {mode}")
    logger.info(f"Target label: '{target}'")
    if client is None and not args.offline:
        logger.info(
            "Tip: set GEMINI_API_KEY in a .env file to let real LLM agents drive "
            "the pipeline."
        )

    ctx = PipelineContext(mode=mode, model_name=args.model, target=target)

    # ---- Agent 1: The Auditor (Data Cleaner) ------------------------------
    raw = DataState.from_csv(config.RAW_CSV)
    ctx.raw_shape, ctx.raw_columns = raw.shape, raw.columns
    cleaner = Agent(
        name="Agent 1 · The Auditor",
        role="Data Cleaner",
        system_instruction=agents.CLEANER_PROMPT.format(target=target),
        tools=build_cleaner_tools(raw),
        brain=_make_brain(client, args.model, config.TEMPERATURE, agents.make_cleaner_policy(raw)),
        logger=logger,
        max_steps=config.MAX_STEPS,
    )
    cleaner_summary = cleaner.run(
        f"Audit and clean the raw dataset (already loaded from "
        f"{config.RAW_CSV.name}). The target label is '{target}'. Begin your audit."
    )
    raw.save(config.CLEAN_CSV)
    logger.info(f"Saved {config.CLEAN_CSV.relative_to(config.BASE_DIR)} ({raw.shape[0]}x{raw.shape[1]})")
    ctx.cleaner = StageRecord(cleaner_summary, list(raw.audit), raw.shape, raw.columns)

    # ---- Agent 2: The Architect (Feature Engineer) ------------------------
    clean = DataState.from_csv(config.CLEAN_CSV)  # received as clean_data.csv
    engineer = Agent(
        name="Agent 2 · The Architect",
        role="Feature Engineer",
        system_instruction=agents.ENGINEER_PROMPT.format(target=target),
        tools=build_engineer_tools(clean, target),
        brain=_make_brain(client, args.model, config.TEMPERATURE, agents.make_engineer_policy(clean, target)),
        logger=logger,
        max_steps=config.MAX_STEPS,
    )
    engineer_summary = engineer.run(
        "The Data Cleaner handed off the clean dataset "
        f"({config.CLEAN_CSV.name}) with this report:\n\n{cleaner_summary}\n\n"
        f"Now engineer and select features. The target label is '{target}'."
    )
    clean.save(config.ENGINEERED_CSV)
    logger.info(
        f"Saved {config.ENGINEERED_CSV.relative_to(config.BASE_DIR)} "
        f"({clean.shape[0]}x{clean.shape[1]})"
    )
    ctx.engineer = StageRecord(engineer_summary, list(clean.audit), clean.shape, clean.columns)

    # ---- Agent 3: The Coder (Model Trainer) -------------------------------
    recorder = ExecutionRecorder(config.GENERATED_CODE_DIR)
    data_path = config.ENGINEERED_CSV.relative_to(config.BASE_DIR)
    trainer = Agent(
        name="Agent 3 · The Coder",
        role="Model Trainer",
        system_instruction=agents.TRAINER_PROMPT.format(data_path=data_path, target=target),
        tools=build_trainer_tools(recorder),
        brain=_make_brain(client, args.model, config.TEMPERATURE, agents.make_trainer_policy(recorder, target)),
        logger=logger,
        max_steps=config.MAX_STEPS,
    )
    trainer_summary = trainer.run(
        "The Feature Engineer handed off the engineered dataset "
        f"({config.ENGINEERED_CSV.name}) with this report:\n\n{engineer_summary}\n\n"
        "Train, evaluate and iterate on an XGBoost model. Begin."
    )
    ctx.trainer_summary = trainer_summary
    ctx.executions = recorder.executions

    # ---- Final report -----------------------------------------------------
    report.generate(ctx, config.FINAL_REPORT)
    logger.banner("Pipeline complete", "Artifacts written")
    for path in [config.CLEAN_CSV, config.ENGINEERED_CSV, config.EXECUTION_LOG, config.FINAL_REPORT]:
        logger.info(f"→ {path.relative_to(config.BASE_DIR)}")


if __name__ == "__main__":
    main()

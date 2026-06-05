# The Multi-Agent AutoML Team

An autonomous **AI data-science team**: three LLM agents that hand work off to
one another in sequence to turn a raw CSV into a trained, evaluated XGBoost
model — reasoning about the data and writing their own code along the way.

```
data/raw_data.csv
   │
   ▼  Agent 1 · The Auditor      (Data Cleaner)      ──► outputs/clean_data.csv
   ▼  Agent 2 · The Architect    (Feature Engineer)  ──► outputs/engineered_data.csv
   ▼  Agent 3 · The Coder        (Model Trainer)     ──► XGBoost + metrics
   │
   ▼  outputs/final_report.md  +  outputs/execution_log.md
```

Information flows from one agent to the next as a **structured report**: each
agent ends its turn with a plain-text summary that becomes the next agent's
briefing, alongside the CSV it saved.

## The agents

| # | Agent | Role | Tools |
|---|-------|------|-------|
| 1 | **The Auditor** | Audits quality, fixes missing values / bad types / high-cardinality columns | `inspect_metadata`, `get_column_stats`, `impute_missing`, `drop_column` |
| 2 | **The Architect** | Creates new features, encodes categoricals, selects the most predictive columns | `create_interaction`, `encode_categorical`, `correlation_analysis`, `select_top_features` |
| 3 | **The Coder** | **Writes and runs Python** to train/evaluate XGBoost, then iterates on hyperparameters | `execute_python_code` |

### The Coder's feedback loop (the critical requirement)
Agent 3 does not just run one model. It:
1. **Generates** Python that trains a baseline XGBoost and prints its metrics.
2. **Executes** the code and **reads** the metrics back from stdout.
3. **Decides** — *is this good enough?* If not, it generates new code with
   different hyperparameters and retrains. If yes, it reports and terminates.

## Creative control
The LLM makes the decisions — nothing is hardcoded. There is no "always impute
with 0" or "always use 100 trees". The agents inspect the real data with their
tools and choose: which columns to drop, which imputation strategy fits a
column's type and distribution, which features to engineer, and which
hyperparameters to try next. The system prompts in [src/agents.py](src/agents.py)
describe the *role and tools*, never the answers.

## Setup
```bash
python -m venv .venv && source .venv/bin/activate   # a .venv is already present
pip install -r requirements.txt
cp .env.example .env        # then add your key
```
Get a free Gemini API key at https://aistudio.google.com/apikey and put it in
`.env`:
```
GEMINI_API_KEY=...
```

## Run
```bash
python main.py                 # real LLM agents (uses GEMINI_API_KEY)
python main.py --offline       # deterministic brain — no API key needed
python main.py --target Survived --model gemini-2.5-flash
```

### Two brains, one loop
The agentic loop in [src/agent_core.py](src/agent_core.py) is provider-agnostic:

- **`GeminiBrain`** — the real LLM. Uses Google Gemini **function calling** so
  the *model* picks the tool and arguments at each step. This is the graded
  "creative control" path; it runs whenever an API key is present.
- **`FakeBrain`** — an offline, deterministic stand-in used when no key is set
  (or with `--offline`). It still *reacts to the real tool outputs* in the
  conversation (it branches on the audit stats, on the measured correlations,
  and on the baseline metrics), so the full pipeline — including Agent 3's
  feedback loop — can be demonstrated and tested without a network call.

## Outputs
After a run, `outputs/` contains:

| File | What it is |
|------|------------|
| `clean_data.csv` | Agent 1's cleaned dataset |
| `engineered_data.csv` | Agent 2's feature-engineered dataset |
| `generated_code/train_step_*.py` | the actual Python Agent 3 wrote and ran |
| `execution_log.md` | the full agent "conversation": every thought, tool call, result and handoff |
| `final_report.md` | the summary report: **Raw Data → Final Model Metrics** |

## Layout
```
main.py                 # orchestrates the 3-agent sequential pipeline
src/
  config.py             # paths, model id, API key loading, client factory
  agent_core.py         # the tool-calling loop + GeminiBrain / FakeBrain
  tools.py              # all tool implementations + Gemini function declarations
  agents.py             # system prompts + offline deterministic policies
  data_state.py         # shared, mutable DataFrame state + audit trail
  logging_utils.py      # console + Markdown transcript logger
  report.py             # final report generator
data/raw_data.csv       # the dataset (Titanic)
requirements.txt
.env.example
```

## Student checklist
- ✅ **Agent 1 cleans the data and passes it to Agent 2** — drops ID/free-text/
  empty columns, imputes by strategy, saves `clean_data.csv` + a handoff summary.
- ✅ **Agent 2 adds ≥1 new feature from logic** — e.g. `FamilySize = SibSp + Parch + 1`
  and `FarePerPerson = Fare / (SibSp + Parch + 1)`, then encodes and selects features.
- ✅ **Agent 3 generates and executes Python code** — via `execute_python_code`,
  saved under `outputs/generated_code/`.
- ✅ **Agent 3 reacts to the training results** — reads the metrics and retrains
  with new hyperparameters until satisfied (the feedback loop).

## Note on executing generated code
Agent 3's `execute_python_code` tool runs LLM-generated Python in a separate
subprocess (with a timeout) — this is inherent to the assignment. It is intended
for this controlled, educational AutoML setting on a local dataset.

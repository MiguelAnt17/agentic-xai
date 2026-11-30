# Agentic XAI

Research code for **Agentic AI for Human-Centred Explainability**: can AI agents
turn model scores, explanations and domain context into better risk decisions,
and how do they compare with human analysts using the same evidence?

This repository implements the **agent decisioning framework**. Each case is processed in one bounded agent run:

1. A CrewAI agent (backed by Feedzai's LLM Gateway) receives the case feature
   values, the ML model score and the dataset's domain context.
2. It investigates the case through evidence tools, limited by `max_iter`.
3. It returns a binary decision (1 = high risk, 0 = low risk), a rationale and
   three 1–5 self-ratings: `confidence`, `explanation_utility` (only asked when
   explanations were available) and `task_effort`.
4. Every tool call, token count, latency and the stop reason are recorded, so
   runs can be analysed against the human UI telemetry.

Supported datasets (domain context in `src/dataset_descriptions.py`):
`Adult`, `GermanCredit`, `HELOC`, `MaternalRisk`.

## Evidence tools

Case features and the model score are embedded in the task. Everything else is
queried through tools (`src/tools.py`):

| Group | Tools | Availability |
|---|---|---|
| History | `get_model_score_distribution`, `get_feature_distribution` | always |
| SHAP | `get_shap_explanation` | sampled per case |
| Counterfactual | `get_counterfactual_explanation` | sampled per case |
| ICE | `get_ice_explanation` | sampled per case |
| LIME | `get_lime_explanation` | sampled per case |
| Anchors | `get_anchors_explanation` | sampled per case |

Each explanation group is enabled independently per case with probability
`evidence.explanation_probability` (default 0.5), seeded per repeat by
`evidence.seed`. Tool order is shuffled per case to avoid position bias, and the
gateway client forces at most one tool call per LLM turn.

## Prerequisites

| What | Where | Notes |
|---|---|---|
| Case files | `data/<Dataset>/results_<model_id>.jsonl` | One JSON per line with `case_id`, `feature_names`, `feature_values`, `label`, `model_score`, `model_score_distribution`, `feature_distributions`, `explanations` (`shap`, `lime`, `ice`, `counterfactual`, `anchors`) |
| `zai` CLI | on `PATH` | Used to obtain LLM Gateway tokens |
| `.env` | repository root | See below |

## Install

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

## Environment variables

`.env` is loaded by `main.py` with `load_dotenv(override=True)`.

```bash
LLM_GATEWAY_URL=https://llm-gateway...      # required
LLM_GATEWAY_ACCESS_TOKEN=...                # optional; otherwise read from zai
LLM_GATEWAY_GUARDRAILS=guard_a,guard_b      # optional, comma-separated
```

Gateway tokens are short-lived. When no valid token is set, `src/zai_token.py`
reads it from `~/.zai/kvstore.json` and, if expired, runs
`zai login --location eu-01` (this needs an interactive terminal).

## Running an experiment

Each setup is a YAML file in `experiment_configs/` (schema in `src/config.py`,
unknown keys are rejected). Pass its name without folder or extension:

```bash
python main.py test     # experiment_configs/test.yml
```

```yaml
name: test                 # results/<name>/
condition: A0              # design-matrix label (B0, H0/H1, A0/A1, HA1/HA2)
description: Test condition
model_id: lightgbm         # selects data/<Dataset>/results_<model_id>.jsonl

dataset:
  name: MaternalRisk
  max_cases: 3             # null = all cases

evidence:
  explanation_probability: 0.5
  seed: 42                 # null = non-reproducible sampling

agent:                     # agent-configuration matrix (C0-CX)
  model: claude_haiku_5_5  # LLM Gateway model id
  max_iter: 10
  memory: within_case      # cross_case: not implemented yet
  structure: single_agent  # orchestrator_workers: not implemented yet

repeats: 1                 # repeated runs to estimate run variance
```

A failed case is kept as a row with `stop_reason: error: <Exception>` rather
than dropped, in line with the design's failure-accounting protocol.

## Evaluating

```bash
python evaluate.py test                           # latest version, all repeats
python evaluate.py test --version 3e9eaf031148    # a specific version
python evaluate.py test --repeat 1                # a single repeat
```

Per repeat, `evaluate.py` writes `parsed_responses_r<N>.csv` and
`evaluation_r<N>.json` and prints decision accuracy against the true outcome,
tool usage (share of cases each tool was called), and the distribution and
accuracy-by-level of each self-rating. Cases without a decision count as
failures and are excluded from the metrics.

Human-versus-agent comparisons (agreement, Cohen's kappa, McNemar, error overlap)
from the preliminary study are not part of the current `evaluate.py`.

## Outputs and versioning

Every run is stored under a version id that hashes the config, git commit plus
uncommitted changes, case file, rendered prompts, tool interfaces and package
versions (`src/versioning.py`). Changing any of these creates a new folder, and
rerunning an identical setup overwrites the same one.

```
results/<experiment>/
    LATEST                        version id of the most recent run
    <version_id>/
        config.json               validated experiment config
        manifest.json             code/data/prompt/tool/environment versions
        code.diff                 only when the working tree was dirty
        agent_responses_r<N>.csv  one row per case (columns: ResponseRow in src/schemas.py)
        parsed_responses_r<N>.csv written by evaluate.py
        evaluation_r<N>.json      written by evaluate.py
```

Main response columns: `raw_output_decision`, `raw_output_rationale`, the three
`raw_output_*` ratings, `gt_true_outcome`, `available_explanations`,
`tool_order`, `tool_trace` (JSON list of tool calls with args and results),
`n_tool_calls`, `hit_max_iter`, `prompt_tokens`, `completion_tokens`,
`time_cost`, `stop_reason` and `raw_prompt`.

## Repository layout

```
main.py                      run an experiment config
evaluate.py                  score one experiment's results
experiment_configs/          experiment YAML files
data/<Dataset>/              case files per dataset and model
src/
    config.py                experiment config schema and loader
    data.py                  load case files
    agent.py                 build CrewAI agent, task and crew
    prompts.py               role, goal, backstory, task, rubric, output spec
    dataset_descriptions.py  per-dataset domain context and feature definitions
    tools.py                 evidence tools, tool groups and per-case sampling
    runner.py                per-case execution loop and response rows
    trace.py                 tool-call recording via the CrewAI event bus
    schemas.py               RiskDecision output and ResponseRow CSV schema
    gateway_llm.py           CrewAI LLM that calls the Feedzai LLM Gateway
    zai_token.py             gateway token from the zai CLI session
    experiment.py            results folder layout and saving
    versioning.py            run manifest and version id
    evaluation.py            metrics and terminal report
```

# things

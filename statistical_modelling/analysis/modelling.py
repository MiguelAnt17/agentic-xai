"""Accuracy: P(agent decision == true label), on all cases."""

from common import EXPLANATION_TOOLS, load_data, run

# experiments = ["MaternalRisk_A1_deepseek", "MaternalRisk_A1_haiku"]
experiments = [
    "Adult_A0_haiku",
    "Adult_A1_haiku",
    "Adult_A0_deepseek",
    "Adult_A1_deepseek",
    "MaternalRisk_A0_deepseek",
    "MaternalRisk_A0_haiku",
    "MaternalRisk_A1_deepseek",
    "MaternalRisk_A1_haiku",
]
# experiments = ["Fraud_A0_haiku", "Fraud_A1_haiku"]
out_folder = "benchmark_modelling"

data = load_data(experiments)

# === ACCURACY ===

run(data, "correct", "accuracy", out_folder)

# === PRECISION ===

data_positive = data[data["llm_decision"] == 1].copy()
data_positive["at_risk"] = (data_positive["true_outcome"] == 1).astype(int)

run(data_positive, "at_risk", "precision", out_folder, include_label=False)

# === RECALL ===

data_risk = data[data["true_outcome"] == 1].copy()
data_risk["flagged"] = (data_risk["llm_decision"] == 1).astype(int)

run(data_risk, "flagged", "recall", out_folder)

# === RESCUE ===
# Accuracy on cases where the model was wrong (correct == override)
run(data[~data["model_correct"]], "correct", "rescue", out_folder)

# === HARM ===
# Accuracy on cases where the model was right (correct == no override), so harm rate = 1 - this
run(data[data["model_correct"]], "correct", "no_harm", out_folder)

# === SELF-RATINGS (ordinal 1-5, ordered logit) ===
# OR > 1: the explanation shifts the rating up. Rows without the rating
# (not returned) are dropped.

run(
    data[data["confidence"].notna()],
    "confidence",
    "confidence",
    out_folder,
    kind="ordinal",
)

run(
    data[data["task_effort"].notna()],
    "task_effort",
    "task_effort",
    out_folder,
    kind="ordinal",
)

# Explanation utility is only asked when an explanation was available, and a
# rating of evidence the agent never looked at is not interpretable: keep rows
# where at least one explanation tool was called.
called_explanation = (data[EXPLANATION_TOOLS] > 0).any(axis=1)
data_utility = data[called_explanation & data["explanation_utility"].notna()]

run(
    data_utility,
    "explanation_utility",
    "explanation_utility",
    out_folder,
    kind="ordinal",
)

# === COST (tokens, OLS on log) ===
# Total tokens per case (prompt + completion, summed over the agent's
# iterations). Tokens are right-skewed and strictly positive, so the log is
# modelled: exp(coef) = ratio of geometric-mean tokens with vs without the
# explanation (1.2 = 20% more tokens). The LLM fixed effect absorbs the
# different tokenisers and verbosity of the two LLMs.

data_cost = data.copy()
data_cost["tokens"] = data_cost["prompt_tokens"] + data_cost["completion_tokens"]
data_cost = data_cost[data_cost["tokens"] > 0]

run(data_cost, "tokens", "cost", out_folder, kind="log_linear")

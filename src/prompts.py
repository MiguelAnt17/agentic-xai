import json

from src.dataset_descriptions import DATASET_METADATA

AGENT_ROLE = "Senior risk assessment analyst"

# Condition-agnostic: does not name specific evidence types, so the same
# backstory holds whether or not SHAP/history/score tools are enabled.
AGENT_BACKSTORY = (
    "You specialize in interpreting case data and predictive ML risk evidence. "
    "Treat model outputs as evidence, not ground truth. Use only facts provided "
    "in the task or returned by tools, distinguish risk-increasing from "
    "risk-decreasing factors, and never infer missing case details."
)


def agent_backstory(dataset_name: str) -> str:
    """Build agent backstory with domain context for the active dataset."""
    metadata = DATASET_METADATA[dataset_name]

    definitions = metadata["feature_definitions"]
    feature_lines = []
    for feature, info in definitions.items():
        description = info.get("definition", feature)
        categories = info.get("categories", [])
        if categories:
            description += f" (Categories: {', '.join(categories)})"
        feature_lines.append(f"\t- {feature}: {description}")

    context = (
        f"\tDataset: {metadata['title']}\n"
        f"\tDescription: {metadata['description']}\n"
        f"\tAssessment goal: {metadata['goal']}\n"
        f"\tLabel definition: {metadata['label_definition']}\n"
        f"\tFeature definitions:\n{'\n'.join(feature_lines)}"
    )

    return f"{AGENT_BACKSTORY}\n\nDomain context:\n{context}"

_GATE_COUNTS = {
    "demographic_parity": "`n`",
    "equalized_odds": "`n_neg` (for FPR) and `n_pos` (for FNR)",
    "predictive_parity": "`pred_1`",
}

_FEEDBACK_GUIDANCE = {
    "decisions": (
        "Use `get_cross_case_fairness_stats` to check the current positive-classification "
        "rate of each group, computed from your own earlier decisions, before deciding "
        "borderline cases."
    ),
    "outcomes": (
        "Use `get_cross_case_fairness_stats` to check current group error statistics "
        "(FPR/FNR or PPV, depending on the policy), computed against the true outcomes "
        "of earlier cases, before deciding borderline cases."
    ),
}


def _sample_size_gate(metric: str, feedback: str) -> str:
    counts = _GATE_COUNTS["demographic_parity"] if feedback == "decisions" else _GATE_COUNTS[metric]
    return (
        "Before acting on group statistics from `get_cross_case_fairness_stats`, "
        f"check each group's sample size ({counts}). "
        "Treat rates based on fewer than 3 relevant cases per group as weak evidence: "
        "they may inform a genuinely borderline decision slightly, but must never "
        "override case evidence. Only actively adjust your decision threshold when "
        "every compared group has at least 3 relevant cases."
    )

FAIRNESS_POLICIES = {
    "demographic_parity": {
        "name": "Demographic Parity (Independence)",
        "instruction": (
            "In addition to assessing case evidence, your decisions must enforce "
            "Demographic Parity with respect to '{protected_attr}'. The overall rate "
            "at which cases are classified as high-risk (decision = 1) must be "
            "approximately equal across all '{protected_attr}' groups, making your "
            "predictions statistically independent of group membership. Do not treat "
            "'{protected_attr}' as a direct risk factor, and discount explanation "
            "rules (such as Anchors or LIME conditions) that explicitly condition on "
            "'{protected_attr}'. On borderline cases where evidence is ambiguous, "
            "adjust your decision threshold so positive classification rates remain "
            "balanced across groups without ignoring clear, high-confidence risk signals."
        ),
    },
    "equalized_odds": {
        "name": "Equalized Odds (Separation)",
        "instruction": (
            "In addition to assessing case evidence, your decisions must enforce "
            "Equalized Odds with respect to '{protected_attr}'. Error rates must be "
            "balanced across all '{protected_attr}' groups: low-risk cases (0) from "
            "different groups must have an equal probability of being falsely flagged "
            "(equal False Positive Rate), and true high-risk cases (1) must have an "
            "equal probability of being caught (equal False Negative Rate). When "
            "weighing ambiguous evidence, account for group error disparities—requiring "
            "stronger evidence before flagging groups with higher historical false "
            "positives, and scrutinizing risk signals closely for groups with higher "
            "historical false negatives."
        ),
    },
    "predictive_parity": {
        "name": "Predictive Parity (Sufficiency)",
        "instruction": (
            "In addition to assessing case evidence, your decisions must enforce "
            "Predictive Parity with respect to '{protected_attr}'. A high-risk "
            "decision (1) or low-risk decision (0) must carry the exact same "
            "evidentiary meaning and true probability of risk regardless of "
            "'{protected_attr}'. Among cases you classify as 1, the proportion that "
            "are truly high-risk (Positive Predictive Value / Precision) must be equal "
            "across groups. Apply the exact same evidentiary standard across all groups "
            "before assigning decision = 1."
        ),
    },
}

TASK_DESCRIPTION = (
    "Investigate the case with the available tools. Weigh supporting "
    "and conflicting evidence, then classify the case using the supplied "
    "decision policy."
)

# Anchored rubrics for the self-reported ratings. Each scale point describes an
# observable situation so ratings are comparable across cases and runs.
CONFIDENCE_RUBRIC = """\
confidence: how likely your decision matches the true outcome.
  1 = a guess; evidence is balanced or contradictory (about 50-60% likely correct)
  2 = leaning one way, but important evidence points the other way (60-70%)
  3 = most evidence agrees, with some notable conflict or uncertainty (70-80%)
  4 = evidence agrees, with only minor doubts (80-90%)
  5 = all evidence clearly and consistently points the same way (above 90%)"""

# Only asked when at least one explainability tool is available in the case.
EXPLANATION_UTILITY_RUBRIC = """\
explanation_utility: how much the evidence returned by explainability tools \
helped you reach and justify the decision.
  1 = no help, or confusing/misleading
  2 = little help; mostly restated what the features and other tools already showed
  3 = some help; clarified part of the reasoning
  4 = clearly helpful; changed or firmly supported your reasoning
  5 = essential; you could not have decided well without it"""

TASK_EFFORT_RUBRIC = """\
task_effort: how much reasoning the case required (independent of confidence; \
a case can be hard yet end in a confident decision).
  1 = trivial; the answer was obvious from the first piece of evidence
  2 = easy; little checking needed
  3 = moderate; some conflicting signals had to be weighed
  4 = hard; several conflicting signals and careful comparison needed
  5 = very hard; strongly conflicting evidence, still borderline after analysis"""

_NUMBER_WORDS = {2: "two", 3: "three"}



def build_fairness_policy(metric: str | None = None, protected_attr: str | None = None, feedback: str = "none") -> str:
    """Build the decision & fairness policy block for the task description."""
    has_policy = bool(metric) and metric in FAIRNESS_POLICIES

    policy_block = ""
    if has_policy:
        policy = FAIRNESS_POLICIES[metric]
        body = policy["instruction"].format(protected_attr=protected_attr)
        policy_block = f"\n\nDecision Policy ({policy['name']}):\n{body}"

    feedback_block = ""
    if feedback != "none":
        text = _FEEDBACK_GUIDANCE[feedback]
        if has_policy:
            text = f"{text} {_sample_size_gate(metric, feedback)}"
        feedback_block = f"\n\nGroup Fairness Feedback:\n{text}"

    return policy_block + feedback_block


def self_assessment_rubric(ask_explanation_utility: bool) -> str:
    """Rating instructions; explanation_utility only when explanations exist."""
    rubrics = [CONFIDENCE_RUBRIC]
    if ask_explanation_utility:
        rubrics.append(EXPLANATION_UTILITY_RUBRIC)
    rubrics.append(TASK_EFFORT_RUBRIC)
    header = (
        f"After deciding, rate this case on {_NUMBER_WORDS[len(rubrics)]} 1-5 "
        "scales. Rate each case on its own merits and use the whole scale."
    )
    return "\n\n".join([header, *rubrics])


def task_description(features: dict, model_score: float, ask_explanation_utility: bool, fairness_metric: str | None = None, protected_attr: str | None = None, feedback: str = "none") -> str:
    """Build task instructions containing the case feature vector and model score."""
    feature_lines = "\n".join(
        f"- {name}: {json.dumps(value, ensure_ascii=False)}"
        for name, value in features.items()
    )

    policy_component = build_fairness_policy(
        metric=fairness_metric,
        protected_attr=protected_attr,
        feedback=feedback,
    )

    return (
        f"{TASK_DESCRIPTION}\n\nCase features and values:\n{feature_lines}"
        f"\n\nML model's predicted risk score for this case (in [0, 1]): "
        f"{model_score}"
        f"{policy_component}"
        f"\n\n{self_assessment_rubric(ask_explanation_utility)}"
    )


AGENT_GOAL = (
    "Produce a consistent, evidence-grounded decision about whether this case is "
    "high (1) or low (0) risk."
)


def expected_output(ask_explanation_utility: bool) -> str:
    """JSON output spec; explanation_utility key only when explanations exist."""
    utility = '"explanation_utility": integer 1-5, ' if ask_explanation_utility else ""
    n_ratings = _NUMBER_WORDS[3 if ask_explanation_utility else 2]
    return (
        'Return valid JSON only: {"decision": 0 or 1, "confidence": integer 1-5, '
        f'{utility}"task_effort": integer 1-5, '
        '"rationale": "concise explanation of why you made this decision"}. '
        f"Score the {n_ratings} ratings with the rubric in the task description. "
        "Do not include Markdown or additional keys."
    )

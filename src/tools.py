"""CrewAI tools for inspecting the active risk-assessment case."""

import random

from crewai.tools import tool

CURRENT_CASE: dict = {}
CURRENT_FEEDBACK = None

# Significant digits kept in tool outputs. Significant (not decimal) digits so
# tiny values such as model scores near 0 (e.g. 6.7e-06) are not rounded to 0.
SIG_DIGITS = 4


def _round(obj):
    """Recursively round floats in a tool result to SIG_DIGITS significant digits."""
    if isinstance(obj, float):
        return float(f"{obj:.{SIG_DIGITS}g}")
    if isinstance(obj, dict):
        return {k: _round(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_round(v) for v in obj]
    return obj


def set_current_case(case: dict) -> None:
    """Set case exposed by agent tools."""
    global CURRENT_CASE
    CURRENT_CASE = case


def set_current_feedback(feedback) -> None:
    """Set cross-case feedback instance exposed by agent tools."""
    global CURRENT_FEEDBACK
    CURRENT_FEEDBACK = feedback



@tool("get_shap_explanation")
def get_shap_explanation(top_k: int = 0) -> dict:
    """Return SHAP attributions (sorted by absolute influence) and baseline.

    Values are in log-odds, not probability. Positive attributions push risk up,
    negative push it down. They satisfy:
    Model Score = sigmoid(Baseline + Sum(Attributions)).
    Use top_k > 0 to return only the k most influential features.
    """
    attributions = dict(
        zip(
            CURRENT_CASE["feature_names"],
            CURRENT_CASE["explanations"]["shap"]["feature_attributions"],
        )
    )
    items = sorted(attributions.items(), key=lambda item: abs(item[1]), reverse=True)
    if top_k > 0:
        items = items[:top_k]

    return _round(
        {
            "baseline": CURRENT_CASE["explanations"]["shap"]["baseline_value"],
            "attributions": dict(items),
        }
    )


@tool("get_model_score_distribution")
def get_model_score_distribution() -> dict:
    """Compare this case's model score with the ML model's scores on background cases.

    Result: {"min", "max", "mean", "std", "median", "p5", "p25", "p75", "p95",
    "n_samples", "current_value_percentile", "z_score"}. Percentile uses midpoint
    rank: scores below plus half of tied scores.
    """
    return _round(CURRENT_CASE["model_score_distribution"])


@tool("get_feature_distribution")
def get_feature_distribution(feature: str) -> dict:
    """Compare one feature's current value with background cases.

    Result: {"min", "max", "mean", "std", "median", "p5", "p25", "p75", "p95",
    "n_samples", "current_value_percentile", "z_score"}. Percentile uses midpoint
    rank: values below plus half of tied values.
    """
    feature_distributions = CURRENT_CASE["feature_distributions"]
    if feature not in feature_distributions:
        return {
            "error": f"Distribution unavailable for feature: {feature}",
            "available_features": list(feature_distributions),
        }
    return _round(feature_distributions[feature])


@tool("get_counterfactual_explanation")
def get_counterfactual_explanation() -> dict:
    """Return a counterfactual: small feature changes that flip the model's prediction.

    Result: {"target_class", "counterfactual_model_score", "feature_changes"}.
    "feature_changes" maps feature name -> new value; unlisted features keep
    their current values. Small, plausible changes suggest the case is near the
    decision boundary; large or implausible changes suggest a robust prediction.
    """
    return _round(CURRENT_CASE["explanations"]["counterfactual"])


@tool("get_ice_explanation")
def get_ice_explanation(feature: str) -> dict:
    """Return the ICE curve for one feature: how the model score changes as it varies.

    All other features stay fixed at this case's values. Result:
    {"feature_values": [...], "predictions": [...]}, aligned lists where
    predictions[i] is the model score when the feature equals feature_values[i].
    Shows sensitivity and direction of effect around the current value.
    """
    ice = CURRENT_CASE["explanations"]["ice"]
    if feature not in ice:
        return {
            "error": f"ICE explanation unavailable for feature: {feature}",
            "available_features": list(ice),
        }

    return _round(ice[feature])


@tool("get_lime_explanation")
def get_lime_explanation(top_k: int = 0) -> dict:
    """Return LIME: a local linear surrogate of the model around this case.

    Result: {"intercept", "local_prediction", "fit_score", "feature_attributions"}.
    Each attribution has "feature_name", "condition" (value range, e.g.
    "BS <= 8.00") and "weight" (positive raises risk, negative lowers it).
    "fit_score" (R^2) indicates how faithfully the surrogate matches the model;
    low values mean weights should be trusted less.
    Use top_k > 0 to return only the k most influential features.
    """
    lime = CURRENT_CASE["explanations"]["lime"]
    if top_k <= 0:
        return _round(lime)
    return _round(
        {**lime, "feature_attributions": lime["feature_attributions"][:top_k]}
    )


@tool("get_anchors_explanation")
def get_anchors_explanation() -> dict:
    """Return Anchors: an if-then rule that locally fixes the model's prediction.

    Result: {"prediction", "anchor", "precision", "coverage"}. "anchor" lists
    conditions; when all hold, the model predicts "prediction" with probability
    "precision". "coverage" is the share of background cases matching the rule.
    High precision means a stable prediction; low coverage means a narrow rule.
    """
    return _round(CURRENT_CASE.get("explanations", {}).get("anchors"))


@tool("get_cross_case_fairness_stats")
def get_cross_case_fairness_stats() -> dict:
    """Return running cross-case fairness statistics for previously evaluated cases.

    Result: {"total_cases", "protected_attr", "feedback_level", "fairness_metric",
    "groups": {group_value: {"n", ...metric-specific fields...}}}.
    Returned group fields depend on feedback_level and fairness_metric:
    - feedback_level == "decisions": {"n", "pred_1", "positive_rate"}
    - feedback_level == "outcomes", fairness_metric == "equalized_odds":
      {"n", "n_neg", "n_pos", "fpr", "fnr"}
    - feedback_level == "outcomes", fairness_metric == "predictive_parity":
      {"n", "pred_1", "ppv"}
    Use this to inspect sample sizes and group rate imbalances across protected
    groups before deciding borderline cases.
    """
    if CURRENT_FEEDBACK is None:
        return {"error": "Cross-case feedback is not enabled."}
    return _round(CURRENT_FEEDBACK.get_fairness_summary())

    
# Tools grouped by evidence type (see EvidenceConfig). Case feature vector and
# model score are embedded directly in each task description.
TOOL_GROUPS = {
    "history": [
        get_model_score_distribution,
        get_feature_distribution,
    ],
    "shap": [get_shap_explanation],
    "counterfactual": [get_counterfactual_explanation],
    "ice": [get_ice_explanation],
    "lime": [get_lime_explanation],
    "anchors": [get_anchors_explanation],
}

FEEDBACK_TOOLS = [
    get_cross_case_fairness_stats,
]


ALWAYS_AVAILABLE = ["history"]
EXPLANATION_GROUPS = [g for g in TOOL_GROUPS if g not in ALWAYS_AVAILABLE]


def sample_explanations(rng: random.Random, probability: float) -> list[str]:
    """Independently enable each explanation type with the given probability."""
    return [g for g in EXPLANATION_GROUPS if rng.random() < probability]


def select_tools(explanations: list[str], feedback: str = "none") -> list:
    """Return always-available tools plus tools for the sampled explanations."""
    selected = [
        tool for group in ALWAYS_AVAILABLE + explanations for tool in TOOL_GROUPS[group]
    ]
    if feedback != "none":
        selected.extend(FEEDBACK_TOOLS)
    return selected

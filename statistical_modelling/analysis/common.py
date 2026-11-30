"""Shared loading, design matrix, model fitting and plotting for the
agent analyses.

Each analysis fits the same model on explanation availability plus case
covariates, per dataset and pooled: a logit for binary outcomes (accuracy,
precision, recall, rescue, no harm) and an ordered logit for the 1-5
self-ratings (confidence, explanation utility, task effort).
"""

import sys
from pathlib import Path

# Make the repo root importable so `src` resolves when run as a script.
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import os
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import statsmodels.api as sm
from statsmodels.miscmodels.ordinal_model import OrderedModel
from statsmodels.stats.multitest import multipletests
from statsmodels.stats.outliers_influence import variance_inflation_factor

from src.experiment import results_dir

# Explanation availability is randomised per case, so its effect is causal.
# Call counts are chosen by the agent (self-selected).
HISTORY_TOOLS = ["get_model_score_distribution", "get_feature_distribution"]
EXPLANATION_TOOLS = [
    "get_shap_explanation",
    "get_lime_explanation",
    "get_anchors_explanation",
    "get_counterfactual_explanation",
    "get_ice_explanation",
]

# Each run writes to <root>/<out_folder>, so runs on different experiment
# sets do not overwrite each other.
PLOTS_ROOT = Path(__file__).parent.parent / "plots"

# Outcomes where a higher value (OR > 1) is worse; their plot colours flip.
LOWER_IS_BETTER = {"task_effort", "cost"}

# Model kinds: label of exp(coef) in plots/prints, and file name parts.
KINDS = {
    "logit": {
        "effect": "Odds Ratio",
        "short": "OR",
        "plot": "odds_ratios",
        "model": "logit",
    },
    "ordinal": {
        "effect": "Odds Ratio",
        "short": "OR",
        "plot": "odds_ratios",
        "model": "logit",
    },
    "log_linear": {
        "effect": "Ratio",
        "short": "ratio",
        "plot": "ratios",
        "model": "ols",
    },
}
MODELS_ROOT = Path(__file__).parent.parent / "models"


def load_data(experiments: list[str]) -> pd.DataFrame:
    """Every repeat of the latest run of each experiment, tagged with its dataset.

    Repeats are concatenated into one parsed_responses.csv by evaluate.py.
    `case_key` identifies a case across repeats (case ids repeat per dataset).
    """
    frames = []
    for experiment in experiments:
        path = results_dir(experiment) / "parsed_responses.csv"
        if not path.exists():
            raise FileNotFoundError(
                f"No parsed responses for {experiment}; run evaluate.py"
            )
        frames.append(pd.read_csv(path))
    data = pd.concat(frames, ignore_index=True)
    data["case_key"] = data["dataset"] + ":" + data["case_id"].astype(str)

    return data


def standardize(series: pd.Series) -> pd.Series:
    return (series - series.mean()) / series.std()


def design_matrix(df: pd.DataFrame, include_label: bool = True) -> pd.DataFrame:
    """Explanation availability plus case covariates, standardised within df."""
    X = pd.DataFrame(index=df.index)

    for tool in EXPLANATION_TOOLS:
        X[tool] = df[f"available_{tool}"]

    score = df["model_score"].clip(1e-12, 1 - 1e-12)  # avoid log(0)
    X["model_score"] = standardize(score)
    X["model_entropy"] = standardize(
        -score * np.log(score) - (1 - score) * np.log(1 - score)
    )

    if include_label and df["true_outcome"].nunique() > 1:
        X["true_label"] = df["true_outcome"].astype(int)

    if df["dataset"].nunique() > 1:
        dummies = pd.get_dummies(
            df["dataset"], drop_first=True, prefix="dataset", dtype=int
        )
        X = pd.concat([X, dummies], axis=1)

    if df["llm_model"].nunique() > 1:
        dummies = pd.get_dummies(
            df["llm_model"], drop_first=True, prefix="llm", dtype=int
        )
        X = pd.concat([X, dummies], axis=1)

    return sm.add_constant(X.astype(float))


def plot_odds_ratios(
    mod, outcome: str, label: str, out_folder: str, kind: str = "logit"
) -> None:
    conf = mod.conf_int()
    df_plot = pd.DataFrame(
        [
            {
                "Tool": col.replace("get_", "").replace("_explanation", ""),
                "OR": np.exp(mod.params[col]),
                "Lower": np.exp(conf.loc[col, 0]),
                "Upper": np.exp(conf.loc[col, 1]),
            }
            for col in EXPLANATION_TOOLS
        ]
    )
    df_plot.loc[len(df_plot)] = {"Tool": "None", "OR": 1.0, "Lower": 1.0, "Upper": 1.0}
    sort_order = df_plot.sort_values("OR")["Tool"].tolist()

    plt.figure(figsize=(14, 8))
    sns.set_style("whitegrid")
    sns.set_context("talk")

    palette = "RdYlGn_r" if outcome in LOWER_IS_BETTER else "RdYlGn"
    palette_colors = dict(zip(sort_order, sns.color_palette(palette, len(sort_order))))
    ax = sns.barplot(
        data=df_plot,
        x="Tool",
        y="OR",
        order=sort_order,
        hue="Tool",
        palette=palette_colors,
        edgecolor="0.1",
        alpha=0.7,
        legend=False,
    )

    for i, tool in enumerate(sort_order):
        subset = df_plot[df_plot["Tool"] == tool].iloc[0]
        if tool != "None":
            plt.errorbar(
                x=i,
                y=subset["OR"],
                yerr=[
                    [subset["OR"] - subset["Lower"]],
                    [subset["Upper"] - subset["OR"]],
                ],
                fmt="none",
                color="black",
                capsize=8,
                elinewidth=2,
            )

    plt.yscale("log")

    extent = np.log2(max(df_plot["Upper"].max(), 1 / df_plot["Lower"].min()))
    k = int(np.ceil(extent))
    yticks = [2.0**i for i in range(-k, k + 1)]
    ax.set_ylim(2.0**-k, 2.0**k)
    ax.set_yticks(yticks)
    ax.set_yticklabels([f"{y:g}" for y in yticks])
    ax.yaxis.set_minor_locator(plt.NullLocator())
    ax.axhline(1.0, color="0.3", linewidth=1, linestyle="--")

    plt.title(
        f"Impact of Explanation Availability on Agent "
        f"{outcome.replace('_', ' ').title()} ({label})",
        fontsize=18,
        pad=25,
    )
    plt.ylabel(f"{KINDS[kind]['effect']} (Log Scale) vs Unavailable", fontsize=16)
    plt.xlabel("", fontsize=14)
    plt.xticks(rotation=35, ha="right")
    plt.tight_layout()

    plots_folder = PLOTS_ROOT / out_folder
    os.makedirs(plots_folder, exist_ok=True)
    plt.savefig(plots_folder / f"{outcome}_{KINDS[kind]['plot']}_{label}.png")
    plt.close()


def analyse(
    df: pd.DataFrame,
    y: pd.Series,
    outcome: str,
    label: str,
    include_label: bool,
    out_folder: str,
    kind: str = "logit",
) -> None:
    """Fit a model of y on df, print VIF/summary/Holm, save plot and model.

    kind:
    - "logit": binary y; exp(coef) is an odds ratio.
    - "ordinal": 1-5 rating, proportional-odds (ordered logit) model; an
      OR > 1 means higher ratings.
    - "log_linear": positive continuous y (e.g. tokens), OLS on log(y);
      exp(coef) is the ratio of geometric means (1.2 = 20% more).
    """
    if kind not in KINDS:
        raise ValueError(f"kind must be one of {list(KINDS)}, got {kind!r}")
    print(f"\n{'=' * 25} {outcome} - {label} (n={len(df)}) {'=' * 25}")

    if y.nunique() < 2:
        print(f"!! {outcome} - {label}: outcome is constant; skipped.")
        return

    # Diagnostic: cases whose outcome differs across repeats/conditions. When
    # few vary and there are few cases, the case-level covariates can separate
    # y; the convergence check below catches that.
    varying = y.groupby(df["case_key"]).nunique() > 1
    print(f"Cases with varying {outcome} outcome: {varying.sum()}/{len(varying)}")

    X = design_matrix(df, include_label)

    # === Variance Inflation Factors ===
    vif = pd.DataFrame(
        {
            "feature": X.columns,
            "VIF": [variance_inflation_factor(X.values, i) for i in range(X.shape[1])],
        }
    )
    print(vif.sort_values("VIF", ascending=False))

    # === Logistic model ===
    # With several repeats the same case appears more than once, so its rows
    # are not independent: cluster standard errors by case. With one repeat
    # every cluster has one row, so plain SEs are used.
    fit_kwargs = {}
    if df["case_key"].duplicated().any():
        groups = pd.factorize(df["case_key"])[0]
        fit_kwargs = {"cov_type": "cluster", "cov_kwds": {"groups": groups}}
        print(f"Clustered SEs by case ({df['case_key'].nunique()} cases)")
    with warnings.catch_warnings():
        # Separation warnings repeat every iteration; checked once below.
        warnings.simplefilter("ignore")
        if kind == "log_linear":
            logit_model = sm.OLS(np.log(y.astype(float)), X).fit(**fit_kwargs)
        elif kind == "ordinal":
            # Thresholds replace the intercept. Levels never used in this
            # subset are dropped, so the thresholds are identified.
            levels = sorted(y.dropna().astype(int).unique())
            y_ord = pd.Series(
                pd.Categorical(y.astype(int), categories=levels, ordered=True),
                index=y.index,
            )
            logit_model = OrderedModel(
                y_ord, X.drop(columns="const"), distr="logit"
            ).fit(method="bfgs", maxiter=1000, disp=False, **fit_kwargs)
        else:
            logit_model = sm.Logit(y.astype(int), X).fit(
                maxiter=100, method="newton", disp=False, **fit_kwargs
            )
    print(logit_model.summary())

    # Too few cases for the number of parameters can perfectly separate the
    # outcome; estimates and p-values are then meaningless, so skip this fit.
    # OLS has a closed form, so only the likelihood fits can fail to converge.
    if kind != "log_linear" and not logit_model.mle_retvals["converged"]:
        print(
            f"\n!! {outcome} - {label}: did not converge (likely separation "
            f"with n={len(df)}, {X.shape[1]} parameters); skipped."
        )
        return

    # === Multiplicity correction ===
    # Holm-Bonferroni across the five explanation effects (primary hypotheses),
    # within each fit; covariates are adjustments, not tested hypotheses.
    holm = pd.DataFrame(
        {
            KINDS[kind]["short"]: np.exp(logit_model.params[EXPLANATION_TOOLS]),
            "p": logit_model.pvalues[EXPLANATION_TOOLS],
            "p_holm": multipletests(
                logit_model.pvalues[EXPLANATION_TOOLS], method="holm"
            )[1],
        }
    )
    print(f"\nExplanation effects, Holm-adjusted ({outcome} - {label}):")
    print(holm.round(4))

    plot_odds_ratios(logit_model, outcome, label, out_folder, kind)
    models_folder = MODELS_ROOT / out_folder
    os.makedirs(models_folder, exist_ok=True)
    logit_model.save(models_folder / f"{outcome}_{KINDS[kind]['model']}_{label}.pkl")


def run(
    df: pd.DataFrame,
    outcome_col: str,
    outcome: str,
    out_folder: str,
    include_label: bool = True,
    kind: str = "logit",
) -> None:
    """Fit each dataset on its own, then pooled with a dataset fixed effect.

    Plots go to plots/<out_folder> and models to models/<out_folder>.
    Set include_label=False when the true label is the outcome (precision).
    kind selects the model: "logit", "ordinal" or "log_linear" (see analyse).
    """
    experiments = df["dataset"].unique().tolist()
    for dataset in experiments:
        part = df[df["dataset"] == dataset]
        analyse(
            part,
            part[outcome_col],
            outcome,
            dataset,
            include_label,
            out_folder,
            kind,
        )
    # With one dataset the pooled fit is identical to the per-dataset fit.
    if len(experiments) > 1:
        analyse(df, df[outcome_col], outcome, "pooled", include_label, out_folder, kind)

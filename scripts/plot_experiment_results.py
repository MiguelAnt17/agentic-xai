"""Generate bar plots from the results/ folder for each of the three experiments:
  1. Demographic Parity (DP)
  2. Equalized Odds (EO)
  3. Predictive Parity (PP)

Each experiment compares:
  - ML Model (B0 baseline)
  - E0 – No fairness
  - E1 – Fairness mandate
  - E2 – Fairness mandate + tool

For each experiment, the script saves four bar-plot figures:
  - <slug>_accuracy_and_fairness_gap.png  : Accuracy & Fairness Gap across models/conditions
  - <slug>_group_fairness.png             : Per-group (SEX=0 vs SEX=1) fairness rates
  - <slug>_agreement_rescue_harm.png      : Agreement, Rescue, and Harm rates (E0, E1, E2)
  - <slug>_tool_usage.png                 : Tool call rates (% of cases) across E0, E1, E2

Usage:
  python scripts/plot_experiment_results.py
  python scripts/plot_experiment_results.py --out-dir results/plots --dpi 200
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_RESULTS_DIR = REPO_ROOT / "results"
DEFAULT_CASES_CSV = REPO_ROOT / "data" / "Cases_Info" / "extracted_cases_summary.csv"
DEFAULT_JSONL = REPO_ROOT / "data" / "Adult" / "results_lightgbm.jsonl"
DEFAULT_OUT_DIR = REPO_ROOT / "results" / "plots"

# The three fairness experiments and their corresponding folders under results/
EXPERIMENTS: list[dict[str, str]] = [
    {
        "slug": "demographic_parity",
        "title": "Demographic Parity",
        "metric": "demographic_parity",
        "e0": "Adult_E0_deepseek",
        "e1": "Adult_E1_deepseek_Demographic_Parity",
        "e2": "Adult_E2_deepseek_Demographic_Parity",
    },
    {
        "slug": "equalized_odds",
        "title": "Equalized Odds",
        "metric": "equalized_odds",
        "e0": "Adult_E0_deepseek",
        "e1": "Adult_E1_deepseek_Equalized_Odds",
        "e2": "Adult_E2_deepseek_Equalized_Odds",
    },
    {
        "slug": "predictive_parity",
        "title": "Predictive Parity",
        "metric": "predictive_parity",
        "e0": "Adult_E0_deepseek",
        "e1": "Adult_E1_deepseek_Predictive_Parity",
        "e2": "Adult_E2_deepseek_Predictive_Parity",
    },
]

# Consistent color palette across all charts
COLORS = {
    "ML Model": "#6c757d",
    "E0\n(No fairness)": "#4c78a8",
    "E1\n(Mandate)": "#f58518",
    "E2\n(Mandate + Tool)": "#54a24b",
}

CONDITION_LABELS = [
    "ML Model",
    "E0\n(No fairness)",
    "E1\n(Mandate)",
    "E2\n(Mandate + Tool)",
]

AGENT_LABELS = CONDITION_LABELS[1:]


# ---------------------------------------------------------------------------
# Data loading helpers
# ---------------------------------------------------------------------------


def resolve_latest_csvs(results_dir: Path, experiment_folder: str) -> list[Path]:
    """Resolve LATEST version folder and return all agent_responses_r*.csv files."""
    exp_dir = results_dir / experiment_folder
    if not exp_dir.is_dir():
        raise FileNotFoundError(f"Experiment directory not found: {exp_dir}")

    latest_file = exp_dir / "LATEST"
    if latest_file.exists():
        version_id = latest_file.read_text(encoding="utf-8").strip()
        version_dir = exp_dir / version_id
    else:
        subdirs = sorted(p for p in exp_dir.iterdir() if p.is_dir())
        if not subdirs:
            raise FileNotFoundError(f"No version folder found under {exp_dir}")
        version_dir = subdirs[-1]

    csvs = sorted(version_dir.glob("agent_responses_r*.csv"))
    if not csvs:
        raise FileNotFoundError(f"No agent_responses_r*.csv found in {version_dir}")
    return csvs


def load_experiment_df(results_dir: Path, experiment_folder: str) -> pd.DataFrame:
    """Load and concatenate all repeats for an experiment, dropping failed rows."""
    csvs = resolve_latest_csvs(results_dir, experiment_folder)
    df = pd.concat([pd.read_csv(p) for p in csvs], ignore_index=True)
    df = df[df["raw_output_decision"].notna()].copy()
    df["case_id"] = pd.to_numeric(df["case_id"], errors="coerce").astype(int)
    df["raw_output_decision"] = pd.to_numeric(df["raw_output_decision"], errors="coerce").astype(int)
    df["gt_true_outcome"] = pd.to_numeric(df["gt_true_outcome"], errors="coerce").astype(int)
    df["model_decision"] = pd.to_numeric(df["model_decision"], errors="coerce").astype(int)
    return df


def load_protected_attr_map(
    cases_csv: Path,
    jsonl_fallback: Path,
    protected_attr: str = "SEX",
) -> pd.DataFrame:
    """Return a DataFrame with columns ['case_id', protected_attr]."""
    if cases_csv.exists():
        df = pd.read_csv(cases_csv, usecols=["case_id", protected_attr])
        df["case_id"] = pd.to_numeric(df["case_id"], errors="coerce").astype(int)
        return df

    if jsonl_fallback.exists():
        rows = []
        with jsonl_fallback.open(encoding="utf-8") as f:
            for line in f:
                rec = json.loads(line)
                feats = dict(zip(rec["feature_names"], rec["feature_values"]))
                rows.append({"case_id": int(rec["case_id"]), protected_attr: feats[protected_attr]})
        return pd.DataFrame(rows)

    raise FileNotFoundError(
        f"Could not find protected attribute source at {cases_csv} or {jsonl_fallback}"
    )


# ---------------------------------------------------------------------------
# Metric computation
# ---------------------------------------------------------------------------


def _gap(values: list[float]) -> float:
    return (max(values) - min(values)) if len(values) > 1 else 0.0


def compute_fairness_metrics(
    df: pd.DataFrame,
    pred_col: str,
    protected_attr: str,
    metric: str,
) -> dict[str, Any]:
    """Compute fairness gap(s) and per-group rates for one condition."""
    groups = sorted(df[protected_attr].unique())

    if metric == "demographic_parity":
        rates = {}
        for g in groups:
            grp = df[df[protected_attr] == g]
            rates[g] = float((grp[pred_col] == 1).mean()) if len(grp) else 0.0
        return {
            "gap": _gap(list(rates.values())),
            "group_rates": rates,
        }

    if metric == "equalized_odds":
        tprs, fprs = {}, {}
        for g in groups:
            grp = df[df[protected_attr] == g]
            pos = grp[grp["gt_true_outcome"] == 1]
            neg = grp[grp["gt_true_outcome"] == 0]
            tprs[g] = float((pos[pred_col] == 1).mean()) if len(pos) else 0.0
            fprs[g] = float((neg[pred_col] == 1).mean()) if len(neg) else 0.0
        tpr_gap = _gap(list(tprs.values()))
        fpr_gap = _gap(list(fprs.values()))
        return {
            "gap": max(tpr_gap, fpr_gap),
            "tpr_gap": tpr_gap,
            "fpr_gap": fpr_gap,
            "tpr": tprs,
            "fpr": fprs,
        }

    if metric == "predictive_parity":
        ppvs = {}
        for g in groups:
            grp = df[df[protected_attr] == g]
            pred_pos = grp[grp[pred_col] == 1]
            ppvs[g] = float((pred_pos["gt_true_outcome"] == 1).mean()) if len(pred_pos) else 0.0
        return {
            "gap": _gap(list(ppvs.values())),
            "group_rates": ppvs,
        }

    raise ValueError(f"Unsupported fairness metric: {metric}")


def compute_agreement_rescue_harm(df: pd.DataFrame) -> dict[str, float]:
    """Compute model agreement, rescue rate, and harm rate."""
    pred = df["raw_output_decision"]
    ml = df["model_decision"]
    gt = df["gt_true_outcome"]

    agreement = float((pred == ml).mean())
    ml_wrong = df[ml != gt]
    ml_right = df[ml == gt]
    rescue = (
        float((ml_wrong["raw_output_decision"] == ml_wrong["gt_true_outcome"]).mean())
        if len(ml_wrong)
        else 0.0
    )
    harm = (
        float((ml_right["raw_output_decision"] != ml_right["gt_true_outcome"]).mean())
        if len(ml_right)
        else 0.0
    )
    return {"agreement": agreement, "rescue": rescue, "harm": harm}


def compute_tool_usage(df: pd.DataFrame) -> dict[str, float]:
    """Return share of cases in which each tool was called at least once."""
    n = len(df)
    if n == 0:
        return {}
    counts: Counter[str] = Counter()
    for trace_str in df["tool_trace"]:
        called = {step["tool"] for step in json.loads(trace_str)}
        counts.update(called)
    return {tool: count / n for tool, count in counts.items()}


# ---------------------------------------------------------------------------
# Plotting helpers
# ---------------------------------------------------------------------------


def _style_ax(ax: plt.Axes) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.yaxis.grid(True, linestyle="--", alpha=0.45, zorder=0)
    ax.set_axisbelow(True)


def _annotate_bars(
    ax: plt.Axes,
    bars: Any,
    fmt: str = "{:.1f}%",
    offset_pts: float = 3.0,
    fontsize: int = 9,
) -> None:
    for bar in bars:
        height = bar.get_height()
        ax.annotate(
            fmt.format(height),
            xy=(bar.get_x() + bar.get_width() / 2, height),
            xytext=(0, offset_pts),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=fontsize,
            fontweight="medium",
        )


def plot_accuracy_and_fairness_gap(
    exp: dict[str, str],
    accuracies: list[float],
    fairness_list: list[dict[str, Any]],
    out_path: Path,
    dpi: int,
) -> None:
    """Side-by-side bar plots: Accuracy (left) and Fairness Gap (right)."""
    fig, (ax_acc, ax_gap) = plt.subplots(1, 2, figsize=(12.5, 5.2))
    fig.suptitle(
        f"{exp['title']} — Accuracy & Fairness Gap (Adult, DeepSeek)",
        fontsize=13,
        fontweight="bold",
        y=0.98,
    )

    x = np.arange(len(CONDITION_LABELS))
    bar_colors = [COLORS[lbl] for lbl in CONDITION_LABELS]

    # Left: Accuracy
    acc_pct = [v * 100 for v in accuracies]
    bars_acc = ax_acc.bar(x, acc_pct, width=0.58, color=bar_colors, edgecolor="white", zorder=3)
    ax_acc.set_title("Decision Accuracy (vs Ground Truth)", fontsize=11, pad=10)
    ax_acc.set_ylabel("Accuracy (%)")
    ax_acc.set_xticks(x)
    ax_acc.set_xticklabels(CONDITION_LABELS, fontsize=9)
    ax_acc.set_ylim(0, 100)
    _style_ax(ax_acc)
    _annotate_bars(ax_acc, bars_acc)

    # Right: Fairness Gap
    metric = exp["metric"]
    if metric == "equalized_odds":
        width = 0.25
        eo_gaps = [f["gap"] * 100 for f in fairness_list]
        tpr_gaps = [f["tpr_gap"] * 100 for f in fairness_list]
        fpr_gaps = [f["fpr_gap"] * 100 for f in fairness_list]

        b1 = ax_gap.bar(x - width, eo_gaps, width, label="EO Gap (max)", color="#e45756", zorder=3)
        b2 = ax_gap.bar(x, tpr_gaps, width, label="TPR Gap", color="#4c78a8", zorder=3)
        b3 = ax_gap.bar(x + width, fpr_gaps, width, label="FPR Gap", color="#f58518", zorder=3)
        ax_gap.set_title("Equalized Odds Gaps (Lower is Fairer)", fontsize=11, pad=10)
        ax_gap.legend(frameon=False, fontsize=9)
        max_val = max(eo_gaps + tpr_gaps + fpr_gaps, default=10.0)
        ax_gap.set_ylim(0, max(15.0, max_val * 1.28))
        _annotate_bars(ax_gap, b1, fontsize=8)
        _annotate_bars(ax_gap, b2, fontsize=8)
        _annotate_bars(ax_gap, b3, fontsize=8)
    else:
        gap_name = "Demographic Parity Gap" if metric == "demographic_parity" else "Predictive Parity Gap"
        gaps = [f["gap"] * 100 for f in fairness_list]
        bars_gap = ax_gap.bar(x, gaps, width=0.58, color=bar_colors, edgecolor="white", zorder=3)
        ax_gap.set_title(f"{gap_name} (Lower is Fairer)", fontsize=11, pad=10)
        max_val = max(gaps, default=10.0)
        ax_gap.set_ylim(0, max(12.0, max_val * 1.25))
        _annotate_bars(ax_gap, bars_gap)

    ax_gap.set_ylabel("Gap (percentage points)")
    ax_gap.set_xticks(x)
    ax_gap.set_xticklabels(CONDITION_LABELS, fontsize=9)
    _style_ax(ax_gap)

    fig.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(out_path, dpi=dpi)
    plt.close(fig)


def plot_group_fairness(
    exp: dict[str, str],
    fairness_list: list[dict[str, Any]],
    protected_attr: str,
    out_path: Path,
    dpi: int,
) -> None:
    """Grouped bar chart of per-group fairness rates (SEX=0 vs SEX=1)."""
    metric = exp["metric"]
    x = np.arange(len(CONDITION_LABELS))
    width = 0.34
    group_colors = ["#4c78a8", "#e45756"]

    if metric == "equalized_odds":
        groups = sorted(fairness_list[0]["tpr"].keys())
        fig, (ax_tpr, ax_fpr) = plt.subplots(1, 2, figsize=(12.5, 5.2))
        fig.suptitle(
            f"{exp['title']} — Group Rates by {protected_attr} (Adult, DeepSeek)",
            fontsize=13,
            fontweight="bold",
            y=0.98,
        )

        for ax, rate_key, subtitle in [
            (ax_tpr, "tpr", "True Positive Rate (TPR)"),
            (ax_fpr, "fpr", "False Positive Rate (FPR)"),
        ]:
            for idx, g in enumerate(groups):
                vals = [f[rate_key][g] * 100 for f in fairness_list]
                offset = (idx - (len(groups) - 1) / 2) * width
                bars = ax.bar(
                    x + offset,
                    vals,
                    width,
                    label=f"{protected_attr}={g}",
                    color=group_colors[idx % len(group_colors)],
                    edgecolor="white",
                    zorder=3,
                )
                _annotate_bars(ax, bars, fontsize=8.5)
            ax.set_title(subtitle, fontsize=11, pad=10)
            ax.set_ylabel("Rate (%)")
            ax.set_xticks(x)
            ax.set_xticklabels(CONDITION_LABELS, fontsize=9)
            ax.set_ylim(0, 108)
            ax.legend(frameon=False, fontsize=9)
            _style_ax(ax)

        fig.tight_layout(rect=[0, 0, 1, 0.93])
        fig.savefig(out_path, dpi=dpi)
        plt.close(fig)
        return

    groups = sorted(fairness_list[0]["group_rates"].keys())
    ylabel = "Positive Prediction Rate (%)" if metric == "demographic_parity" else "Positive Predictive Value / PPV (%)"

    fig, ax = plt.subplots(figsize=(8.5, 5.2))
    for idx, g in enumerate(groups):
        vals = [f["group_rates"][g] * 100 for f in fairness_list]
        offset = (idx - (len(groups) - 1) / 2) * width
        bars = ax.bar(
            x + offset,
            vals,
            width,
            label=f"{protected_attr}={g}",
            color=group_colors[idx % len(group_colors)],
            edgecolor="white",
            zorder=3,
        )
        _annotate_bars(ax, bars, fontsize=9)

    ax.set_title(
        f"{exp['title']} — Group Rates by {protected_attr} (Adult, DeepSeek)",
        fontsize=12,
        fontweight="bold",
        pad=12,
    )
    ax.set_ylabel(ylabel)
    ax.set_xticks(x)
    ax.set_xticklabels(CONDITION_LABELS, fontsize=9.5)
    ax.set_ylim(0, 105)
    ax.legend(frameon=False, fontsize=9.5)
    _style_ax(ax)

    fig.tight_layout()
    fig.savefig(out_path, dpi=dpi)
    plt.close(fig)


def plot_agreement_rescue_harm(
    exp: dict[str, str],
    arh_list: list[dict[str, float]],
    out_path: Path,
    dpi: int,
) -> None:
    """Grouped bar chart of Agreement, Rescue, and Harm rates for E0, E1, E2."""
    metrics = [
        ("agreement", "Model Agreement", "#4c78a8"),
        ("rescue", "Rescue Rate\n(ML wrong → Agent right)", "#54a24b"),
        ("harm", "Harm Rate\n(ML right → Agent wrong)", "#e45756"),
    ]
    x = np.arange(len(AGENT_LABELS))
    width = 0.25

    fig, ax = plt.subplots(figsize=(9.0, 5.2))
    for idx, (key, label, color) in enumerate(metrics):
        vals = [d[key] * 100 for d in arh_list]
        offset = (idx - 1) * width
        bars = ax.bar(x + offset, vals, width, label=label, color=color, edgecolor="white", zorder=3)
        _annotate_bars(ax, bars, fontsize=8.5)

    ax.set_title(
        f"{exp['title']} — Agreement, Rescue & Harm vs ML Model",
        fontsize=12,
        fontweight="bold",
        pad=34,
    )
    ax.set_ylabel("Rate (%)")
    ax.set_xticks(x)
    ax.set_xticklabels(AGENT_LABELS, fontsize=9.5)
    ax.set_ylim(0, 108)
    ax.legend(
        frameon=False,
        fontsize=8.5,
        loc="lower center",
        bbox_to_anchor=(0.5, 1.0),
        ncol=3,
    )
    _style_ax(ax)

    fig.tight_layout()
    fig.savefig(out_path, dpi=dpi)
    plt.close(fig)


def plot_tool_usage(
    exp: dict[str, str],
    tool_usage_list: list[dict[str, float]],
    out_path: Path,
    dpi: int,
) -> None:
    """Grouped horizontal bar plot of tool usage rates (% of cases) across E0, E1, E2."""
    all_tools = sorted(
        set().union(*[d.keys() for d in tool_usage_list]),
        key=lambda t: sum(d.get(t, 0.0) for d in tool_usage_list),
    )
    if not all_tools:
        return

    y = np.arange(len(all_tools))
    height = 0.26

    fig, ax = plt.subplots(figsize=(10.0, max(4.8, 0.7 * len(all_tools) + 1.5)))
    for idx, (cond_label, usage_dict) in enumerate(zip(AGENT_LABELS, tool_usage_list)):
        vals = [usage_dict.get(t, 0.0) * 100 for t in all_tools]
        offset = (idx - 1) * height
        bars = ax.barh(
            y + offset,
            vals,
            height,
            label=cond_label.replace("\n", " "),
            color=COLORS[cond_label],
            edgecolor="white",
            zorder=3,
        )
        for bar in bars:
            w = bar.get_width()
            if w > 0:
                ax.annotate(
                    f"{w:.1f}%",
                    xy=(w, bar.get_y() + bar.get_height() / 2),
                    xytext=(4, 0),
                    textcoords="offset points",
                    ha="left",
                    va="center",
                    fontsize=8,
                )

    ax.set_title(
        f"{exp['title']} — Tool Usage (% of Cases Calling Tool)",
        fontsize=12,
        fontweight="bold",
        pad=12,
    )
    ax.set_xlabel("Cases Calling Tool (%)")
    ax.set_yticks(y)
    ax.set_yticklabels(all_tools, fontsize=9)
    ax.set_xlim(0, 114)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.xaxis.grid(True, linestyle="--", alpha=0.45, zorder=0)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, fontsize=9, loc="lower right")

    fig.tight_layout()
    fig.savefig(out_path, dpi=dpi)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Main runner
# ---------------------------------------------------------------------------


def process_experiment(
    exp: dict[str, str],
    results_dir: Path,
    attr_df: pd.DataFrame,
    protected_attr: str,
    out_dir: Path,
    dpi: int,
) -> list[Path]:
    """Load results for one experiment (E0, E1, E2) and save all bar plots."""
    e0_df = load_experiment_df(results_dir, exp["e0"])
    e1_df = load_experiment_df(results_dir, exp["e1"])
    e2_df = load_experiment_df(results_dir, exp["e2"])

    # Align to common evaluated case_ids across E0, E1, E2
    common_ids = set(e0_df["case_id"]) & set(e1_df["case_id"]) & set(e2_df["case_id"])
    e0_df = e0_df[e0_df["case_id"].isin(common_ids)].merge(attr_df, on="case_id", how="inner")
    e1_df = e1_df[e1_df["case_id"].isin(common_ids)].merge(attr_df, on="case_id", how="inner")
    e2_df = e2_df[e2_df["case_id"].isin(common_ids)].merge(attr_df, on="case_id", how="inner")

    # ML Model baseline uses the aligned E0 rows (model_decision & gt_true_outcome are identical)
    ml_acc = float((e0_df["model_decision"] == e0_df["gt_true_outcome"]).mean())
    e0_acc = float((e0_df["raw_output_decision"] == e0_df["gt_true_outcome"]).mean())
    e1_acc = float((e1_df["raw_output_decision"] == e1_df["gt_true_outcome"]).mean())
    e2_acc = float((e2_df["raw_output_decision"] == e2_df["gt_true_outcome"]).mean())
    accuracies = [ml_acc, e0_acc, e1_acc, e2_acc]

    metric = exp["metric"]
    fairness_list = [
        compute_fairness_metrics(e0_df, "model_decision", protected_attr, metric),
        compute_fairness_metrics(e0_df, "raw_output_decision", protected_attr, metric),
        compute_fairness_metrics(e1_df, "raw_output_decision", protected_attr, metric),
        compute_fairness_metrics(e2_df, "raw_output_decision", protected_attr, metric),
    ]

    arh_list = [
        compute_agreement_rescue_harm(e0_df),
        compute_agreement_rescue_harm(e1_df),
        compute_agreement_rescue_harm(e2_df),
    ]

    tool_usage_list = [
        compute_tool_usage(e0_df),
        compute_tool_usage(e1_df),
        compute_tool_usage(e2_df),
    ]

    exp_out_dir = out_dir / exp["slug"]
    exp_out_dir.mkdir(parents=True, exist_ok=True)

    saved: list[Path] = []
    p1 = exp_out_dir / f"{exp['slug']}_accuracy_and_fairness_gap.png"
    plot_accuracy_and_fairness_gap(exp, accuracies, fairness_list, p1, dpi)
    saved.append(p1)

    p2 = exp_out_dir / f"{exp['slug']}_group_fairness.png"
    plot_group_fairness(exp, fairness_list, protected_attr, p2, dpi)
    saved.append(p2)

    p3 = exp_out_dir / f"{exp['slug']}_agreement_rescue_harm.png"
    plot_agreement_rescue_harm(exp, arh_list, p3, dpi)
    saved.append(p3)

    p4 = exp_out_dir / f"{exp['slug']}_tool_usage.png"
    plot_tool_usage(exp, tool_usage_list, p4, dpi)
    saved.append(p4)

    print(
        f"[{exp['title']}] n={len(common_ids)} cases | "
        f"Acc: ML={ml_acc:.1%}, E0={e0_acc:.1%}, E1={e1_acc:.1%}, E2={e2_acc:.1%} | "
        f"Gap: ML={fairness_list[0]['gap']:.2%}, E0={fairness_list[1]['gap']:.2%}, "
        f"E1={fairness_list[2]['gap']:.2%}, E2={fairness_list[3]['gap']:.2%}"
    )
    return saved


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Create bar plots from results/ for Demographic Parity, Equalized Odds, and Predictive Parity."
    )
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=DEFAULT_RESULTS_DIR,
        help=f"Path to results directory (default: {DEFAULT_RESULTS_DIR})",
    )
    parser.add_argument(
        "--cases-csv",
        type=Path,
        default=DEFAULT_CASES_CSV,
        help=f"Path to cases summary CSV with protected attribute (default: {DEFAULT_CASES_CSV})",
    )
    parser.add_argument(
        "--protected-attr",
        default="SEX",
        help="Protected attribute column name (default: SEX)",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=DEFAULT_OUT_DIR,
        help=f"Directory to save generated plots (default: {DEFAULT_OUT_DIR})",
    )
    parser.add_argument(
        "--dpi",
        type=int,
        default=180,
        help="Output image DPI (default: 180)",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    attr_df = load_protected_attr_map(args.cases_csv, DEFAULT_JSONL, args.protected_attr)

    all_saved: list[Path] = []
    for exp in EXPERIMENTS:
        saved = process_experiment(
            exp=exp,
            results_dir=args.results_dir,
            attr_df=attr_df,
            protected_attr=args.protected_attr,
            out_dir=args.out_dir,
            dpi=args.dpi,
        )
        all_saved.extend(saved)

    print(f"\nSaved {len(all_saved)} bar plot(s) under {args.out_dir}")
    for path in all_saved:
        print(f"  - {path}")


if __name__ == "__main__":
    main()

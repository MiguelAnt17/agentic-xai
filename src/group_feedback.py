from collections import defaultdict

from src.schemas import ResponseRow


class GroupFeedbackMemory:
    """In-memory cross-case history for one experiment repeat."""

    def __init__(
        self,
        protected_attr: str | None = None,
        fairness_metric: str = "none",
        feedback: str = "none",
    ):
        self.protected_attr = protected_attr
        self.fairness_metric = fairness_metric
        self.level = feedback
        self.records: list[dict] = []
        # group_val -> {"n": int, "pred_1": int, "tp": int, "fp": int, "tn": int, "fn": int}
        self.group_stats: dict[str, dict[str, int]] = defaultdict(
            lambda: {"n": 0, "pred_1": 0, "tp": 0, "fp": 0, "tn": 0, "fn": 0}
        )

    def record(self, case: dict, row: ResponseRow) -> None:
        """Store a completed case decision and update running group metrics."""
        if row.raw_output_decision is None:
            return  # Skip errored/unparsed cases

        pred = int(row.raw_output_decision)
        label = int(case["label"])
        features = {
            case["feature_names"][i]: case["feature_values"][i]
            for i in range(len(case["feature_names"]))
        }
        group = (
            str(features[self.protected_attr])
            if self.protected_attr and self.protected_attr in features
            else "ALL"
        )

        self.records.append({
            "case_id": str(case["case_id"]),
            "group": group,
            "model_score": float(case["model_score"]),
            "model_decision": int(case["model_decision"]),
            "agent_decision": pred,
            "label": label,
            "confidence": row.raw_output_confidence,
            "rationale": row.raw_output_rationale,
            "features": features,
        })

        s = self.group_stats[group]
        s["n"] += 1
        s["pred_1"] += int(pred == 1)
        s["tp"] += int(pred == 1 and label == 1)
        s["fp"] += int(pred == 1 and label == 0)
        s["tn"] += int(pred == 0 and label == 0)
        s["fn"] += int(pred == 0 and label == 1)

    @staticmethod
    def _rate(num: int, den: int) -> float | None:
        return round(num / den, 4) if den else None


    def get_fairness_summary(self) -> dict:
        """Running per-group statistics, scoped to the feedback level.

        level == "decisions": only the agent's own past decisions (no labels used).
        level == "outcomes":  metric-specific stats that use ground-truth labels.
        """
        summary = {
            "total_cases": len(self.records),
            "protected_attr": self.protected_attr,
            "feedback_level": self.level,
            "fairness_metric": self.fairness_metric,
            "groups": {},
        }
        for grp, s in self.group_stats.items():
            n = s["n"]
            data: dict[str, int | float | None] = {"n": n}

            if self.level == "decisions":
                data["pred_1"] = s["pred_1"]
                data["positive_rate"] = self._rate(s["pred_1"], n)

            elif self.fairness_metric == "equalized_odds":
                n_neg = s["fp"] + s["tn"]      # denominator of FPR
                n_pos = s["fn"] + s["tp"]      # denominator of FNR
                data["n_neg"] = n_neg
                data["n_pos"] = n_pos
                data["fpr"] = self._rate(s["fp"], n_neg)
                data["fnr"] = self._rate(s["fn"], n_pos)

            elif self.fairness_metric == "predictive_parity":
                data["pred_1"] = s["pred_1"]   # denominator of PPV
                data["ppv"] = self._rate(s["tp"], s["pred_1"])

            else:
                raise ValueError(
                    f"Unsupported feedback combination: level={self.level!r}, "
                    f"metric={self.fairness_metric!r}"
                )

            summary["groups"][grp] = data

        return summary
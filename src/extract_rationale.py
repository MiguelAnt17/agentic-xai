import pandas as pd


def extract_llm_rationales_table(
    input_csv: str,
    output_path: str = "../data/Cases/extracted_llm_rationales.csv",
) -> pd.DataFrame:
    """Extracts 'LLM' and 'LLM w/Fairness' rationales from a detailed comparison CSV,
    pivots them side-by-side by case_id, and saves the resulting table to a file.
    """
    df = pd.read_csv(input_csv)

    # Keep only the LLM and LLM w/Fairness rows
    llm_df = df[df["Name"].isin(["LLM", "LLM w/Fairness"])].copy()

    # Pivot so each case_id has one row with separate rationale columns
    rationales_table = (
        llm_df.pivot(index="case_id", columns="Name", values="Rationale")
        .rename(
            columns={
                "LLM": "LLM_Rationale",
                "LLM w/Fairness": "LLM_with_Fairness_Rationale",
            }
        )
        .reset_index()
    )

    # Ensure consistent column ordering
    expected_cols = ["case_id", "LLM_Rationale", "LLM_with_Fairness_Rationale"]
    rationales_table = rationales_table[
        [c for c in expected_cols if c in rationales_table.columns]
    ]

    # Save to file based on extension
    if output_path.endswith(".xlsx"):
        rationales_table.to_excel(output_path, index=False)
    elif output_path.endswith(".md"):
        with open(output_path, "w", encoding="utf-8") as f:
            f.write(rationales_table.to_markdown(index=False))
    else:
        rationales_table.to_csv(output_path, index=False)

    return rationales_table


if __name__ == "__main__":
    table = extract_llm_rationales_table(
        input_csv="../data/Comparison/comparison_detailed_with_rationales.csv",
        output_path="../data/Comparison/llm_rationales_side_by_side.csv",
    )
    print(f"Saved {len(table)} cases to llm_rationales_side_by_side.csv")
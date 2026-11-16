"""Calculate firewall flow-action rates from a CIC23 firewall rules CSV."""

import argparse
from pathlib import Path

import pandas as pd


def find_action_column(frame: pd.DataFrame) -> str:
    normalized = {
        str(column).strip().lower(): column
        for column in frame.columns
    }
    if "action" not in normalized:
        raise ValueError("The firewall rules CSV does not contain an action column.")
    return normalized["action"]


def classify_ground_truth(frame: pd.DataFrame) -> pd.Series:
    normalized = {
        str(column).strip().lower(): column
        for column in frame.columns
    }
    benign = pd.Series(False, index=frame.index)

    source_column = normalized.get("__cic23_source_category")
    if source_column:
        source_category = frame[source_column].astype("string").str.strip().str.lower()
        benign |= source_category.eq("benign_final")

    label_column = normalized.get("label")
    if label_column:
        numeric_labels = pd.to_numeric(frame[label_column], errors="coerce")
        text_labels = frame[label_column].astype("string").str.strip().str.lower()
        benign |= numeric_labels.eq(0) | text_labels.isin(
            {"0", "false", "benign", "normal"}
        )

    return pd.Series(
        ["benign" if is_benign else "malicious" for is_benign in benign],
        index=frame.index,
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Calculate DROP, INSPECT, and ACCEPT flow rates."
    )
    parser.add_argument(
        "firewall_rules",
        type=Path,
        nargs="?",
        help="Path to a CIC23 cic23_firewall_rules.csv file",
    )
    parser.add_argument(
        "--path",
        dest="firewall_rules_option",
        type=Path,
        help="Alternative firewall rules CSV argument",
    )
    parser.add_argument(
        "--output",
        type=Path,
        help="Output CSV path (default: <firewall_rules directory>/cic23_action_rates.csv)",
    )
    args = parser.parse_args()

    firewall_rules_value = args.firewall_rules_option or args.firewall_rules
    if firewall_rules_value is None:
        parser.error("Provide a firewall rules CSV path.")
    firewall_rules = firewall_rules_value.resolve()
    if not firewall_rules.is_file():
        parser.error(f"Firewall rules CSV does not exist: {firewall_rules}")

    frame = pd.read_csv(firewall_rules)
    action_column = find_action_column(frame)
    actions = frame[action_column].astype("string").str.strip().str.upper()
    ground_truth = classify_ground_truth(frame)
    total_flows = len(actions)

    supported_actions = ["DROP", "INSPECT", "ACCEPT"]
    report_rows = []
    for ground_truth_name in ["benign", "malicious"]:
        class_mask = ground_truth.eq(ground_truth_name)
        class_actions = actions[class_mask]
        class_total = len(class_actions)
        counts = class_actions.value_counts()
        for action_name in supported_actions:
            flow_count = int(counts.get(action_name, 0))
            report_rows.append({
                "ground_truth": ground_truth_name,
                "action": action_name,
                "flow_count": flow_count,
                "rate": flow_count / class_total if class_total else 0.0,
            })

        unknown_mask = class_actions.isna() | (
            class_actions.notna() & ~class_actions.isin(supported_actions)
        )
        unknown_count = int(unknown_mask.sum())
        if unknown_count:
            report_rows.append({
                "ground_truth": ground_truth_name,
                "action": "OTHER",
                "flow_count": unknown_count,
                "rate": unknown_count / class_total if class_total else 0.0,
            })

    report = pd.DataFrame(report_rows)

    output_path = (
        args.output.resolve()
        if args.output
        else firewall_rules.parent / "cic23_action_rates.csv"
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    report.to_csv(output_path, index=False, float_format="%.6f")
    print(f"Calculated rates for {total_flows} flows")
    print(report.to_string(index=False, formatters={"rate": lambda value: f"{value:.2%}"}))
    print(f"Saved action rates to {output_path}")


if __name__ == "__main__":
    main()

import argparse
from pathlib import Path

import pandas as pd


INPUT_FILENAME = "cic23_firewall_rules_with_agent_actions.csv"
OUTPUT_FILENAME = "totality_flow_accuracy.csv"


def find_column(frame: pd.DataFrame, *candidates: str) -> str:
    column = find_optional_column(frame, *candidates)
    if column is not None:
        return column
    raise ValueError(
        "Missing required column; expected one of: " + ", ".join(candidates)
    )


def find_optional_column(frame: pd.DataFrame, *candidates: str) -> str | None:
    normalized_columns = {
        str(column).strip().lower(): column for column in frame.columns
    }
    for candidate in candidates:
        column = normalized_columns.get(candidate)
        if column is not None:
            return column
    return None


def calculate_accuracy_row(
    metric: str,
    flow_type: str,
    predictions: pd.Series,
    benign: pd.Series,
    included: pd.Series | None = None,
) -> dict[str, object]:
    if included is not None:
        predictions = predictions[included]
        benign = benign[included]
    expected_actions = benign.map({True: "ACCEPT", False: "DROP"})
    correct = predictions.eq(expected_actions).fillna(False)
    total_flows = len(predictions)
    correct_flows = int(correct.sum())
    return {
        "metric": metric,
        "flow_type": flow_type,
        "correct_flows": correct_flows,
        "total_flows": total_flows,
        "accuracy": correct_flows / total_flows if total_flows else 0.0,
    }


def calculate_accuracies(frame: pd.DataFrame) -> pd.DataFrame:
    label_column = find_column(frame, "__cic23_source_category")
    action_column = find_column(frame, "action", "actions")
    agent_action_column = find_optional_column(
        frame, "agent_actions", "agent_action"
    )

    labels = frame[label_column].astype("string").str.strip()
    benign = (
        labels.isna()
        | labels.eq("")
        | labels.str.lower().eq("benign_final").fillna(False)
    ).fillna(False)
    normalized_labels = labels.str.upper()

    firewall_actions = (
        frame[action_column].astype("string").str.strip().str.upper()
    )
    if agent_action_column is None:
        agent_actions = pd.Series(pd.NA, index=frame.index, dtype="string")
    else:
        agent_actions = (
            frame[agent_action_column]
            .astype("string")
            .str.strip()
            .str.upper()
        )
    has_agent_action = agent_actions.notna() & agent_actions.ne("")
    firewall_predictions = agent_actions.where(
        has_agent_action, firewall_actions
    )

    rows = [
        calculate_accuracy_row(
            "firewall_total_accuracy", "all", firewall_predictions, benign
        ),
        calculate_accuracy_row(
            "agent_total_accuracy",
            "all",
            agent_actions,
            benign,
            has_agent_action,
        ),
    ]

    accepted_flows = firewall_actions.eq("ACCEPT").fillna(False)
    rows.append(
        calculate_accuracy_row(
            "agent_accept_flows_accuracy",
            "ACCEPT",
            agent_actions,
            benign,
            accepted_flows & has_agent_action,
        )
    )

    malicious_types = sorted(
        normalized_labels[~benign].dropna().unique().tolist()
    )
    for malicious_type in malicious_types:
        flows_of_type = normalized_labels.eq(malicious_type).fillna(False)
        rows.append(
            calculate_accuracy_row(
                "agent_malicious_type_accuracy",
                malicious_type,
                agent_actions,
                benign,
                flows_of_type & has_agent_action,
            )
        )
        rows.append(
            calculate_accuracy_row(
                "firewall_malicious_type_accuracy",
                malicious_type,
                firewall_predictions,
                benign,
                flows_of_type,
            )
        )

    return pd.DataFrame(
        rows,
        columns=[
            "metric",
            "flow_type",
            "correct_flows",
            "total_flows",
            "accuracy",
        ],
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Calculate firewall and agent flow-action accuracies."
    )
    parser.add_argument(
        "folder_path",
        type=Path,
        help=f"Agent folder containing {INPUT_FILENAME}",
    )
    parser.add_argument(
        "--output",
        type=Path,
        help=f"Output CSV path (default: <agent folder>/{OUTPUT_FILENAME})",
    )
    args = parser.parse_args()

    agent_folder = args.folder_path.resolve()
    if not agent_folder.is_dir():
        parser.error(f"Agent folder does not exist: {agent_folder}")

    input_path = agent_folder / INPUT_FILENAME
    if not input_path.is_file():
        parser.error(f"Agent firewall CSV does not exist: {input_path}")

    frame = pd.read_csv(input_path)
    try:
        report = calculate_accuracies(frame)
    except ValueError as error:
        parser.error(str(error))

    output_path = (
        args.output.resolve()
        if args.output
        else agent_folder / OUTPUT_FILENAME
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    report.to_csv(output_path, index=False, float_format="%.6f")
    print(report.to_string(index=False, formatters={"accuracy": "{:.2%}".format}))
    print(f"Saved accuracy report to {output_path}")


if __name__ == "__main__":
    main()

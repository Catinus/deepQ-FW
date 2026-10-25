"""Train a DQN on CICIoT2023 flows and emit decisions and static rules."""
"""I have became way too lazy to let a agent write an agent to give firewall rules to pass suspicious packets to an agent"""

import argparse
import time
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import torch as T

from DQN import Agent


BENIGN_LABELS = {"0", "false"}
EXCLUDED_FEATURES = {"number"}
ACTION_NAMES = {0: "ACCEPT", 1: "DROP", 2: "INSPECT"}
PARQUET_SUFFIXES = {".parquet", ".pq"}
DATASET_SUFFIXES = {".csv", *PARQUET_SUFFIXES}


def _read_dataset(path: Path, max_rows: Optional[int] = None) -> pd.DataFrame:
    """Read a CSV or Parquet dataset, optionally stopping after max_rows."""
    suffix = path.suffix.lower()
    if suffix == ".csv":
        return pd.read_csv(path, nrows=max_rows)
    if suffix not in PARQUET_SUFFIXES:
        raise ValueError("Dataset files must use the .csv, .parquet, or .pq extension.")

    try:
        import pyarrow.parquet as parquet
    except ImportError as error:
        raise RuntimeError(
            "Reading Parquet datasets requires PyArrow. Install it with 'pip install pyarrow'."
        ) from error

    parquet_file = parquet.ParquetFile(path)
    batches = parquet_file.iter_batches(batch_size=min(max_rows or 65_536, 65_536))
    frames: list[pd.DataFrame] = []
    rows_read = 0
    for batch in batches:
        frame = batch.to_pandas()
        if max_rows is not None:
            frame = frame.iloc[: max_rows - rows_read]
        frames.append(frame)
        rows_read += len(frame)
        if max_rows is not None and rows_read >= max_rows:
            break
    return (
        pd.concat(frames, ignore_index=True)
        if frames
        else pd.DataFrame(columns=parquet_file.schema_arrow.names)
    )


def _write_dataset(data: pd.DataFrame, path: Path) -> None:
    """Write results as CSV or Parquet according to the output extension."""
    path.parent.mkdir(parents=True, exist_ok=True)
    suffix = path.suffix.lower()
    if suffix == ".csv":
        data.to_csv(path, index=False)
    elif suffix in PARQUET_SUFFIXES:
        try:
            data.to_parquet(path, index=False)
        except ImportError as error:
            raise RuntimeError(
                "Writing Parquet datasets requires PyArrow. "
                "Install it with 'pip install pyarrow'."
            ) from error
    else:
        raise ValueError("Output files must use the .csv, .parquet, or .pq extension.")


def _find_label_column(data: pd.DataFrame) -> str:
    """Find a common CICIoT2023 target-column name."""
    label_names = {"label", "class", "target", "attack"}
    for column in data.columns:
        if str(column).strip().lower().replace(" ", "_") in label_names:
            return column
    raise ValueError(
        "The dataset must contain a target column named label, class, target, or attack."
    )


def _malicious_labels(labels: pd.Series) -> np.ndarray:
    """Map CICIoT labels to 0 for benign and 1 for malicious traffic."""
    numeric = pd.to_numeric(labels, errors="coerce")
    if numeric.notna().all():
        # CICIoT numeric labels conventionally use 0 for benign and nonzero for attacks.
        return (numeric.to_numpy() != 0).astype(np.int64)

    normalized = labels.astype("string").str.strip().str.lower()
    if normalized.isna().any():
        raise ValueError("The dataset target column contains missing labels.")
    benign = (
        normalized.isin(BENIGN_LABELS)
        | normalized.str.contains("benign", regex=False)
        | normalized.str.startswith("normal")
    )
    return (~benign).to_numpy(dtype=np.int64)


def _action_counts(decisions: pd.DataFrame) -> dict[str, int]:
    """Count correct, incorrect, and inspection outcomes by traffic label."""
    label_column = _find_label_column(decisions)
    malicious = _malicious_labels(decisions[label_column]).astype(bool)
    actions = decisions["action"].to_numpy()
    return {
        "Correct DROP (attack)": int(np.count_nonzero((actions == "DROP") & malicious)),
        "Correct ACCEPT (benign)": int(
            np.count_nonzero((actions == "ACCEPT") & ~malicious)
        ),
        "INSPECT (benign)": int(
            np.count_nonzero((actions == "INSPECT") & ~malicious)
        ),
        "INSPECT (attack)": int(
            np.count_nonzero((actions == "INSPECT") & malicious)
        ),
        "Incorrect DROP (benign)": int(
            np.count_nonzero((actions == "DROP") & ~malicious)
        ),
        "Incorrect ACCEPT (attack)": int(
            np.count_nonzero((actions == "ACCEPT") & malicious)
        ),
    }


def _numeric_feature_frame(data: pd.DataFrame, label_column: str) -> pd.DataFrame:
    """Extract numeric flow features and impute missing values."""
    feature_columns: list[str] = []
    numeric_features: dict[str, pd.Series] = {}

    for column in data.columns:
        if column == label_column or str(column).strip().lower() in EXCLUDED_FEATURES:
            continue
        values = pd.to_numeric(data[column], errors="coerce").replace(
            [np.inf, -np.inf], np.nan
        )
        if values.notna().any():
            feature_columns.append(column)
            numeric_features[column] = values

    if not feature_columns:
        raise ValueError("The dataset contains no numeric flow features.")

    feature_frame = pd.DataFrame(numeric_features, index=data.index)
    return feature_frame.fillna(feature_frame.median()).fillna(0.0)


def _standardize_features(feature_frame: pd.DataFrame) -> np.ndarray:
    """Convert numeric flow fields to finite, standardized DQN inputs."""
    features = feature_frame.to_numpy(dtype=np.float32)

    mean = features.mean(axis=0, dtype=np.float64)
    scale = features.std(axis=0, dtype=np.float64)
    scale[scale == 0] = 1.0
    features = ((features - mean) / scale).astype(np.float32)
    features = np.nan_to_num(features, copy=False, nan=0.0, posinf=0.0, neginf=0.0)
    return features


def _build_rule_table(
    decisions: pd.DataFrame,
    agent_actions: np.ndarray,
    *,
    rule_penalty: float,
    benign_inspection_penalty: float,
    attack_inspection_penalty: float,
) -> pd.DataFrame:
    """Build static threshold rules guided by agent suggestions and flow labels."""
    label_column = _find_label_column(decisions)
    features = _numeric_feature_frame(decisions, label_column)
    labels = _malicious_labels(decisions[label_column])
    suggestions = np.asarray(agent_actions, dtype=np.int64)
    if suggestions.shape != labels.shape:
        raise ValueError("Agent suggestions must contain one action per flow.")
    covered = np.zeros(len(decisions), dtype=bool)
    rules: list[dict[str, object]] = []
    benign = labels == 0

    candidates: list[tuple[str, str, float]] = []
    for column in features.columns:
        values = np.unique(features[column].to_numpy(dtype=np.float64))
        if len(values) < 2:
            continue
        boundaries = values[:-1] + (values[1:] - values[:-1]) / 2
        if len(boundaries) > 64:
            # Bound search work for high-cardinality features while sampling their range.
            indices = np.linspace(0, len(boundaries) - 1, 64, dtype=int)
            boundaries = boundaries[np.unique(indices)]
        candidates.extend(
            (column, operator, float(threshold))
            for threshold in boundaries
            for operator in (">", "<")
        )

    while candidates:
        best_rule: Optional[dict[str, object]] = None
        best_mask: Optional[np.ndarray] = None
        best_gain = 0.0
        remaining = ~covered

        for column, operator, threshold in candidates:
            values = features[column].to_numpy(dtype=np.float64)
            matched = (
                values > threshold if operator == ">" else values < threshold
            ) & remaining
            if not matched.any():
                continue

            suggested_counts = np.bincount(
                suggestions[matched], minlength=len(ACTION_NAMES)
            )
            action = int(np.argmax(suggested_counts))
            if suggested_counts[action] <= max(suggested_counts) / 2:
                continue

            # Score each candidate by its labelled outcomes and charge for
            # adding a rule so narrow matches must justify their complexity.
            if action == 1:
                gain = 1.0 * np.count_nonzero(matched & ~benign)
                gain -= 15.0 * np.count_nonzero(matched & benign)
            elif action == 0:
                gain = 3.0 * np.count_nonzero(matched & benign)
                gain -= 6.0 * np.count_nonzero(matched & ~benign)
            else:
                gain = (2.0 - benign_inspection_penalty) * np.count_nonzero(
                    matched & benign
                )
                gain -= (1.0 + attack_inspection_penalty) * np.count_nonzero(
                    matched & ~benign
                )
            gain -= rule_penalty
            if gain > best_gain:
                best_gain = gain
                best_mask = matched
                best_rule = {
                    "feature": column,
                    "operator": operator,
                    "threshold": threshold,
                    "action": ACTION_NAMES[action],
                }

        if best_rule is None or best_mask is None:
            break
        best_rule["rule_id"] = f"RULE_{len(rules) + 1:06d}"
        best_rule["match_type"] = "THRESHOLD"
        rules.append(best_rule)
        covered |= best_mask

    # Explicit blocks precede inspection and allow rules; unmatched flows still drop.
    action_priority = {"DROP": 0, "INSPECT": 1, "ACCEPT": 2}
    rules.sort(key=lambda rule: action_priority[str(rule["action"])])
    for index, rule in enumerate(rules, start=1):
        rule["rule_id"] = f"RULE_{index:06d}"

    rule_table = pd.DataFrame(
        rules,
        columns=["rule_id", "match_type", "feature", "operator", "threshold", "action"],
    )
    default_rule = {
        "rule_id": "DEFAULT",
        "match_type": "DEFAULT",
        "feature": pd.NA,
        "operator": pd.NA,
        "threshold": pd.NA,
        # Unmatched flows remain blocked by the fail-closed default policy.
        "action": ACTION_NAMES[1],
    }
    return pd.concat([rule_table, pd.DataFrame([default_rule])], ignore_index=True)


def _apply_rule_table(
    features: pd.DataFrame, rule_table: pd.DataFrame
) -> tuple[list[str], list[str]]:
    """Apply ordered threshold rules and return decisions and matched rule IDs."""
    actions = np.full(len(features), ACTION_NAMES[1], dtype=object)
    matched_rules = np.full(len(features), "DEFAULT", dtype=object)
    assigned = np.zeros(len(features), dtype=bool)
    for rule in rule_table.itertuples(index=False):
        if rule.match_type != "THRESHOLD":
            continue
        values = features[rule.feature].to_numpy(dtype=np.float64)
        mask = (
            values > rule.threshold
            if rule.operator == ">"
            else values < rule.threshold
        )
        # Keep the first matching rule authoritative, as in an ordered firewall chain.
        mask &= ~assigned
        actions[mask] = rule.action
        matched_rules[mask] = rule.rule_id
        assigned |= mask
    return actions.tolist(), matched_rules.tolist()


def generate_rules(
    data: pd.DataFrame,
    *,
    epochs: int = 3,
    batch_size: int = 64,
    learning_rate: float = 0.001,
    rule_penalty: float = 6.0,
    benign_inspection_penalty: float = 1.0,
    attack_inspection_penalty: float = 0.1,
    seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Use a DQN to discover compact static rules and return their flow decisions.

    The input must include a CICIoT-style label column. Numeric target values use
    0 for benign and nonzero for malicious; string labels containing "benign" or
    "normal" (or equal to "0") are benign. All other string labels are attacks.
    The DQN guides offline rule search; only the resulting static rules determine
    the returned firewall actions. Returns per-flow results and the static rule
    table in that order.
    """
    if data.empty:
        raise ValueError("The dataset is empty.")
    if epochs < 1:
        raise ValueError("epochs must be at least 1.")
    if batch_size < 1:
        raise ValueError("batch_size must be at least 1.")
    if rule_penalty < 0:
        raise ValueError("rule_penalty must be non-negative.")
    if benign_inspection_penalty < 0:
        raise ValueError("benign_inspection_penalty must be non-negative.")
    if attack_inspection_penalty < 0:
        raise ValueError("attack_inspection_penalty must be non-negative.")

    result = data.copy()
    result.columns = result.columns.map(lambda column: str(column).strip().lower())
    if result.columns.duplicated().any():
        raise ValueError("Column names must be unique after lowercasing and trimming.")

    label_column = _find_label_column(result)
    labels = _malicious_labels(result[label_column])
    rule_features = _numeric_feature_frame(result, label_column)
    features = _standardize_features(rule_features)

    np.random.seed(seed)
    T.manual_seed(seed)
    effective_batch_size = min(batch_size, len(features))
    agent = Agent(
        gamma=0.99,
        epsilon=1.0,
        lr=learning_rate,
        input_dims=(features.shape[1],),
        batch_size=effective_batch_size,
        n_actions=len(ACTION_NAMES),
        max_mem_size=min(100_000, max(effective_batch_size, len(features))),
        eps_end=0.01,
    )
    rng = np.random.default_rng(seed)

    for _ in range(epochs):
        for index in rng.permutation(len(features)):
            state = features[index]
            action = agent.choose_action(state)
            is_malicious = bool(labels[index])
            expected_action = int(is_malicious)
            if action == 2:
                # Inspection has its own costs, with different penalties by label.
                reward = -(
                    attack_inspection_penalty
                    if is_malicious
                    else benign_inspection_penalty
                )
            elif action == expected_action:
                reward = 1.0
            elif action == 1:
                # for dropped benign traffic.
                reward = -50.0
            else:
                #for accepted malicious traffic.
                reward = -5.0

            agent.store_transition(state, action, reward, state, True)
            agent.learn()

    decisions: list[int] = []
    device = agent.Q_eval.device
    agent.Q_eval.eval()
    with T.no_grad():
        for start in range(0, len(features), 8192):
            batch = T.as_tensor(
                features[start : start + 8192], dtype=T.float32, device=device
            )
            decisions.extend(agent.Q_eval(batch).argmax(dim=1).cpu().tolist())

    # The DQN proposes preferences offline; the emitted static rules decide traffic.
    rule_table = _build_rule_table(
        result,
        np.asarray(decisions, dtype=np.int64),
        rule_penalty=rule_penalty,
        benign_inspection_penalty=benign_inspection_penalty,
        attack_inspection_penalty=attack_inspection_penalty,
    )
    result["action"], result["matched_rule"] = _apply_rule_table(
        rule_features, rule_table
    )
    return result, rule_table


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Use a DQN to discover static firewall rules from a labelled "
            "CICIoT2023 dataset."
        )
    )
    parser.add_argument(
        "dataset",
        type=Path,
        help="Path to a labelled CICIoT2023 CSV or Parquet file",
    )
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        help="Per-flow decisions output path (default: <dataset>_firewall_rules with the input format)",
    )
    parser.add_argument(
        "--rules-output",
        type=Path,
        help="Static rule table path (default: <dataset>_static_rules with the input format)",
    )
    parser.add_argument(
        "--max-rows",
        "--limit",
        type=int,
        help="Read at most this many dataset rows",
    )
    parser.add_argument("--epochs", type=int, default=3, help="Training passes over the data")
    parser.add_argument("--batch-size", type=int, default=64, help="DQN replay batch size")
    parser.add_argument(
        "--learning-rate", type=float, default=0.001, help="DQN optimizer learning rate"
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    args = parser.parse_args()

    if args.max_rows is not None and args.max_rows < 1:
        parser.error("--max-rows must be at least 1.")
    if not args.dataset.is_file():
        parser.error(f"Dataset file does not exist: {args.dataset}")
    if args.dataset.suffix.lower() not in DATASET_SUFFIXES:
        parser.error("Dataset files must use the .csv, .parquet, or .pq extension.")
    if args.output is not None and args.output.suffix.lower() not in DATASET_SUFFIXES:
        parser.error("Output files must use the .csv, .parquet, or .pq extension.")
    if (
        args.rules_output is not None
        and args.rules_output.suffix.lower() not in DATASET_SUFFIXES
    ):
        parser.error("Rule table files must use the .csv, .parquet, or .pq extension.")

    data = _read_dataset(args.dataset, max_rows=args.max_rows)
    decisions, rule_table = generate_rules(
        data,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        seed=args.seed,
    )
    output_suffix = args.dataset.suffix.lower()
    timestamp = time.strftime("%Y%m%d_%H%M%S")
    output_dir = args.dataset.parent / f"{args.dataset.stem}_{timestamp}"
    output_path = args.output or output_dir / (
        f"{args.dataset.stem}_firewall_rules{output_suffix}"
    )
    rules_output_path = args.rules_output or output_dir / (
        f"{args.dataset.stem}_static_rules{output_suffix}"
    )
    if output_path.resolve() == rules_output_path.resolve():
        parser.error("The flow decisions and rule table must use different output paths.")
    _write_dataset(decisions, output_path)
    _write_dataset(rule_table, rules_output_path)

    print(f"Saved firewall decisions to: {output_path}")
    print(f"Saved static firewall rule table to: {rules_output_path}")
    print(f"Static threshold rules: {len(rule_table) - 1}")
    print(f"Rules by action:\n{rule_table['action'].value_counts()}")
    print(f"Default policy: {ACTION_NAMES[1]}")
    print("\nFirewall Action Distribution:")
    print(decisions["action"].value_counts())
    print("\nFirewall Outcomes by Ground Truth:")
    for outcome, count in _action_counts(decisions).items():
        print(f"{outcome}: {count}")
    print("\nMatched Rules Breakdown:")
    print(decisions["matched_rule"].value_counts())


if __name__ == "__main__":
    main()

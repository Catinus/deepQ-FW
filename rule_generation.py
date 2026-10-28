"""Train a DQN on CICIoT2023 flows and emit decisions and static rules."""
"""I have became way too lazy to let a agent write an agent to give firewall rules to pass suspicious packets to an agent"""

import argparse
import secrets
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

# Central reward and penalty configuration. Keep all scoring values here so
# flow training and generated static rules use the same policy.
CORRECT_ATTACK_DROP_REWARD = 13.0
CORRECT_BENIGN_ACCEPT_REWARD = 19.0
ATTACK_INSPECT_REWARD = -1.0
BENIGN_INSPECT_REWARD = -3.0
BENIGN_DROP_PENALTY = 1000.0
ATTACK_ACCEPT_PENALTY = 1900.0
BENIGN_INSPECTION_PENALTY = 0.0
ATTACK_INSPECTION_PENALTY = 0.0
RULE_PENALTY = 100.0
INSPECTION_UNCERTAINTY_REWARD = 0.5
INSPECTION_MINORITY_FRACTION = 0.30
INSPECTION_MAX_CLASS_FRACTION = 0.70
INSPECTION_MIN_MATCHES = 5000
MIN_RULE_MATCHES = 5000


def _is_uncertain_region(
    benign_fraction: float,
    matched_count: int,
) -> bool:
    if matched_count < INSPECTION_MIN_MATCHES:
        return False

    minority_fraction = min(benign_fraction, 1.0 - benign_fraction)
    majority_fraction = max(benign_fraction, 1.0 - benign_fraction)
    return (
        minority_fraction >= INSPECTION_MINORITY_FRACTION
        and majority_fraction <= INSPECTION_MAX_CLASS_FRACTION
    )


def _read_dataset(
    path: Path,
    max_rows: Optional[int] = None,
    seed: int = 42,
) -> pd.DataFrame:
    """Read a dataset, randomly sampling up to max_rows from CSV files."""
    suffix = path.suffix.lower()
    if suffix == ".csv":
        if max_rows is None:
            return pd.read_csv(path)

        rng = np.random.default_rng(seed)
        reservoir: list[tuple[object, ...]] = []
        columns: Optional[list[str]] = None
        rows_seen = 0
        for chunk in pd.read_csv(path, chunksize=65_536):
            if columns is None:
                columns = [str(column) for column in chunk.columns]
            for row in chunk.itertuples(index=False, name=None):
                rows_seen += 1
                if len(reservoir) < max_rows:
                    reservoir.append(row)
                else:
                    replacement = int(rng.integers(0, rows_seen))
                    if replacement < max_rows:
                        reservoir[replacement] = row
        return pd.DataFrame(reservoir, columns=columns)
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


def _find_latest_rule_table(dataset: Path) -> Optional[Path]:
    """Return the newest static rule table next to a dataset."""
    candidates = [
        path
        for path in dataset.parent.rglob("*static_rules*")
        if path.is_file() and path.suffix.lower() in DATASET_SUFFIXES
    ]
    return max(candidates, key=lambda path: path.stat().st_mtime, default=None)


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
    previous_rules: Optional[pd.DataFrame] = None,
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

    if previous_rules is not None and not previous_rules.empty:
        required_columns = {"feature", "operator", "threshold", "action"}
        if not required_columns.issubset(previous_rules.columns):
            raise ValueError(
                "Previous rule table must contain feature, operator, threshold, and action columns."
            )
        previous_candidates: list[tuple[str, str, float]] = []
        for rule in previous_rules.itertuples(index=False):
            feature = str(rule.feature).strip().lower()
            operator = str(rule.operator).strip()
            if feature not in features.columns or operator not in {">", "<"}:
                continue
            try:
                threshold = float(rule.threshold)
            except (TypeError, ValueError):
                continue
            previous_candidates.append((feature, operator, threshold))
        # Discover fresh regions before retrying seeded thresholds. This lets
        # new data create additional rules instead of permanently anchoring
        # the greedy rule builder to the previous policy.
        candidates = list(dict.fromkeys(candidates + previous_candidates))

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

            benign_count = int(np.count_nonzero(matched & benign))
            malicious_count = int(np.count_nonzero(matched & ~benign))
            matched_count = benign_count + malicious_count
            if matched_count < MIN_RULE_MATCHES:
                continue
            benign_fraction = benign_count / matched_count if matched_count else 0.0
            uncertain_region = _is_uncertain_region(benign_fraction, matched_count)
            action = 2 if uncertain_region else int(np.argmax(suggested_counts))
            if not uncertain_region and suggested_counts[action] <= max(suggested_counts) / 2:
                continue

            # Score each candidate by its labelled outcomes and charge for
            # adding a rule so narrow matches must justify their complexity.
            if action == 1:
                gain = CORRECT_ATTACK_DROP_REWARD * np.count_nonzero(matched & ~benign)
                gain -= BENIGN_DROP_PENALTY * np.count_nonzero(matched & benign)
            elif action == 0:
                gain = CORRECT_BENIGN_ACCEPT_REWARD * np.count_nonzero(matched & benign)
                gain -= ATTACK_ACCEPT_PENALTY * np.count_nonzero(matched & ~benign)
            else:
                gain = (
                    BENIGN_INSPECT_REWARD - benign_inspection_penalty
                ) * np.count_nonzero(matched & benign)
                gain += (
                    ATTACK_INSPECT_REWARD - attack_inspection_penalty
                ) * np.count_nonzero(matched & ~benign)

                # Ambiguous candidates—those containing both benign and malicious
                # flows—deserve extra credit for inspection. Pure-class regions
                # should rely on the base rewards and settle on DROP or ACCEPT.
                benign_count = int(np.count_nonzero(matched & benign))
                malicious_count = int(np.count_nonzero(matched & ~benign))
                matched_count = benign_count + malicious_count
                if matched_count:
                    benign_fraction = benign_count / matched_count
                    label_entropy_factor = 4.0 * benign_fraction * (1.0 - benign_fraction)
                    gain += INSPECTION_UNCERTAINTY_REWARD * label_entropy_factor * matched_count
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


def _refine_generated_rules(
    rule_table: pd.DataFrame,
    decisions: pd.DataFrame,
    agent_actions: np.ndarray,
) -> pd.DataFrame:
    """Let the run-time agent remove unsupported rules and modify their actions."""
    suggestions = np.asarray(agent_actions, dtype=np.int64)
    if suggestions.shape != (len(decisions),):
        raise ValueError("Agent suggestions must contain one action per flow.")

    label_column = _find_label_column(decisions)
    features = _numeric_feature_frame(decisions, label_column)
    labels = _malicious_labels(decisions[label_column])
    benign = labels == 0
    assigned = np.zeros(len(decisions), dtype=bool)
    retained: list[dict[str, object]] = []

    for rule in rule_table.itertuples(index=False):
        if rule.match_type != "THRESHOLD":
            continue

        values = features[rule.feature].to_numpy(dtype=np.float64)
        matched = (
            values > rule.threshold
            if rule.operator == ">"
            else values < rule.threshold
        ) & ~assigned
        if not matched.any():
            continue

        counts = np.bincount(suggestions[matched], minlength=len(ACTION_NAMES))
        benign_count = int(np.count_nonzero(matched & benign))
        malicious_count = int(np.count_nonzero(matched & ~benign))
        matched_count = benign_count + malicious_count
        if matched_count < MIN_RULE_MATCHES:
            continue
        benign_fraction = benign_count / matched_count if matched_count else 0.0
        uncertain_region = _is_uncertain_region(benign_fraction, matched_count)
        action = 2 if uncertain_region else int(np.argmax(counts))
        majority = uncertain_region or counts[action] > counts.max() / 2
        supports_benign = action == 0 and np.count_nonzero(matched & benign) > 0
        supports_attack = action == 1 and np.count_nonzero(matched & ~benign) > 0
        if not majority or (action != 2 and not supports_benign and not supports_attack):
            continue

        modified = rule._asdict()
        modified["action"] = ACTION_NAMES[action]
        retained.append(modified)
        assigned |= matched

    retained.sort(key=lambda rule: {"DROP": 0, "INSPECT": 1, "ACCEPT": 2}[str(rule["action"])] )
    for index, rule in enumerate(retained, start=1):
        rule["rule_id"] = f"RULE_{index:06d}"
        rule["match_type"] = "THRESHOLD"

    columns = ["rule_id", "match_type", "feature", "operator", "threshold", "action"]
    default_rule = {
        "rule_id": "DEFAULT",
        "match_type": "DEFAULT",
        "feature": pd.NA,
        "operator": pd.NA,
        "threshold": pd.NA,
        "action": ACTION_NAMES[1],
    }
    rule_table = pd.DataFrame(retained, columns=columns)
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
    previous_rules: Optional[pd.DataFrame] = None,
    epochs: int = 3,
    batch_size: int = 2048,
    learning_rate: float = 0.001,
    rule_penalty: float = RULE_PENALTY,
    benign_inspection_penalty: float = BENIGN_INSPECTION_PENALTY,
    attack_inspection_penalty: float = ATTACK_INSPECTION_PENALTY,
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
        eps_dec=1e-5,
    )
    rng = np.random.default_rng(seed)

    for _ in range(epochs):
        epoch_indices = rng.permutation(len(features))
        for step, index in enumerate(epoch_indices, start=1):
            state = features[index]
            action = agent.choose_action(state)
            is_malicious = bool(labels[index])
            expected_action = int(is_malicious)
            if action == 2:
                base_reward = (
                    ATTACK_INSPECT_REWARD
                    if is_malicious
                    else BENIGN_INSPECT_REWARD
                )
                inspection_penalty = (
                    attack_inspection_penalty
                    if is_malicious
                    else benign_inspection_penalty
                )
                reward = base_reward - inspection_penalty
            elif action == expected_action:
                reward = (
                    CORRECT_ATTACK_DROP_REWARD
                    if is_malicious
                    else CORRECT_BENIGN_ACCEPT_REWARD
                )
            elif action == 1:
                reward = -BENIGN_DROP_PENALTY
            else:
                reward = -ATTACK_ACCEPT_PENALTY

            agent.store_transition(state, action, reward, state, True)
            if agent.mem_cntr % effective_batch_size == 0:
                agent.learn()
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
        previous_rules=previous_rules,
        rule_penalty=rule_penalty,
        benign_inspection_penalty=benign_inspection_penalty,
        attack_inspection_penalty=attack_inspection_penalty,
    )
    rule_table = _refine_generated_rules(
        rule_table,
        result,
        np.asarray(decisions, dtype=np.int64),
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
        "additional_dataset",
        nargs="?",
        type=Path,
        help="Optional second dataset to concatenate with the primary dataset",
    )
    parser.add_argument(
        "--additional-dataset",
        dest="additional_dataset_option",
        type=Path,
        help="Optional second dataset (alternative to the positional argument)",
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
        "--rules-input",
        type=Path,
        help="Previous static rule table to seed and continuously refine",
    )
    parser.add_argument(
        "--no-auto-rules",
        action="store_true",
        help="Do not automatically seed from the newest saved static rule table",
    )
    parser.add_argument(
        "--max-rows",
        "--limit",
        type=int,
        help="Read at most this many rows from the primary dataset",
    )
    parser.add_argument(
        "--additional-max-rows",
        "--additional-limit",
        type=int,
        help="Read at most this many rows from the additional dataset",
    )
    parser.add_argument(
        "--additional-label",
        choices=("benign", "malicious"),
        help="Override every row in the additional dataset as benign or malicious",
    )
    parser.add_argument("--epochs", type=int, default=3, help="Training passes over the data")
    parser.add_argument("--batch-size", type=int, default=64, help="DQN replay batch size")
    parser.add_argument(
        "--learning-rate", type=float, default=0.001, help="DQN optimizer learning rate"
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument(
        "--random-seed",
        action="store_true",
        help="Use a different random seed for every run",
    )
    args = parser.parse_args()

    effective_seed = (
        secrets.randbelow(2**31 - 1)
        if args.random_seed
        else args.seed
    )

    if args.max_rows is not None and args.max_rows < 1:
        parser.error("--max-rows must be at least 1.")
    if args.additional_max_rows is not None and args.additional_max_rows < 1:
        parser.error("--additional-max-rows must be at least 1.")
    if args.additional_dataset is not None and args.additional_dataset_option is not None:
        parser.error("Specify the additional dataset either positionally or with --additional-dataset, not both.")

    additional_dataset = args.additional_dataset_option or args.additional_dataset
    if args.additional_label is not None and additional_dataset is None:
        parser.error("--additional-label requires an additional dataset.")

    datasets = [args.dataset]
    if additional_dataset is not None:
        datasets.append(additional_dataset)

    for dataset in datasets:
        if not dataset.is_file():
            parser.error(f"Dataset file does not exist: {dataset}")
        if dataset.suffix.lower() not in DATASET_SUFFIXES:
            parser.error("Dataset files must use the .csv, .parquet, or .pq extension.")
    if args.output is not None and args.output.suffix.lower() not in DATASET_SUFFIXES:
        parser.error("Output files must use the .csv, .parquet, or .pq extension.")
    if (
        args.rules_output is not None
        and args.rules_output.suffix.lower() not in DATASET_SUFFIXES
    ):
        parser.error("Rule table files must use the .csv, .parquet, or .pq extension.")
    if args.rules_input is not None:
        if not args.rules_input.is_file():
            parser.error("Previous rule table does not exist.")
        if args.rules_input.suffix.lower() not in DATASET_SUFFIXES:
            parser.error("Previous rule table must use .csv, .parquet, or .pq format.")

    data_frames = [
        _read_dataset(args.dataset, max_rows=args.max_rows, seed=effective_seed)
    ]
    if additional_dataset is not None:
        additional_data = _read_dataset(
            additional_dataset,
            max_rows=args.additional_max_rows,
            seed=effective_seed + 1,
        )
        if args.additional_label is not None:
            try:
                label_column = _find_label_column(data_frames[0])
            except ValueError as error:
                raise ValueError(
                    "The primary dataset must contain a label column when using "
                    "--additional-label."
                ) from error

            try:
                additional_label_column = _find_label_column(additional_data)
            except ValueError:
                additional_label_column = label_column
            else:
                if additional_label_column != label_column:
                    additional_data = additional_data.rename(
                        columns={additional_label_column: label_column}
                    )

            additional_data = additional_data.copy()
            additional_data[label_column] = (
                0 if args.additional_label == "benign" else "Malicious"
            )

        data_frames.append(additional_data)
    data = pd.concat(data_frames, ignore_index=True, sort=False)
    data = data.sample(frac=1, random_state=effective_seed).reset_index(drop=True)

    print(
        "Dataset rows: "
        f"primary={len(data_frames[0])}, "
        f"additional={len(data_frames[1]) if len(data_frames) > 1 else 0}, "
        f"total={len(data)}"
    )

    previous_rules_path = args.rules_input
    if previous_rules_path is None and not args.no_auto_rules:
        previous_rules_path = _find_latest_rule_table(args.dataset)

    previous_rules = None
    if previous_rules_path is not None:
        previous_rules = _read_dataset(previous_rules_path)
        previous_rules.columns = previous_rules.columns.map(str.lower)
        print(f"Seeding rules from: {previous_rules_path}")

    decisions, rule_table = generate_rules(
        data,
        previous_rules=previous_rules,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        seed=effective_seed,
    )
    print(f"Run seed: {effective_seed}")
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

"""Train a DQN on CICIoT2023 flows and emit static firewall decisions.

The script learns flow-level action preferences, then converts those preferences
into ordered threshold rules. The static rules—not the DQN at inference time—
are the authoritative firewall policy written to the output table.
"""

import argparse
import secrets
import sqlite3
import time
import warnings
from contextlib import closing
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import torch as T

from DQN import Agent


# Numeric and textual benign labels are normalized into the same binary class.
BENIGN_LABELS = {"0", "false"}
EXCLUDED_FEATURES = {"number", "id"}
ACTION_NAMES = {0: "ACCEPT", 1: "DROP", 2: "INSPECT"}
SOURCE_CATEGORY_COLUMN = "__cic23_source_category"
BENIGN_CATEGORY = "Benign_Final"
MERGED_SOURCE_DATASET = "MERGED_CSV"
DEFAULT_CATEGORY_SAMPLE = 1000
DEFAULT_BENIGN_SAMPLE_MULTIPLIER = 50.0
PARQUET_SUFFIXES = {".parquet", ".pq"}
DATASET_SUFFIXES = {".csv", *PARQUET_SUFFIXES, ".sqlite3", ".sqlite", ".db"}

CORRECT_ATTACK_DROP_REWARD = 100.0
CORRECT_BENIGN_ACCEPT_REWARD = 115.0
ATTACK_INSPECT_REWARD = 3.5
BENIGN_INSPECT_REWARD = 0.0
BENIGN_DROP_PENALTY = 4700.0
ATTACK_ACCEPT_PENALTY = 10000.0
BENIGN_INSPECTION_PENALTY = 0.0
ATTACK_INSPECTION_PENALTY = 0.0
RULE_PENALTY = 10
MIN_RULE_MATCHES = 50
MAX_REORDER_STATE_RULES = 128


def _parse_category_list(value: str) -> list[str]:
    return list(
        dict.fromkeys(
            category.strip()
            for category in value.replace(";", ",").split(",")
            if category.strip()
        )
    )


def _split_sample_counts(category_count: int, sample_size: int) -> list[int]:
    if category_count == 0:
        return []
    base, remainder = divmod(sample_size, category_count)
    return [
        base + (1 if index < remainder else 0)
        for index in range(category_count)
    ]


def _read_stratified_sqlite_dataset(
    path: Path,
    *,
    attack_sample: int,
    benign_sample: Optional[int],
    benign_multiplier: float,
    max_rows: Optional[int],
    seed: int,
    source_dataset: Optional[str] = None,
    category: Optional[str] = None,
    included_categories: Optional[list[str]] = None,
    excluded_categories: Optional[list[str]] = None,
) -> pd.DataFrame:
    """Sample each attack category, excluding the merged source by default."""
    with closing(sqlite3.connect(path)) as connection:
        if source_dataset:
            source_predicates = ["LOWER(__cic23_source_dataset) = LOWER(?)"]
            source_parameters: list[object] = [source_dataset]
        else:
            source_predicates = [
                "LOWER(COALESCE(__cic23_source_dataset, '')) != LOWER(?)"
            ]
            source_parameters = [MERGED_SOURCE_DATASET]

        predicates = [
            "__cic23_source_category IS NOT NULL",
            *source_predicates,
        ]
        parameters = list(source_parameters)
        if category:
            predicates.append("LOWER(__cic23_source_category) LIKE LOWER(?)")
            parameters.append(f"%{category}%")

        category_rows = connection.execute(
            "SELECT DISTINCT __cic23_source_category FROM flows "
            f"WHERE {' AND '.join(predicates)} "
            "ORDER BY __cic23_source_category",
            parameters,
        )
        categories = [str(row[0]) for row in category_rows]
        category_lookup = {item.lower(): item for item in categories}
        included = {item.lower() for item in included_categories or []}
        excluded = {item.lower() for item in excluded_categories or []}
        missing = sorted(included - set(category_lookup))
        if missing:
            raise ValueError(
                "Unknown included SQLite categories: " + ", ".join(missing)
            )

        if included:
            attack_categories = [
                category_name
                for category_name in categories
                if category_name.lower() in included
                and category_name.lower() != BENIGN_CATEGORY.lower()
            ]
        else:
            attack_categories = [
                category_name
                for category_name in categories
                if category_name.lower() not in excluded
                and category_name.lower() != BENIGN_CATEGORY.lower()
            ]
        benign_categories = [
            category_name
            for category_name in categories
            if category_name.lower() == BENIGN_CATEGORY.lower()
        ]

        per_attack_category = attack_sample
        if max_rows is not None and attack_categories and attack_sample:
            if max_rows < len(attack_categories):
                raise ValueError(
                    "--max-rows must allow at least one flow per selected "
                    "attack category to preserve balanced category sampling."
                )
            per_attack_category = min(
                attack_sample,
                max_rows // len(attack_categories),
            )

        def sample_category(category_name: str, sample_size: int) -> pd.DataFrame:
            if sample_size < 1:
                return pd.DataFrame()
            sample_predicates = [
                "LOWER(__cic23_source_category) = LOWER(?)",
                *source_predicates,
            ]
            sample_parameters: list[object] = [
                category_name,
                *source_parameters,
            ]
            return pd.read_sql_query(
                "SELECT * FROM flows "
                f"WHERE {' AND '.join(sample_predicates)} "
                "ORDER BY random() LIMIT ?",
                connection,
                params=[*sample_parameters, sample_size],
            )

        sampled_frames: list[pd.DataFrame] = []
        for category_name in attack_categories:
            sampled = sample_category(
                category_name,
                per_attack_category,
            )
            if not sampled.empty:
                sampled_frames.append(sampled)
        sampled_attack_count = sum(len(frame) for frame in sampled_frames)
        benign_count = (
            benign_sample
            if benign_sample is not None
            else int(sampled_attack_count * benign_multiplier)
        )
        if max_rows is not None:
            benign_count = min(
                benign_count,
                max(0, max_rows - sampled_attack_count),
            )

        benign_quotas = _split_sample_counts(
            len(benign_categories),
            benign_count,
        )
        for category_name, quota in zip(benign_categories, benign_quotas):
            sampled = sample_category(category_name, quota)
            if not sampled.empty:
                sampled_frames.append(sampled)

    if not sampled_frames:
        raise ValueError("No SQLite flows matched the category sampling options.")

    sampled = pd.concat(sampled_frames, ignore_index=True)
    sampled = sampled.sample(frac=1.0, random_state=seed).reset_index(drop=True)
    return _prepare_sqlite_labels(sampled, skip_ambiguous=True)


def _read_training_dataset(
    path: Path,
    *,
    max_rows: Optional[int],
    seed: int,
    source_dataset: Optional[str],
    category: Optional[str],
    attack_sample: int,
    benign_sample: Optional[int],
    benign_multiplier: float,
    included_categories: list[str],
    excluded_categories: list[str],
) -> pd.DataFrame:
    if path.suffix.lower() in {".sqlite3", ".sqlite", ".db"}:
        return _read_stratified_sqlite_dataset(
            path,
            attack_sample=attack_sample,
            benign_sample=benign_sample,
            benign_multiplier=benign_multiplier,
            max_rows=max_rows,
            seed=seed,
            source_dataset=source_dataset,
            category=category,
            included_categories=included_categories,
            excluded_categories=excluded_categories,
        )
    return _read_dataset(
        path,
        max_rows=max_rows,
        seed=seed,
    )


def _read_dataset(
    path: Path,
    max_rows: Optional[int] = None,
    seed: int = 42,
) -> pd.DataFrame:
    """Read a CSV or Parquet dataset, optionally limiting its rows."""
    suffix = path.suffix.lower()
    if suffix == ".csv":
        # Without a row limit, importing the complete CSV avoids all sampling logic.
        if max_rows is None:
            return pd.read_csv(path)

        # Reservoir sampling keeps memory bounded while giving every input row
        # an equal chance of being retained when max_rows is smaller than the file.
        rng = np.random.default_rng(seed)
        reservoir: list[tuple[object, ...]] = []
        columns: Optional[list[str]] = None
        rows_seen = 0
        # Streaming chunks prevent loading the complete CSV solely to choose
        # a random subset. This is important for large CICIoT exports.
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
    # Reject unsupported formats before attempting format-specific dependencies.
    if suffix not in PARQUET_SUFFIXES:
        raise ValueError("Dataset files must be CSV or Parquet.")

    # PyArrow is loaded lazily because CSV-only users should not need to install it.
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
    # Recursive lookup permits timestamped output directories from earlier runs.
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
    label_names = {"label", "class", "target", "attack", "attack_type"}
    for column in data.columns:
        if str(column).strip().lower().replace(" ", "_") in label_names:
            return column
    raise ValueError(
        "The dataset must contain a target column named label, class, target, attack, or attack_type."
    )


def _prepare_sqlite_labels(
    data: pd.DataFrame, *, skip_ambiguous: bool = False
) -> pd.DataFrame:
    """Resolve SQLite labels while preserving explicit flow labels as authoritative."""
    data = data.copy()
    try:
        label_column = _find_label_column(data)
    except ValueError:
        label_column = "Label"
        categories = (
            data[SOURCE_CATEGORY_COLUMN].astype("string")
            if SOURCE_CATEGORY_COLUMN in data
            else pd.Series("unknown", index=data.index, dtype="string")
        )
        normalized = categories.fillna("unknown").str.strip().str.lower()
        benign = normalized.str.contains("benign", regex=False) | normalized.str.contains("normal", regex=False)
        known_attack = ~(benign | normalized.isin(["root", "unknown", "merged"]))
        identifiable = benign | known_attack
        ambiguous_count = int((~identifiable).sum())
        if ambiguous_count and not skip_ambiguous:
            raise ValueError(
                "No label column is available and the category cannot identify "
                "these rows. Use an explicit full-dataset --additional-label or "
                "select another category."
            )
        if ambiguous_count:
            warnings.warn(
                f"Skipping {ambiguous_count} SQLite row(s) with no label and "
                "ambiguous source categories.",
                RuntimeWarning,
                stacklevel=2,
            )
            data = data.loc[identifiable].copy()
            benign = benign.loc[identifiable]
        data[label_column] = benign.map({True: 0, False: "Malicious"})
        return data

    # A real null label in a merged file is resolved from category only when it
    # is unambiguous; database values and source CSV labels always take priority.
    null_labels = data[label_column].isna()
    if null_labels.any():
        categories = (
            data[SOURCE_CATEGORY_COLUMN].astype("string")
            if SOURCE_CATEGORY_COLUMN in data
            else pd.Series("unknown", index=data.index, dtype="string")
        )
        normalized = categories.fillna("unknown").str.lower()
        benign_categories = normalized.str.contains("benign", regex=False) | normalized.str.contains("normal", regex=False)
        attack_categories = ~benign_categories & ~normalized.isin(["root", "unknown", "merged"])
        identifiable = benign_categories | attack_categories
        ambiguous = null_labels & ~identifiable
        ambiguous_count = int(ambiguous.sum())
        if ambiguous_count and not skip_ambiguous:
            raise ValueError("Some rows have null labels and ambiguous source categories.")
        if ambiguous_count:
            warnings.warn(
                f"Skipping {ambiguous_count} SQLite row(s) with null labels and "
                "ambiguous source categories.",
                RuntimeWarning,
                stacklevel=2,
            )
            data = data.loc[~ambiguous].copy()
            null_labels = data[label_column].isna()
            normalized = normalized.loc[~ambiguous]
            benign_categories = benign_categories.loc[~ambiguous]
            attack_categories = attack_categories.loc[~ambiguous]
        resolved = pd.Series(data[label_column], index=data.index, dtype="object")
        resolved.loc[null_labels & benign_categories] = 0
        resolved.loc[null_labels & attack_categories] = "Malicious"
        data[label_column] = resolved
    return data


BENIGN_LABELS.add("benign")


def _malicious_labels(labels: pd.Series) -> np.ndarray:
    """Map CICIoT labels to 0 for benign and 1 for malicious traffic."""
    numeric = pd.to_numeric(labels, errors="coerce")
    # Numeric 0 is benign; nonzero values represent different attack families.
    if numeric.notna().all():
        return (numeric.to_numpy() != 0).astype(np.int64)

    # Text labels require normalization because source CSVs use inconsistent casing.
    normalized = labels.astype("string").str.strip().str.lower()
    if normalized.isna().any():
        raise ValueError("The dataset target column contains missing labels.")
    benign = (
        normalized.isin(BENIGN_LABELS)
        | normalized.str.contains("benign", regex=False)
        | normalized.str.startswith("normal")
    )
    return (~benign).to_numpy(dtype=np.int64)


def _balanced_epoch_indices(labels: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Interleave classes so each epoch does not insert one class as a long block."""
    labels = np.asarray(labels, dtype=np.int64)
    benign_indices = np.flatnonzero(labels == 0)
    malicious_indices = np.flatnonzero(labels != 0)
    rng.shuffle(benign_indices)
    rng.shuffle(malicious_indices)

    if len(benign_indices) == 0:
        return malicious_indices
    if len(malicious_indices) == 0:
        return benign_indices

    total_count = len(labels)
    benign_count = len(benign_indices)

    # Place benign rows according to cumulative class frequency. This uses
    # every row exactly once and avoids long Python loops while distributing
    # both classes proportionally across the epoch.
    cumulative_before = np.floor(
        np.arange(total_count, dtype=np.float64) * benign_count / total_count
    ).astype(np.int64)
    cumulative_after = np.floor(
        (np.arange(total_count, dtype=np.float64) + 1.0)
        * benign_count
        / total_count
    ).astype(np.int64)
    benign_slots = cumulative_after > cumulative_before
    if benign_slots.sum() != benign_count:
        benign_slots[:benign_count] = True

    epoch_indices = np.empty(total_count, dtype=np.int64)
    epoch_indices[benign_slots] = benign_indices
    epoch_indices[~benign_slots] = malicious_indices
    return epoch_indices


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


def _policy_reward(actions: list[str], labels: np.ndarray) -> float:
    action_values = np.asarray(actions, dtype=object)
    malicious = np.asarray(labels, dtype=bool)
    rewards = np.zeros(len(action_values), dtype=np.float64)
    rewards[~malicious & (action_values == "ACCEPT")] = CORRECT_BENIGN_ACCEPT_REWARD
    rewards[malicious & (action_values == "DROP")] = CORRECT_ATTACK_DROP_REWARD
    rewards[~malicious & (action_values == "DROP")] = -BENIGN_DROP_PENALTY
    rewards[malicious & (action_values == "ACCEPT")] = -ATTACK_ACCEPT_PENALTY
    rewards[~malicious & (action_values == "INSPECT")] = BENIGN_INSPECT_REWARD
    rewards[malicious & (action_values == "INSPECT")] = ATTACK_INSPECT_REWARD
    return float(rewards.sum())


def _numeric_feature_frame(data: pd.DataFrame, label_column: str) -> pd.DataFrame:
    """Extract numeric flow features and impute missing values."""
    feature_columns: list[str] = []
    numeric_features: dict[str, pd.Series] = {}

    for column in data.columns:
        # Labels and operational identifiers must never become learned firewall features.
        if column == label_column or str(column).strip().lower() in EXCLUDED_FEATURES:
            continue
        values = pd.to_numeric(data[column], errors="coerce").replace(
            [np.inf, -np.inf], np.nan
        )
        if str(column).startswith("__cic23_"):
            continue
        if values.notna().any():
            feature_columns.append(column)
            numeric_features[column] = values

    if not feature_columns:
        raise ValueError("The dataset contains no numeric flow features.")

    feature_frame = pd.DataFrame(numeric_features, index=data.index)
    # Median imputation preserves columns with missing values; a zero fallback
    # handles columns whose entire imported population is unavailable.
    return feature_frame.fillna(feature_frame.median()).fillna(0.0)


def _standardize_features(feature_frame: pd.DataFrame) -> np.ndarray:
    """Convert numeric flow fields to finite, standardized DQN inputs."""
    features = feature_frame.to_numpy(dtype=np.float32)

    # Zero mean and unit scale keep feature magnitudes from dominating DQN gradients.
    mean = features.mean(axis=0, dtype=np.float64)
    scale = features.std(axis=0, dtype=np.float64)
    # Constant columns have no usable variance and must map to a stable scale of one.
    scale[scale == 0] = 1.0
    features = ((features - mean) / scale).astype(np.float32)
    # A final finite-value guard protects training if the source contains
    # undefined arithmetic results introduced before preprocessing.
    features = np.nan_to_num(features, copy=False, nan=0.0, posinf=0.0, neginf=0.0)
    return features


def _best_region_action(
    matched: np.ndarray,
    benign: np.ndarray,
    suggested_counts: np.ndarray,
    benign_inspection_penalty: float = BENIGN_INSPECTION_PENALTY,
    attack_inspection_penalty: float = ATTACK_INSPECTION_PENALTY,
) -> tuple[int, float]:
    benign_count = int(np.count_nonzero(matched & benign))
    attack_count = int(np.count_nonzero(matched & ~benign))
    rewards = np.asarray(
        [
            CORRECT_BENIGN_ACCEPT_REWARD * benign_count
            - ATTACK_ACCEPT_PENALTY * attack_count,
            CORRECT_ATTACK_DROP_REWARD * attack_count
            - BENIGN_DROP_PENALTY * benign_count,
            (BENIGN_INSPECT_REWARD - benign_inspection_penalty) * benign_count
            + (ATTACK_INSPECT_REWARD - attack_inspection_penalty) * attack_count,
        ],
        dtype=np.float64,
    )
    best_reward = float(rewards.max())
    tied_actions = np.flatnonzero(rewards == best_reward)
    action = int(tied_actions[np.argmax(suggested_counts[tied_actions])])
    return action, best_reward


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
    # Ordered coverage prevents one generated rule from masking smaller regions
    # whose threshold predicates overlap in later greedy rule-selection rounds.
    covered = np.zeros(len(decisions), dtype=bool)
    rules: list[dict[str, object]] = []
    benign = labels == 0

    candidates: list[tuple[str, str, float]] = []
    # Only unique midpoints between observed values can separate threshold regions.
    for column in features.columns:
        values = np.unique(features[column].to_numpy(dtype=np.float64))
        if len(values) < 2:
            continue
        boundaries = values[:-1] + (values[1:] - values[:-1]) / 2
        if len(boundaries) > 64:
            # Bound search work for high-cardinality features while sampling their range.
            indices = np.linspace(0, len(boundaries) - 1, 64, dtype=int)
            boundaries = boundaries[np.unique(indices)]
        # Create both directions because less-than and greater-than regions
        # can describe materially different packet populations.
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

        # Every threshold candidate is scored against flows not already owned
        # by a stronger rule in the ordered firewall table.
        for column, operator, threshold in candidates:
            values = features[column].to_numpy(dtype=np.float64)
            matched = (
                values > threshold if operator == ">" else values < threshold
            ) & remaining
            if not matched.any():
                continue

            matched_count = int(np.count_nonzero(matched))
            if matched_count < MIN_RULE_MATCHES:
                continue
            suggested_counts = np.bincount(
                suggestions[matched], minlength=len(ACTION_NAMES)
            )
            action, gain = _best_region_action(
                matched,
                benign,
                suggested_counts,
                benign_inspection_penalty,
                attack_inspection_penalty,
            )

            # A rule must recover more reward than it costs to add; otherwise,
            # repeated coarse thresholds would grow the policy indefinitely.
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

    # Keep greedy selection order: the first matching rule is authoritative.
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
    """Retain supported rules and score their actions against labeled outcomes."""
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
        matched_count = int(np.count_nonzero(matched))
        if matched_count < MIN_RULE_MATCHES:
            continue
        action, reward = _best_region_action(matched, benign, counts)
        if reward <= 0:
            continue

        modified = rule._asdict()
        modified["action"] = ACTION_NAMES[action]
        retained.append(modified)
        assigned |= matched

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
    # Rules are applied as an ordered firewall chain; later rules may only
    # claim flows that have not already matched an earlier rule.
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


def _rule_match_masks(
    features: pd.DataFrame,
    rule_table: pd.DataFrame,
) -> tuple[list[dict[str, object]], list[np.ndarray]]:
    """Return threshold rules and their first-match masks."""
    threshold_rules: list[dict[str, object]] = []
    masks: list[np.ndarray] = []
    assigned = np.zeros(len(features), dtype=bool)
    for rule in rule_table.itertuples(index=False):
        if rule.match_type != "THRESHOLD":
            continue
        values = features[rule.feature].to_numpy(dtype=np.float64)
        predicate = values > rule.threshold if rule.operator == ">" else values < rule.threshold
        mask = predicate & ~assigned
        threshold_rules.append(rule._asdict())
        masks.append(mask)
        assigned |= mask
    return threshold_rules, masks


def _paper_reconfigure_rule_table(
    features: pd.DataFrame,
    rule_table: pd.DataFrame,
    labels: Optional[np.ndarray] = None,
) -> tuple[pd.DataFrame, dict[str, float]]:
    """Reorder high-hit rules by observed matches, regardless of action."""
    threshold_rules, masks = _rule_match_masks(features, rule_table)
    if len(threshold_rules) < 2:
        return rule_table.copy(), {
            "current_comparison_cost": 0.0,
            "candidate_comparison_cost": 0.0,
            "throughput_proxy_gain": 0.0,
        }

    state_limit = min(MAX_REORDER_STATE_RULES, len(threshold_rules))
    state_indices = sorted(
        range(len(threshold_rules)),
        key=lambda index: (-int(np.count_nonzero(masks[index])), index),
    )[:state_limit]
    state_set = set(state_indices)

    candidate_indices = list(range(len(threshold_rules)))
    for slot, original_index in zip(
        sorted(state_set),
        state_indices,
    ):
        candidate_indices[slot] = original_index

    candidate_rules = [threshold_rules[index].copy() for index in candidate_indices]
    for index, rule in enumerate(candidate_rules, start=1):
        rule["rule_id"] = f"RULE_{index:06d}"
        rule["match_type"] = "THRESHOLD"

    columns = ["rule_id", "match_type", "feature", "operator", "threshold", "action"]
    default_rules = rule_table[
        rule_table["match_type"].astype("string").str.upper().eq("DEFAULT")
    ]
    candidate_table = pd.concat(
        [
            pd.DataFrame(candidate_rules, columns=columns),
            default_rules,
        ],
        ignore_index=True,
    )

    total = max(len(features), 1)
    candidate_masks = _rule_match_masks(features, candidate_table)[1]
    current_cost = sum(
        (position + 1) * int(np.count_nonzero(mask))
        for position, mask in enumerate(masks)
    ) / total
    candidate_cost = sum(
        (position + 1) * int(np.count_nonzero(mask))
        for position, mask in enumerate(candidate_masks)
    ) / total
    metrics = {
        "current_comparison_cost": float(current_cost),
        "candidate_comparison_cost": float(candidate_cost),
        "throughput_proxy_gain": float(
            (current_cost - candidate_cost) / max(current_cost, 1.0)
        ),
    }
    if labels is not None:
        if np.asarray(labels).shape != (len(features),):
            raise ValueError("Labels must contain one value per flow.")
        current_actions = _apply_rule_table(features, rule_table)[0]
        candidate_actions = _apply_rule_table(features, candidate_table)[0]
        current_reward = _policy_reward(current_actions, labels)
        candidate_reward = _policy_reward(candidate_actions, labels)
        metrics["current_policy_reward"] = current_reward
        metrics["candidate_policy_reward"] = candidate_reward
        if candidate_reward < current_reward:
            return rule_table.copy(), metrics
    if candidate_cost > current_cost:
        return rule_table.copy(), metrics
    return candidate_table, metrics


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

    # Fix NumPy and PyTorch seeds before replay sampling and network initialization
    # so a fixed CLI seed reproduces the same model-training trajectory.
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

    # Shuffle each epoch, then visit every standardized flow once per pass.
    for _ in range(epochs):
        epoch_indices = _balanced_epoch_indices(labels, rng)
        epoch_offset = 0
        while epoch_offset < len(epoch_indices):
            # Keep each action-selection batch within one Q-network update interval.
            steps_to_update = effective_batch_size - (
                agent.mem_cntr % effective_batch_size
            )
            batch_end = min(
                epoch_offset + steps_to_update,
                len(epoch_indices),
            )
            batch_indices = epoch_indices[epoch_offset:batch_end]
            batch_actions = agent.choose_actions(features[batch_indices])

            for index, action in zip(batch_indices, batch_actions):
                state = features[index]
                is_malicious = bool(labels[index])
                expected_action = int(is_malicious)
                # INSPECT is intermediate: class-specific base rewards penalize or
                # permit uncertain packet handling without accepting or dropping it.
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

            epoch_offset = batch_end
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
        help="Path to a CICIoT2023 CSV, Parquet, or SQLite database",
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
        "--action-counts-output",
        type=Path,
        help="CSV action-count summary path (default: <dataset>_action_counts.csv)",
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
    parser.add_argument(
        "--database-dataset",
        help=(
            "Select one exact SQLite source tag; by default all source tags "
            f"except {MERGED_SOURCE_DATASET} are used"
        ),
    )
    parser.add_argument(
        "--database-category",
        help="Database category filter, such as Benign_Final or DDoS",
    )
    parser.add_argument(
        "--dataset-sample",
        type=int,
        default=DEFAULT_CATEGORY_SAMPLE,
        help="SQLite flows sampled per non-benign category",
    )
    parser.add_argument(
        "--benign-sample",
        type=int,
        help="Absolute SQLite benign sample count; overrides the multiplier",
    )
    parser.add_argument(
        "--benign-sample-multiplier",
        type=float,
        default=DEFAULT_BENIGN_SAMPLE_MULTIPLIER,
        help="SQLite benign flows sampled per selected attack flow",
    )
    parser.add_argument(
        "--dataset-exclude",
        default="",
        help="SQLite categories to exclude, separated by commas or semicolons",
    )
    parser.add_argument(
        "--dataset-include",
        default="",
        help="Override exclusions and include only these SQLite categories",
    )
    parser.add_argument(
        "--additional-database-dataset",
        help="Source database population for the additional database input",
    )
    parser.add_argument(
        "--additional-database-category",
        help="Database category filter for the additional database input",
    )
    parser.add_argument("--epochs", type=int, default=3, help="Training passes over the data")
    parser.add_argument(
        "--rounds",
        type=int,
        default=1,
        help="Number of independently randomized SQLite training rounds",
    )
    parser.add_argument("--batch-size", type=int, default=256, help="DQN replay batch size")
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

    # Random seeds improve reproducibility for debugging, while random-seed mode
    # deliberately tests policy robustness across different reservoir samples.
    effective_seed = (
        secrets.randbelow(2**31 - 1)
        if args.random_seed
        else args.seed
    )

    if args.max_rows is not None and args.max_rows < 1:
        parser.error("--max-rows must be at least 1.")
    if args.additional_max_rows is not None and args.additional_max_rows < 1:
        parser.error("--additional-max-rows must be at least 1.")
    if args.dataset_sample < 0:
        parser.error("--dataset-sample must be non-negative.")
    if args.benign_sample is not None and args.benign_sample < 0:
        parser.error("--benign-sample must be non-negative.")
    if args.benign_sample_multiplier < 0:
        parser.error("--benign-sample-multiplier must be non-negative.")
    if args.rounds < 1:
        parser.error("--rounds must be at least 1.")
    if args.additional_dataset is not None and args.additional_dataset_option is not None:
        parser.error("Specify the additional dataset either positionally or with --additional-dataset, not both.")

    additional_dataset = args.additional_dataset_option or args.additional_dataset
    included_categories = _parse_category_list(args.dataset_include)
    excluded_categories = _parse_category_list(args.dataset_exclude)
    if args.additional_label is not None and additional_dataset is None:
        parser.error("--additional-label requires an additional dataset.")

    datasets = [args.dataset]
    if additional_dataset is not None:
        datasets.append(additional_dataset)

    for dataset in datasets:
        if not dataset.is_file():
            parser.error(f"Dataset file does not exist: {dataset}")
        if dataset.suffix.lower() not in DATASET_SUFFIXES:
            parser.error("Dataset files must use .csv, .parquet, .pq, .sqlite3, .sqlite, or .db.")
    output_formats = {".csv", *PARQUET_SUFFIXES}
    if args.output is not None and args.output.suffix.lower() not in output_formats:
        parser.error("Output files must use the .csv, .parquet, or .pq extension.")
    if (
        args.rules_output is not None
        and args.rules_output.suffix.lower() not in output_formats
    ):
        parser.error("Rule table files must use the .csv, .parquet, or .pq extension.")
    if (
        args.action_counts_output is not None
        and args.action_counts_output.suffix.lower() != ".csv"
    ):
        parser.error("Action-count output must use the .csv extension.")
    if args.rules_input is not None:
        if not args.rules_input.is_file():
            parser.error("Previous rule table does not exist.")
        if args.rules_input.suffix.lower() not in {".csv", *PARQUET_SUFFIXES}:
            parser.error("Previous rule table must use .csv, .parquet, or .pq format.")

    # Primary data is sampled independently from additional data so each input
    # contributes reproducible, but intentionally different, random rows.
    data_frames = [
        _read_training_dataset(
            args.dataset,
            max_rows=args.max_rows,
            seed=effective_seed,
            source_dataset=args.database_dataset,
            category=args.database_category,
            attack_sample=args.dataset_sample,
            benign_sample=args.benign_sample,
            benign_multiplier=args.benign_sample_multiplier,
            included_categories=included_categories,
            excluded_categories=excluded_categories,
        )
    ]
    if additional_dataset is not None:
        additional_data = _read_training_dataset(
            additional_dataset,
            max_rows=args.additional_max_rows,
            seed=effective_seed + 1,
            source_dataset=args.additional_database_dataset or args.database_dataset,
            category=args.additional_database_category or args.database_category,
            attack_sample=args.dataset_sample,
            benign_sample=args.benign_sample,
            benign_multiplier=args.benign_sample_multiplier,
            included_categories=included_categories,
            excluded_categories=excluded_categories,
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

            # Full-dataset labeling is an explicit feature for a known benign or
            # malicious corpus whose source may have no useful target column.
            additional_data = additional_data.copy()
            additional_data[label_column] = (
                0 if args.additional_label == "benign" else "Malicious"
            )

        data_frames.append(additional_data)
    # Concatenate source populations first, then shuffle them so ordered source
    # boundaries cannot bias gradient and replay sampling.
    data = pd.concat(data_frames, ignore_index=True, sort=False)
    data = data.sample(frac=1, random_state=effective_seed).reset_index(drop=True)

    def sample_round(round_index: int) -> pd.DataFrame:
        if round_index == 0:
            return data

        round_seed = effective_seed + round_index * 1_000_003
        round_frames = [
            _read_training_dataset(
                args.dataset,
                max_rows=args.max_rows,
                seed=round_seed,
                source_dataset=args.database_dataset,
                category=args.database_category,
                attack_sample=args.dataset_sample,
                benign_sample=args.benign_sample,
                benign_multiplier=args.benign_sample_multiplier,
                included_categories=included_categories,
                excluded_categories=excluded_categories,
            )
        ]
        if additional_dataset is not None:
            round_additional = _read_training_dataset(
                additional_dataset,
                max_rows=args.additional_max_rows,
                seed=round_seed + 1,
                source_dataset=(
                    args.additional_database_dataset or args.database_dataset
                ),
                category=args.additional_database_category or args.database_category,
                attack_sample=args.dataset_sample,
                benign_sample=args.benign_sample,
                benign_multiplier=args.benign_sample_multiplier,
                included_categories=included_categories,
                excluded_categories=excluded_categories,
            )
            if args.additional_label is not None:
                label_column = _find_label_column(round_frames[0])
                try:
                    additional_label_column = _find_label_column(round_additional)
                except ValueError:
                    additional_label_column = label_column
                if additional_label_column != label_column:
                    round_additional = round_additional.rename(
                        columns={additional_label_column: label_column}
                    )
                round_additional = round_additional.copy()
                round_additional[label_column] = (
                    0 if args.additional_label == "benign" else "Malicious"
                )
            round_frames.append(round_additional)

        round_data = pd.concat(round_frames, ignore_index=True, sort=False)
        return round_data.sample(
            frac=1, random_state=round_seed
        ).reset_index(drop=True)

    print(
        "Dataset rows: "
        f"primary={len(data_frames[0])}, "
        f"additional={len(data_frames[1]) if len(data_frames) > 1 else 0}, "
        f"total={len(data)}"
    )

    # Explicit rule paths take priority; otherwise, the newest saved table in
    # the dataset tree seeds the next continuous refinement run automatically.
    previous_rules_path = args.rules_input
    if previous_rules_path is None and not args.no_auto_rules:
        previous_rules_path = _find_latest_rule_table(args.dataset)

    previous_rules = None
    if previous_rules_path is not None:
        previous_rules = _read_dataset(previous_rules_path)
        previous_rules.columns = previous_rules.columns.map(str.lower)
        print(f"Seeding rules from: {previous_rules_path}")

    final_rule_table = previous_rules
    for round_index in range(args.rounds):
        print(f"\nTraining round {round_index + 1}/{args.rounds}")
        round_data = sample_round(round_index)
        print(f"Randomized round rows: {len(round_data)}")
        decisions, rule_table = generate_rules(
            round_data,
            previous_rules=previous_rules,
            epochs=args.epochs,
            batch_size=args.batch_size,
            learning_rate=args.learning_rate,
            seed=effective_seed + round_index,
        )

        round_features = _numeric_feature_frame(
            decisions,
            _find_label_column(decisions),
        )
        rule_table, reconfiguration_metrics = _paper_reconfigure_rule_table(
            round_features,
            rule_table,
            labels=_malicious_labels(
                decisions[_find_label_column(decisions)]
            ),
        )
        decisions["action"], decisions["matched_rule"] = _apply_rule_table(
            round_features,
            rule_table,
        )
        print(
            "Reconfiguration metrics: "
            f"comparison_cost={reconfiguration_metrics['candidate_comparison_cost']:.4f}, "
            f"throughput_proxy_gain="
            f"{reconfiguration_metrics['throughput_proxy_gain']:.4%}"
        )
        previous_rules = rule_table
        final_rule_table = rule_table

    rule_table = final_rule_table if final_rule_table is not None else previous_rules
    print(f"Run seed: {effective_seed}")
    output_suffix = ".csv" if args.dataset.suffix.lower() in {".sqlite3", ".sqlite", ".db"} else args.dataset.suffix.lower()
    # Timestamped directories preserve each run while explicit output paths can
    # still override them for workflows that require stable filenames. SQLite is
    # an input corpus, so default results are CSV rather than attempting to
    # overwrite the source database.
    timestamp = time.strftime("%Y%m%d_%H%M%S")
    output_dir = args.dataset.parent / f"{args.dataset.stem}_{timestamp}"
    output_path = args.output or output_dir / (
        f"{args.dataset.stem}_firewall_rules{output_suffix}"
    )
    rules_output_path = args.rules_output or output_dir / (
        f"{args.dataset.stem}_static_rules{output_suffix}"
    )
    action_counts_output_path = args.action_counts_output or output_dir / (
        f"{args.dataset.stem}_action_counts.csv"
    )
    resolved_output_paths = {
        output_path.resolve(),
        rules_output_path.resolve(),
        action_counts_output_path.resolve(),
    }
    if len(resolved_output_paths) != 3:
        parser.error("Decision, rule, and action-count outputs must use different paths.")

    action_counts = (
        decisions["action"]
        .value_counts()
        .rename_axis("action")
        .reset_index(name="count")
    )
    _write_dataset(decisions, output_path)
    _write_dataset(rule_table, rules_output_path)
    _write_dataset(action_counts, action_counts_output_path)

    print(f"Saved firewall decisions to: {output_path}")
    print(f"Saved static firewall rule table to: {rules_output_path}")
    print(f"Saved action counts to: {action_counts_output_path}")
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

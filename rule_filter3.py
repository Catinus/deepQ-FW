
import argparse
import secrets
import sqlite3
from datetime import datetime
from fractions import Fraction
from pathlib import Path
import re

import pandas as pd


DATABASE_PATH = Path("CIC23/cic23.sqlite3")
BENIGN_EXCLUDE = "Benign_Final"
DATASET_EXCLUDE = ""
BENIGN_CATEGORY = BENIGN_EXCLUDE
DATASET_SAMPLE = 100000
BENIGN_SAMPLE_MULTIPLIER = 2

PORTSCAN = 0.9383
BRUTEFORCE = 0.0009
DGA = 0.0012 #Mirai, I know this isnt really one to one, but as bot nets i am not bothered to redo category at 2am
PING_FLOOD = 0.0012
COMMAND_INJ = 0.0012
BOT_GENUA = 0.0023  #this covers wide range of RCE attacks
DNS_DOS = 0.0018
PASSWD_HTTP = 0.0135 #this will fold into brute force
OTHER = 0.0396

BRUTE_PASS_CBL = BRUTEFORCE + PASSWD_HTTP


# Explicit shares are fractions of --dataset-sample and should total 1.
# Unlisted categories share any remaining fraction by available flow counts.
# If a category lacks enough flows, its unused share is redistributed.
ATTACK_CATEGORY_PERCENTAGES: dict[str, float] = {
    # PORTSCAN (5 subtypes)
    "Recon-HostDiscovery": PORTSCAN / 5,
    "Recon-OSScan": PORTSCAN / 5,
    "Recon-PingSweep": PORTSCAN / 5,
    "Recon-PortScan": PORTSCAN / 5,
    "VulnerabilityScan": PORTSCAN / 5,

    # BRUTEFORCE + PASSWD_HTTP folded in (1 subtype)
    "DictionaryBruteForce": BRUTE_PASS_CBL,

    # DGA (3 subtypes)
    #"Mirai-greeth_flood": DGA / 3,
    "Mirai-greip_flood": DGA / 2,
    "Mirai-udpplain": DGA / 2,

    # PING_FLOOD (1 subtype)
    "DDoS-ICMP_Flood": PING_FLOOD / 1,

    # COMMAND_INJ (1 subtype)
    "CommandInjection": COMMAND_INJ / 1,

    # BOT_GENUA (5 subtypes)
    "Backdoor_Malware": BOT_GENUA / 5,
    "SqlInjection": BOT_GENUA / 5,
    "Uploading_Attack": BOT_GENUA / 5,
    "XSS": BOT_GENUA / 5,
    "BrowserHijacking": BOT_GENUA / 5,

    # DNS_DOS (1 subtype)
    "DNS_Spoofing": DNS_DOS / 1,

    # OTHER (16 subtypes)
    "DDoS-ACK_Fragmentation": OTHER / 16,
    "DDoS-HTTP_Flood": OTHER / 16,
    "DDoS-ICMP_Fragmentation": OTHER / 16,
    "DDoS-PSHACK_FLOOD": OTHER / 16,
    "DDoS-RSTFINFLOOD": OTHER / 16,
    "DDoS-SYN_Flood": OTHER / 16,
    "DDoS-SlowLoris": OTHER / 16,
    "DDoS-SynonymousIP_Flood": OTHER / 16,
    "DDoS-TCP_Flood": OTHER / 16,
    "DDoS-UDP_Flood": OTHER / 16,
    "DDoS-UDP_Fragmentation": OTHER / 16,
    "DoS-HTTP_Flood": OTHER / 16,
    "DoS-SYN_Flood": OTHER / 16,
    "DoS-TCP_Flood": OTHER / 16,
    "DoS-UDP_Flood": OTHER / 16,
    "MITM-ArpSpoofing": OTHER / 16,
}
MERGED_SOURCE_DATASET = "MERGED_CSV"
MERGED_CATEGORY_EXCLUDE = ("Mirai-greeth_flood", "VulnerabilityScan")
RULESET_PATH = Path("CIC23/cic23_20261204_214311/cic23_static_rules.csv")


def normalize_column_name(column: object) -> str:
    return str(column).strip().lower()


def parse_categories(value: str) -> list[str]:
    return [
        category.strip()
        for category in re.split(r"[,;]", value)
        if category.strip()
    ]


def normalize_category_name(category: str) -> str:
    return re.sub(r"[^a-z0-9]", "", category.lower())


def resolve_feature_column(flow: pd.DataFrame, feature: str) -> str:
    normalized_feature = normalize_column_name(feature)
    normalized_columns = {
        normalize_column_name(column): column
        for column in flow.columns
    }
    canonical_feature = re.sub(r"[\s_]+", "", normalized_feature)
    for normalized, original in normalized_columns.items():
        if re.sub(r"[\s_]+", "", normalized) == canonical_feature:
            return original
    raise ValueError(f"Rule feature not found in sampled flows: {feature}")


def apply_rule_table(
    flows: pd.DataFrame,
    rule_table: pd.DataFrame,
) -> pd.DataFrame:
    actions = pd.Series(
        rule_table.loc[
            rule_table["match_type"].str.upper().eq("DEFAULT"),
            "action",
        ].iloc[-1],
        index=flows.index,
        dtype=object,
    )
    matched_rules = pd.Series("DEFAULT", index=flows.index, dtype=object)
    unassigned = pd.Series(True, index=flows.index)

    for rule in rule_table.itertuples(index=False):
        if str(rule.match_type).upper() != "THRESHOLD":
            continue

        feature = resolve_feature_column(flows, str(rule.feature))
        values = pd.to_numeric(flows[feature], errors="coerce")
        operator = str(rule.operator).strip()
        threshold = float(rule.threshold)
        if operator == ">":
            matches = (values > threshold) & unassigned
        elif operator == "<":
            matches = (values < threshold) & unassigned
        elif operator == ">=":
            matches = (values >= threshold) & unassigned
        elif operator == "<=":
            matches = (values <= threshold) & unassigned
        elif operator == "=":
            matches = (values == threshold) & unassigned
        else:
            raise ValueError(f"Unsupported static rule operator: {operator}")

        actions.loc[matches] = rule.action
        matched_rules.loc[matches] = rule.rule_id
        unassigned.loc[matches] = False

    flows["action"] = actions
    flows["matched_rule"] = matched_rules
    return flows


def category_predicate(
    category: str,
    *,
    exclude_merged_source: bool = False,
    merged_label_excludes: set[str] | None = None,
) -> tuple[str, list[object]]:
    predicates = ["__cic23_source_category = ?"]
    parameters: list[object] = [category]
    if exclude_merged_source:
        predicates.append(
            "LOWER(COALESCE(__cic23_source_dataset, '')) != LOWER(?)"
        )
        parameters.append(MERGED_SOURCE_DATASET)
    elif merged_label_excludes:
        normalized_label = (
            "LOWER(REPLACE(REPLACE(REPLACE(COALESCE(Label, ''), '-', ''), "
            "'_', ''), ' ', ''))"
        )
        placeholders = ", ".join("?" for _ in merged_label_excludes)
        predicates.append(
            "(LOWER(COALESCE(__cic23_source_dataset, '')) != LOWER(?) "
            f"OR {normalized_label} NOT IN ({placeholders}))"
        )
        parameters.append(MERGED_SOURCE_DATASET)
        parameters.extend(sorted(merged_label_excludes))
    return " AND ".join(predicates), parameters


def count_category(
    connection: sqlite3.Connection,
    category: str,
    *,
    exclude_merged_source: bool = False,
    merged_label_excludes: set[str] | None = None,
) -> int:
    predicate, parameters = category_predicate(
        category,
        exclude_merged_source=exclude_merged_source,
        merged_label_excludes=merged_label_excludes,
    )
    row = connection.execute(
        f"SELECT COUNT(*) FROM flows WHERE {predicate}",
        parameters,
    ).fetchone()
    return int(row[0])


def sample_category(
    connection: sqlite3.Connection,
    category: str,
    sample_size: int,
    *,
    exclude_merged_source: bool = False,
    merged_label_excludes: set[str] | None = None,
) -> pd.DataFrame:
    """Sample a category while excluding selected merged-source rows."""
    predicate, parameters = category_predicate(
        category,
        exclude_merged_source=exclude_merged_source,
        merged_label_excludes=merged_label_excludes,
    )
    parameters.append(sample_size)
    query = (
        "SELECT * FROM flows "
        f"WHERE {predicate} "
        "ORDER BY random() LIMIT ?"
    )
    return pd.read_sql_query(query, connection, params=parameters)


def get_categories(connection: sqlite3.Connection) -> list[str]:
    rows = connection.execute(
        "SELECT DISTINCT __cic23_source_category "
        "FROM flows "
        "WHERE __cic23_source_category IS NOT NULL "
        "ORDER BY __cic23_source_category"
    )
    return [str(row[0]) for row in rows]


def split_sample_counts(category_count: int, sample_size: int) -> list[int]:
    if category_count == 0:
        return []
    base, remainder = divmod(sample_size, category_count)
    return [
        base + (1 if index < remainder else 0)
        for index in range(category_count)
    ]


def allocate_sample_counts(
    category_counts: dict[str, int],
    sample_size: int,
    category_percentages: dict[str, float] | None = None,
) -> dict[str, int]:
    """Allocate the sample budget by fractions, respecting category availability."""
    if sample_size < 0:
        raise ValueError("The sample size must be non-negative.")
    allocations = {category: 0 for category in category_counts}
    available_counts = {
        category: count for category, count in category_counts.items() if count > 0
    }
    total_available = sum(available_counts.values())
    target_size = min(sample_size, total_available)
    if target_size == 0:
        return allocations

    configured_percentages = category_percentages or {}
    normalized_percentages: dict[str, Fraction] = {}
    for category, percentage in configured_percentages.items():
        normalized_category = category.strip().lower()
        if normalized_category in normalized_percentages:
            raise ValueError(
                f"Duplicate attack percentage configuration for {category}."
            )
        try:
            fraction = Fraction(str(percentage))
        except (ValueError, ZeroDivisionError) as error:
            raise ValueError(
                f"Invalid attack percentage for {category}: {percentage}"
            ) from error
        if fraction < 0 or fraction > 1:
            raise ValueError(
                f"Attack percentage for {category} must be between 0 and 1."
            )
        normalized_percentages[normalized_category] = fraction

    active_percentages = {
        category: normalized_percentages[category.strip().lower()]
        for category in available_counts
        if category.strip().lower() in normalized_percentages
    }

    if not active_percentages:
        weights = {
            category: Fraction(count, total_available)
            for category, count in available_counts.items()
        }
    else:
        configured_total = sum(active_percentages.values(), Fraction(0))
        if configured_total > 1:
            raise ValueError(
                "Configured attack category percentages cannot total more than 1."
            )

        unconfigured_categories = [
            category
            for category in available_counts
            if category not in active_percentages
        ]
        remaining_percentage = Fraction(1) - configured_total
        unconfigured_total = sum(
            available_counts[category] for category in unconfigured_categories
        )
        weights = {
            category: percentage
            for category, percentage in active_percentages.items()
        }
        if unconfigured_total:
            for category in unconfigured_categories:
                weights[category] = (
                    remaining_percentage
                    * available_counts[category]
                    / unconfigured_total
                )

    remaining_capacities = available_counts.copy()
    active_categories = set(available_counts)
    remaining_size = target_size
    while remaining_size:
        active_weight_total = sum(
            (weights[category] for category in active_categories),
            Fraction(0),
        )
        if active_weight_total:
            active_weights = {
                category: weights[category] / active_weight_total
                for category in active_categories
            }
        else:
            active_capacity = sum(
                remaining_capacities[category]
                for category in active_categories
            )
            active_weights = {
                category: Fraction(
                    remaining_capacities[category],
                    active_capacity,
                )
                for category in active_categories
            }

        quotas = {
            category: remaining_size * active_weights[category]
            for category in active_categories
        }
        saturated_categories = [
            category
            for category, quota in quotas.items()
            if quota >= remaining_capacities[category]
        ]
        if saturated_categories:
            for category in saturated_categories:
                count = remaining_capacities[category]
                allocations[category] += count
                remaining_size -= count
                active_categories.remove(category)
            continue

        remainders: dict[str, Fraction] = {}
        for category, quota in quotas.items():
            whole_flows = quota.numerator // quota.denominator
            allocations[category] += whole_flows
            remaining_capacities[category] -= whole_flows
            remaining_size -= whole_flows
            remainders[category] = quota - whole_flows

        for category in sorted(
            active_categories,
            key=lambda item: (-remainders[item], item),
        ):
            if remaining_size == 0:
                break
            allocations[category] += 1
            remaining_capacities[category] -= 1
            remaining_size -= 1
        break
    return allocations


def normalize_flow_columns(flows: pd.DataFrame) -> pd.DataFrame:
    flows = flows.copy()
    flows.columns = [
        normalize_column_name(column) for column in flows.columns
    ]
    return flows


def build_flow_ruling_report(flows: pd.DataFrame) -> pd.DataFrame:
    report = (
        flows.groupby(["action", "matched_rule"], dropna=False)
        .size()
        .reset_index(name="flow_count")
        .sort_values(["action", "flow_count"], ascending=[True, False])
        .reset_index(drop=True)
    )
    report["flow_percentage"] = (
        report["flow_count"] / len(flows) * 100.0
        if len(flows)
        else 0.0
    )
    return report


def build_output_directory(
    database_path: Path,
    excluded_categories: list[str],
    timestamp: str,
    included_categories: list[str] | None = None,
) -> Path:
    if included_categories:
        selection_text = "include_" + "-".join(
            re.sub(r"[^A-Za-z0-9]+", "_", category).strip("_")
            for category in included_categories
        )
    else:
        selection_text = "exclude_" + "-".join(
            re.sub(r"[^A-Za-z0-9]+", "_", category).strip("_")
            for category in excluded_categories
        )
    output_directory = database_path.parent / (
        f"rule_filter_{timestamp}_{selection_text}"
    )
    output_directory.mkdir(parents=True, exist_ok=True)
    return output_directory


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Sample CIC23 flows, apply static rules, and export firewall decisions."
    )
    parser.add_argument("--database", type=Path, default=DATABASE_PATH)
    parser.add_argument(
        "--dataset-sample",
        type=int,
        default=DATASET_SAMPLE,
        help="Overall non-benign sample budget; category shares are set in DEFINE",
    )
    parser.add_argument(
        "--benign-sample",
        type=int,
        help="Absolute benign sample count; overrides --benign-sample-multiplier",
    )
    parser.add_argument(
        "--benign-sample-multiplier",
        type=float,
        default=BENIGN_SAMPLE_MULTIPLIER,
        help="Benign samples per sampled non-benign flow",
    )
    parser.add_argument(
        "--dataset-exclude",
        default=DATASET_EXCLUDE,
        help="Additional categories to exclude, separated by commas or semicolons",
    )
    parser.add_argument(
        "--dataset-include",
        default="",
        help="Override exclusions and include only these categories, separated by commas or semicolons",
    )
    parser.add_argument(
        "--merged-category-exclude",
        default=",".join(MERGED_CATEGORY_EXCLUDE),
        help=(
            "Category or Label values to exclude from MERGED_CSV rows; "
            "matching ignores case, spaces, hyphens, and underscores"
        ),
    )
    parser.add_argument("--ruleset", type=Path, default=RULESET_PATH)
    parser.add_argument("--seed", type=int)
    args = parser.parse_args()

    database_path = args.database.resolve()
    ruleset_path = args.ruleset.resolve()
    if not database_path.is_file():
        parser.error(f"SQLite database does not exist: {database_path}")
    if not ruleset_path.is_file():
        parser.error(f"Static rules CSV does not exist: {ruleset_path}")
    if (
        args.dataset_sample < 0
        or (args.benign_sample is not None and args.benign_sample < 0)
        or args.benign_sample_multiplier < 0
    ):
        parser.error("Dataset sample counts must be non-negative.")
    try:
        configured_attack_shares = [
            Fraction(str(share))
            for share in ATTACK_CATEGORY_PERCENTAGES.values()
        ]
    except (ValueError, ZeroDivisionError) as error:
        parser.error(f"Invalid attack category percentage: {error}")
    if any(share < 0 or share > 1 for share in configured_attack_shares):
        parser.error("Each attack category percentage must be between 0 and 1.")
    if (
        configured_attack_shares
        and abs(sum(configured_attack_shares, Fraction(0)) - 1)
        > Fraction(1, 1_000_000_000_000)
    ):
        parser.error("ATTACK_CATEGORY_PERCENTAGES must add up to 1.")

    excluded_categories = list(dict.fromkeys(
        [BENIGN_EXCLUDE, *parse_categories(args.dataset_exclude)]
    ))
    included_categories = parse_categories(args.dataset_include)
    merged_category_excludes = {
        normalize_category_name(category)
        for category in parse_categories(args.merged_category_exclude)
    }
    included_normalized = {
        category.lower() for category in included_categories
    }
    excluded_normalized = {
        category.lower() for category in excluded_categories
    }
    seed = args.seed if args.seed is not None else secrets.randbelow(2**31 - 1)

    with sqlite3.connect(database_path) as connection:
        categories = get_categories(connection)
        normalized_available_categories = {
            category.lower() for category in categories
        }
        unknown_percentage_categories = [
            category
            for category in ATTACK_CATEGORY_PERCENTAGES
            if category.strip().lower() not in normalized_available_categories
        ]
        if unknown_percentage_categories:
            raise ValueError(
                "Unknown attack percentage categories: "
                + ", ".join(unknown_percentage_categories)
            )
        benign_percentage_categories = [
            category
            for category in ATTACK_CATEGORY_PERCENTAGES
            if category.strip().lower() == BENIGN_CATEGORY.lower()
        ]
        if benign_percentage_categories:
            raise ValueError(
                "Benign categories cannot be configured in "
                "ATTACK_CATEGORY_PERCENTAGES."
            )
        available_normalized = {
            category.lower(): category for category in categories
        }
        missing_includes = [
            category
            for category in included_categories
            if category.lower() not in available_normalized
        ]
        if missing_includes:
            raise ValueError(
                "Unknown included categories: " + ", ".join(missing_includes)
            )
        sampled_frames: list[pd.DataFrame] = []

        if included_categories:
            malicious_categories = [
                category
                for category in categories
                if category.lower() in included_normalized
                and category.lower() != BENIGN_CATEGORY.lower()
            ]
        else:
            malicious_categories = [
                category
                for category in categories
                if category.lower() not in excluded_normalized
                and category.lower() != BENIGN_CATEGORY.lower()
            ]
        category_counts = {
            category: count_category(
                connection,
                category,
                exclude_merged_source=(
                    normalize_category_name(category)
                    in merged_category_excludes
                ),
                merged_label_excludes=merged_category_excludes,
            )
            for category in malicious_categories
        }
        category_sample_counts = allocate_sample_counts(
            category_counts,
            args.dataset_sample,
            ATTACK_CATEGORY_PERCENTAGES,
        )
        for category in malicious_categories:
            sampled = sample_category(
                connection,
                category,
                category_sample_counts[category],
                exclude_merged_source=(
                    normalize_category_name(category)
                    in merged_category_excludes
                ),
                merged_label_excludes=merged_category_excludes,
            )
            if not sampled.empty:
                sampled_frames.append(sampled)

        sampled_non_benign_count = sum(len(frame) for frame in sampled_frames)
        benign_sample_size = (
            args.benign_sample
            if args.benign_sample is not None
            else int(sampled_non_benign_count * args.benign_sample_multiplier)
        )
        benign_categories = [
            category
            for category in categories
            if category.lower() == BENIGN_CATEGORY.lower()
        ]
        benign_category_counts = split_sample_counts(
            len(benign_categories), benign_sample_size
        )
        for category, count in zip(benign_categories, benign_category_counts):
            sampled = sample_category(connection, category, count)
            if not sampled.empty:
                sampled_frames.append(sampled)

    if not sampled_frames:
        raise RuntimeError("No flows matched the requested sampling configuration.")

    sampled_flows = pd.concat(sampled_frames, ignore_index=True)
    sampled_flows = normalize_flow_columns(sampled_flows)
    sampled_flows = sampled_flows.sample(frac=1.0, random_state=seed).reset_index(drop=True)

    rule_table = pd.read_csv(ruleset_path)
    sampled_flows = apply_rule_table(sampled_flows, rule_table)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_directory = build_output_directory(
        database_path, excluded_categories, timestamp, included_categories
    )
    output_path = output_directory / "cic23_firewall_rules.csv"
    sampled_flows.to_csv(output_path, index=False)
    print(f"Saved {len(sampled_flows)} flows to {output_path}")

    ruling_report = build_flow_ruling_report(sampled_flows)
    report_path = output_directory / "cic23_flow_ruling_report.csv"
    ruling_report.to_csv(report_path, index=False, float_format="%.6f")
    print("\nStatic-rule flow ruling report:")
    print(
        ruling_report.to_string(
            index=False,
            formatters={"flow_percentage": lambda value: f"{value:.2f}%"},
        )
    )
    print(f"Saved flow ruling report to {report_path}")


if __name__ == "__main__":
    main()

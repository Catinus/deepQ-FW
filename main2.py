"""
Alt main, for testing purpose.

CUR TEST: latency calculation

"""
import torch as T
import numpy as np
import pandas as pd
import argparse
import json
from datetime import datetime
from pathlib import Path
import time

from DQN import DQN

file_path = "CIC23/rule_filter_20261104_153220_exclude_Benign_Final-Mirai_greeth_flood-DNS_Spoofing/cic23_firewall_rules.csv"
"""
Benign_Final/BenignTraffic.pcap.csv
DDoS-RSTFINFLOOD/DDoS-RSTFINFlood.pcap.csv
Recon-PortScan/Recon-PortScan.pcap.csv
DDoS-ICMP_Fragmentation/DDoS-ICMP_Fragmentation.pcap.csv
DDoS-ICMP_Flood/DDoS-ICMP_Flood.pcap.csv
rule_filter_20261104_153220_exclude_Benign_Final-Mirai_greeth_flood-DNS_Spoofing

DONT ASK WHY MY NAMING CONVENTION IS SO SHIT

"""

columns_selected = [
    "Header_Length", 
    "Protocol Type", #https://www.iana.org/assignments/protocol-numbers
    "Time_To_Live", 
    "fin_flag_number", 
    "syn_flag_number", 
    "rst_flag_number", 
    "ack_flag_number",
    "http",
    "https",
    "dns",  
    "TCP", 
    "UDP", 
    "avg",
    "std",
    "iat"
]


def resolve_feature_columns(frame):
    normalized_columns = {}
    for column in frame.columns:
        normalized = str(column).strip().lower().replace("_", "").replace(" ", "")
        normalized_columns.setdefault(normalized, column)

    resolved_columns = []
    missing_columns = []
    for selected in columns_selected:
        normalized = str(selected).strip().lower().replace("_", "").replace(" ", "")
        if normalized not in normalized_columns:
            missing_columns.append(selected)
            continue
        resolved_columns.append(normalized_columns[normalized])

    if missing_columns:
        raise ValueError(
            "Missing selected feature columns: " + ", ".join(missing_columns)
        )
    return resolved_columns


def resolve_column(frame, requested):
    requested_normalized = str(requested).strip().lower().replace("_", "").replace(" ", "")
    for column in frame.columns:
        normalized = str(column).strip().lower().replace("_", "").replace(" ", "")
        if normalized == requested_normalized:
            return column
    raise ValueError(f"Missing required column: {requested}")
"""["header_length",
    "protocol_type",
    "time_to_live",
    "rate",
    "fin_flag_number",
    "syn_flag_number",
    "rst_flag_number",
    "psh_flag_number",
    "ack_flag_number",
    "ece_flag_number",
    "cwr_flag_number",
    "ack_count",
    "syn_count",
    "fin_count",
    "rst_count",
    "http",
    "https",
    "dns",
    "telnet",
    "smtp",
    "ssh",
    "irc",
    "tcp",
    "udp",
    "dhcp",
    "arp",
    "icmp",
    "igmp",
    "ipv",
    "llc",
    "tot_sum",
    "min",
    "max",
    "avg",
    "std",
    "tot_size",
    "iat",
    "number",
    "variance"]""" #All columns in CIC2023


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "firewall_rules",
        nargs="?",
        default=file_path,
        help="Firewall decisions CSV used as input",
    )
    parser.add_argument(
        "--agent",
        type=Path,
        required=True,
        help="Saved secondary agent directory to import and use without training",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=4,
    )
    parser.add_argument(
        "--timing-repeats",
        type=int,
        default=10,
        help="Number of full-batch inference runs used to calculate average timing",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=-1,
        help="Flows per inference batch; use -1 to process all flows together",
    )

    args = parser.parse_args()
    file_path = args.firewall_rules
    imported_agent_directory = args.agent.resolve()
    seed = args.seed
    if args.timing_repeats < 1:
        parser.error("--timing-repeats must be at least 1")
    if args.batch_size != -1 and args.batch_size < 1:
        parser.error("--batch-size must be -1 or at least 1")

    # Load the dataset
    data = pd.read_csv(file_path)
    #print(data.columns.tolist())
    # use the previous evaluated firewall results for agent
    data_inspect = data[data["action"].str.contains("INSPECT", na=False, regex=False)]
    data_accept = data[data["action"].str.contains("ACCEPT", na=False, regex=False)]
    sample_accept = data_accept.sample(frac=0.05, random_state=seed)
    data_forward_final = (
        pd.concat([sample_accept, data_inspect])
        .sort_index()
        .reset_index(drop=True)
    )
    if data_forward_final.empty:
        raise ValueError("No ACCEPT or INSPECT flows are available for inference.")

    metadata_path = imported_agent_directory / "metadata.json"
    preprocessing_path = imported_agent_directory / "preprocessing.npz"
    model_path = imported_agent_directory / "agent_model.pt"
    if not metadata_path.is_file():
        raise FileNotFoundError(f"Missing imported agent metadata: {metadata_path}")
    if not preprocessing_path.is_file():
        raise FileNotFoundError(
            f"Missing imported agent preprocessing data: {preprocessing_path}"
        )
    if not model_path.is_file():
        raise FileNotFoundError(f"Missing imported agent model: {model_path}")
    imported_metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    columns_selected = imported_metadata["features"]

    resolved_features = resolve_feature_columns(data_forward_final)
    forwarded_features = data_forward_final[resolved_features].rename(
        columns={
            actual: selected
            for actual, selected in zip(resolved_features, columns_selected)
        }
    ).apply(
        pd.to_numeric, errors="coerce"
    )
    forwarded_features = forwarded_features.fillna(
        forwarded_features.median(numeric_only=True)
    ).fillna(0.0)
    preprocessing = np.load(preprocessing_path)
    imported_mean = preprocessing["mean"]
    imported_std = preprocessing["std"]
    if len(imported_mean) != len(columns_selected) or len(imported_std) != len(columns_selected):
        raise ValueError(
            "Imported preprocessing dimensions do not match the agent features."
        )
    states = (
        (forwarded_features.to_numpy(dtype=np.float32) - imported_mean.astype(np.float32))
        / np.where(imported_std == 0, 1.0, imported_std).astype(np.float32)
    )
    states = np.nan_to_num(states, copy=False)

    benign = pd.Series(False, index=data_forward_final.index)
    if "__cic23_source_category" in data_forward_final.columns:
        source_category = data_forward_final["__cic23_source_category"].astype(
            "string"
        ).str.strip().str.lower()
        benign |= source_category.eq("benign_final")

    label_column = resolve_column(data_forward_final, "Label")
    numeric_labels = pd.to_numeric(
        data_forward_final[label_column], errors="coerce"
    )
    text_labels = data_forward_final[label_column].astype("string").str.strip().str.lower()
    benign |= numeric_labels.eq(0) | text_labels.isin(
        {"0", "false", "benign", "normal"}
    )

    malicious = (~benign).to_numpy(dtype=bool)

    if imported_metadata.get("n_actions", 2) != 2:
        raise ValueError("The imported agent must have exactly two actions.")
    model = DQN(
        lr=0.0003,
        input_dim=(states.shape[1],),
        fc1_dim=256,
        fc2_dim=256,
        n_actions=2,
        device="cuda" if T.cuda.is_available() else "cpu",
        #device="cpu"
    )
    model.load_state_dict(T.load(model_path, map_location=model.device))
    model.eval()
    state_tensor = T.as_tensor(states, dtype=T.float32, device=model.device)
    synchronize = model.device.type == "cuda"
    batch_size = len(state_tensor) if args.batch_size == -1 else args.batch_size

    def run_inference_batches():
        batch_decisions = []
        for start in range(0, len(state_tensor), batch_size):
            batch = state_tensor[start : start + batch_size]
            batch_decisions.append(model(batch).argmax(dim=1))
        return T.cat(batch_decisions).cpu().tolist()

    with T.inference_mode():
        for _ in range(10):
            run_inference_batches()
        if synchronize:
            T.cuda.synchronize(model.device)

        batch_times = []
        decisions = None
        for _ in range(args.timing_repeats):
            if synchronize:
                T.cuda.synchronize(model.device)
            started_at = time.perf_counter()
            decisions = run_inference_batches()
            if synchronize:
                T.cuda.synchronize(model.device)
            batch_times.append(time.perf_counter() - started_at)

    average_batch_seconds = float(np.mean(batch_times))
    flow_count = len(decisions)
    print(f"Inference batch size: {batch_size} flows")
    print(f"Average full-pass inference time: {average_batch_seconds:.6f} seconds")
    print(
        "Amortized inference time per flow: "
        f"{average_batch_seconds / flow_count:.9f} seconds"
    )
    print(f"Amortized throughput: {flow_count / average_batch_seconds:.2f} flows/second")

    # Batch-size-1 timing can be added here using one-row slices of state_tensor.

    data_forward_final["secondary_action"] = [
        "DROP" if action == 1 else "ACCEPT" for action in decisions
    ]
    data_forward_final["ground_truth"] = np.where(
        malicious, "malicious", "benign"
    )
    data_forward_final["malicious"] = malicious
    agent_processed_rows = data_forward_final[
        data_forward_final["secondary_action"].isin(["ACCEPT", "DROP"])
    ].copy()
    if len(agent_processed_rows) != len(states):
        raise RuntimeError(
            "Agent output count does not match the number of processed flows: "
            f"{len(agent_processed_rows)} != {len(states)}"
        )
    wrongly_actioned_rows = agent_processed_rows[
        (
            (agent_processed_rows["ground_truth"] == "benign")
            & (agent_processed_rows["secondary_action"] == "DROP")
        )
        | (
            (agent_processed_rows["ground_truth"] == "malicious")
            & (agent_processed_rows["secondary_action"] == "ACCEPT")
        )
    ].copy()
    wrongly_actioned_rows["error_type"] = np.where(
        wrongly_actioned_rows["ground_truth"] == "benign",
        "benign drop",
        "attack acceptance",
    )
    display_columns = {
        actual: selected
        for actual, selected in zip(resolved_features, columns_selected)
    }
    report_columns = columns_selected + [
        "ground_truth",
        "malicious",
        "secondary_action",
    ]
    secondary_report = agent_processed_rows.rename(columns=display_columns)[
        report_columns
    ]
    #print(secondary_report)

    action_outcomes = pd.DataFrame({
        "ground_truth": ["benign", "benign", "malicious", "malicious"],
        "secondary_action": ["ACCEPT", "DROP", "ACCEPT", "DROP"],
        "outcome": [
            "benign acceptance",
            "benign drop",
            "attack acceptance",
            "attack drop",
        ],
    })
    outcome_counts = (
        agent_processed_rows.groupby(
            ["ground_truth", "secondary_action"], observed=True
        )
        .size()
        .rename("count")
    )
    action_outcomes["count"] = [
        outcome_counts.get((row.ground_truth, row.secondary_action), 0)
        for row in action_outcomes.itertuples(index=False)
    ]
    ground_truth_counts = (
        agent_processed_rows.groupby("ground_truth", observed=True)
        .size()
        .rename("total_flows")
    )
    action_outcomes["total_flows"] = [
        ground_truth_counts.get(row, 0)
        for row in action_outcomes["ground_truth"]
    ]
    action_outcomes["rate"] = np.divide(
        action_outcomes["count"],
        action_outcomes["total_flows"],
        out=np.zeros(len(action_outcomes), dtype=np.float64),
        where=action_outcomes["total_flows"].to_numpy() != 0,
    )

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    agent_directory = Path(file_path).resolve().parent / f"{timestamp}_inference"
    agent_directory.mkdir(parents=True, exist_ok=True)
    secondary_report.to_csv(
        agent_directory / "secondary_action_report.csv",
        index=False,
    )
    agent_processed_rows.to_csv(
        agent_directory / "agent_actions.csv",
        index=False,
    )
    wrongly_actioned_rows.to_csv(
        agent_directory / "wrongly_actioned_flows.csv",
        index=False,
    )
    action_outcomes.to_csv(
        agent_directory / "action_report_summary.csv",
        index=False,
        float_format="%.6f",
    )
    print("\nAgent action outcomes:")
    print(action_outcomes.to_string(index=False, formatters={"rate": "{:.2%}".format}))

    print(f"Inference reports saved to: {agent_directory}")

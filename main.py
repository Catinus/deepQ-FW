import torch as T
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import numpy as np
import pandas as pd
import secrets
import argparse
import json
from datetime import datetime
from pathlib import Path

from DQN import DQN
from DQN import Agent
from set_rule_FW import set_rule_FW

MALICIOUS_DROP_REWARD = 1240.0
MALICIOUS_ACCEPT_PENALTY = -20000.0
BENIGN_ACCEPT_REWARD = 5.0
BENIGN_DROP_PENALTY = -350.0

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
        help="Saved secondary agent directory to import and use without training",
    )
    parser.add_argument(
        "--train-imported",
        action="store_true",
        help="Fine-tune the imported agent on the current firewall decisions",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=4
    )


    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--target-interval", type=int, default=500)
    parser.add_argument(
        "--wrong-flow-repeat",
        type=int,
        default=3,
        help="Store each incorrectly actioned flow this many extra times per round",
    )
    args = parser.parse_args()
    file_path = args.firewall_rules
    imported_agent_directory = args.agent.resolve() if args.agent else None
    if args.train_imported and not imported_agent_directory:
        parser.error("--train-imported requires --agent")
    if not args.seed:
        seed = secrets.randbelow(2**31 - 1)
    else:
        seed = args.seed
    rounds = args.rounds
    if rounds < 1:
        parser.error("--rounds must be at least 1")
    if args.wrong_flow_repeat < 0:
        parser.error("--wrong-flow-repeat must be non-negative")
    batch_size = args.batch_size
    if batch_size < 1:
        parser.error("--batch-size must be at least 1")
    if args.target_interval < 1:
        parser.error("--target-interval must be at least 1")

    # Load the dataset
    data = pd.read_csv(file_path)
    print(data.columns.tolist())
    # use the previous evaluated firewall results for agent
    data_inspect = data[data["action"].str.contains("INSPECT", na=False, regex=False)]
    data_accept = data[data["action"].str.contains("ACCEPT", na=False, regex=False)]
    sample_accept = data_accept.sample(frac=0.05, random_state=seed)
    data_forward_final = (
        pd.concat([sample_accept, data_inspect])
        .sort_index()
        .reset_index(drop=True)
    )

    imported_metadata = None
    if imported_agent_directory:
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
    feature_std = forwarded_features.std().replace(0.0, 1.0).fillna(1.0)
    if imported_agent_directory:
        preprocessing = np.load(preprocessing_path)
        imported_mean = preprocessing["mean"]
        imported_std = preprocessing["std"]
        if len(imported_mean) != len(columns_selected) or len(imported_std) != len(columns_selected):
            raise ValueError(
                "Imported preprocessing dimensions do not match the agent features."
            )
        preprocessing_mean = imported_mean
        preprocessing_std = np.where(imported_std == 0, 1.0, imported_std)
        states = (
            (forwarded_features.to_numpy(dtype=np.float32) - imported_mean.astype(np.float32))
            / np.where(imported_std == 0, 1.0, imported_std).astype(np.float32)
        )
    else:
        preprocessing_mean = forwarded_features.mean().to_numpy(dtype=np.float64)
        preprocessing_std = feature_std.to_numpy(dtype=np.float64)
        states = (
            (forwarded_features - forwarded_features.mean()) / feature_std
        ).to_numpy(dtype=np.float32)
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

    agent = Agent(
        gamma=0.99,
        epsilon=1.0,
        lr=0.0003,
        input_dims=(states.shape[1],),
        batch_size=min(batch_size, len(states)),
        n_actions=2,
        max_mem_size=max(1000, len(states)),
        device="cuda" if T.cuda.is_available() else "cpu",
        replace_target_interval=args.target_interval,
    )

    if imported_agent_directory:
        agent.Q_eval.load_state_dict(
            T.load(model_path, map_location=agent.Q_eval.device)
        )
        agent.Q_target.load_state_dict(agent.Q_eval.state_dict())
        agent.epsilon = 0.25 if args.train_imported else 1.0

    if not imported_agent_directory or args.train_imported:
        rng = np.random.default_rng(seed)
        wrong_flow_indices = np.empty(0, dtype=np.int64)
        for _ in range(rounds):
            indices = rng.permutation(len(states))
            if args.wrong_flow_repeat and len(wrong_flow_indices):
                wrong_actions = agent.choose_actions(states[wrong_flow_indices])
                wrong_actions = np.asarray(wrong_actions, dtype=np.int64)
                wrong_malicious = malicious[wrong_flow_indices]
                wrong_rewards = np.empty(len(wrong_flow_indices), dtype=np.float64)
                wrong_rewards[wrong_malicious] = np.where(
                    wrong_actions[wrong_malicious] == 1,
                    MALICIOUS_DROP_REWARD,
                    MALICIOUS_ACCEPT_PENALTY,
                )
                wrong_rewards[~wrong_malicious] = np.where(
                    wrong_actions[~wrong_malicious] == 0,
                    BENIGN_ACCEPT_REWARD,
                    BENIGN_DROP_PENALTY,
                )
                for wrong_index, wrong_action, wrong_reward in zip(
                    wrong_flow_indices,
                    wrong_actions,
                    wrong_rewards,
                ):
                    state = states[wrong_index]
                    for _ in range(args.wrong_flow_repeat):
                        agent.store_transition(
                            state,
                            int(wrong_action),
                            float(wrong_reward),
                            state,
                            True,
                        )

            for start in range(0, len(indices), batch_size):
                batch_indices = indices[start : start + batch_size]
                batch_actions = agent.choose_actions(states[batch_indices])
                for index, action in zip(batch_indices, batch_actions):
                    state = states[index]
                    if malicious[index]:
                        reward = (
                            MALICIOUS_DROP_REWARD
                            if action == 1
                            else MALICIOUS_ACCEPT_PENALTY
                        )
                    else:
                        reward = (
                            BENIGN_ACCEPT_REWARD
                            if action == 0
                            else BENIGN_DROP_PENALTY
                        )
                    agent.store_transition(state, action, reward, state, True)

                if agent.mem_cntr >= agent.batch_size:
                    agent.learn()

            with T.no_grad():
                state_tensor = T.as_tensor(
                    states, dtype=T.float32, device=agent.Q_eval.device
                )
                round_actions = agent.Q_eval(state_tensor).argmax(dim=1).cpu().numpy()
            wrong_flow_indices = np.flatnonzero(
                (malicious & (round_actions == 0))
                | (~malicious & (round_actions == 1))
            )

    agent.Q_eval.eval()
    with T.no_grad():
        state_tensor = T.as_tensor(states, dtype=T.float32, device=agent.Q_eval.device)
        decisions = agent.Q_eval(state_tensor).argmax(dim=1).cpu().tolist()

    all_forwarded_features = data[resolved_features].rename(
        columns={
            actual: selected
            for actual, selected in zip(resolved_features, columns_selected)
        }
    ).apply(pd.to_numeric, errors="coerce")
    all_forwarded_features = all_forwarded_features.fillna(
        forwarded_features.median(numeric_only=True)
    ).fillna(0.0)
    all_states = (
        all_forwarded_features.to_numpy(dtype=np.float32)
        - preprocessing_mean.astype(np.float32)
    ) / preprocessing_std.astype(np.float32)
    all_states = np.nan_to_num(all_states, copy=False)
    all_decisions = []
    with T.no_grad():
        for start in range(0, len(all_states), 8192):
            full_state_tensor = T.as_tensor(
                all_states[start : start + 8192],
                dtype=T.float32,
                device=agent.Q_eval.device,
            )
            all_decisions.extend(
                agent.Q_eval(full_state_tensor).argmax(dim=1).cpu().tolist()
            )
    firewall_rules_with_agent_actions = data.copy()
    firewall_rules_with_agent_actions["agent_actions"] = [
        "DROP" if action == 1 else "ACCEPT" for action in all_decisions
    ]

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
    print(secondary_report)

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
    agent_directory = Path(file_path).resolve().parent / f"{timestamp}_agent"
    agent_directory.mkdir(parents=True, exist_ok=True)
    secondary_report.to_csv(
        agent_directory / "secondary_action_report.csv",
        index=False,
    )
    full_actions_path = (
        agent_directory / "cic23_firewall_rules_with_agent_actions.csv"
    )
    firewall_rules_with_agent_actions.to_csv(full_actions_path, index=False)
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
    print(f"Saved all-flow agent decisions to: {full_actions_path}")

    T.save(
        agent.Q_eval.state_dict(),
        agent_directory / "agent_model.pt",
    )
    np.savez(
        agent_directory / "preprocessing.npz",
        mean=preprocessing_mean,
        std=preprocessing_std,
    )
    metadata = {
        "features": columns_selected,
        "resolved_features": resolved_features,
        "input_dims": states.shape[1],
        "n_actions": agent.n_actions,
        "actions": ["ACCEPT", "DROP"],
        "rounds": rounds,
        "firewall_rules": str(Path(file_path).resolve()),
    }
    (agent_directory / "metadata.json").write_text(
        json.dumps(metadata, indent=2),
        encoding="utf-8",
    )
    print(f"Secondary agent saved to: {agent_directory}")

import torch as T
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import numpy as np
import pandas as pd

from DQN import DQN
from DQN import Agent
from set_rule_FW import set_rule_FW

file_path = "V:/Homeworks/Y5S1/SYSC 4701/AttackDataset/CIC23/CSV/Benign_Final/BenignTraffic.pcap.csv"
"""
Benign_Final/BenignTraffic.pcap.csv
DDoS-RSTFINFLOOD/DDoS-RSTFINFlood.pcap.csv
Recon-PortScan/Recon-PortScan.pcap.csv
DDoS-ICMP_Fragmentation/DDoS-ICMP_Fragmentation.pcap.csv
DDoS-ICMP_Flood/DDoS-ICMP_Flood.pcap.csv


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
    # Load the dataset
    data = pd.read_csv(file_path)
    print(data.columns.tolist())
    # Execute the simulation function to apply deterministic rules and evaluate flows
    processed_data = set_rule_FW(data, default_policy="DROP")
    print("--- Dropped Flows Detail ---")
    dropped_flows = processed_data[processed_data["action"].str.contains("DROP")]
    #"""
    for index, row in dropped_flows.iterrows():
        print(f"Flow {index}: Action = {row['action']} | Rule = {row['matched_rule']}")
        # Print the data attributes/features for this dropped flow
        print(row.to_dict())
        print("-" * 40)
    #    """
    # Output the result distribution
    print("Firewall Action Distribution:")
    print(processed_data["action"].value_counts())
    
    print("\nMatched Rules Breakdown:")
    print(processed_data["matched_rule"].value_counts())

"""
if __name__ == "__main__":
    # Load the dataset
    data = pd.read_csv(file_path)
    # Select the relevant columns
    #data_selected = data[columns_selected]

    # Process each row (flow) through the firewall rules function directly
    results = []
    for i in range(len(data)):
        # Extract a single row dictionary or pass row data to your firewall rule evaluator
        row = data.iloc[i]
        
        # Evaluate your deterministic firewall rules (e.g., using np.select or conditional logic)
        # Assuming `evaluate_firewall_rules(row)` returns the decision string ("DROP", "ACCEPT", "SUS")
        decision = evaluate_firewall_rules(row)
        
        results.append(decision)

    # Add the processing results back to the original dataframe for analysis
    data["Firewall_Decision"] = results
    print(data["Firewall_Decision"].value_counts())
    """
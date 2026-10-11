import torch as T
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import numpy as np
import pandas as pd

from DQN import DQN
from DQN import Agent

file_path = "V:/Homeworks/Y5S1/SYSC 4701/AttackDataset/CIC23/CSV/Backdoor_Malware/Backdoor_Malware.pcap.csv"

columns_selected = [
    "Header_Length", 
    "Protocol Type", 
    "Time_To_Live", 
    "fin_flag_number", 
    "syn_flag_number", 
    "rst_flag_number", 
    "ack_flag_number", 
    "HTTP", 
    "HTTPS", 
    "DNS", 
    "TCP", 
    "UDP"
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
    #print(data.columns.tolist())
    # Select the relevant columns
    data_selected = data[columns_selected]

    # Convert the DataFrame to a NumPy array
    data_array = data_selected.to_numpy()

    # Convert the NumPy array to a PyTorch tensor
    data_tensor = T.tensor(data_array, dtype=T.float32)

    # Initialize the DQN agent
    input_dims = (data_tensor.shape[1],)  # Number of features in the input
    n_actions = 2  # Allow or Drop
    agent = Agent(gamma=0.99, epsilon=1.0, lr=0.001, input_dims=input_dims, batch_size=64, n_actions=n_actions)

    # Example: Choose an action for the first packet in the dataset
    observation = data_tensor[0].numpy()  # Get the first packet's features as a NumPy array
    action = agent.choose_action(observation)
    
    print("Selected Action for the first packet:", "Drop" if action == 1 else "Allow")
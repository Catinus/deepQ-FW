import numpy as np
import pandas as pd


def set_rule_FW(df: pd.DataFrame, default_policy: str = "DROP") -> pd.DataFrame:

    df = df.copy()
    df.columns = df.columns.str.lower().str.strip()
    print(df.columns.tolist())
    # Rule conditions adapted for flow-level statistical summaries
    #high rate of syn at high percentage with extremely low average packet size
    cond_syn_flood = (df.get("rate", pd.Series(0, index=df.index)) > 10000) & (df.get("syn_flag_number", pd.Series(0, index=df.index)) > 0.2) & (df.get("avg", pd.Series(0, index=df.index)) < 100)
    #high rate of ack at overly high percentage with extremely low average packet size
    cond_ack_flood = (df.get("rate", pd.Series(0, index=df.index)) > 12000) & (df.get("ack_flag_number", pd.Series(0, index=df.index)) > 0.85) & (df.get("avg", pd.Series(0, index=df.index)) < 100)
    #high rate of fin or rst at overly high percentage with extremely low average packet size
    cond_fin_rst_flood = (df.get("rate", pd.Series(0, index=df.index)) > 10000) & ((df.get("fin_flag_number", pd.Series(0, index=df.index)) > 0.4) | (df.get("rst_flag_number", pd.Series(0, index=df.index)) > 0.4)) & (df.get("avg", pd.Series(0, index=df.index)) < 100)

   


    cond_port_block = (
        (df.get("telnet", pd.Series(0, index=df.index)) > 0) 
        | (df.get("smtp", pd.Series(0, index=df.index)) > 0) 
        | (df.get("irc", pd.Series(0, index=df.index)) > 0) #In all benign traffic datasets, there are a small amount of IRC traffic, I elected to block it since its unlikely for most IoT devices to use IRC, and it is often used for botnet command and control.
    )
    cond_malformed = df.get("min", pd.Series(60, index=df.index)) < 20



    cond_gray_datarate = ((df.get("avg", pd.Series(0, index=df.index)) < 100) & (df.get("rate", pd.Series(0, index=df.index)) < 1000) & (df.get("std", pd.Series(0, index=df.index)) < 5))

    cond_gray_flag = (df.get("fin_flag_number", pd.Series(0, index=df.index)) > 0.15) | (df.get("syn_flag_number", pd.Series(0, index=df.index)) > 0.15) | (df.get("rst_flag_number", pd.Series(0, index=df.index)) > 0.15) | (df.get("psh_flag_number", pd.Series(0, index=df.index)) > 0.3) | (df.get("ack_flag_number", pd.Series(0, index=df.index)) > 0.15)


    cond_rate_limited_services = (
        ((df.get("arp", pd.Series(0, index=df.index))*df.get("rate", pd.Series(0, index=df.index))) > 500)    # effective ARP rate limit@500pps
        | ((df.get("icmp", pd.Series(0, index=df.index))*df.get("rate", pd.Series(0, index=df.index))) > 500)    # effective ICMP rate limit@500pps
        | ((df.get("igmp", pd.Series(0, index=df.index))*df.get("rate", pd.Series(0, index=df.index))) > 100)    # effective IGMP rate limit@100pps
        #| ((df.get("llc", pd.Series(0, index=df.index))*df.get("rate", pd.Series(0, index=df.index))) > 100)    # effective LLC rate limit@100pps
    )
    cond_low_rate_pass = ((df.get("rate", pd.Series(0, index=df.index)) < 1000))
    cond_allowed_services = (
        (df.get("http", pd.Series(0, index=df.index)) > 0)    # port 80 whitelist
        | (df.get("https", pd.Series(0, index=df.index)) > 0)  # port 443 whitelist
        | (df.get("dns", pd.Series(0, index=df.index)) > 0)    # port 53 whitelist
        | (df.get("ssh", pd.Series(0, index=df.index)) > 0)    # port 22 whitelist
        | (df.get("dhcp", pd.Series(0, index=df.index)) > 0)   # port 67/68 whitelist
        | (df.get("arp", pd.Series(0, index=df.index)) > 0)    # ARP whitelist
        | (df.get("icmp", pd.Series(0, index=df.index)) > 0)    # ICMP whitelist
        | (df.get("igmp", pd.Series(0, index=df.index)) > 0)    # IGMP whitelist
        #| (df.get("llc", pd.Series(0, index=df.index)) > 0)    # LLC whitelist
    )

    conditions = [
        cond_port_block,
        cond_syn_flood,
        cond_ack_flood,
        cond_fin_rst_flood,
        cond_rate_limited_services,
        #cond_malformed,
        cond_gray_flag,
        cond_gray_datarate,
        cond_low_rate_pass,
        cond_allowed_services
    ]

    actions = [ "DROP", 
                "DROP", 
                "DROP",
                "DROP",
                "DROP",
                #"DROP", 
                "SUS",
                "SUS",
                "ACCEPT",
                "ACCEPT"
               ]
    rule_names = [
        "INPUT: Drop Insecure Port Flow",
        "INPUT: Drop SYN Flood Flow",
        "INPUT: Drop ACK Flood Flow",
        "INPUT: Drop FIN/RST Flood Flow",
        "INPUT: DROP Rate-Limited Services Flow",
        #"INPUT: Drop Malformed Packet Size Flow",
        "INPUT: suspicious ACK/FIN/RST/PSH/SYN Flow",
        "INPUT: suspicious Low Data Rate Flow",
        "INPUT: Accept Low Rate bypass Flow",
        "INPUT: Accept Authorized Services Flow",
    ]

    df["action"] = np.select(conditions, actions, default=default_policy)
    df["matched_rule"] = np.select(
        conditions,
        rule_names,
        default=f"INPUT: Default Policy ({default_policy})",
    )

    return df
from ryu.base import app_manager
from ryu.controller import ofp_event
from ryu.controller.handler import MAIN_DISPATCHER, CONFIG_DISPATCHER, set_ev_cls
from ryu.ofproto import ofproto_v1_3
from ryu.lib.packet import packet, ethernet, ipv4, tcp, udp, icmp

import torch
import numpy as np
import time
from collections import defaultdict
import joblib

from DESN_FEATUREATTENTION import DESN_FEATUREATTENTION

# =========================================================
# LOAD TRAINED MODEL + SCALER
# =========================================================
CKPT_PATH = "desn_fan_multiclass_23feat.pth"
SCALER_PATH = "scaler.save"

ckpt = torch.load(CKPT_PATH, map_location="cpu")
scaler = joblib.load(SCALER_PATH)

FEATURE_COLUMNS = ckpt["feature_columns"]
FEATURE_INDEX = {f: i for i, f in enumerate(FEATURE_COLUMNS)}

SEQ_LEN = ckpt["seq_len"]
INPUT_SIZE = len(FEATURE_COLUMNS)
RES_SIZES = ckpt["reservoir_sizes"]

model = DESN_FEATUREATTENTION(
    input_size=INPUT_SIZE,
    reservoir_sizes=RES_SIZES,
    num_classes=4
)
model.load_state_dict(ckpt["model_state_dict"])
model.eval()

# =========================================================
# LABELS + LAYERS
# =========================================================
LABEL_MAP = {
    0: ("NORMAL", "NORMAL"),
    1: ("SHREW", "TRANSPORT"),
    2: ("SLOWHTTP", "APPLICATION"),
    3: ("SLOWICMP", "NETWORK")
}

# =========================================================
# FLOW STATE
# =========================================================
flow_stats = defaultdict(lambda: {
    "start": None,
    "last": None,
    "pkt": 0,
    "bytes": 0
})

flow_sequences = defaultdict(list)

# =========================================================
# HELPERS
# =========================================================
def protocol_to_layer(tcp_pkt, udp_pkt, icmp_pkt):
    if icmp_pkt:
        return "NETWORK"
    if tcp_pkt:
        return "TRANSPORT/APPLICATION"
    if udp_pkt:
        return "TRANSPORT"
    return "UNKNOWN"

# =========================================================
# RYU APPLICATION
# =========================================================
class RyuDESNIDS(app_manager.RyuApp):
    OFP_VERSIONS = [ofproto_v1_3.OFP_VERSION]

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.mac_to_port = {}
        self.logger.info("🔥 DESN Cross-Layer IDS Started")
        self.logger.info(f"Model features={INPUT_SIZE}, SEQ_LEN={SEQ_LEN}")

    # -----------------------------------------------------
    # DEFAULT FLOW (DO NOT BLOCK TRAFFIC)
    # -----------------------------------------------------
    @set_ev_cls(ofp_event.EventOFPSwitchFeatures, CONFIG_DISPATCHER)
    def switch_features_handler(self, ev):
        dp = ev.msg.datapath
        ofp = dp.ofproto
        parser = dp.ofproto_parser

        match = parser.OFPMatch()
        actions = [parser.OFPActionOutput(ofp.OFPP_CONTROLLER,
                                          ofp.OFPCML_NO_BUFFER)]
        inst = [parser.OFPInstructionActions(ofp.OFPIT_APPLY_ACTIONS, actions)]

        dp.send_msg(parser.OFPFlowMod(
            datapath=dp,
            priority=0,
            match=match,
            instructions=inst
        ))

    # -----------------------------------------------------
    # PACKET IN HANDLER
    # -----------------------------------------------------
    @set_ev_cls(ofp_event.EventOFPPacketIn, MAIN_DISPATCHER)
    def packet_in_handler(self, ev):
        msg = ev.msg
        dp = msg.datapath
        ofp = dp.ofproto
        parser = dp.ofproto_parser
        in_port = msg.match['in_port']

        pkt = packet.Packet(msg.data)
        eth = pkt.get_protocol(ethernet.ethernet)

        if eth is None:
            return

        dst = eth.dst
        src_mac = eth.src

        dpid = dp.id
        self.mac_to_port.setdefault(dpid, {})

        # Learn MAC
        self.mac_to_port[dpid][src_mac] = in_port

        # Decide out port
        if dst in self.mac_to_port[dpid]:
            out_port = self.mac_to_port[dpid][dst]
        else:
            out_port = ofp.OFPP_FLOOD

        actions = [parser.OFPActionOutput(out_port)]

        # Forward packet
        out = parser.OFPPacketOut(
            datapath=dp,
            buffer_id=msg.buffer_id,
            in_port=in_port,
            actions=actions,
            data=msg.data if msg.buffer_id == ofp.OFP_NO_BUFFER else None
        )
        dp.send_msg(out)

        # ================== IDS PART ==================
        ip = pkt.get_protocol(ipv4.ipv4)
        if ip is None:
            return

        # Ignore broadcast/multicast
        if ip.dst.startswith("224.") or ip.dst == "255.255.255.255":
            return

        tcp_pkt = pkt.get_protocol(tcp.tcp)
        udp_pkt = pkt.get_protocol(udp.udp)
        icmp_pkt = pkt.get_protocol(icmp.icmp)

        proto = ip.proto
        src = ip.src
        dst = ip.dst

        key = (src, dst, proto)

        now = time.time()
        stats = flow_stats[key]

        if stats["start"] is None:
            stats["start"] = now
            stats["last"] = now

        stats["pkt"] += 1
        stats["bytes"] += msg.total_len

        iat = now - stats["last"]
        stats["last"] = now
        duration = max(now - stats["start"], 1e-6)

        # =================================================
        # FEATURE VECTOR
        # =================================================
        feat = np.zeros(INPUT_SIZE, dtype=np.float32)

        def setf(name, val):
            if name in FEATURE_INDEX:
                feat[FEATURE_INDEX[name]] = val

        # ---- Flow stats ----
        setf("Length", msg.total_len)
        setf("Flow_Duration", duration)
        setf("Total_Packets", stats["pkt"])
        setf("Total_Bytes", stats["bytes"])
        setf("Packet_Rate", stats["pkt"] / duration)
        setf("Byte_Rate", stats["bytes"] / duration)

        mean_pkt = stats["bytes"] / stats["pkt"]
        setf("Mean_Packet_Size", mean_pkt)
        setf("Average_Bytes_Per_Packet", mean_pkt)
        setf("Average_Bytes_Per_Flow", mean_pkt)
        setf("Peak_Traffic_Volume", msg.total_len)

        # ---- Ports ----
        if tcp_pkt:
            setf("src_port", tcp_pkt.src_port)
            setf("dst_port", tcp_pkt.dst_port)
        elif udp_pkt:
            setf("src_port", udp_pkt.src_port)
            setf("dst_port", udp_pkt.dst_port)
        else:
            setf("src_port", -1)
            setf("dst_port", -1)

        # ---- Patterns ----
        setf("Connection_Patterns", 1 if tcp_pkt else 0)
        setf("Traffic_Patterns", proto)
        setf("Requests_Per_Flow", stats["pkt"] if tcp_pkt else 0)

        setf(
            "Flow_Count_Per_Source",
            sum(1 for (s, _, _) in flow_stats.keys() if s == src)
        )

        # =================================================
        # SEQUENCE BUFFER
        # =================================================
        flow_sequences[key].append(feat)

        if len(flow_sequences[key]) < SEQ_LEN:
            return

        if len(flow_sequences[key]) > SEQ_LEN:
            flow_sequences[key].pop(0)

        x = np.array(flow_sequences[key]).reshape(-1, INPUT_SIZE)
        x = scaler.transform(x)
        x = torch.tensor(x, dtype=torch.float32).unsqueeze(0)

        # =================================================
        # INFERENCE
        # =================================================
        with torch.no_grad():
            logits = model(x)
            pred = torch.argmax(logits, dim=1).item()

        # =================================================
        # PROTOCOL ↔ ATTACK CONSISTENCY FILTER
        # =================================================
        valid = True

        # SLOWICMP must be ICMP
        if pred == 3 and not icmp_pkt:
            valid = False

        # SHREW & SLOWHTTP must be TCP
        if pred in [1, 2] and not tcp_pkt:
            valid = False

        if not valid:
            return

        # =================================================
        # OUTPUT
        # =================================================
        attack_name, attack_layer = LABEL_MAP[pred]
        pkt_layer = protocol_to_layer(tcp_pkt, udp_pkt, icmp_pkt)

        if attack_name != "NORMAL":
            self.logger.warning(
                f"🚨 ATTACK DETECTED: {attack_name} | "
                f"Attack-Layer={attack_layer} | "
                f"Packet-Layer={pkt_layer} | "
                f"SRC={src} DST={dst}"
            )
        else:
            self.logger.info(
                f"✅ NORMAL | Packet-Layer={pkt_layer} | SRC={src} DST={dst}"
            )


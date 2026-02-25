#!/usr/bin/env python3

import logging
import re
import sys
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Tuple


logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")


###############################################################################
# Utilities
###############################################################################
def resolve_data_directory(run_name: str) -> Path:
    artifact_root = Path(__file__).resolve().parents[2]
    return artifact_root / "plot" / "experiments" / run_name / "data"


def parse_timestamp(line: str) -> datetime | None:
    m = RE_TIMESTAMP.search(line)
    if not m:
        return None
    return datetime.strptime(m.group(0), "%Y-%m-%d %H:%M:%S,%f")


def normalize_hostname(host: str) -> str:
    return host.replace(".grid5000.fr", "")


def compute_stats(values: List[float]) -> Tuple[float, float, float]:
    if not values:
        return 0.0, 0.0, 0.0
    n = len(values)
    maximum = max(values)
    average = sum(values) / n
    variance = sum((v - average) ** 2 for v in values) / n
    return maximum, average, variance


def avg_and_var(values: List[float]) -> Tuple[float, float]:
    if not values:
        return 0.0, 0.0
    n = len(values)
    avg = sum(values) / n
    var = sum((v - avg) ** 2 for v in values) / n
    return avg, var


###############################################################################
# Regex patterns
###############################################################################
RE_TIMESTAMP = re.compile(r"\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2},\d{3}")
RE_ROUND = re.compile(r"\[ROUND (\d+)\]")
RE_SENT_FITINS = re.compile(
    r"\[ROUND (\d+)\] Sending FitIns to client (\w+)\s.*\(raw=(\d+), proto=(\d+)\)"
)
RE_TOTAL_OUTGOING_PROTO = re.compile(
    r"\[ROUND (\d+)\].*Protobuf-serialized instructions size:\s(\d+)\sbytes"
)
RE_TOTAL_OUTGOING_RAW = re.compile(
    r"\[ROUND (\d+)\].*Raw size\s*:\s(\d+)\sbytes"
)
RE_RECEIVED_FITRES = re.compile(
    r"\[ROUND (\d+)\] Received FitRes from client ([\w\-\.\d]+),\s+(\w+)\s.*\(raw=(\d+), proto=(\d+)\)"
)
RE_CLIENT_RECEIVED = re.compile(r"Received: train message")
RE_SENT_REPLY = re.compile(r"Sent reply")
RE_CLIENT_NUM_DATA = re.compile(r"Total number of images in dataloader:\s(\d+)")
RE_EVAL_START = re.compile(r"Aggregated parameters size", re.IGNORECASE)
RE_EVAL_STOP = re.compile(r"fit progress", re.IGNORECASE)


###############################################################################
# Main
###############################################################################
def main() -> None:
    if len(sys.argv) != 2:
        logging.error("Usage: python parse_run_log.py <run_name>")
        sys.exit(1)

    run_name = sys.argv[1]
    data_dir = resolve_data_directory(run_name)

    if not data_dir.is_dir():
        raise FileNotFoundError(f"Run data directory not found: {data_dir}")

    run_log_path = data_dir / "run_log.txt"
    rounds_stats_path = data_dir / "rounds_stats.txt"
    clients_stats_path = data_dir / "clients_stats.txt"
    run_stats_path = data_dir / "run_stats.txt"

    if not run_log_path.is_file():
        raise FileNotFoundError(f"{run_log_path} not found")

    rounds_data = defaultdict(
        lambda: {
            "start_time": None,
            "outgoing_proto": 0,
            "outgoing_raw": 0,
            "incoming_proto": 0,
            "incoming_raw": 0,
            "com_times": [],
            "train_times": [],
            "idle_time_round": 0.0,
            "eval_time_round": 0.0,
            "train_time_round": 0.0,
        }
    )

    clients_data = defaultdict(
        lambda: {
            "hostname": None,
            "train_times": [],
            "com_times": [],
            "num_data": 0,
        }
    )

    hash_to_hostname: Dict[str, str] = {}
    hostname_to_hash: Dict[str, str] = {}
    in_flight = {}
    events: List[Tuple[datetime, str]] = []

    earliest_ts = None
    latest_ts = None

    with run_log_path.open("r", encoding="utf-8") as f:
        lines = f.readlines()

    for line in lines:
        ts = parse_timestamp(line)
        if ts:
            earliest_ts = ts if earliest_ts is None else min(earliest_ts, ts)
            latest_ts = ts if latest_ts is None else max(latest_ts, ts)

        stripped = line.strip()
        match = RE_RECEIVED_FITRES.search(stripped)
        if match:
            full_host = normalize_hostname(match.group(2))
            c_hash = match.group(3)
            hash_to_hostname.setdefault(c_hash, full_host)
            hostname_to_hash.setdefault(full_host, c_hash)

    for line in lines:
        stripped = line.strip()
        if not stripped:
            continue

        ts = parse_timestamp(stripped)
        if not ts:
            continue

        parts = stripped.split(" | ", maxsplit=2)
        if len(parts) < 3:
            continue

        host_part = normalize_hostname(parts[0].strip())
        msg_part = parts[-1].strip()

        rm = RE_ROUND.search(msg_part)
        if rm:
            rno = int(rm.group(1))
            if rounds_data[rno]["start_time"] is None:
                rounds_data[rno]["start_time"] = ts

        mo_proto = RE_TOTAL_OUTGOING_PROTO.search(msg_part)
        if mo_proto:
            rounds_data[int(mo_proto.group(1))]["outgoing_proto"] += int(
                mo_proto.group(2)
            )

        mo_raw = RE_TOTAL_OUTGOING_RAW.search(msg_part)
        if mo_raw:
            rounds_data[int(mo_raw.group(1))]["outgoing_raw"] += int(
                mo_raw.group(2)
            )

        sf = RE_SENT_FITINS.search(msg_part)
        if sf:
            rno = int(sf.group(1))
            c_hash = sf.group(2)
            in_flight[(rno, c_hash)] = {
                "server_sent_time": ts,
                "client_received_time": None,
                "client_sent_reply_time": None,
                "server_received_reply_time": None,
                "hostname": None,
            }

        if RE_CLIENT_RECEIVED.search(msg_part):
            events.append((ts, "+T"))

        if RE_SENT_REPLY.search(msg_part):
            events.append((ts, "-T"))

        if RE_EVAL_START.search(msg_part):
            events.append((ts, "+E"))
        elif RE_EVAL_STOP.search(msg_part):
            events.append((ts, "-E"))

        nd = RE_CLIENT_NUM_DATA.search(msg_part)
        if nd:
            val = int(nd.group(1))
            poss = hostname_to_hash.get(host_part)
            if poss:
                clients_data[poss]["num_data"] = max(
                    clients_data[poss]["num_data"], val
                )
                clients_data[poss]["hostname"] = host_part

    events.sort(key=lambda x: x[0])

    round_nums = sorted(rounds_data.keys())
    round_intervals = []

    for i, rno in enumerate(round_nums):
        st = rounds_data[rno]["start_time"]
        if not st:
            continue
        et = (
            rounds_data[round_nums[i + 1]]["start_time"]
            if i < len(round_nums) - 1
            else latest_ts
        )
        if et and et > st:
            round_intervals.append((rno, st, et))

    train_count = 0
    eval_active = False
    eidx = 0

    for rno, r_st, r_et in round_intervals:
        last_t = r_st
        while eidx < len(events) and events[eidx][0] < r_et:
            tpos, evtype = events[eidx]
            if tpos > last_t:
                seg_len = (tpos - last_t).total_seconds()
                if train_count == 0 and not eval_active:
                    rounds_data[rno]["idle_time_round"] += seg_len
                if train_count > 0:
                    rounds_data[rno]["train_time_round"] += seg_len
                if eval_active:
                    rounds_data[rno]["eval_time_round"] += seg_len
                last_t = tpos

            if evtype == "+T":
                train_count += 1
            elif evtype == "-T":
                train_count = max(0, train_count - 1)
            elif evtype == "+E":
                eval_active = True
            elif evtype == "-E":
                eval_active = False

            eidx += 1

        if last_t < r_et:
            seg_len = (r_et - last_t).total_seconds()
            if train_count == 0 and not eval_active:
                rounds_data[rno]["idle_time_round"] += seg_len
            if train_count > 0:
                rounds_data[rno]["train_time_round"] += seg_len
            if eval_active:
                rounds_data[rno]["eval_time_round"] += seg_len

    write_rounds_stats(rounds_stats_path, rounds_data)
    write_clients_stats(clients_stats_path, clients_data, hash_to_hostname)
    write_run_stats(
        run_stats_path,
        rounds_data,
        earliest_ts,
        latest_ts,
    )

    logging.info("Post-processing completed successfully.")


###############################################################################
# Writers
###############################################################################
def write_rounds_stats(path: Path, rounds_data: Dict) -> None:
    with path.open("w", encoding="utf-8") as f:
        f.write(
            "round_number,start_time,"
            "data_sent_server_proto,data_sent_server_raw,"
            "data_received_server_proto,data_received_server_raw,"
            "max_com_time,avg_com_time,var_com_time,"
            "max_train_time,avg_train_time,var_train_time,"
            "idle_time_round,eval_time_round,train_time_round\n"
        )

        for rno in sorted(rounds_data.keys()):
            rd = rounds_data[rno]
            max_c, avg_c, var_c = compute_stats(rd["com_times"])
            max_t, avg_t, var_t = compute_stats(rd["train_times"])

            st_str = (
                rd["start_time"].strftime("%Y-%m-%d %H:%M:%S")
                if rd["start_time"]
                else ""
            )

            f.write(
                f"{rno},{st_str},"
                f"{rd['outgoing_proto']},{rd['outgoing_raw']},"
                f"{rd['incoming_proto']},{rd['incoming_raw']},"
                f"{max_c:.4f},{avg_c:.4f},{var_c:.4f},"
                f"{max_t:.4f},{avg_t:.4f},{var_t:.4f},"
                f"{rd['idle_time_round']:.4f},{rd['eval_time_round']:.4f},{rd['train_time_round']:.4f}\n"
            )


def write_clients_stats(
    path: Path,
    clients_data: Dict,
    hash_to_hostname: Dict[str, str],
) -> None:
    with path.open("w", encoding="utf-8") as f:
        f.write(
            "client_hash,hostname,"
            "total_training_time,total_com_time,"
            "avg_train_time,avg_com_time,"
            "var_train_time,var_com_time,"
            "num_data\n"
        )

        all_hashes = set(clients_data.keys()) | set(hash_to_hostname.keys())
        for c_hash in sorted(all_hashes):
            info = clients_data[c_hash]
            hostname = info["hostname"] or hash_to_hostname.get(c_hash, "unknown")

            total_train = sum(info["train_times"])
            total_com = sum(info["com_times"])
            _, at, vt = compute_stats(info["train_times"])
            _, ac, vc = compute_stats(info["com_times"])

            f.write(
                f"{c_hash},{hostname},"
                f"{total_train:.4f},{total_com:.4f},"
                f"{at:.4f},{ac:.4f},"
                f"{vt:.4f},{vc:.4f},"
                f"{info['num_data']}\n"
            )


def write_run_stats(
    path: Path,
    rounds_data: Dict,
    earliest_ts: datetime | None,
    latest_ts: datetime | None,
) -> None:
    round_nums = sorted(rounds_data.keys())

    idle_rounds = [rounds_data[r]["idle_time_round"] for r in round_nums]
    eval_rounds = [rounds_data[r]["eval_time_round"] for r in round_nums]
    train_rounds = [rounds_data[r]["train_time_round"] for r in round_nums]

    idle_avg, idle_var = avg_and_var(idle_rounds)
    eval_avg, eval_var = avg_and_var(eval_rounds)

    total_run_time = (
        (latest_ts - earliest_ts).total_seconds()
        if earliest_ts and latest_ts and latest_ts > earliest_ts
        else 0.0
    )

    percent_idle = (
        sum(idle_rounds) / total_run_time * 100
        if total_run_time > 0
        else 0.0
    )

    with path.open("w", encoding="utf-8") as f:
        f.write(
            "total_run_time_seconds,"
            "idle_time,training_time,evaluation_time,"
            "average_idle_time_per_round,variance_idle_time_per_round,"
            "average_eval_time_per_round,variance_eval_time_per_round,"
            "percent_idle_time\n"
        )

        f.write(
            f"{total_run_time:.4f},"
            f"{sum(idle_rounds):.4f},"
            f"{sum(train_rounds):.4f},"
            f"{sum(eval_rounds):.4f},"
            f"{idle_avg:.4f},{idle_var:.4f},"
            f"{eval_avg:.4f},{eval_var:.4f},"
            f"{percent_idle:.2f}\n"
        )


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        logging.error(f"ERROR: {exc}")
        sys.exit(1)
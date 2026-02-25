#!/usr/bin/env python3

import csv
import json
import logging
import sys
from datetime import datetime
from pathlib import Path
from collections import defaultdict

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")


def resolve_data_directory(run_name: str) -> Path:
    """
    Assumes script lives in artifacts/plot/new/.
    """
    artifact_root = Path(__file__).resolve().parents[2]
    return artifact_root / "plot" / "experiments" / run_name / "data"


def parse_time_str(tstr: str):
    for fmt in ("%Y-%m-%d %H:%M:%S,%f", "%Y-%m-%d %H:%M:%S"):
        try:
            return datetime.strptime(tstr, fmt)
        except ValueError:
            continue
    return None


def main():
    if len(sys.argv) != 2:
        logging.error("Usage: python parse_psutil_network_data.py <run_name>")
        sys.exit(1)

    run_name = sys.argv[1]
    data_directory = resolve_data_directory(run_name)

    if not data_directory.is_dir():
        raise FileNotFoundError(f"Run data directory not found: {data_directory}")

    csv_lille = data_directory / "lille.csv"
    rounds_stats_path = data_directory / "rounds_stats.txt"
    run_stats_path = data_directory / "run_stats.txt"

    if not rounds_stats_path.exists():
        raise FileNotFoundError("rounds_stats.txt missing")
    if not csv_lille.exists():
        raise FileNotFoundError("lille.csv missing")

    # ------------------------------------------------------------------
    # 1) Read round intervals
    # ------------------------------------------------------------------
    round_to_start = {}

    with open(rounds_stats_path, "r") as fin:
        reader = csv.DictReader(fin)
        for row in reader:
            try:
                rno = int(row["round_number"])
                dt = parse_time_str(row["start_time"])
                if dt:
                    round_to_start[rno] = dt
            except Exception:
                continue

    round_list = sorted(round_to_start.keys())
    round_intervals = []

    for i, rno in enumerate(round_list):
        start = round_to_start[rno]
        end = round_to_start.get(round_list[i + 1]) if i + 1 < len(round_list) else None
        round_intervals.append((rno, start, end))

    r1_end = next((et for r, _, et in round_intervals if r == 1), None)

    if r1_end is None:
        logging.warning("Round 1 end not found. All traffic treated as 'rest'.")

    # ------------------------------------------------------------------
    # 2) Parse network counters
    # ------------------------------------------------------------------
    iface_data = defaultdict(list)

    with open(csv_lille, "r") as fin:
        reader = csv.DictReader(fin)
        for row in reader:
            metric = row["metric_id"]
            if metric not in (
                "network_ifacein_bytes_total",
                "network_ifaceout_bytes_total",
            ):
                continue

            try:
                dt = datetime.fromisoformat(row["timestamp"]).replace(tzinfo=None)
                val = float(row["value"])
            except Exception:
                continue

            labels = row.get("labels", "{}").replace("'", '"')
            try:
                lbl_dict = json.loads(labels)
            except Exception:
                lbl_dict = {}

            interface = lbl_dict.get("interface", "unknown")
            key = (metric, interface)
            iface_data[key].append((dt, val))

    # ------------------------------------------------------------------
    # 3) Compute deltas
    # ------------------------------------------------------------------
    net_in_before_r1 = 0.0
    net_in_rest = 0.0
    net_out_before_r1 = 0.0
    net_out_rest = 0.0

    for (metric, _), values in iface_data.items():
        values.sort()
        prev = None

        for dt, val in values:
            if prev:
                delta = max(val - prev[1], 0)
                duration = (dt - prev[0]).total_seconds()
                if duration <= 0:
                    prev = (dt, val)
                    continue

                rate = delta / duration

                if r1_end:
                    # before + round1
                    if prev[0] < r1_end:
                        overlap_end = min(dt, r1_end)
                        overlap = (overlap_end - prev[0]).total_seconds()
                        if overlap > 0:
                            amount = rate * overlap
                            if "ifacein" in metric:
                                net_in_before_r1 += amount
                            else:
                                net_out_before_r1 += amount

                    # rest
                    if dt > r1_end:
                        overlap_start = max(prev[0], r1_end)
                        overlap = (dt - overlap_start).total_seconds()
                        if overlap > 0:
                            amount = rate * overlap
                            if "ifacein" in metric:
                                net_in_rest += amount
                            else:
                                net_out_rest += amount
                else:
                    if "ifacein" in metric:
                        net_in_rest += delta
                    else:
                        net_out_rest += delta

            prev = (dt, val)

    # ------------------------------------------------------------------
    # 4) Write results to run_stats.txt
    # ------------------------------------------------------------------
    in_bef = net_in_before_r1 / 1_000_000
    in_res = net_in_rest / 1_000_000
    out_bef = net_out_before_r1 / 1_000_000
    out_res = net_out_rest / 1_000_000

    logging.info(f"net_in_before_and_r1 = {in_bef:.4f} MB")
    logging.info(f"net_in_rest = {in_res:.4f} MB")

    with open(run_stats_path, "r") as fin:
        rows = list(csv.reader(fin))

    header = rows[0]

    new_cols = [
        "net_in_mb_before_and_r1",
        "net_in_mb_rest",
        "net_out_mb_before_and_r1",
        "net_out_mb_rest",
    ]

    for col in new_cols:
        if col not in header:
            header.append(col)

    col_index = {c: header.index(c) for c in header}

    if len(rows) < 2:
        rows.append([""] * len(header))

    while len(rows[1]) < len(header):
        rows[1].append("")

    rows[1][col_index["net_in_mb_before_and_r1"]] = f"{in_bef:.4f}"
    rows[1][col_index["net_in_mb_rest"]] = f"{in_res:.4f}"
    rows[1][col_index["net_out_mb_before_and_r1"]] = f"{out_bef:.4f}"
    rows[1][col_index["net_out_mb_rest"]] = f"{out_res:.4f}"

    with open(run_stats_path, "w", newline="") as fout:
        writer = csv.writer(fout)
        writer.writerows(rows)

    logging.info("Updated run_stats.txt with network split metrics.")


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        logging.error(f"ERROR: {e}")
        sys.exit(1)
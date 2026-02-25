#!/usr/bin/env python3

import csv
import json
import logging
import re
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


def parse_time_str(tstr):
    for fmt in ("%Y-%m-%d %H:%M:%S,%f", "%Y-%m-%d %H:%M:%S"):
        try:
            return datetime.strptime(tstr, fmt)
        except ValueError:
            continue
    return None


def fromiso_no_tz(tstr):
    try:
        dt = datetime.fromisoformat(tstr)
        return dt.replace(tzinfo=None)
    except Exception:
        return None


def main():
    if len(sys.argv) != 2:
        logging.error("Usage: python parse_lille_csv.py <run_name>")
        sys.exit(1)

    run_name = sys.argv[1]
    data_directory = resolve_data_directory(run_name)

    if not data_directory.is_dir():
        raise FileNotFoundError(f"Run data directory not found: {data_directory}")

    CSV_FILES = [
        data_directory / "lille.csv",
        data_directory / "rennes.csv",
        data_directory / "nantes.csv",
        data_directory / "nancy.csv",
    ]

    rounds_stats_path = data_directory / "rounds_stats.txt"
    clients_stats_path = data_directory / "clients_stats.txt"
    run_stats_path = data_directory / "run_stats.txt"

    if not rounds_stats_path.exists():
        raise FileNotFoundError("rounds_stats.txt missing")

    # ---------------------------------------------------------------------
    # Parse rounds intervals
    # ---------------------------------------------------------------------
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

    # ---------------------------------------------------------------------
    # Read grid CSV metrics
    # ---------------------------------------------------------------------
    wanted_metrics = {
        "bmc_node_power_watt",
        "bmc_node_power_watthour_total",
        "pdu_outlet_power_watt",
        "network_ifacein_bytes_total",
        "network_ifaceout_bytes_total",
        "wattmetre_power_watt",
    }

    all_rows = []

    for csv_path in CSV_FILES:
        if not csv_path.exists():
            logging.warning(f"{csv_path} missing, skipping.")
            continue

        with open(csv_path, "r") as fin:
            reader = csv.DictReader(fin)
            for row in reader:
                metric = row["metric_id"]
                if metric not in wanted_metrics:
                    continue

                dt = fromiso_no_tz(row["timestamp"])
                if not dt:
                    continue

                try:
                    val = float(row["value"])
                except Exception:
                    val = 0.0

                labels = row.get("labels", "{}").replace("'", '"')
                try:
                    lbl_dict = json.loads(labels)
                except Exception:
                    lbl_dict = {}

                interface = lbl_dict.get("interface", "")
                all_rows.append((dt, row["device_id"], metric, val, interface))

    all_rows.sort(key=lambda x: x[0])

    # ---------------------------------------------------------------------
    # Build per-device usage
    # ---------------------------------------------------------------------
    data_map = defaultdict(list)
    for dt, dev, metric, val, intf in all_rows:
        data_map[(dev, metric, intf)].append((dt, val))

    def new_usage():
        return {
            "bmc_node_power_wh": 0.0,
            "pdu_outlet_wh": 0.0,
            "wattmetre_wh": 0.0,
            "data_in_bytes": 0.0,
            "data_out_bytes": 0.0,
        }

    device_metrics = defaultdict(new_usage)

    def cumulative_intervals(lst):
        lst.sort()
        intervals = []
        prev = None
        for dt, val in lst:
            if prev:
                delta = max(val - prev[1], 0)
                intervals.append((prev[0], dt, delta))
            prev = (dt, val)
        return intervals

    def instant_intervals(lst):
        lst.sort()
        intervals = []
        prev = None
        for dt, val in lst:
            if prev:
                dt_s = (dt - prev[0]).total_seconds()
                avg = (val + prev[1]) / 2
                wh = (avg * dt_s) / 3600
                intervals.append((prev[0], dt, wh))
            prev = (dt, val)
        return intervals

    for (dev, metric, _), values in data_map.items():
        if "watthour_total" in metric or "bytes_total" in metric:
            intervals = cumulative_intervals(values)
        else:
            intervals = instant_intervals(values)

        total = sum(x[2] for x in intervals)

        if "bmc_node_power" in metric:
            device_metrics[dev]["bmc_node_power_wh"] += total
        elif "pdu_outlet" in metric:
            device_metrics[dev]["pdu_outlet_wh"] += total
        elif "wattmetre" in metric:
            device_metrics[dev]["wattmetre_wh"] += total
        elif "ifacein" in metric:
            device_metrics[dev]["data_in_bytes"] += total
        elif "ifaceout" in metric:
            device_metrics[dev]["data_out_bytes"] += total

    logging.info(f"Computed usage for {len(device_metrics)} devices.")

    # ---------------------------------------------------------------------
    # Update run_stats.txt (summary only)
    # ---------------------------------------------------------------------
    if not run_stats_path.exists():
        raise FileNotFoundError("run_stats.txt missing")

    total_energy = sum(
        usage["bmc_node_power_wh"] for usage in device_metrics.values()
    )

    with open(run_stats_path, "r") as fin:
        rows = list(csv.reader(fin))

    header = rows[0]
    if "bmc_node_energy_total" not in header:
        header.append("bmc_node_energy_total")

    col_index = header.index("bmc_node_energy_total")

    if len(rows) < 2:
        rows.append([""] * len(header))

    while len(rows[1]) < len(header):
        rows[1].append("")

    rows[1][col_index] = f"{total_energy / 1000:.4f}"

    with open(run_stats_path, "w", newline="") as fout:
        writer = csv.writer(fout)
        writer.writerows(rows)

    logging.info("Updated run_stats.txt with total energy.")


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        logging.error(f"ERROR: {e}")
        sys.exit(1)
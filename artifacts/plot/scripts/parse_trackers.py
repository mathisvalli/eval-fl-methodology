#!/usr/bin/env python3

import csv
import logging
import re
import sys
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Tuple


logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

TRACKER_COLUMN_NAME = "tracker_energy_kwh"
TRACKER_VAR_COLUMN_NAME = "tracker_energy_var_kwh"
TRACKER_DISP_COLUMN_NAME = "tracker_energy_disp_kwh"

TIMEFMT = "%a %b %d %H:%M:%S %Y"
RE_TS = re.compile(r"\[(.+?)\]")
RE_POWER_CPU_OR_DRAM = re.compile(r"power:\s*([\d\.]+)\s*W")
RE_GPU_POWER = re.compile(r"GPU power:\s*\[([\d\.\s,]+)\]\s*W")
RE_HOST = re.compile(r"(?:[a-z0-9\-]+(?:\.[a-z0-9\-]+)+\.grid5000\.fr)")


def resolve_data_directory(run_name: str) -> Path:
    artifact_root = Path(__file__).resolve().parents[2]
    return artifact_root / "plot" / "experiments" / run_name / "data"


def unify_hostname(h: str) -> str:
    return h.replace(".grid5000.fr", "")


def parse_timestamp(line: str) -> datetime | None:
    m = RE_TS.search(line)
    if not m:
        return None
    try:
        return datetime.strptime(m.group(1).strip(), TIMEFMT)
    except ValueError:
        return None


def extract_power_cpu_dram(line: str) -> float:
    m = RE_POWER_CPU_OR_DRAM.search(line)
    return float(m.group(1)) if m else 0.0


def extract_power_gpu(line: str) -> float:
    m = RE_GPU_POWER.search(line)
    if not m:
        return 0.0
    total = 0.0
    for piece in m.group(1).split(","):
        try:
            total += float(piece.strip())
        except ValueError:
            pass
    return total


def integrate_power(samples: List[Tuple[datetime, float]]) -> List[Tuple[datetime, float]]:
    if not samples:
        return []
    samples.sort(key=lambda x: x[0])
    cumulative = 0.0
    result = [(samples[0][0], 0.0)]
    prev_ts, prev_p = samples[0]

    for cur_ts, cur_p in samples[1:]:
        dt_h = (cur_ts - prev_ts).total_seconds() / 3600.0
        avg_p = (prev_p + cur_p) / 2.0
        cumulative += avg_p * dt_h
        result.append((cur_ts, cumulative))
        prev_ts, prev_p = cur_ts, cur_p

    return result


def gather_all_hosts_power(logs_dir: Path) -> Dict[str, List[Tuple[datetime, float]]]:
    host_to_files = defaultdict(list)

    for fpath in logs_dir.glob("*.txt"):
        match = RE_HOST.search(fpath.name)
        if match:
            hostname = unify_hostname(match.group(0))
            host_to_files[hostname].append(fpath)

    all_hosts_power = {}
    for host, files_list in host_to_files.items():
        aggregator = defaultdict(float)
        for fpath in files_list:
            with fpath.open("r", encoding="utf-8") as f:
                for line in f:
                    ts = parse_timestamp(line)
                    if not ts:
                        continue
                    power = (
                        extract_power_gpu(line)
                        if "GPU power:" in line
                        else extract_power_cpu_dram(line)
                    )
                    aggregator[ts] += power
        samples = [(ts, pw) for ts, pw in aggregator.items()]
        all_hosts_power[host] = integrate_power(samples)

    return all_hosts_power


def cumulative_wh_at_time(series: List[Tuple[datetime, float]], t: datetime) -> float:
    if not series:
        return 0.0
    if t <= series[0][0]:
        return 0.0
    if t >= series[-1][0]:
        return series[-1][1]

    prev_val = 0.0
    for ts, val in series:
        if ts > t:
            return prev_val
        prev_val = val
    return prev_val


def compute_variance(values: List[float]) -> float:
    if not values:
        return 0.0
    mean = sum(values) / len(values)
    return sum((v - mean) ** 2 for v in values) / len(values)


def read_round_intervals(rounds_stats_path: Path):
    round_to_start = {}
    round_list = []

    with rounds_stats_path.open("r", encoding="utf-8") as f:
        reader = csv.reader(f)
        header = next(reader, None)
        if not header:
            return {}, []

        try:
            rno_idx = header.index("round_number")
            st_idx = header.index("start_time")
        except ValueError:
            return {}, []

        for row in reader:
            if len(row) <= max(rno_idx, st_idx):
                continue
            try:
                rno = int(row[rno_idx])
            except ValueError:
                continue
            st_str = row[st_idx].strip()
            if not st_str:
                continue
            for fmt in ("%Y-%m-%d %H:%M:%S,%f", "%Y-%m-%d %H:%M:%S"):
                try:
                    dt = datetime.strptime(st_str, fmt)
                    round_to_start[rno] = dt
                    round_list.append(rno)
                    break
                except ValueError:
                    continue

    round_list.sort()
    intervals = []
    for i, rno in enumerate(round_list):
        st = round_to_start[rno]
        et = (
            round_to_start[round_list[i + 1]]
            if i < len(round_list) - 1
            else None
        )
        intervals.append((rno, st, et))
    return intervals


def main():
    if len(sys.argv) != 2:
        logging.error("Usage: python parse_tracker_energy.py <run_name>")
        sys.exit(1)

    run_name = sys.argv[1]
    data_dir = resolve_data_directory(run_name)

    rounds_stats = data_dir / "rounds_stats.txt"
    clients_stats = data_dir / "clients_stats.txt"
    run_stats = data_dir / "run_stats.txt"

    all_hosts_power = gather_all_hosts_power(data_dir)
    intervals = read_round_intervals(rounds_stats)

    energy_by_round = {}
    per_round_per_host = defaultdict(dict)
    host_totals = defaultdict(float)

    max_ts = max(
        (series[-1][0] for series in all_hosts_power.values() if series),
        default=None,
    )

    for rno, st, et in intervals:
        if et is None:
            et = max_ts
        if et is None:
            energy_by_round[rno] = 0.0
            continue

        total_wh = 0.0
        for host, series in all_hosts_power.items():
            cstart = cumulative_wh_at_time(series, st)
            cend = cumulative_wh_at_time(series, et)
            used = max(0.0, cend - cstart)
            total_wh += used
            per_round_per_host[rno][host] = used / 1000.0
            host_totals[host] += used / 1000.0

        energy_by_round[rno] = total_wh / 1000.0

    total_energy = sum(host_totals.values())
    run_variance = compute_variance(list(host_totals.values()))
    run_mean = total_energy / len(host_totals) if host_totals else 0.0
    run_disp = run_variance / run_mean if run_mean > 0 else 0.0

    update_csv_column(rounds_stats, "round_number", energy_by_round, TRACKER_COLUMN_NAME)
    update_csv_column(
        rounds_stats,
        "round_number",
        {r: compute_variance(list(per_round_per_host[r].values())) for r in per_round_per_host},
        TRACKER_VAR_COLUMN_NAME,
    )
    update_csv_column(
        rounds_stats,
        "round_number",
        {
            r: (
                compute_variance(list(per_round_per_host[r].values()))
                / (sum(per_round_per_host[r].values()) / len(per_round_per_host[r]))
                if per_round_per_host[r]
                else 0.0
            )
            for r in per_round_per_host
        },
        TRACKER_DISP_COLUMN_NAME,
    )

    update_csv_column(clients_stats, "hostname", host_totals, TRACKER_COLUMN_NAME)
    update_single_value(run_stats, TRACKER_COLUMN_NAME, total_energy)
    update_single_value(run_stats, TRACKER_VAR_COLUMN_NAME, run_variance)
    update_single_value(run_stats, TRACKER_DISP_COLUMN_NAME, run_disp)

    logging.info("Tracker energy processing complete.")


def update_csv_column(csv_path: Path, key_col: str, mapping: Dict, col_name: str):
    with csv_path.open("r", encoding="utf-8") as f:
        rows = list(csv.reader(f))

    header = rows[0]
    if col_name not in header:
        header.append(col_name)
    col_idx = header.index(col_name)
    key_idx = header.index(key_col)

    new_rows = [header]
    for row in rows[1:]:
        while len(row) < len(header):
            row.append("")
        key = row[key_idx]
        if key_col == "round_number":
            try:
                key = int(key)
            except ValueError:
                new_rows.append(row)
                continue
        else:
            key = unify_hostname(key)
        value = mapping.get(key, 0.0)
        row[col_idx] = f"{value:.12f}"
        new_rows.append(row)

    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerows(new_rows)


def update_single_value(csv_path: Path, col_name: str, value: float):
    with csv_path.open("r", encoding="utf-8") as f:
        rows = list(csv.reader(f))

    header = rows[0]
    if col_name not in header:
        header.append(col_name)
    col_idx = header.index(col_name)

    if len(rows) == 1:
        rows.append([""] * len(header))

    row = rows[1]
    while len(row) < len(header):
        row.append("")
    row[col_idx] = f"{value:.12f}"

    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerows(rows)


if __name__ == "__main__":
    main()
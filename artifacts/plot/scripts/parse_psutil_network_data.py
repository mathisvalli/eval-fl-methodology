#!/usr/bin/env python3

import csv
import logging
import re
import sys
from pathlib import Path
from typing import Dict, Tuple

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")


def resolve_data_directory(run_name: str) -> Path:
    """
    Assumes script lives in artifacts/plot/new/.
    """
    artifact_root = Path(__file__).resolve().parents[2]
    return artifact_root / "plot" / "experiments" / run_name / "data"


def parse_snetio_chunk(chunk: str) -> Dict[str, int]:
    """
    Parses a snetio(...) chunk and extracts numeric fields.
    """
    result: Dict[str, int] = {}
    fields = re.findall(
        r"(bytes_sent|bytes_recv|packets_sent|packets_recv|errin|errout|dropin|dropout)=(\d+)",
        chunk,
    )
    for key, val_str in fields:
        result[key] = int(val_str)
    return result


def parse_network_usage(network_usage_file: Path) -> Dict[int, Tuple[int, int]]:
    """
    Parses network_usage.txt and returns:
        round_to_cumulative[rno] = (total_sent_bytes, total_recv_bytes)
    """
    if not network_usage_file.is_file():
        raise FileNotFoundError(f"{network_usage_file} not found")

    iface_chunk_pattern = re.compile(r"'([^']+)': snetio\(([^)]*)\)")
    round_to_cumulative: Dict[int, Tuple[int, int]] = {}

    with network_usage_file.open("r", encoding="utf-8") as fin:
        for line in fin:
            line = line.strip()
            parts = line.split(",", 1)
            if len(parts) < 2:
                continue

            try:
                rno = int(parts[0].strip())
            except ValueError:
                continue

            usage_str = parts[1].strip()
            matches = iface_chunk_pattern.findall(usage_str)

            total_sent = 0
            total_recv = 0

            for iface_name, chunk in matches:
                if iface_name.lower() == "lo":
                    continue
                parsed = parse_snetio_chunk(chunk)
                total_sent += parsed.get("bytes_sent", 0)
                total_recv += parsed.get("bytes_recv", 0)

            round_to_cumulative[rno] = (total_sent, total_recv)

    return round_to_cumulative


def compute_round_deltas(round_to_cumulative: Dict[int, Tuple[int, int]]) -> Dict[int, Tuple[int, int]]:
    """
    Converts cumulative counters to per-round deltas.
    """
    round_deltas: Dict[int, Tuple[int, int]] = {}

    prev_sent = 0
    prev_recv = 0
    prev_round = None

    for rno in sorted(round_to_cumulative.keys()):
        cur_sent, cur_recv = round_to_cumulative[rno]

        if prev_round is None:
            delta_sent = 0
            delta_recv = 0
        else:
            delta_sent = max(0, cur_sent - prev_sent)
            delta_recv = max(0, cur_recv - prev_recv)

        round_deltas[rno] = (delta_sent, delta_recv)
        prev_sent, prev_recv = cur_sent, cur_recv
        prev_round = rno

    return round_deltas


def update_rounds_stats(rounds_stats_file: Path, round_deltas: Dict[int, Tuple[int, int]]) -> None:
    if not rounds_stats_file.is_file():
        raise FileNotFoundError(f"{rounds_stats_file} not found")

    with rounds_stats_file.open("r", newline="", encoding="utf-8") as fin:
        rows = list(csv.reader(fin))

    if not rows:
        raise RuntimeError(f"{rounds_stats_file} is empty")

    header = rows[0]
    data_rows = rows[1:]

    col_sent = "net_bytes_sent_mb"
    col_recv = "net_bytes_recv_mb"

    if col_sent not in header:
        header.append(col_sent)
    if col_recv not in header:
        header.append(col_recv)

    col_index = {c: i for i, c in enumerate(header)}

    if "round_number" not in col_index:
        raise RuntimeError("No 'round_number' column in rounds_stats.txt")

    round_idx = col_index["round_number"]

    for row in data_rows:
        while len(row) < len(header):
            row.append("")

        try:
            rno = int(row[round_idx])
        except Exception:
            continue

        delta_sent, delta_recv = round_deltas.get(rno, (0, 0))
        row[col_index[col_sent]] = f"{delta_sent / 1_000_000:.4f}"
        row[col_index[col_recv]] = f"{delta_recv / 1_000_000:.4f}"

    with rounds_stats_file.open("w", newline="", encoding="utf-8") as fout:
        writer = csv.writer(fout)
        writer.writerow(header)
        writer.writerows(data_rows)

    logging.info(f"Updated {rounds_stats_file} with per-round network usage.")


def update_run_stats(run_stats_file: Path, round_deltas: Dict[int, Tuple[int, int]]) -> None:
    if not run_stats_file.is_file():
        raise FileNotFoundError(f"{run_stats_file} not found")

    total_sent = sum(v[0] for v in round_deltas.values())
    total_recv = sum(v[1] for v in round_deltas.values())

    total_sent_mb = total_sent / 1_000_000
    total_recv_mb = total_recv / 1_000_000

    with run_stats_file.open("r", newline="", encoding="utf-8") as fin:
        rows = list(csv.reader(fin))

    if not rows:
        raise RuntimeError(f"{run_stats_file} is empty")

    header = rows[0]
    data_rows = rows[1:] if len(rows) > 1 else []

    col_sent_tot = "net_bytes_sent_total_mb"
    col_recv_tot = "net_bytes_recv_total_mb"

    if col_sent_tot not in header:
        header.append(col_sent_tot)
    if col_recv_tot not in header:
        header.append(col_recv_tot)

    col_index = {c: i for i, c in enumerate(header)}

    if not data_rows:
        data_rows = [[""] * len(header)]

    row0 = data_rows[0]
    while len(row0) < len(header):
        row0.append("")

    row0[col_index[col_sent_tot]] = f"{total_sent_mb:.4f}"
    row0[col_index[col_recv_tot]] = f"{total_recv_mb:.4f}"

    with run_stats_file.open("w", newline="", encoding="utf-8") as fout:
        writer = csv.writer(fout)
        writer.writerow(header)
        writer.writerows(data_rows)

    logging.info(
        f"Updated {run_stats_file} with totals: "
        f"sent={total_sent_mb:.4f} MB, recv={total_recv_mb:.4f} MB"
    )


def main():
    if len(sys.argv) != 2:
        logging.error("Usage: python parse_psutil_network_rounds.py <run_name>")
        sys.exit(1)

    run_name = sys.argv[1]
    data_dir = resolve_data_directory(run_name)

    if not data_dir.is_dir():
        raise FileNotFoundError(f"Run data directory not found: {data_dir}")

    network_usage_file = data_dir / "network_usage.txt"
    rounds_stats_file = data_dir / "rounds_stats.txt"
    run_stats_file = data_dir / "run_stats.txt"

    round_to_cumulative = parse_network_usage(network_usage_file)
    round_deltas = compute_round_deltas(round_to_cumulative)

    update_rounds_stats(rounds_stats_file, round_deltas)
    update_run_stats(run_stats_file, round_deltas)


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        logging.error(f"ERROR: {e}")
        sys.exit(1)
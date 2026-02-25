#!/usr/bin/env python3

import re
import logging
import sys
from pathlib import Path


logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")


def resolve_data_directory(run_name: str) -> Path:
    """
    Assumes script lives in artifacts/plot/new/.
    Resolves artifact root automatically.
    """
    artifact_root = Path(__file__).resolve().parents[2]
    return artifact_root / "plot" / "experiments" / run_name / "data"


def main() -> None:
    if len(sys.argv) != 2:
        logging.error("Usage: python repair_metrics_txt.py <run_name>")
        sys.exit(1)

    run_name = sys.argv[1]
    data_directory = resolve_data_directory(run_name)

    if not data_directory.is_dir():
        raise FileNotFoundError(f"Run data directory not found: {data_directory}")

    file_rounds_stats = data_directory / "rounds_stats.txt"
    file_run_stats = data_directory / "run_stats.txt"
    file_clients_stats = data_directory / "clients_stats.txt"
    file_selection_counts = data_directory / "client_selection_counts.txt"
    file_data_processed = data_directory / "datapoint_processed.txt"

    # -------------------------------------------------------------------------
    # 1) Read client_selection_counts.txt
    # -------------------------------------------------------------------------
    selection_counts = {}
    re_sel = re.compile(r"Client ID:\s+(\w+),\s+Selection Count:\s+(\d+)")

    if file_selection_counts.exists():
        with open(file_selection_counts, "r") as f:
            for line in f:
                match = re_sel.search(line.strip())
                if match:
                    selection_counts[match.group(1)] = int(match.group(2))
    else:
        logging.warning(f"{file_selection_counts} not found; selection_count set to 0.")

    # -------------------------------------------------------------------------
    # 2) Read datapoint_processed.txt
    # -------------------------------------------------------------------------
    data_processed_per_round = {}
    re_data = re.compile(r"Round\s*:\s*(\d+)\s*,\s*data_processed\s*:\s*(\d+)")

    if file_data_processed.exists():
        with open(file_data_processed, "r") as f:
            for line in f:
                match = re_data.search(line.strip())
                if match:
                    data_processed_per_round[int(match.group(1))] = int(match.group(2))
    else:
        logging.warning(f"{file_data_processed} not found; data_processed set to 0.")

    total_data_processed = sum(data_processed_per_round.values())

    # -------------------------------------------------------------------------
    # 3) Update clients_stats.txt
    # -------------------------------------------------------------------------
    logging.info(f"Updating {file_clients_stats} with selection_count...")

    tmp_path = file_clients_stats.with_suffix(".tmp")

    with open(file_clients_stats, "r") as fin, open(tmp_path, "w") as fout:
        lines = fin.readlines()
        if not lines:
            raise RuntimeError(f"{file_clients_stats} is empty.")

        fout.write(lines[0].strip() + ",selection_count\n")

        for row in lines[1:]:
            row = row.strip()
            if not row:
                continue
            cols = row.split(",")
            c_hash = cols[0].strip()
            sel_count = selection_counts.get(c_hash, 0)
            fout.write(row + f",{sel_count}\n")

    tmp_path.replace(file_clients_stats)

    # -------------------------------------------------------------------------
    # 4) Update rounds_stats.txt
    # -------------------------------------------------------------------------
    logging.info(f"Updating {file_rounds_stats} with data_processed...")

    tmp_path = file_rounds_stats.with_suffix(".tmp")

    with open(file_rounds_stats, "r") as fin, open(tmp_path, "w") as fout:
        lines = fin.readlines()
        if not lines:
            raise RuntimeError(f"{file_rounds_stats} is empty.")

        fout.write(lines[0].strip() + ",data_processed\n")

        for row in lines[1:]:
            row = row.strip()
            if not row:
                continue
            cols = row.split(",")
            try:
                round_number = int(cols[0])
            except ValueError:
                logging.warning(f"Skipping malformed row: {row}")
                continue

            dp = data_processed_per_round.get(round_number, 0)
            fout.write(row + f",{dp}\n")

    tmp_path.replace(file_rounds_stats)

    # -------------------------------------------------------------------------
    # 5) Update run_stats.txt
    # -------------------------------------------------------------------------
    logging.info(f"Updating {file_run_stats} with total_data_processed...")

    tmp_path = file_run_stats.with_suffix(".tmp")

    with open(file_run_stats, "r") as fin, open(tmp_path, "w") as fout:
        lines = fin.readlines()
        if not lines:
            raise RuntimeError(f"{file_run_stats} is empty.")

        fout.write(lines[0].strip() + ",total_data_processed\n")

        for row in lines[1:]:
            row = row.strip()
            if not row:
                continue
            fout.write(row + f",{total_data_processed}\n")

    tmp_path.replace(file_run_stats)

    logging.info("Post-processing complete.")


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        logging.error(f"ERROR: {e}")
        sys.exit(1)
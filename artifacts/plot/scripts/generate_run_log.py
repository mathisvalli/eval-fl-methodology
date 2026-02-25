#!/usr/bin/env python3

import sys
import re
import glob
import os
from datetime import datetime
from pathlib import Path


def resolve_data_directory(run_name: str) -> Path:
    """
    Resolve artifact data directory for a given run.
    Assumes script is located inside artifacts/plot/new/
    """
    artifact_root = Path(__file__).resolve().parents[2]
    return artifact_root / "plot" / "experiments" / run_name / "data"


def generate_run_log(data_directory: Path) -> None:
    log_entries = []

    client_pattern = re.compile(r"^client_(\d+)_(.*?)\.grid5000\.fr\.log$")
    timestamp_pattern = re.compile(r"(\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2},\d{3})")

    client_files = glob.glob(str(data_directory / "client_*.grid5000.fr.log"))

    for filepath in client_files:
        base_name = os.path.basename(filepath)
        match = client_pattern.match(base_name)
        if not match:
            continue

        hostname = match.group(2)

        with open(filepath, "r") as file:
            for line in file:
                ts_match = timestamp_pattern.search(line)
                if not ts_match:
                    continue

                timestamp_str = ts_match.group(1)
                tstamp = datetime.strptime(timestamp_str, "%Y-%m-%d %H:%M:%S,%f")
                new_line = f"{hostname} {line.strip()}"
                log_entries.append((tstamp, new_line))

    # Server log
    server_files = glob.glob(str(data_directory / "server_*.grid5000.fr.log"))

    if server_files:
        with open(server_files[0], "r") as f:
            for line in f:
                ts_match = timestamp_pattern.search(line)
                if not ts_match:
                    continue

                timestamp_str = ts_match.group(1)
                tstamp = datetime.strptime(timestamp_str, "%Y-%m-%d %H:%M:%S,%f")
                new_line = f"server {line.strip()}"
                log_entries.append((tstamp, new_line))

    log_entries.sort(key=lambda x: x[0])

    output_file = data_directory / "run_log.txt"

    with open(output_file, "w") as out:
        for _, linestr in log_entries:
            out.write(linestr + "\n")

    print(f"Generated run log: {output_file}")


def main() -> None:
    if len(sys.argv) != 2:
        print("Usage: python generate_run_log.py <run_name>", file=sys.stderr)
        sys.exit(1)

    run_name = sys.argv[1]
    data_directory = resolve_data_directory(run_name)

    if not data_directory.is_dir():
        raise FileNotFoundError(f"Run data directory not found: {data_directory}")

    generate_run_log(data_directory)


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print(f"ERROR: {e}", file=sys.stderr)
        sys.exit(1)
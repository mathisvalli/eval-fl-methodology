#!/usr/bin/env python3

import csv
import logging
import math
import re
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import pandas as pd

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")


def resolve_data_directory(run_name: str) -> Path:
    """
    Assumes script lives in artifacts/plot/new/.
    """
    artifact_root = Path(__file__).resolve().parents[2]
    return artifact_root / "plot" / "experiments" / run_name / "data"


def parse_metrics_file(path: Path) -> Dict[int, Dict[str, float]]:
    """
    Reads metrics.txt and returns:
        metrics_by_round[rno] = { "Accuracy": 0.112, "Loss": 153.28, ... }
    Skips round 0.
    Expected format:
        Round <n>: Loss 281.58, Accuracy 0.247, ...
    """
    pattern_round = re.compile(r"^Round\s+(\d+):\s+(.*)$")
    metrics_by_round: Dict[int, Dict[str, float]] = {}

    if not path.is_file():
        logging.warning(f"{path} not found.")
        return metrics_by_round

    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue

            m = pattern_round.search(line)
            if not m:
                continue

            try:
                rno = int(m.group(1))
            except ValueError:
                continue

            if rno == 0:
                continue

            rest = m.group(2)
            parts = [p.strip() for p in rest.split(",") if p.strip()]
            metric_dict: Dict[str, float] = {}

            for p in parts:
                sub = p.rsplit(None, 1)  # split into "<key> <value>"
                if len(sub) != 2:
                    continue
                key_str, val_str = sub
                try:
                    metric_dict[key_str] = float(val_str)
                except ValueError:
                    continue

            if metric_dict:
                metrics_by_round[rno] = metric_dict

    return metrics_by_round


def merge_metrics_into_rounds(rounds_path: Path, metrics_by_round: Dict[int, Dict[str, float]]) -> List[str]:
    """
    Updates rounds_stats.txt in-place by adding metrics columns and filling values per round.
    Returns the list of metric names that were seen in metrics_by_round (sorted).
    """
    if not rounds_path.is_file():
        raise FileNotFoundError(f"{rounds_path} not found")

    with rounds_path.open("r", encoding="utf-8") as fin:
        rows = list(csv.reader(fin))

    if not rows:
        logging.warning(f"{rounds_path} is empty.")
        return []

    header = rows[0]
    data_rows = rows[1:]

    all_metric_names = sorted({k for md in metrics_by_round.values() for k in md.keys()})
    if not all_metric_names:
        logging.info("No metric names found to merge into rounds_stats.")
        return []

    # Add missing columns (preserve deterministic order)
    for mn in all_metric_names:
        if mn not in header:
            header.append(mn)

    col_index = {c: i for i, c in enumerate(header)}

    # Fill per round (assumes first column is round_number, like your original)
    for row in data_rows:
        if not row:
            continue
        while len(row) < len(header):
            row.append("")

        try:
            rno = int(row[0])
        except Exception:
            continue

        md = metrics_by_round.get(rno)
        if not md:
            continue

        for mkey, mval in md.items():
            row[col_index[mkey]] = str(mval)

    with rounds_path.open("w", newline="", encoding="utf-8") as fout:
        w = csv.writer(fout)
        w.writerow(header)
        w.writerows(data_rows)

    logging.info(f"Merged metrics into {rounds_path}. Added/updated metrics: {all_metric_names}")
    return all_metric_names


def compute_final_metrics_from_rounds(rounds_path: Path, metric_names: List[str]) -> Tuple[int, Dict[str, float]]:
    """
    Reads rounds_stats.txt with pandas, sorts by round_number, and computes the mean of each
    metric over the last 5% of rows (min 1).
    Returns (n_last, {metric_name: mean}).
    """
    df = pd.read_csv(rounds_path)
    if df.empty:
        return 0, {}

    if "round_number" not in df.columns:
        logging.warning("No 'round_number' column found; cannot compute last rounds reliably.")
        return 0, {}

    df = df.sort_values(by="round_number")

    num_rows = len(df)
    n_last = int(round(0.05 * num_rows))
    if n_last < 1:
        n_last = 1

    last_n = df.tail(n_last)

    final_values: Dict[str, float] = {}
    for mname in metric_names:
        if mname not in last_n.columns:
            continue
        col = pd.to_numeric(last_n[mname], errors="coerce").dropna()
        if col.empty:
            final_values[mname] = float("nan")
        else:
            final_values[mname] = float(col.mean())

    return n_last, final_values


def store_final_metrics_in_run_stats(run_stats_path: Path, final_values: Dict[str, float]) -> None:
    """
    Writes final_<metric> columns into run_stats.txt (in-place).
    Keeps existing columns and first data row; preserves additional rows if present.
    """
    if not run_stats_path.is_file():
        logging.warning(f"{run_stats_path} not found; cannot store final metrics.")
        return

    with run_stats_path.open("r", encoding="utf-8") as fin:
        rows = list(csv.reader(fin))

    if not rows:
        logging.warning(f"{run_stats_path} is empty; cannot store final metrics.")
        return

    header = rows[0]
    data_rows = rows[1:] if len(rows) > 1 else []

    if not data_rows:
        data_rows = [[""] * len(header)]

    row0 = data_rows[0]
    while len(row0) < len(header):
        row0.append("")

    col_index = {c: i for i, c in enumerate(header)}

    def ensure_column(col_name: str) -> int:
        if col_name not in col_index:
            header.append(col_name)
            col_index[col_name] = len(header) - 1
        return col_index[col_name]

    # Ensure row length matches new header
    for mname, avg_val in final_values.items():
        col_name = f"final_{mname.replace(' ', '_')}"
        idx = ensure_column(col_name)
        while len(row0) < len(header):
            row0.append("")

        if isinstance(avg_val, float) and math.isnan(avg_val):
            row0[idx] = ""
        else:
            row0[idx] = f"{avg_val:.6f}"

    # Pad all rows to new header length
    for r in data_rows:
        while len(r) < len(header):
            r.append("")

    with run_stats_path.open("w", newline="", encoding="utf-8") as fout:
        w = csv.writer(fout)
        w.writerow(header)
        w.writerows(data_rows)

    logging.info(f"Stored {len(final_values)} final metrics in {run_stats_path}.")


def main() -> None:
    if len(sys.argv) != 2:
        logging.error("Usage: python parse_metrics.py <run_name>")
        sys.exit(1)

    run_name = sys.argv[1]
    data_dir = resolve_data_directory(run_name)

    if not data_dir.is_dir():
        raise FileNotFoundError(f"Run data directory not found: {data_dir}")

    rounds_stats = data_dir / "rounds_stats.txt"
    run_stats = data_dir / "run_stats.txt"
    metrics_txt = data_dir / "metrics.txt"

    metrics_by_round = parse_metrics_file(metrics_txt)
    if not metrics_by_round:
        logging.warning(f"No metrics found in {metrics_txt} (or only round 0).")
        # Still return cleanly; nothing to merge/store.
        return

    logging.info(f"Parsed metrics for rounds: {sorted(metrics_by_round.keys())}")

    metric_names = merge_metrics_into_rounds(rounds_stats, metrics_by_round)
    if not metric_names:
        return

    n_last, final_values = compute_final_metrics_from_rounds(rounds_stats, metric_names)
    if not final_values:
        logging.warning("No final metric values computed; skipping run_stats update.")
        return

    store_final_metrics_in_run_stats(run_stats, final_values)
    logging.info(f"Computed final metrics using last {n_last} rounds.")


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        logging.error(f"ERROR: {e}")
        sys.exit(1)
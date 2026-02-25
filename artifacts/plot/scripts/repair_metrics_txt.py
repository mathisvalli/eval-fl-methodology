#!/usr/bin/env python3
"""
Extract centralized evaluation metrics from a Flower server log.

This script:
  1. Parses the "History (metrics, centralized):" block from server logs.
  2. Generates metrics_extracted.csv (per-round metrics).
  3. Optionally rewrites metrics.txt if it only contains round 0.

Usage:
    python extract_metrics.py <run_name> --base-dir <experiments_root>

Example:
    python extract_metrics.py run_fraction_fit_08 \
        --base-dir artifacts/plot/experiments
"""

import argparse
import csv
import glob
import logging
import os
import re
import sys


logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

MARKER = "History (metrics, centralized):"
BLOCK_END_RE = re.compile(r"\n\s*\n")
METRIC_SERIES_RE = re.compile(r"['\"]([^'\"]+)['\"]\s*:\s*\[([^\]]*)\]")
PAIR_RE = re.compile(r"\(\s*(\d+)\s*,\s*([0-9]*\.?[0-9]+)\s*\)")
ROUND_LINE_RE = re.compile(r"^Round\s+(\d+):")


def format_metric_name(key: str) -> str:
    key = key.lower()
    if key in ("subset_acc", "subset_accuracy"):
        return "Subset Accuracy"
    if key in ("top5_accuracy", "top_5_accuracy"):
        return "Top-5 Accuracy"
    if key == "balanced_accuracy":
        return "Balanced Accuracy"
    return " ".join(word.capitalize() for word in key.split("_"))


def parse_metrics_block(log_text: str) -> str:
    idx = log_text.find(MARKER)
    if idx == -1:
        raise ValueError(f"Marker '{MARKER}' not found in log")
    block = log_text[idx + len(MARKER):]
    match = BLOCK_END_RE.search(block)
    if match:
        block = block[:match.start()]
    block = block.strip()
    if not block:
        raise ValueError("Metrics block is empty")
    return block


def load_raw_metrics(log_path: str):
    with open(log_path, "r", encoding="utf-8", errors="replace") as f:
        text = f.read()

    block = parse_metrics_block(text)
    raw = {}

    for m in METRIC_SERIES_RE.finditer(block):
        metric = m.group(1)
        series_text = m.group(2)

        pairs = []
        for p in PAIR_RE.finditer(series_text):
            r = int(p.group(1))
            v = float(p.group(2))
            pairs.append((r, v))

        if pairs:
            raw[metric] = pairs

    if not raw:
        raise ValueError("No metric series found in block")

    return raw


def build_round_table(raw):
    rounds = {}
    for metric, series in raw.items():
        for r, v in series:
            rounds.setdefault(r, {})[metric] = v
    return rounds


def write_csv(rounds, out_path):
    all_metrics = sorted({m for vals in rounds.values() for m in vals})
    header = ["round_number"] + all_metrics

    with open(out_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        for r in sorted(rounds):
            row = [r] + [rounds[r].get(m, "") for m in all_metrics]
            writer.writerow(row)


def metrics_txt_has_rounds_gt0(path):
    if not os.path.isfile(path):
        return False

    with open(path, "r", encoding="utf-8", errors="replace") as f:
        for line in f:
            m = ROUND_LINE_RE.match(line.strip())
            if m and int(m.group(1)) > 0:
                return True
    return False


def rewrite_metrics_txt(rounds, path):
    lines = []
    for r in sorted(rounds):
        parts = []
        for raw_key in sorted(rounds[r]):
            name = format_metric_name(raw_key)
            value = rounds[r][raw_key]
            parts.append(f"{name} {value}")
        lines.append(f"Round {r}: {', '.join(parts)}\n")

    with open(path, "w", encoding="utf-8") as f:
        f.writelines(lines)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("run_name", help="Name of the experiment run directory")
    parser.add_argument(
        "--base-dir",
        default=os.environ.get("EXPERIMENTS_DIR", "."),
        help="Base experiments directory (default: current dir or EXPERIMENTS_DIR env var)",
    )
    args = parser.parse_args()

    data_dir = os.path.join(args.base_dir, args.run_name, "data")

    if not os.path.isdir(data_dir):
        logging.error(f"Data directory not found: {data_dir}")
        return 1

    logs = sorted(glob.glob(os.path.join(data_dir, "server_0_*.log")))
    if not logs:
        logging.error(f"No server_0_*.log found in {data_dir}")
        return 1

    log_path = logs[0]
    logging.info(f"Parsing metrics from log: {os.path.basename(log_path)}")

    try:
        raw = load_raw_metrics(log_path)
    except Exception as e:
        logging.error(f"Failed to extract metrics: {e}")
        return 1

    rounds = build_round_table(raw)

    csv_path = os.path.join(data_dir, "metrics_extracted.csv")
    write_csv(rounds, csv_path)
    logging.info(f"Wrote metrics CSV to {csv_path}")

    metrics_txt_path = os.path.join(data_dir, "metrics.txt")
    if not metrics_txt_has_rounds_gt0(metrics_txt_path):
        rewrite_metrics_txt(rounds, metrics_txt_path)
        logging.info("Rewrote metrics.txt with extracted rounds")
    else:
        logging.info("metrics.txt already contains rounds >0; skipping rewrite")

    return 0


if __name__ == "__main__":
    sys.exit(main())
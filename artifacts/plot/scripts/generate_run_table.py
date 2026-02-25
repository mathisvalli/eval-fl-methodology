#!/usr/bin/env python3

import csv
import sys
from pathlib import Path
import pandas as pd


def resolve_experiments_dir() -> Path:
    """
    Assumes this script lives in artifacts/plot/new/.
    Resolves artifact root automatically.
    """
    artifact_root = Path(__file__).resolve().parents[2]
    return artifact_root / "plot" / "experiments"


def read_run_stats(run_dir: Path) -> dict | None:
    """
    Reads run_stats.txt from run_dir/data/run_stats.txt.
    Returns dict of columns, or None if missing/invalid.
    """
    run_stats_path = run_dir / "data" / "run_stats.txt"

    if not run_stats_path.is_file():
        return None

    with open(run_stats_path, "r") as fin:
        rows = list(csv.reader(fin))

    if len(rows) < 2:
        return None

    header = rows[0]
    data = rows[1]

    stats_dict = {}
    for i, col_name in enumerate(header):
        val_str = data[i].strip()
        try:
            stats_dict[col_name] = float(val_str)
        except ValueError:
            stats_dict[col_name] = val_str

    return stats_dict


def main() -> None:
    base_experiments_dir = resolve_experiments_dir()
    output_plots_dir = base_experiments_dir / "new" / "test_plots"
    output_plots_dir.mkdir(parents=True, exist_ok=True)

    if not base_experiments_dir.is_dir():
        raise FileNotFoundError(f"Experiments directory not found: {base_experiments_dir}")

    # Deterministic sorted listing
    run_dirs = sorted(
        d for d in base_experiments_dir.iterdir()
        if d.is_dir() and not d.name.startswith(".") and d.name != "new"
    )

    if not run_dirs:
        raise RuntimeError("No run directories found.")

    rows_dict_list = []
    all_columns = set()

    for rd in run_dirs:
        run_name = rd.name
        stats = read_run_stats(rd)
        if stats is None:
            continue

        stats["run_name"] = run_name

        all_columns.update(stats.keys())
        rows_dict_list.append(stats)

    if not rows_dict_list:
        raise RuntimeError("No valid run_stats.txt found in any run directory.")

    # Build union of columns
    all_columns = list(all_columns)
    if "run_name" in all_columns:
        all_columns.remove("run_name")

    all_columns.sort()
    final_columns = ["run_name"] + all_columns

    df_summary = pd.DataFrame(rows_dict_list)

    # Ensure all columns exist
    for col in final_columns:
        if col not in df_summary.columns:
            df_summary[col] = 0

    df_summary = df_summary[final_columns].fillna(0)
    df_summary = df_summary.sort_values(by="run_name")

    out_csv = output_plots_dir / "runs_summary.csv"
    df_summary.to_csv(out_csv, index=False)

    print(f"Saved merged run_stats to: {out_csv}")


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print(f"ERROR: {e}", file=sys.stderr)
        sys.exit(1)
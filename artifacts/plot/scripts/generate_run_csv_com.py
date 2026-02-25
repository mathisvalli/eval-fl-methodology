#!/usr/bin/env python3

import os
import sys
import pandas as pd


def get_col(df: pd.DataFrame, col_name: str) -> pd.Series:
    """
    Return column if present, otherwise a zero-filled Series
    of matching length.
    """
    if col_name in df.columns:
        return df[col_name].fillna(0.0)
    return pd.Series(0.0, index=df.index)


def main() -> None:
    # Resolve artifact root (script assumed inside artifacts/)
    artifact_root = os.path.abspath(
        os.path.join(os.path.dirname(__file__), "..", "..")
    )

    base_experiments_dir = os.path.join(
        artifact_root, "plot", "experiments"
    )

    output_plots_dir = os.path.join(
        base_experiments_dir, "new", "test_plots"
    )

    runs_summary_csv = os.path.join(output_plots_dir, "runs_summary.csv")

    if not os.path.isfile(runs_summary_csv):
        raise FileNotFoundError(f"{runs_summary_csv} not found")

    df = pd.read_csv(runs_summary_csv)

    if df.empty:
        raise ValueError("runs_summary.csv is empty")

    if "run_name" not in df.columns:
        raise KeyError("run_name column missing in runs_summary.csv")

    # Raw / proto
    recv_raw = get_col(df, "total_received_raw_mb")
    sent_raw = get_col(df, "total_sent_raw_mb")
    recv_proto = get_col(df, "total_received_proto_mb")
    sent_proto = get_col(df, "total_sent_proto_mb")

    # psutil
    net_recv_mb = get_col(df, "net_bytes_recv_total_mb")
    net_sent_mb = get_col(df, "net_bytes_sent_total_mb")

    # API REST
    net_in_rest = get_col(df, "net_in_mb_rest")
    net_out_rest = get_col(df, "net_out_mb_rest")

    # Compute communication columns
    df["total_raw_com"] = sent_raw + recv_raw
    df["total_proto_com"] = sent_proto + recv_proto
    df["total_psutil_com"] = net_sent_mb + net_recv_mb
    df["total_api_com"] = net_in_rest + net_out_rest

    cols_com = [
        "run_name",
        "total_raw_com",
        "total_proto_com",
        "total_psutil_com",
        "total_api_com",
    ]

    df_com = df[cols_com].copy()

    out_csv = os.path.join(output_plots_dir, "runs_summary_com.csv")
    df_com.to_csv(out_csv, index=False)

    print(f"Saved communication summary to: {out_csv}")


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print(f"ERROR: {e}", file=sys.stderr)
        sys.exit(1)
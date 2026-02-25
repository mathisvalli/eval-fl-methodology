#!/usr/bin/env python3

import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def resolve_output_dir() -> Path:
    artifact_root = Path(__file__).resolve().parents[2]
    out_dir = artifact_root / "plot" / "experiments" / "new" / "test_plots"
    out_dir.mkdir(parents=True, exist_ok=True)
    return out_dir


def format_run_time(seconds: float) -> str:
    m = int(seconds) // 60
    s = int(seconds) % 60
    return f"{m}m{s}s"


def red_to_green_color(value_ratio: float):
    r = 1.0 - value_ratio
    g = value_ratio
    return (r, g, 0.0)


def main():
    output_plots_dir = resolve_output_dir()
    runs_summary_csv = output_plots_dir / "runs_summary.csv"

    if not runs_summary_csv.is_file():
        print(f"Error: {runs_summary_csv} not found.")
        return

    df = pd.read_csv(runs_summary_csv)
    if df.empty:
        print("runs_summary.csv is empty.")
        return

    df["run_time_numeric"] = df.get("total_run_time_seconds", 0.0)

    if "pct_com_time" not in df.columns:
        if {"idle_time", "total_run_time_seconds"}.issubset(df.columns):
            df["pct_com_time"] = 0.0
            mask = df["total_run_time_seconds"] > 1e-9
            df.loc[mask, "pct_com_time"] = (
                df.loc[mask, "idle_time"]
                / df.loc[mask, "total_run_time_seconds"]
                * 100.0
            )
        else:
            df["pct_com_time"] = 0.0

    df["pct_com_numeric"] = df["pct_com_time"]
    df["data_inout_numeric"] = (
        df.get("net_in_mb_rest", 0.0)
        + df.get("net_out_mb_rest", 0.0)
    )
    df["data_proc_numeric"] = df.get("total_data_processed", 0.0)
    df["energy_numeric"] = df.get("tracker_energy_kwh", 0.0)
    df["bmc_total_numeric"] = df.get("bmc_node_energy_total", 0.0)

    final_vals, flair_vals, nonflair_vals = [], [], []
    for _, row in df.iterrows():
        rn = str(row.get("run_name", ""))
        if "FLAIR" in rn.upper():
            v = float(row.get("final_Micro_F1", 0.0))
            flair_vals.append(v)
        else:
            v = float(row.get("final_Accuracy", 0.0))
            nonflair_vals.append(v)
        final_vals.append(v)

    df["final_metric_numeric"] = final_vals
    min_flair, max_flair = (
        (min(flair_vals), max(flair_vals)) if flair_vals else (0.0, 1.0)
    )
    min_nonflair, max_nonflair = (
        (min(nonflair_vals), max(nonflair_vals))
        if nonflair_vals
        else (0.0, 1.0)
    )

    def get_range(col):
        arr = df[col].dropna().values
        if len(arr) == 0:
            return (0.0, 1.0)
        mn, mx = arr.min(), arr.max()
        if abs(mx - mn) < 1e-12:
            mx = mn + 1.0
        return (mn, mx)

    global_ranges = {
        c: get_range(c)
        for c in [
            "run_time_numeric",
            "pct_com_numeric",
            "data_inout_numeric",
            "data_proc_numeric",
            "energy_numeric",
            "bmc_total_numeric",
        ]
    }

    numeric_info = {
        "Run Time": {"src": "run_time_numeric", "lowest_is_best": True},
        "% Com Time": {"src": "pct_com_numeric", "lowest_is_best": True},
        "Data In+Out (MB)": {"src": "data_inout_numeric", "lowest_is_best": True},
        "Data Processed": {"src": "data_proc_numeric", "lowest_is_best": True},
        "Final Metric": {"src": "final_metric_numeric", "lowest_is_best": False},
        "Energy (kWh)": {"src": "energy_numeric", "lowest_is_best": True},
        "BMC (kWh)": {"src": "bmc_total_numeric", "lowest_is_best": True},
        "Score": {"src": "score_val", "lowest_is_best": False},
    }

    table_rows = []
    for _, row in df.iterrows():
        rt = float(row["run_time_numeric"])
        pct = float(row["pct_com_numeric"])
        dio = float(row["data_inout_numeric"])
        dp = float(row["data_proc_numeric"])
        fm = float(row["final_metric_numeric"])
        eng = float(row["energy_numeric"])
        bmc = float(row["bmc_total_numeric"])

        is_flair = "FLAIR" in str(row.get("run_name", "")).upper()

        table_rows.append(
            {
                "Run": str(row.get("run_name", "")),
                "Run Time": format_run_time(rt),
                "% Com Time": f"{pct:.2f}%",
                "Data In+Out (MB)": f"{dio:.1f}",
                "Data Processed": f"{dp:.0f}",
                "Final Metric": f"{fm:.3f}",
                "Energy (kWh)": f"{eng:.3f}",
                "BMC (kWh)": f"{bmc:.3f}",
                "run_time_numeric": rt,
                "pct_com_numeric": pct,
                "data_inout_numeric": dio,
                "data_proc_numeric": dp,
                "final_metric_numeric": fm,
                "energy_numeric": eng,
                "bmc_total_numeric": bmc,
                "fmin": min_flair if is_flair else min_nonflair,
                "fmax": max_flair if is_flair else max_nonflair,
                "score_val": 0.0,
            }
        )

    df_table = pd.DataFrame(table_rows)

    def get_color_ratio(val, info, row):
        src = info["src"]
        if src == "final_metric_numeric":
            mn, mx = row["fmin"], row["fmax"]
        elif src == "score_val":
            return val
        else:
            mn, mx = global_ranges.get(src, (0.0, 1.0))

        ratio = (val - mn) / (mx - mn) if abs(mx - mn) >= 1e-12 else 0.5
        if info["lowest_is_best"]:
            ratio = 1.0 - ratio
        return max(0.0, min(1.0, ratio))

    spider_metrics = [
        "Run Time",
        "% Com Time",
        "Data In+Out (MB)",
        "Data Processed",
        "Final Metric",
        "Energy (kWh)",
    ]

    for i in range(len(df_table)):
        ratios = [
            get_color_ratio(
                df_table.iloc[i][numeric_info[m]["src"]],
                numeric_info[m],
                df_table.iloc[i],
            )
            for m in spider_metrics
        ]
        df_table.at[i, "score_val"] = (
            sum(ratios) / len(ratios) if ratios else 0.5
        )

    df_table["Score"] = df_table["score_val"].apply(
        lambda x: f"{x * 100:.1f}"
    )

    final_columns = [
        "Run",
        "Run Time",
        "% Com Time",
        "Data In+Out (MB)",
        "Data Processed",
        "Final Metric",
        "Energy (kWh)",
        "BMC (kWh)",
        "Score",
    ]

    fig_table, ax_table = plt.subplots(
        figsize=(14, 1.0 + len(df_table) * 0.6)
    )
    ax_table.axis("off")

    cell_text = [
        [str(r[col]) for col in final_columns]
        for _, r in df_table.iterrows()
    ]

    table = ax_table.table(
        cellText=cell_text,
        colLabels=final_columns,
        cellLoc="center",
        loc="center",
    )

    table.auto_set_font_size(False)
    table.set_fontsize(9)

    for row_idx in range(len(df_table)):
        for col_idx, col_name in enumerate(final_columns):
            cell = table[row_idx + 1, col_idx]
            if col_name in numeric_info:
                ratio = get_color_ratio(
                    float(
                        df_table.iloc[row_idx][
                            numeric_info[col_name]["src"]
                        ]
                    ),
                    numeric_info[col_name],
                    df_table.iloc[row_idx],
                )
                cell.set_facecolor(red_to_green_color(ratio))

    fig_table.tight_layout()
    png_path = output_plots_dir / "runs_summary_table_colored.png"
    plt.savefig(png_path, dpi=150, bbox_inches="tight")
    plt.close(fig_table)
    print(f"Saved table to {png_path}")

    n_runs = len(df_table)
    angles = np.linspace(
        0, 2 * np.pi, len(spider_metrics), endpoint=False
    ).tolist()
    angles.append(angles[0])

    def get_spider_vals(row):
        vals = [
            get_color_ratio(
                row[numeric_info[m]["src"]],
                numeric_info[m],
                row,
            )
            for m in spider_metrics
        ]
        vals.append(vals[0])
        return vals

    fig_sp, axes = plt.subplots(
        1, n_runs, subplot_kw=dict(polar=True), figsize=(4 * n_runs, 4)
    )

    if n_runs == 1:
        axes = [axes]

    for i, ax in enumerate(axes):
        data = df_table.iloc[i]
        vals = get_spider_vals(data)
        ax.plot(angles, vals, linewidth=1.5)
        ax.fill(angles, vals, alpha=0.3)
        ax.set_xticks(angles[:-1])
        ax.set_xticklabels(
            ["Time", "%Com", "InOut", "Data", "Metric", "Energy"],
            fontsize=7,
        )
        ax.set_yticks([])
        ax.set_ylim(0, 1)
        ax.set_title(data["Run"], y=1.08, fontsize=9)

    fig_sp.tight_layout()
    sp_path = output_plots_dir / "runs_summary_spiders.png"
    plt.savefig(sp_path, dpi=150, bbox_inches="tight")
    plt.close(fig_sp)
    print(f"Saved spider plots to {sp_path}")


if __name__ == "__main__":
    main()
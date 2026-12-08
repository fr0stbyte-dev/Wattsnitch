"""
WattSnitch 2.0 — electricity-usage anomaly detector

Install:
    pip install pandas numpy matplotlib openpyxl

Run:
    python WattSnitch_2.0.py
    python WattSnitch_2.0.py --input Power_Theft_Data.xlsx
    python WattSnitch_2.0.py --input data.csv --threshold 1.5 --output results

Input columns required: Normal_Usage, Meter_Reading
Optional input column: Day

An anomaly is a statistical alert, not proof of electricity theft.
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

APP_NAME = "WattSnitch 2.0"
DEFAULT_THRESHOLD = 1.5

# Original sample data from the supplied WattSnitch.py
SAMPLE_DATA = {
    "Day": list(range(1, 11)),
    "Normal_Usage": [15.2, 14.8, 15.0, 14.9, 15.1, 14.7, 15.3, 15.1, 14.8, 15.0],
    "Meter_Reading": [15.3, 14.7, 15.0, 10.5, 15.0, 14.8, 15.4, 9.9, 14.7, 15.0],
}


def load_dataset(input_path=None):
    """Load CSV/Excel data, or use the original ten-day sample."""
    if not input_path:
        print("[INFO] Using the original WattSnitch 10-day sample.")
        return pd.DataFrame(SAMPLE_DATA)

    path = Path(input_path).expanduser()
    if not path.is_file():
        raise FileNotFoundError(f"Input file not found: {path}")

    if path.suffix.lower() == ".csv":
        return pd.read_csv(path)
    if path.suffix.lower() in (".xlsx", ".xls"):
        return pd.read_excel(path)

    raise ValueError("Input must be a .csv, .xlsx, or .xls file.")


def clean_dataset(df):
    """Validate the expected columns and remove invalid rows."""
    df = df.copy()
    df.columns = [str(c).strip() for c in df.columns]

    required = {"Normal_Usage", "Meter_Reading"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(
            "Missing column(s): " + ", ".join(sorted(missing))
            + ". Required: Normal_Usage and Meter_Reading."
        )
    if df.empty:
        raise ValueError("The dataset is empty.")

    if "Day" not in df.columns:
        df.insert(0, "Day", range(1, len(df) + 1))

    for col in ("Day", "Normal_Usage", "Meter_Reading"):
        df[col] = pd.to_numeric(df[col], errors="coerce")

    old_count = len(df)
    df = df.dropna(subset=["Day", "Normal_Usage", "Meter_Reading"]).copy()
    if len(df) < old_count:
        print(f"[WARNING] Removed {old_count - len(df)} invalid row(s).")
    if df.empty:
        raise ValueError("No valid data rows remain.")
    if (df[["Normal_Usage", "Meter_Reading"]] < 0).any().any():
        raise ValueError("Usage values cannot be negative.")

    return df.sort_values("Day").reset_index(drop=True)


def analyse_consumption(df, threshold=DEFAULT_THRESHOLD):
    """
    Apply the original Z-score idea to Difference = Normal_Usage - Meter_Reading.

    Positive Difference means the meter reading is below expected usage.
    Only unusually high positive Z-scores are flagged as possible anomalies.
    """
    if threshold <= 0:
        raise ValueError("Threshold must be greater than zero.")

    result = df.copy()
    result["Difference"] = result["Normal_Usage"] - result["Meter_Reading"]
    mean_diff = float(result["Difference"].mean())
    std_diff = float(result["Difference"].std(ddof=1))

    if not np.isfinite(std_diff) or np.isclose(std_diff, 0):
        result["Z_score"] = 0.0
        result["Anomaly"] = False
    else:
        result["Z_score"] = (result["Difference"] - mean_diff) / std_diff
        result["Anomaly"] = result["Z_score"] > threshold

    result["Status"] = np.where(result["Anomaly"], "POSSIBLE ANOMALY", "Normal")
    result["Usage_Gap_Percent"] = np.where(
        result["Normal_Usage"] > 0,
        result["Difference"] / result["Normal_Usage"] * 100,
        np.nan,
    )
    return result, mean_diff, std_diff


def print_results(result, mean_diff, std_diff, threshold):
    print("\\n[RESULTS]")
    cols = ["Day", "Normal_Usage", "Meter_Reading", "Difference", "Z_score", "Status"]
    print(result[cols].to_string(
        index=False,
        formatters={
            "Normal_Usage": "{:.2f}".format,
            "Meter_Reading": "{:.2f}".format,
            "Difference": "{:.2f}".format,
            "Z_score": "{:.2f}".format,
        },
    ))

    flagged = result[result["Anomaly"]]
    print("\\n[SUMMARY]")
    print(f"Days analysed      : {len(result)}")
    print(f"Mean usage gap     : {mean_diff:.3f} kWh")
    print(f"Standard deviation : {std_diff:.3f} kWh")
    print(f"Z-score threshold  : {threshold:.2f}")
    print(f"Possible anomalies : {len(flagged)}")
    if flagged.empty:
        print("Flagged days       : None")
    else:
        print("Flagged days       : " + ", ".join(flagged["Day"].astype(str)))
    print("Reminder: an alert is not confirmation of theft.")


def create_chart(result, mean_diff, std_diff, threshold, output_path):
    """Save a chart comparing usage and showing the anomaly threshold."""
    fig, axes = plt.subplots(2, 1, figsize=(11, 8), sharex=True)

    axes[0].plot(result["Day"], result["Normal_Usage"], marker="o",
                 linewidth=2, label="Expected usage")
    axes[0].plot(result["Day"], result["Meter_Reading"], marker="s",
                 linewidth=2, label="Meter reading")
    axes[0].set_title("WattSnitch 2.0 — Expected vs Metered Usage")
    axes[0].set_ylabel("Energy (kWh)")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend()

    axes[1].bar(result["Day"], result["Difference"], label="Expected - actual")
    axes[1].axhline(mean_diff, linestyle="--", label="Mean usage gap")
    if np.isfinite(std_diff):
        limit = mean_diff + threshold * std_diff
        axes[1].axhline(limit, linestyle=":", linewidth=2,
                        label=f"Alert threshold ({threshold:.1f} SD)")
    flagged = result[result["Anomaly"]]
    if not flagged.empty:
        axes[1].scatter(flagged["Day"], flagged["Difference"], marker="x",
                        s=100, linewidths=2, label="Possible anomaly")
    axes[1].set_title("Usage Gap and Possible Anomalies")
    axes[1].set_xlabel("Day")
    axes[1].set_ylabel("Difference (kWh)")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend()

    fig.tight_layout()
    fig.savefig(output_path, dpi=160, bbox_inches="tight")
    plt.show()
    plt.close(fig)
    print(f"[SAVED] Chart: {output_path}")


def save_outputs(result, output_dir, mean_diff, std_diff, threshold):
    output_dir = Path(output_dir).expanduser()
    output_dir.mkdir(parents=True, exist_ok=True)

    csv_path = output_dir / "WattSnitch_Results.csv"
    report_path = output_dir / "WattSnitch_Report.txt"
    chart_path = output_dir / "WattSnitch_Chart.png"

    result.to_csv(csv_path, index=False)
    flagged = result[result["Anomaly"]]

    lines = [
        f"{APP_NAME} — Analysis Report",
        "=" * 40,
        f"Rows analysed: {len(result)}",
        f"Mean usage gap: {mean_diff:.4f} kWh",
        f"Standard deviation: {std_diff:.4f} kWh",
        f"Z-score threshold: {threshold:.2f}",
        f"Possible anomalies: {len(flagged)}",
        "",
        "Flagged rows:",
    ]
    if flagged.empty:
        lines.append("None")
    else:
        for _, row in flagged.iterrows():
            lines.append(
                f"Day {row['Day']}: expected {row['Normal_Usage']:.2f} kWh; "
                f"meter {row['Meter_Reading']:.2f} kWh; "
                f"gap {row['Difference']:.2f} kWh; Z-score {row['Z_score']:.2f}"
            )
    lines += [
        "",
        "Interpretation: flagged rows are unusual patterns that may need inspection.",
        "They are not proof of electricity theft or meter tampering.",
        "The original ten-day sample is illustrative, not a validated field dataset.",
    ]
    report_path.write_text("\\n".join(lines), encoding="utf-8")
    print(f"[SAVED] Results CSV: {csv_path}")
    print(f"[SAVED] Text report: {report_path}")
    create_chart(result, mean_diff, std_diff, threshold, chart_path)


def run(input_path=None, output_dir="WattSnitch_Output", threshold=DEFAULT_THRESHOLD):
    print("=" * 64)
    print(f"  {APP_NAME} — Electricity Usage Anomaly Detector")
    print("=" * 64)
    try:
        data = clean_dataset(load_dataset(input_path))
        result, mean_diff, std_diff = analyse_consumption(data, threshold)
        print_results(result, mean_diff, std_diff, threshold)
        save_outputs(result, output_dir, mean_diff, std_diff, threshold)
        print("\\n[DONE] WattSnitch analysis completed.")
        return 0
    except (FileNotFoundError, ValueError, OSError, ImportError) as exc:
        print(f"\\n[ERROR] {exc}", file=sys.stderr)
        return 1


def parse_arguments():
    parser = argparse.ArgumentParser(description="WattSnitch electricity anomaly detector")
    parser.add_argument("--input", "-i", help="Input .csv or .xlsx dataset")
    parser.add_argument("--output", "-o", default="WattSnitch_Output",
                        help="Output folder (default: WattSnitch_Output)")
    parser.add_argument("--threshold", "-t", type=float, default=DEFAULT_THRESHOLD,
                        help="One-sided Z-score threshold (default: 1.5)")
    return parser.parse_args()


def wattsnitch_start():
    args = parse_arguments()
    return run(args.input, args.output, args.threshold)


if __name__ == "__main__":
    raise SystemExit(wattsnitch_start())

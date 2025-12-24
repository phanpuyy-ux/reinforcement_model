# plot_compare_runs.py
# Compare baseline vs slow runs using exported CSVs (one metric per CSV).
# Fixes:
# - Robust numeric coercion (handles leading apostrophes like "'-27")
# - Optional smoothing, but keeps discrete metrics (reward/pegs/steps) unsmoothed by default
# - Saves one PNG per metric

import argparse
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt


# -----------------------------
# Helpers
# -----------------------------
def normalize_cols(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df.columns = [str(c).strip().lower() for c in df.columns]
    return df


def coerce_numeric_series(s: pd.Series) -> pd.Series:
    """
    Make MLflow-exported weird strings numeric:
    examples seen in your CSV: "'-27", "'-21", "130"
    Also handles commas, spaces, quotes.
    """
    s = s.astype(str).str.strip()

    # remove wrapping quotes and leading apostrophes (Excel/CSV-export style)
    s = s.str.replace('"', '', regex=False)
    s = s.str.replace("'", "", regex=False)   # <-- THIS fixes your 130-flatline issue

    # remove thousand separators
    s = s.str.replace(",", "", regex=False)

    return pd.to_numeric(s, errors="coerce")


def find_step_col(df: pd.DataFrame) -> str:
    candidates = [
        "step", "steps", "global_step", "training_step",
        "iteration", "iter", "timestep", "time_step",
    ]
    for c in candidates:
        if c in df.columns:
            return c
    for c in df.columns:
        if "step" in c:
            return c
    raise ValueError(f"Cannot detect step column. Columns: {df.columns.tolist()}")


def find_value_col(df: pd.DataFrame, metric_name: str) -> str:
    mn = metric_name.strip().lower()
    if mn in df.columns:
        return mn
    if "value" in df.columns:
        return "value"
    value_like = [c for c in df.columns if "value" in c and c != "value"]
    if value_like:
        return value_like[0]
    step_col = find_step_col(df)
    other_cols = [c for c in df.columns if c != step_col]
    if len(other_cols) == 1:
        return other_cols[0]
    raise ValueError(f"Cannot detect value column for metric '{metric_name}'. Columns: {df.columns.tolist()}")


def read_metric_csv(csv_path: Path, metric_name: str):
    df = pd.read_csv(csv_path)
    df = normalize_cols(df)

    step_col = find_step_col(df)
    val_col = find_value_col(df, metric_name)

    df[step_col] = coerce_numeric_series(df[step_col])
    df[val_col] = coerce_numeric_series(df[val_col])

    df = df.dropna(subset=[step_col, val_col]).sort_values(step_col)
    return df, step_col, val_col


def rolling_smooth(y: pd.Series, window: int):
    if window is None or window <= 1:
        return y
    return y.rolling(window, min_periods=1).mean()


def metric_from_filename(p: Path) -> str:
    return p.stem.strip().lower()


def list_csvs(folder: Path):
    return sorted([p for p in folder.glob("*.csv") if p.is_file()])


def pick_matching_pairs(baseline_dir: Path, slow_dir: Path):
    b_files = {metric_from_filename(p): p for p in list_csvs(baseline_dir)}
    s_files = {metric_from_filename(p): p for p in list_csvs(slow_dir)}

    common = sorted(set(b_files.keys()) & set(s_files.keys()))
    pairs = [(m, b_files[m], s_files[m]) for m in common]
    missing_b = sorted(set(s_files.keys()) - set(b_files.keys()))
    missing_s = sorted(set(b_files.keys()) - set(s_files.keys()))
    return pairs, missing_b, missing_s


def default_ylabel(metric: str) -> str:
    mapping = {
        "avg_reward": "Average reward",
        "reward": "Reward",
        "loss": "Loss",
        "epsilon": "Epsilon",
        "avg_pegs": "Pegs remaining (avg)",
        "pegs": "Pegs remaining",
        "steps": "Episode length / steps",
        "win_rate": "Win rate",
    }
    return mapping.get(metric, metric)


def should_smooth(metric: str, smooth_window: int, smooth_all: bool) -> int:
    if smooth_window <= 1:
        return 0
    if smooth_all:
        return smooth_window
    # by default, DO NOT smooth discrete/jumpy metrics (match your MLflow “spiky” look)
    no_smooth = {"reward", "pegs", "steps"}
    return 0 if metric in no_smooth else smooth_window


# -----------------------------
# Plotting
# -----------------------------
def plot_metric_pair(
    metric: str,
    baseline_csv: Path,
    slow_csv: Path,
    out_dir: Path,
    smooth: int,
    smooth_all: bool,
    debug: bool,
    baseline_label: str = "Baseline (target update=100)",
    slow_label: str = "Slow (target update=1000)",
):
    b_df, b_step, b_val = read_metric_csv(baseline_csv, metric)
    s_df, s_step, s_val = read_metric_csv(slow_csv, metric)

    sw = should_smooth(metric, smooth, smooth_all)
    b_y = rolling_smooth(b_df[b_val], sw)
    s_y = rolling_smooth(s_df[s_val], sw)

    if debug:
        print(f"\n== {metric} ==")
        print(f" baseline file: {baseline_csv.name}")
        print(f"  [baseline] step[{b_step}] min={b_df[b_step].min():g} max={b_df[b_step].max():g} n={len(b_df)}")
        print(f"  [baseline] val [{b_val}]   min={b_df[b_val].min():g} max={b_df[b_val].max():g} unique≈{b_df[b_val].nunique()}")
        print(f" slow file:     {slow_csv.name}")
        print(f"  [slow] step[{s_step}] min={s_df[s_step].min():g} max={s_df[s_step].max():g} n={len(s_df)}")
        print(f"  [slow] val [{s_val}]   min={s_df[s_val].min():g} max={s_df[s_val].max():g} unique≈{s_df[s_val].nunique()}")
        print(f"  smoothing window used: {sw}")

    plt.figure()
    plt.plot(b_df[b_step], b_y, label=baseline_label)
    plt.plot(s_df[s_step], s_y, label=slow_label, linestyle="--", alpha=0.9)

    plt.title(f"{metric}: Baseline vs Slow")
    plt.xlabel("Step")
    plt.ylabel(default_ylabel(metric))
    plt.legend()
    plt.tight_layout()

    out_path = out_dir / f"compare_{metric}.png"
    plt.savefig(out_path, dpi=200)
    plt.close()
    return out_path


# -----------------------------
# Main
# -----------------------------
def main():
    parser = argparse.ArgumentParser(description="Compare baseline vs slow CSV metrics and save plots.")
    parser.add_argument("--baseline_dir", type=str, required=True, help="Folder with baseline CSVs")
    parser.add_argument("--slow_dir", type=str, required=True, help="Folder with slow CSVs")
    parser.add_argument("--out_dir", type=str, default="compare_plots", help="Output folder for PNGs")
    parser.add_argument("--smooth", type=int, default=0, help="Rolling mean window (e.g., 20). 0/1 disables.")
    parser.add_argument("--smooth_all", action="store_true", help="Also smooth reward/pegs/steps (default: no).")
    parser.add_argument("--only", type=str, default="", help="Comma-separated metrics to plot (e.g., avg_reward,loss)")
    parser.add_argument("--debug", action="store_true", help="Print detailed stats per metric.")
    args = parser.parse_args()

    baseline_dir = Path(args.baseline_dir)
    slow_dir = Path(args.slow_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    pairs, missing_b, missing_s = pick_matching_pairs(baseline_dir, slow_dir)

    if args.only.strip():
        wanted = [m.strip().lower() for m in args.only.split(",") if m.strip()]
        pairs = [p for p in pairs if p[0] in wanted]

    if not pairs:
        print("No matching CSV metric files found between the two folders.")
        print(f"baseline_dir: {baseline_dir}")
        print(f"slow_dir: {slow_dir}")
        return

    if missing_b:
        print("[WARN] These metrics exist in slow_dir but not in baseline_dir:", missing_b)
    if missing_s:
        print("[WARN] These metrics exist in baseline_dir but not in slow_dir:", missing_s)

    saved = []
    for metric, b_csv, s_csv in pairs:
        try:
            out_path = plot_metric_pair(
                metric=metric,
                baseline_csv=b_csv,
                slow_csv=s_csv,
                out_dir=out_dir,
                smooth=args.smooth,
                smooth_all=args.smooth_all,
                debug=args.debug,
            )
            saved.append(out_path)
            print(f"[OK] {metric} -> {out_path}")
        except Exception as e:
            print(f"[FAIL] {metric}: {e}")

    print("\nDone. Saved plots:")
    for p in saved:
        print(" -", p)


if __name__ == "__main__":
    main()

# 04_grand_average_theta_plots.py

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import mne

# =========================================================
# PATHS
# =========================================================

DATA_DIR = Path(r"C:\Users\serba\OneDrive\Desktop\THESIS DATA")

TFR_DIR = DATA_DIR / "TFR"
SUMMARY_DIR = DATA_DIR / "THETA_SUMMARIES"
FIGURE_DIR = DATA_DIR / "THETA_FIGURES"

FIGURE_DIR.mkdir(exist_ok=True)

TIMECOURSE_FILE = SUMMARY_DIR / "theta_timecourses_PO7_PO8.csv"
WINDOW_FILE = SUMMARY_DIR / "theta_summary_time_windows_PO7_PO8.csv"

# =========================================================
# SETTINGS
# =========================================================

TIME_WINDOW_COLUMNS = [
    "theta_mean_100_150ms",
    "theta_mean_150_200ms",
    "theta_mean_200_250ms",
    "theta_mean_250_300ms"
]

TIME_WINDOW_LABELS = {
    "theta_mean_100_150ms": "100-150",
    "theta_mean_150_200ms": "150-200",
    "theta_mean_200_250ms": "200-250",
    "theta_mean_250_300ms": "250-300"
}

LOCKS = ["cue", "target"]

# =========================================================
# HELPER FUNCTIONS
# =========================================================

def classify_block(condition):
    condition = str(condition).lower()

    if "pure_shape" in condition:
        return "Pure shape"
    elif "pure_colour" in condition or "pure_color" in condition:
        return "Pure colour"
    elif "mixed" in condition:
        return "Mixed"
    else:
        return "Unknown"


def sem(values):
    values = np.asarray(values, dtype=float)
    values = values[~np.isnan(values)]

    if len(values) <= 1:
        return np.nan

    return values.std(ddof=1) / np.sqrt(len(values))


# =========================================================
# LOAD CSV DATA
# =========================================================

timecourse_df = pd.read_csv(TIMECOURSE_FILE)
window_df = pd.read_csv(WINDOW_FILE)

timecourse_df["block_type"] = timecourse_df["condition"].apply(classify_block)
window_df["block_type"] = window_df["condition"].apply(classify_block)

timecourse_df = timecourse_df[timecourse_df["block_type"] != "Unknown"]
window_df = window_df[window_df["block_type"] != "Unknown"]

# =========================================================
# FIGURE 1: GRAND-AVERAGE THETA TIME COURSES
# =========================================================

for lock in LOCKS:

    df_lock = timecourse_df[timecourse_df["lock"] == lock].copy()

    if df_lock.empty:
        print(f"No time-course data found for lock: {lock}")
        continue

    grouped = (
        df_lock
        .groupby(["block_type", "time"], as_index=False)
        .agg(
            mean_theta=("theta_percent_change", "mean"),
            se_theta=("theta_percent_change", sem)
        )
    )

    plt.figure(figsize=(10, 6))

    for block_type in ["Pure shape", "Pure colour", "Mixed"]:
        df_block = grouped[grouped["block_type"] == block_type]

        if df_block.empty:
            continue

        x = df_block["time"].to_numpy()
        y = df_block["mean_theta"].to_numpy()
        se = df_block["se_theta"].to_numpy()

        plt.plot(x, y, label=block_type)
        plt.fill_between(x, y - se, y + se, alpha=0.2)

    plt.axvline(0, linestyle="--", linewidth=1)
    plt.axhline(0, linestyle="--", linewidth=1)
    plt.axvspan(0.100, 0.300, alpha=0.15)

    plt.title(f"Grand-average posterior theta time course ({lock}-locked)")
    plt.xlabel("Time from onset (s)")
    plt.ylabel("Theta percent change from baseline")
    plt.legend()
    plt.tight_layout()

    out_file = FIGURE_DIR / f"grand_average_theta_timecourse_{lock}_PO7_PO8.png"
    plt.savefig(out_file, dpi=300)
    plt.close()

    print(f"Saved: {out_file}")

# =========================================================
# FIGURE 2: THETA TIME-WINDOW PLOTS
# =========================================================

window_long = window_df.melt(
    id_vars=["participant", "lock", "condition", "block_type", "n_epochs"],
    value_vars=TIME_WINDOW_COLUMNS,
    var_name="time_window",
    value_name="theta_percent_change"
)

window_long["time_window_label"] = window_long["time_window"].map(TIME_WINDOW_LABELS)

for lock in LOCKS:

    df_lock = window_long[window_long["lock"] == lock].copy()

    if df_lock.empty:
        print(f"No time-window data found for lock: {lock}")
        continue

    grouped = (
        df_lock
        .groupby(["block_type", "time_window_label"], as_index=False)
        .agg(
            mean_theta=("theta_percent_change", "mean"),
            se_theta=("theta_percent_change", sem)
        )
    )

    x_order = ["100-150", "150-200", "200-250", "250-300"]

    plt.figure(figsize=(8, 6))

    for block_type in ["Pure shape", "Pure colour", "Mixed"]:
        df_block = grouped[grouped["block_type"] == block_type].copy()

        if df_block.empty:
            continue

        df_block["time_window_label"] = pd.Categorical(
            df_block["time_window_label"],
            categories=x_order,
            ordered=True
        )

        df_block = df_block.sort_values("time_window_label")

        x = np.arange(len(df_block))
        y = df_block["mean_theta"].to_numpy()
        se = df_block["se_theta"].to_numpy()

        plt.errorbar(
            x,
            y,
            yerr=se,
            marker="o",
            capsize=4,
            label=block_type
        )

    plt.xticks(np.arange(len(x_order)), x_order)
    plt.axhline(0, linestyle="--", linewidth=1)

    plt.title(f"Posterior theta across 50-ms windows ({lock}-locked)")
    plt.xlabel("Time window after onset (ms)")
    plt.ylabel("Theta percent change from baseline")
    plt.legend()
    plt.tight_layout()

    out_file = FIGURE_DIR / f"theta_50ms_time_windows_{lock}_PO7_PO8.png"
    plt.savefig(out_file, dpi=300)
    plt.close()

    print(f"Saved: {out_file}")

# =========================================================
# FIGURE 3: GRAND-AVERAGE THETA TFR HEATMAPS
# =========================================================

for lock in LOCKS:

    tfr_files = sorted(TFR_DIR.glob(f"PP*_{lock}_theta-tfr.h5"))

    if len(tfr_files) == 0:
        print(f"No TFR files found for lock: {lock}")
        continue

    all_data = []
    times = None
    freqs = None

    for tfr_file in tfr_files:

        print(f"Reading TFR: {tfr_file.name}")

        tfr = mne.time_frequency.read_tfrs(tfr_file)[0]

        data = tfr.data

        # Expected shape for EpochsTFR:
        # epochs x channels x freqs x times
        if data.ndim == 4:
            participant_average = data.mean(axis=(0, 1))
        # Fallback if already averaged:
        # channels x freqs x times
        elif data.ndim == 3:
            participant_average = data.mean(axis=0)
        else:
            raise RuntimeError(f"Unexpected TFR data shape: {data.shape}")

        all_data.append(participant_average)

        times = tfr.times
        freqs = tfr.freqs

    grand_average = np.mean(np.stack(all_data, axis=0), axis=0)

    plt.figure(figsize=(10, 6))

    plt.imshow(
        grand_average,
        aspect="auto",
        origin="lower",
        extent=[times[0], times[-1], freqs[0], freqs[-1]]
    )

    plt.colorbar(label="Theta percent change from baseline")
    plt.axvline(0, linestyle="--", linewidth=1)
    plt.axvspan(0.100, 0.300, alpha=0.15)

    plt.title(f"Grand-average posterior theta TFR ({lock}-locked)")
    plt.xlabel("Time from onset (s)")
    plt.ylabel("Frequency (Hz)")
    plt.tight_layout()

    out_file = FIGURE_DIR / f"grand_average_theta_TFR_{lock}_PO7_PO8.png"
    plt.savefig(out_file, dpi=300)
    plt.close()

    print(f"Saved: {out_file}")

print("\nDone. All figures saved to:")
print(FIGURE_DIR)
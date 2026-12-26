# 08_FCz_theta_TFR_and_plots.py

import sys
import subprocess
from pathlib import Path

# =========================================================
# AUTO-INSTALL REQUIRED PACKAGE
# =========================================================

try:
    import h5io
except ImportError:
    print("h5io not found. Installing h5io...")
    subprocess.check_call([sys.executable, "-m", "pip", "install", "h5io"])
    import h5io

import mne
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# =========================================================
# PATHS
# =========================================================

DATA_DIR = Path(r"C:\Users\serba\OneDrive\Desktop\THESIS DATA")

EPOCHS_DIR = DATA_DIR / "EPOCHS"

TFR_DIR = DATA_DIR / "TFR_FCZ"
SUMMARY_DIR = DATA_DIR / "THETA_SUMMARIES_FCZ"
FIGURE_DIR = DATA_DIR / "THETA_FIGURES_FCZ"

TFR_DIR.mkdir(exist_ok=True)
SUMMARY_DIR.mkdir(exist_ok=True)
FIGURE_DIR.mkdir(exist_ok=True)

# =========================================================
# SETTINGS
# =========================================================

ROI_CHANNELS = ["FCz"]

FREQS = np.arange(4, 9)   # 4, 5, 6, 7, 8 Hz
N_CYCLES = FREQS / 2

BASELINE = (-0.6, -0.2)
BASELINE_MODE = "percent"

TIME_WINDOWS = {
    "100_150ms": (0.100, 0.150),
    "150_200ms": (0.150, 0.200),
    "200_250ms": (0.200, 0.250),
    "250_300ms": (0.250, 0.300),
    "100_300ms": (0.100, 0.300)
}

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
# FILES
# =========================================================

epoch_files = sorted([
    f for f in EPOCHS_DIR.glob("PP*-epo.fif")
    if (
        f.name.endswith("_cue-epo.fif")
        or f.name.endswith("_target-epo.fif")
    )
])

print(f"Found {len(epoch_files)} epoch files:")
for f in epoch_files:
    print(f.name)

# =========================================================
# HELPER FUNCTIONS
# =========================================================

def extract_participant_and_lock(epoch_path):
    name = epoch_path.name
    participant = name.split("_")[0]

    if name.endswith("_cue-epo.fif"):
        lock = "cue"
    elif name.endswith("_target-epo.fif"):
        lock = "target"
    else:
        lock = "unknown"

    return participant, lock


def compute_theta_tfr(epochs):
    epochs_roi = epochs.copy().pick(ROI_CHANNELS)

    power = mne.time_frequency.tfr_morlet(
        epochs_roi,
        freqs=FREQS,
        n_cycles=N_CYCLES,
        use_fft=True,
        return_itc=False,
        average=False,
        decim=2,
        n_jobs=-1
    )

    power.apply_baseline(
        baseline=BASELINE,
        mode=BASELINE_MODE
    )

    return power


def condition_timecourse(power, condition):
    condition_power = power[condition]
    data = condition_power.data

    # data shape:
    # n_epochs x n_channels x n_freqs x n_times
    theta_tc = data.mean(axis=(0, 1, 2))

    return theta_tc


def condition_window_mean(power, condition, tmin, tmax):
    condition_power = power[condition]
    data = condition_power.data
    times = condition_power.times

    time_mask = (times >= tmin) & (times <= tmax)

    if not time_mask.any():
        raise RuntimeError(
            f"No time points found between {tmin} and {tmax} seconds."
        )

    theta_mean = data[:, :, :, time_mask].mean()

    return theta_mean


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
# PART 1: COMPUTE FCz TFRs AND EXPORT CSVs
# =========================================================

timecourse_rows = []
summary_rows = []

for epoch_file in epoch_files:

    participant, lock = extract_participant_and_lock(epoch_file)

    print("\n" + "=" * 80)
    print(f"Computing FCz theta TFR: {participant} | {lock}")
    print(f"File: {epoch_file.name}")

    try:
        epochs = mne.read_epochs(epoch_file, preload=True)

        missing_channels = [
            ch for ch in ROI_CHANNELS
            if ch not in epochs.ch_names
        ]

        if missing_channels:
            raise RuntimeError(
                f"Missing FCz channel for {participant}: {missing_channels}"
            )

        power = compute_theta_tfr(epochs)

        tfr_out = TFR_DIR / f"{participant}_{lock}_theta_FCz-tfr.h5"
        power.save(tfr_out, overwrite=True)

        for condition in power.event_id.keys():

            theta_tc = condition_timecourse(power, condition)

            for time, value in zip(power.times, theta_tc):
                timecourse_rows.append({
                    "participant": participant,
                    "lock": lock,
                    "condition": condition,
                    "time": time,
                    "theta_percent_change": value,
                    "n_epochs": len(power[condition])
                })

            summary_row = {
                "participant": participant,
                "lock": lock,
                "condition": condition,
                "n_epochs": len(power[condition]),
                "tfr_file": str(tfr_out)
            }

            for window_label, (tmin, tmax) in TIME_WINDOWS.items():
                theta_mean = condition_window_mean(
                    power,
                    condition,
                    tmin,
                    tmax
                )

                summary_row[f"theta_mean_{window_label}"] = theta_mean

            summary_rows.append(summary_row)

        print(f"Saved TFR: {tfr_out.name}")

    except Exception as e:
        print(f"ERROR for {participant} | {lock}: {e}")

        error_row = {
            "participant": participant,
            "lock": lock,
            "condition": "ERROR",
            "n_epochs": None,
            "tfr_file": None,
            "error_message": str(e)
        }

        for window_label in TIME_WINDOWS.keys():
            error_row[f"theta_mean_{window_label}"] = None

        summary_rows.append(error_row)

timecourse_df = pd.DataFrame(timecourse_rows)
summary_df = pd.DataFrame(summary_rows)

timecourse_out = SUMMARY_DIR / "theta_timecourses_FCz.csv"
summary_out = SUMMARY_DIR / "theta_summary_time_windows_FCz.csv"

timecourse_df.to_csv(timecourse_out, index=False)
summary_df.to_csv(summary_out, index=False)

print("\n" + "=" * 80)
print("FCz theta TFR extraction complete.")
print(f"Saved FCz time courses to: {timecourse_out}")
print(f"Saved FCz time-window summary to: {summary_out}")

# =========================================================
# PART 2: LOAD CSVs FOR PLOTTING
# =========================================================

timecourse_df["block_type"] = timecourse_df["condition"].apply(classify_block)
summary_df["block_type"] = summary_df["condition"].apply(classify_block)

timecourse_df = timecourse_df[timecourse_df["block_type"] != "Unknown"]
summary_df = summary_df[summary_df["block_type"] != "Unknown"]

# =========================================================
# FIGURE 1: FCz GRAND-AVERAGE THETA TIME COURSES
# =========================================================

for lock in LOCKS:

    df_lock = timecourse_df[timecourse_df["lock"] == lock].copy()

    if df_lock.empty:
        print(f"No FCz time-course data found for lock: {lock}")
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

    plt.title(f"Grand-average FCz theta time course ({lock}-locked)")
    plt.xlabel("Time from onset (s)")
    plt.ylabel("Theta percent change from baseline")
    plt.legend()
    plt.tight_layout()

    out_file = FIGURE_DIR / f"grand_average_theta_timecourse_{lock}_FCz.png"
    plt.savefig(out_file, dpi=300)
    plt.close()

    print(f"Saved: {out_file}")

# =========================================================
# FIGURE 2: FCz THETA TIME-WINDOW PLOTS
# =========================================================

window_long = summary_df.melt(
    id_vars=["participant", "lock", "condition", "block_type", "n_epochs"],
    value_vars=TIME_WINDOW_COLUMNS,
    var_name="time_window",
    value_name="theta_percent_change"
)

window_long["time_window_label"] = window_long["time_window"].map(TIME_WINDOW_LABELS)

for lock in LOCKS:

    df_lock = window_long[window_long["lock"] == lock].copy()

    if df_lock.empty:
        print(f"No FCz time-window data found for lock: {lock}")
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

    plt.title(f"FCz theta across 50-ms windows ({lock}-locked)")
    plt.xlabel("Time window after onset (ms)")
    plt.ylabel("Theta percent change from baseline")
    plt.legend()
    plt.tight_layout()

    out_file = FIGURE_DIR / f"theta_50ms_time_windows_{lock}_FCz.png"
    plt.savefig(out_file, dpi=300)
    plt.close()

    print(f"Saved: {out_file}")

# =========================================================
# FIGURE 3: FCz GRAND-AVERAGE THETA TFR HEATMAPS
# =========================================================

for lock in LOCKS:

    tfr_files = sorted(TFR_DIR.glob(f"PP*_{lock}_theta_FCz-tfr.h5"))

    if len(tfr_files) == 0:
        print(f"No FCz TFR files found for lock: {lock}")
        continue

    all_data = []
    times = None
    freqs = None

    for tfr_file in tfr_files:

        print(f"Reading FCz TFR: {tfr_file.name}")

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

    plt.title(f"Grand-average FCz theta TFR ({lock}-locked)")
    plt.xlabel("Time from onset (s)")
    plt.ylabel("Frequency (Hz)")
    plt.tight_layout()

    out_file = FIGURE_DIR / f"grand_average_theta_TFR_{lock}_FCz.png"
    plt.savefig(out_file, dpi=300)
    plt.close()

    print(f"Saved: {out_file}")

print("\n" + "=" * 80)
print("Done. FCz outputs saved to:")
print(SUMMARY_DIR)
print(FIGURE_DIR)
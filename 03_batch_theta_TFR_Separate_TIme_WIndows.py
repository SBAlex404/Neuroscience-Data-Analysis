# 03_batch_theta_TFR_time_windows.py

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

# =========================================================
# PATHS
# =========================================================

DATA_DIR = Path(r"C:\Users\serba\OneDrive\Desktop\THESIS DATA")

EPOCHS_DIR = DATA_DIR / "EPOCHS"
TFR_DIR = DATA_DIR / "TFR"
SUMMARY_DIR = DATA_DIR / "THETA_SUMMARIES"

TFR_DIR.mkdir(exist_ok=True)
SUMMARY_DIR.mkdir(exist_ok=True)

# =========================================================
# SETTINGS
# =========================================================

ROI_CHANNELS = ["PO7", "PO8"]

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
# FUNCTIONS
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
    """
    Returns theta time course averaged across:
    epochs, PO7/PO8, and theta frequencies.
    """

    condition_power = power[condition]
    data = condition_power.data

    # data shape:
    # n_epochs x n_channels x n_freqs x n_times
    theta_tc = data.mean(axis=(0, 1, 2))

    return theta_tc


def condition_window_mean(power, condition, tmin, tmax):
    """
    Returns mean theta percent change in a given time window,
    averaged across epochs, PO7/PO8, and theta frequencies.
    """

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


# =========================================================
# MAIN LOOP
# =========================================================

timecourse_rows = []
summary_rows = []

for epoch_file in epoch_files:

    participant, lock = extract_participant_and_lock(epoch_file)

    print("\n" + "=" * 80)
    print(f"Computing theta TFR: {participant} | {lock}")
    print(f"File: {epoch_file.name}")

    try:
        epochs = mne.read_epochs(epoch_file, preload=True)

        missing_channels = [
            ch for ch in ROI_CHANNELS
            if ch not in epochs.ch_names
        ]

        if missing_channels:
            raise RuntimeError(
                f"Missing ROI channels for {participant}: {missing_channels}"
            )

        power = compute_theta_tfr(epochs)

        # -------------------------------------------------
        # Save full TFR object
        # -------------------------------------------------

        tfr_out = TFR_DIR / f"{participant}_{lock}_theta-tfr.h5"
        power.save(tfr_out, overwrite=True)

        # -------------------------------------------------
        # Export condition-level time courses and summaries
        # -------------------------------------------------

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

# =========================================================
# SAVE CSV OUTPUTS
# =========================================================

timecourse_df = pd.DataFrame(timecourse_rows)
summary_df = pd.DataFrame(summary_rows)

timecourse_out = SUMMARY_DIR / "theta_timecourses_PO7_PO8.csv"
summary_out = SUMMARY_DIR / "theta_summary_time_windows_PO7_PO8.csv"

timecourse_df.to_csv(timecourse_out, index=False)
summary_df.to_csv(summary_out, index=False)

print("\n" + "=" * 80)
print("Batch theta TFR complete.")
print(f"Saved time courses to: {timecourse_out}")
print(f"Saved theta time-window summary to: {summary_out}")
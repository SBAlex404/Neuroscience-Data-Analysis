# 06_theta_TFR_switch_mixing.py

import sys
import subprocess
from pathlib import Path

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

EPOCHS_DIR = DATA_DIR / "EPOCHS_SWITCH_MIXING"
TFR_DIR = DATA_DIR / "TFR_SWITCH_MIXING"
SUMMARY_DIR = DATA_DIR / "THETA_SUMMARIES_SWITCH_MIXING"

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

epoch_files = sorted(EPOCHS_DIR.glob("PP*_target_switch_mixing-epo.fif"))

print(f"Found {len(epoch_files)} switch/mixing target epoch files:")
for f in epoch_files:
    print(f.name)

# =========================================================
# FUNCTIONS
# =========================================================

def extract_participant(epoch_path):
    return epoch_path.name.split("_")[0]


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


# =========================================================
# MAIN LOOP
# =========================================================

timecourse_rows = []
summary_rows = []

for epoch_file in epoch_files:

    participant = extract_participant(epoch_file)

    print("\n" + "=" * 80)
    print(f"Computing switch/mixing theta TFR: {participant}")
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

        tfr_out = TFR_DIR / f"{participant}_target_switch_mixing_theta-tfr.h5"
        power.save(tfr_out, overwrite=True)

        # -------------------------------------------------
        # Export condition-level time courses and summaries
        # -------------------------------------------------

        for condition in power.event_id.keys():

            theta_tc = condition_timecourse(power, condition)

            for time, value in zip(power.times, theta_tc):
                timecourse_rows.append({
                    "participant": participant,
                    "lock": "target",
                    "condition": condition,
                    "time": time,
                    "theta_percent_change": value,
                    "n_epochs": len(power[condition])
                })

            summary_row = {
                "participant": participant,
                "lock": "target",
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
        print(f"ERROR for {participant}: {e}")

        error_row = {
            "participant": participant,
            "lock": "target",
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

timecourse_out = SUMMARY_DIR / "theta_timecourses_switch_mixing_PO7_PO8.csv"
summary_out = SUMMARY_DIR / "theta_summary_switch_mixing_time_windows_PO7_PO8.csv"

timecourse_df.to_csv(timecourse_out, index=False)
summary_df.to_csv(summary_out, index=False)

print("\n" + "=" * 80)
print("Switch/mixing theta TFR complete.")
print(f"Saved time courses to: {timecourse_out}")
print(f"Saved theta time-window summary to: {summary_out}")
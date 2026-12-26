# 03_batch_theta_TFR_baseline_comparison_keep_electrodes.py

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

EPOCHS_DIR = DATA_DIR / "EPOCHS"
TFR_DIR = DATA_DIR / "TFR_BASELINE_COMPARISON"
SUMMARY_DIR = DATA_DIR / "THETA_SUMMARIES_BASELINE_COMPARISON"

TFR_DIR.mkdir(exist_ok=True)
SUMMARY_DIR.mkdir(exist_ok=True)

# =========================================================
# SETTINGS
# =========================================================

ROI_CHANNELS = ["PO7", "PO8"]
FREQS = np.arange(4, 9)   # 4, 5, 6, 7, 8 Hz
N_CYCLES = FREQS / 2

BASELINE = (-0.6, -0.2)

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
    if f.name.endswith("_cue-epo.fif") or f.name.endswith("_target-epo.fif")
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


def compute_raw_theta_power(epochs):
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

    return power


def get_time_mask(times, tmin, tmax):
    mask = (times >= tmin) & (times <= tmax)

    if not mask.any():
        raise RuntimeError(f"No time points found between {tmin} and {tmax} seconds.")

    return mask


def normalize_data(data, times):
    """
    Input data shape:
    n_epochs x n_channels x n_freqs x n_times

    Returns:
    raw power,
    percent change using -600 to -200 ms baseline,
    percent change using whole-epoch reference,
    log-ratio using whole-epoch reference.
    """

    baseline_mask = get_time_mask(times, BASELINE[0], BASELINE[1])

    baseline_ref = data[:, :, :, baseline_mask].mean(axis=3, keepdims=True)
    epoch_ref = data.mean(axis=3, keepdims=True)

    eps = np.finfo(float).eps

    percent_baseline = ((data - baseline_ref) / (baseline_ref + eps)) * 100
    percent_epochref = ((data - epoch_ref) / (epoch_ref + eps)) * 100
    log_epochref = 10 * np.log10((data + eps) / (epoch_ref + eps))

    return {
        "raw_power": data,
        "percent_baseline_-600_-200": percent_baseline,
        "percent_whole_epoch": percent_epochref,
        "log_ratio_whole_epoch": log_epochref
    }


def classify_transition(condition):
    """
    Keeps existing condition labels.
    Transition labels will be refined later in R if needed.
    This function only gives broad labels based on condition names.
    """

    condition_lower = condition.lower()

    if "switch" in condition_lower:
        return "mixed_switch"
    elif "repeat" in condition_lower:
        return "mixed_repeat"
    elif "pure" in condition_lower:
        return "pure"
    else:
        return "unclassified"


# =========================================================
# MAIN LOOP
# =========================================================

summary_rows = []
timecourse_rows = []
outlier_rows = []

for epoch_file in epoch_files:

    participant, lock = extract_participant_and_lock(epoch_file)

    print("\n" + "=" * 80)
    print(f"Computing raw theta TFR: {participant} | {lock}")
    print(f"File: {epoch_file.name}")

    try:
        epochs = mne.read_epochs(epoch_file, preload=True)

        missing_channels = [ch for ch in ROI_CHANNELS if ch not in epochs.ch_names]
        if missing_channels:
            raise RuntimeError(f"Missing ROI channels for {participant}: {missing_channels}")

        power = compute_raw_theta_power(epochs)

        tfr_out = TFR_DIR / f"{participant}_{lock}_raw_theta-tfr.h5"
        power.save(tfr_out, overwrite=True)

        times = power.times

        for condition in power.event_id.keys():

            condition_power = power[condition]
            data = condition_power.data
            normalized = normalize_data(data, times)

            n_epochs = len(condition_power)
            transition_type = classify_transition(condition)

            for norm_name, norm_data in normalized.items():

                # -------------------------------------------------
                # Time courses, keeping electrode separate
                # -------------------------------------------------

                for ch_idx, electrode in enumerate(condition_power.ch_names):

                    # Average over epochs and theta frequencies, keep time
                    theta_tc = norm_data[:, ch_idx, :, :].mean(axis=(0, 1))

                    for time, value in zip(times, theta_tc):
                        timecourse_rows.append({
                            "participant": participant,
                            "lock": lock,
                            "condition": condition,
                            "transition_type": transition_type,
                            "electrode": electrode,
                            "normalization": norm_name,
                            "time": time,
                            "theta_value": value,
                            "n_epochs": n_epochs
                        })

                    # -------------------------------------------------
                    # Time-window summaries, keeping electrode separate
                    # -------------------------------------------------

                    for window_label, (tmin, tmax) in TIME_WINDOWS.items():

                        time_mask = get_time_mask(times, tmin, tmax)

                        theta_mean = norm_data[:, ch_idx, :, :][:, :, time_mask].mean()

                        summary_rows.append({
                            "participant": participant,
                            "lock": lock,
                            "condition": condition,
                            "transition_type": transition_type,
                            "electrode": electrode,
                            "normalization": norm_name,
                            "time_window": window_label,
                            "tmin": tmin,
                            "tmax": tmax,
                            "theta_mean": theta_mean,
                            "n_epochs": n_epochs,
                            "tfr_file": str(tfr_out)
                        })

                        outlier_rows.append({
                            "participant": participant,
                            "lock": lock,
                            "condition": condition,
                            "transition_type": transition_type,
                            "electrode": electrode,
                            "normalization": norm_name,
                            "time_window": window_label,
                            "theta_mean": theta_mean,
                            "abs_theta_mean": abs(theta_mean),
                            "n_epochs": n_epochs
                        })

        print(f"Saved raw TFR: {tfr_out.name}")

    except Exception as e:
        print(f"ERROR for {participant} | {lock}: {e}")

        summary_rows.append({
            "participant": participant,
            "lock": lock,
            "condition": "ERROR",
            "transition_type": "ERROR",
            "electrode": None,
            "normalization": None,
            "time_window": None,
            "tmin": None,
            "tmax": None,
            "theta_mean": None,
            "n_epochs": None,
            "tfr_file": None,
            "error_message": str(e)
        })

# =========================================================
# SAVE OUTPUTS
# =========================================================

summary_df = pd.DataFrame(summary_rows)
timecourse_df = pd.DataFrame(timecourse_rows)
outlier_df = pd.DataFrame(outlier_rows)

summary_out = SUMMARY_DIR / "theta_summary_baseline_comparison_keep_electrodes.csv"
timecourse_out = SUMMARY_DIR / "theta_timecourses_baseline_comparison_keep_electrodes.csv"
outlier_out = SUMMARY_DIR / "theta_outlier_check_baseline_comparison.csv"

summary_df.to_csv(summary_out, index=False)
timecourse_df.to_csv(timecourse_out, index=False)

# Sort largest values to inspect extreme cases
outlier_df = outlier_df.sort_values("abs_theta_mean", ascending=False)
outlier_df.to_csv(outlier_out, index=False)

print("\n" + "=" * 80)
print("Theta baseline-comparison extraction complete.")
print(f"Saved summary to: {summary_out}")
print(f"Saved time courses to: {timecourse_out}")
print(f"Saved outlier check to: {outlier_out}")
# 05_target_FCz_theta_switch_mixing_whole_epoch_FIXED.py

from pathlib import Path
import numpy as np
import pandas as pd
import mne

# =========================================================
# PATHS
# =========================================================

DATA_DIR = Path(r"C:\Users\serba\OneDrive\Desktop\THESIS DATA")

EPOCHS_DIR = DATA_DIR / "EPOCHS"
SUMMARY_DIR = DATA_DIR / "THETA_SUMMARIES_BASELINE_COMPARISON"
TFR_DIR = DATA_DIR / "TFR_FCZ_WHOLE_EPOCH"

SUMMARY_DIR.mkdir(exist_ok=True)
TFR_DIR.mkdir(exist_ok=True)

# =========================================================
# SETTINGS
# =========================================================

CHANNEL = "FCz"

FREQS = np.arange(4, 9)   # 4, 5, 6, 7, 8 Hz
N_CYCLES = FREQS / 2

TIME_WINDOWS = {
    "100_300ms": (0.100, 0.300),
    "300_400ms": (0.300, 0.400),
    "400_500ms": (0.400, 0.500),
    "500_600ms": (0.500, 0.600),
    "300_600ms": (0.300, 0.600)
}

EXCLUDE_PARTICIPANTS = ["PP05"]

# =========================================================
# MARKER FUNCTIONS
# =========================================================

def cue_marker_to_task(marker):
    if marker in [111, 121, 131]:
        return "shape"
    elif marker in [112, 122, 132]:
        return "colour"
    return None


def cue_marker_to_context(marker):
    if marker in [111, 112]:
        return "pure_shape"
    elif marker in [121, 122]:
        return "pure_colour"
    elif marker in [131, 132]:
        return "mixed"
    return None


def target_marker_to_context(marker):
    if marker in [211, 212, 213, 214]:
        return "pure_shape"
    elif marker in [221, 222, 223, 224]:
        return "pure_colour"
    elif marker in [231, 232, 233, 234]:
        return "mixed"
    return None


def get_task_order(participant):
    number = int(participant.replace("PP", ""))
    return "pure_first" if number % 2 == 1 else "mixed_first"


def get_time_mask(times, tmin, tmax):
    mask = (times >= tmin) & (times <= tmax)

    if not mask.any():
        raise RuntimeError(
            f"No time points found between {tmin} and {tmax} seconds."
        )

    return mask


# =========================================================
# FILES
# =========================================================

target_files = sorted(EPOCHS_DIR.glob("PP*_target-epo.fif"))

print(f"Found {len(target_files)} target epoch files.")

# =========================================================
# MAIN LOOP
# =========================================================

summary_rows = []
trial_count_rows = []
diagnostic_rows = []

for target_file in target_files:

    participant = target_file.name.split("_")[0]

    if participant in EXCLUDE_PARTICIPANTS:
        print(f"Skipping excluded participant: {participant}")
        continue

    cue_file = EPOCHS_DIR / f"{participant}_cue-epo.fif"

    print("\n" + "=" * 80)
    print(f"Processing {participant}")

    if not cue_file.exists():
        print(f"Missing cue file for {participant}: {cue_file.name}")
        continue

    try:
        target_epochs = mne.read_epochs(target_file, preload=True)
        cue_epochs = mne.read_epochs(cue_file, preload=True)

        if CHANNEL not in target_epochs.ch_names:
            raise RuntimeError(f"{CHANNEL} missing for {participant}")

        target_epochs = target_epochs.copy().pick([CHANNEL])

        target_markers = target_epochs.events[:, 2].astype(int)
        cue_markers = cue_epochs.events[:, 2].astype(int)

        n_trials = min(len(target_markers), len(cue_markers))

        if len(target_markers) != len(cue_markers):
            print(
                f"WARNING: cue and target epoch counts differ for {participant}: "
                f"{len(cue_markers)} cue, {len(target_markers)} target. "
                f"Using first {n_trials} trials."
            )

        target_epochs = target_epochs[:n_trials]
        target_markers = target_markers[:n_trials]
        cue_markers = cue_markers[:n_trials]

        current_tasks = [cue_marker_to_task(m) for m in cue_markers]
        cue_contexts = [cue_marker_to_context(m) for m in cue_markers]
        target_contexts = [target_marker_to_context(m) for m in target_markers]

        trial_contexts = []

        for i in range(n_trials):

            target_context = target_contexts[i]
            current_task = current_tasks[i]

            if target_context in ["pure_shape", "pure_colour"]:
                trial_contexts.append("pure")

            elif target_context == "mixed":

                if i == 0:
                    trial_contexts.append("mixed_first_trial")

                else:
                    previous_task = current_tasks[i - 1]
                    previous_target_context = target_contexts[i - 1]

                    if previous_target_context != "mixed":
                        trial_contexts.append("mixed_first_trial")
                    elif current_task == previous_task:
                        trial_contexts.append("mixed_repeat")
                    else:
                        trial_contexts.append("mixed_switch")

            else:
                trial_contexts.append("unclassified")

        meta = pd.DataFrame({
            "participant": participant,
            "task_order": get_task_order(participant),
            "trial_index": np.arange(n_trials),
            "cue_marker": cue_markers,
            "target_marker": target_markers,
            "current_task": current_tasks,
            "cue_context": cue_contexts,
            "target_context": target_contexts,
            "trial_context": trial_contexts
        })

        diagnostic_rows.append({
            "participant": participant,
            "n_trials_used": n_trials,
            "n_pure": (meta["trial_context"] == "pure").sum(),
            "n_mixed_repeat": (meta["trial_context"] == "mixed_repeat").sum(),
            "n_mixed_switch": (meta["trial_context"] == "mixed_switch").sum(),
            "n_mixed_first_trial": (meta["trial_context"] == "mixed_first_trial").sum(),
            "n_unclassified": (meta["trial_context"] == "unclassified").sum(),
            "target_markers": sorted(set(target_markers)),
            "cue_markers": sorted(set(cue_markers))
        })

        # -------------------------------------------------
        # TFR
        # -------------------------------------------------

        power = mne.time_frequency.tfr_morlet(
            target_epochs,
            freqs=FREQS,
            n_cycles=N_CYCLES,
            use_fft=True,
            return_itc=False,
            average=False,
            decim=2,
            n_jobs=-1
        )

        tfr_out = TFR_DIR / f"{participant}_target_FCz_raw_theta-tfr.h5"
        power.save(tfr_out, overwrite=True)

        data = power.data
        times = power.times

        # data shape:
        # epochs x channels x freqs x times
        eps = np.finfo(float).eps
        epoch_ref = data.mean(axis=3, keepdims=True)
        data_percent_whole_epoch = ((data - epoch_ref) / (epoch_ref + eps)) * 100

        valid_contexts = ["pure", "mixed_repeat", "mixed_switch"]

        for trial_context in valid_contexts:

            context_indices = meta.index[
                meta["trial_context"] == trial_context
            ].to_numpy()

            trial_count_rows.append({
                "participant": participant,
                "trial_context": trial_context,
                "n_trials": len(context_indices)
            })

            if len(context_indices) == 0:
                continue

            for current_task in ["shape", "colour"]:

                task_indices = meta.index[
                    (meta["trial_context"] == trial_context) &
                    (meta["current_task"] == current_task)
                ].to_numpy()

                if len(task_indices) == 0:
                    continue

                for window_label, (tmin, tmax) in TIME_WINDOWS.items():

                    time_mask = get_time_mask(times, tmin, tmax)

                    subset = data_percent_whole_epoch[
                        task_indices,
                        0,
                        :,
                        :
                    ]

                    # subset shape:
                    # selected epochs x frequencies x times
                    theta_mean = subset[:, :, time_mask].mean()

                    summary_rows.append({
                        "participant": participant,
                        "task_order": get_task_order(participant),
                        "lock": "target",
                        "trial_context": trial_context,
                        "current_task": current_task,
                        "electrode": CHANNEL,
                        "time_window": window_label,
                        "tmin": tmin,
                        "tmax": tmax,
                        "theta_mean": theta_mean,
                        "n_epochs": len(task_indices),
                        "normalization": "percent_whole_epoch",
                        "tfr_file": str(tfr_out)
                    })

        print(f"Done {participant}")

    except Exception as e:
        print(f"ERROR for {participant}: {e}")


# =========================================================
# SAVE OUTPUTS
# =========================================================

summary_df = pd.DataFrame(summary_rows)
trial_count_df = pd.DataFrame(trial_count_rows)
diagnostic_df = pd.DataFrame(diagnostic_rows)

summary_out = SUMMARY_DIR / "theta_target_FCz_switch_mixing_whole_epoch.csv"
trial_count_out = SUMMARY_DIR / "theta_target_FCz_trial_counts.csv"
diagnostic_out = SUMMARY_DIR / "theta_target_FCz_diagnostics.csv"

summary_df.to_csv(summary_out, index=False)
trial_count_df.to_csv(trial_count_out, index=False)
diagnostic_df.to_csv(diagnostic_out, index=False)

print("\n" + "=" * 80)
print("FCz target-locked switch/mixing extraction complete.")
print(f"Saved summary to: {summary_out}")
print(f"Saved trial counts to: {trial_count_out}")
print(f"Saved diagnostics to: {diagnostic_out}")

print("\nSummary shape:")
print(summary_df.shape)

print("\nPreview:")
print(summary_df.head())

print("\nDiagnostics:")
print(diagnostic_df)
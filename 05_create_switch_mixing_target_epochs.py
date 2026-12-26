# 05_create_switch_mixing_target_epochs.py

from pathlib import Path
import numpy as np
import pandas as pd
import mne

# =========================================================
# PATHS
# =========================================================

DATA_DIR = Path(r"C:\Users\serba\OneDrive\Desktop\THESIS DATA")

EPOCHS_DIR = DATA_DIR / "EPOCHS"
OUT_DIR = DATA_DIR / "EPOCHS_SWITCH_MIXING"

OUT_DIR.mkdir(exist_ok=True)

# =========================================================
# EVENT CODES
# =========================================================

PURE_SHAPE_TARGETS = [211, 212, 213, 214]
PURE_COLOUR_TARGETS = [221, 222, 223, 224]
MIXED_TARGETS = [231, 232, 233, 234]

PURE_SHAPE_CUES = [111, 112]
PURE_COLOUR_CUES = [121, 122]

MIXED_SHAPE_CUE = 131
MIXED_COLOUR_CUE = 132

NEW_EVENT_ID = {
    "pure_shape": 1,
    "pure_colour": 2,
    "mixed_repeat_shape": 3,
    "mixed_repeat_colour": 4,
    "mixed_switch_shape": 5,
    "mixed_switch_colour": 6
}

# =========================================================
# FILES
# =========================================================

target_files = sorted(EPOCHS_DIR.glob("PP*_target-epo.fif"))

print(f"Found {len(target_files)} target epoch files.")

# =========================================================
# FUNCTIONS
# =========================================================

def find_previous_cue_code(target_sample, cue_events):
    """
    Finds the cue immediately preceding a given target.
    """

    previous_cues = cue_events[cue_events[:, 0] < target_sample]

    if len(previous_cues) == 0:
        return None

    return int(previous_cues[-1, 2])


def classify_target_trial(target_code, cue_code, previous_mixed_task):
    """
    Classifies a target trial as pure, mixed repeat, or mixed switch.
    """

    if target_code in PURE_SHAPE_TARGETS:
        return "pure_shape", previous_mixed_task

    if target_code in PURE_COLOUR_TARGETS:
        return "pure_colour", previous_mixed_task

    if target_code in MIXED_TARGETS:

        if cue_code == MIXED_SHAPE_CUE:
            current_task = "shape"
        elif cue_code == MIXED_COLOUR_CUE:
            current_task = "colour"
        else:
            return None, previous_mixed_task

        if previous_mixed_task is None:
            return None, current_task

        if current_task == previous_mixed_task:
            label = f"mixed_repeat_{current_task}"
        else:
            label = f"mixed_switch_{current_task}"

        return label, current_task

    return None, previous_mixed_task


# =========================================================
# MAIN LOOP
# =========================================================

summary_rows = []

for target_file in target_files:

    participant = target_file.name.split("_")[0]
    cue_file = EPOCHS_DIR / f"{participant}_cue-epo.fif"

    print("\n" + "=" * 80)
    print(f"Processing {participant}")

    if not cue_file.exists():
        print(f"Missing cue file for {participant}: {cue_file.name}")
        continue

    target_epochs = mne.read_epochs(target_file, preload=True)
    cue_epochs = mne.read_epochs(cue_file, preload=True)

    target_events = target_epochs.events.copy()
    cue_events = cue_epochs.events.copy()

    new_event_codes = []
    keep_indices = []

    previous_trial_was_mixed = False
    previous_mixed_task = None

    for idx, event in enumerate(target_events):

        target_sample = event[0]
        target_code = int(event[2])

        cue_code = find_previous_cue_code(target_sample, cue_events)

        # Reset mixed sequence when the current trial is not mixed
        if target_code not in MIXED_TARGETS:
            previous_trial_was_mixed = False
            previous_mixed_task = None

        # First mixed trial after a non-mixed trial is excluded
        if target_code in MIXED_TARGETS and not previous_trial_was_mixed:
            if cue_code == MIXED_SHAPE_CUE:
                previous_mixed_task = "shape"
            elif cue_code == MIXED_COLOUR_CUE:
                previous_mixed_task = "colour"
            else:
                previous_mixed_task = None

            previous_trial_was_mixed = True
            continue

        label, updated_previous_mixed_task = classify_target_trial(
            target_code=target_code,
            cue_code=cue_code,
            previous_mixed_task=previous_mixed_task
        )

        if label is not None:
            keep_indices.append(idx)
            new_event_codes.append(NEW_EVENT_ID[label])

            summary_rows.append({
                "participant": participant,
                "original_target_code": target_code,
                "preceding_cue_code": cue_code,
                "new_condition": label
            })

        if target_code in MIXED_TARGETS:
            previous_mixed_task = updated_previous_mixed_task
            previous_trial_was_mixed = True

    if len(keep_indices) == 0:
        print(f"No valid switch/mixing epochs created for {participant}.")
        continue

    new_epochs = target_epochs[keep_indices].copy()
    new_epochs.events[:, 2] = np.array(new_event_codes)
    new_epochs.event_id = NEW_EVENT_ID

    out_file = OUT_DIR / f"{participant}_target_switch_mixing-epo.fif"
    new_epochs.save(out_file, overwrite=True)

    print(f"Saved: {out_file.name}")
    print(new_epochs.event_id)
    print(f"Number of retained epochs: {len(new_epochs)}")

# =========================================================
# SAVE CLASSIFICATION SUMMARY
# =========================================================

summary_df = pd.DataFrame(summary_rows)

summary_out = OUT_DIR / "switch_mixing_trial_classification_summary.csv"
summary_df.to_csv(summary_out, index=False)

print("\n" + "=" * 80)
print("Done.")
print(f"Saved classification summary to: {summary_out}")
print(f"Saved new target epochs to: {OUT_DIR}")
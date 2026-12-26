# 02_batch_epoching.py

from pathlib import Path
import mne
import pandas as pd

# =========================================================
# PATHS
# =========================================================

DATA_DIR = Path(r"C:\Users\serba\OneDrive\Desktop\THESIS DATA")
CLEANED_DIR = DATA_DIR / "CLEANED EEG"
EPOCHS_DIR = DATA_DIR / "EPOCHS"
QC_DIR = DATA_DIR / "EPOCH_QC"

EPOCHS_DIR.mkdir(exist_ok=True)
QC_DIR.mkdir(exist_ok=True)

cleaned_files = sorted(CLEANED_DIR.glob("PP*_clean_raw.fif"))

print(f"Found {len(cleaned_files)} cleaned files:")
for f in cleaned_files:
    print(f.name)

# =========================================================
# EVENT IDS
# =========================================================

cue_event_id = {
    "pure_shape/shape_cue": 111,
    "pure_shape/colour_cue": 112,
    "pure_colour/shape_cue": 121,
    "pure_colour/colour_cue": 122,
    "mixed/shape_cue": 131,
    "mixed/colour_cue": 132,
}

target_event_id = {
    "pure_shape/blue_circle": 211,
    "pure_shape/blue_diamond": 212,
    "pure_shape/yellow_circle": 213,
    "pure_shape/yellow_diamond": 214,

    "pure_colour/blue_circle": 221,
    "pure_colour/blue_diamond": 222,
    "pure_colour/yellow_circle": 223,
    "pure_colour/yellow_diamond": 224,

    "mixed/blue_circle": 231,
    "mixed/blue_diamond": 232,
    "mixed/yellow_circle": 233,
    "mixed/yellow_diamond": 234,
}

all_event_id = {**cue_event_id, **target_event_id}

# =========================================================
# EPOCH SETTINGS
# =========================================================

TMIN = -0.6
TMAX = 1.2
BASELINE = None

# No amplitude rejection yet.
# We first want to create epochs and inspect trial counts.
REJECT = None

# =========================================================
# FUNCTIONS
# =========================================================

def extract_participant_id(fif_path):
    return fif_path.name.split("_")[0]


def get_events_from_raw(raw):

    events, annotation_event_id = mne.events_from_annotations(raw)

    print("Annotation event ID:")
    print(annotation_event_id)

    mapped_event_id = {}

    for label, mne_code in annotation_event_id.items():

        # Example label:
        # 'Stimulus/S111'

        if "Stimulus/S" in label:

            marker = label.split("Stimulus/S")[-1]

            if marker.isdigit():

                mapped_event_id[int(marker)] = mne_code

    return events, mapped_event_id


def build_mne_event_id(desired_event_id, mapped_event_id):
    """
    desired_event_id:
        condition name -> original marker number

    mapped_event_id:
        original marker number -> MNE internal event code

    returns:
        condition name -> MNE internal event code
    """
    out = {}

    for condition_name, marker in desired_event_id.items():
        if marker in mapped_event_id:
            out[condition_name] = mapped_event_id[marker]

    return out


def count_epochs(epochs, participant, lock):
    rows = []

    for condition in epochs.event_id.keys():
        rows.append({
            "participant": participant,
            "lock": lock,
            "condition": condition,
            "n_epochs": len(epochs[condition])
        })

    return rows


# =========================================================
# MAIN LOOP
# =========================================================

qc_rows = []
summary_rows = []

for fif in cleaned_files:
    participant = extract_participant_id(fif)

    print("\n" + "=" * 80)
    print(f"Epoching {participant}: {fif.name}")

    try:
        raw = mne.io.read_raw_fif(fif, preload=True)

        events, mapped_event_id = get_events_from_raw(raw)

        cue_mne_event_id = build_mne_event_id(
            cue_event_id,
            mapped_event_id
        )

        target_mne_event_id = build_mne_event_id(
            target_event_id,
            mapped_event_id
        )

        print(f"Found cue event IDs: {cue_mne_event_id}")
        print(f"Found target event IDs: {target_mne_event_id}")

        # -------------------------------------------------
        # Cue-locked epochs
        # -------------------------------------------------

        cue_epochs = mne.Epochs(
            raw,
            events,
            event_id=cue_mne_event_id,
            tmin=TMIN,
            tmax=TMAX,
            baseline=BASELINE,
            preload=True,
            reject=REJECT,
            reject_by_annotation=True
        )

        cue_out = EPOCHS_DIR / f"{participant}_cue-epo.fif"
        cue_epochs.save(cue_out, overwrite=True)

        print(f"Saved cue epochs: {cue_out.name}")

        # -------------------------------------------------
        # Target-locked epochs
        # -------------------------------------------------

        target_epochs = mne.Epochs(
            raw,
            events,
            event_id=target_mne_event_id,
            tmin=TMIN,
            tmax=TMAX,
            baseline=BASELINE,
            preload=True,
            reject=REJECT,
            reject_by_annotation=True
        )

        target_out = EPOCHS_DIR / f"{participant}_target-epo.fif"
        target_epochs.save(target_out, overwrite=True)

        print(f"Saved target epochs: {target_out.name}")

        # -------------------------------------------------
        # QC counts
        # -------------------------------------------------

        qc_rows.extend(count_epochs(cue_epochs, participant, "cue"))
        qc_rows.extend(count_epochs(target_epochs, participant, "target"))

        summary_rows.append({
            "participant": participant,
            "status": "OK",
            "n_cue_epochs": len(cue_epochs),
            "n_target_epochs": len(target_epochs),
            "cue_epoch_file": str(cue_out),
            "target_epoch_file": str(target_out)
        })

    except Exception as e:
        print(f"ERROR for {participant}: {e}")

        summary_rows.append({
            "participant": participant,
            "status": "ERROR",
            "error_message": str(e)
        })

# =========================================================
# SAVE QC FILES
# =========================================================

qc_df = pd.DataFrame(qc_rows)
summary_df = pd.DataFrame(summary_rows)

qc_out = QC_DIR / "epoch_trial_counts_by_condition.csv"
summary_out = QC_DIR / "epoching_summary.csv"

qc_df.to_csv(qc_out, index=False)
summary_df.to_csv(summary_out, index=False)

print("\n" + "=" * 80)
print("Batch epoching complete.")
print(f"Saved condition counts to: {qc_out}")
print(f"Saved summary to: {summary_out}")
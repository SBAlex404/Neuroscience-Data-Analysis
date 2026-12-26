from pathlib import Path
import re
import pandas as pd
import mne

# =========================================================
# PATHS
# =========================================================

tfr_dir = Path(r"C:\Users\serba\OneDrive\Desktop\THESIS DATA\TFR")
out_dir = Path(r"C:\Users\serba\OneDrive\Desktop\THESIS DATA\TFR")

electrodes = ["PO7", "PO8"]

time_window = (0.100, 0.300)
theta_band = (4, 8)

# =========================================================
# HELPERS
# =========================================================

def extract_participant(filename):
    match = re.search(r"PP\d+", filename)
    return match.group(0) if match else "UNKNOWN"


def parse_condition(condition):
    parts = condition.split("/")
    block = parts[0]
    item = parts[1] if len(parts) > 1 else ""

    cue_type = ""
    target_colour = ""
    target_shape = ""

    if "shape_cue" in item:
        cue_type = "shape"
    elif "colour_cue" in item:
        cue_type = "colour"

    if "blue" in item:
        target_colour = "blue"
    elif "yellow" in item:
        target_colour = "yellow"

    if "circle" in item:
        target_shape = "circle"
    elif "diamond" in item:
        target_shape = "diamond"

    return block, item, cue_type, target_colour, target_shape


def extract_theta_mean(elec_tfr):
    data = elec_tfr.data

    freq_mask = (
        (elec_tfr.freqs >= theta_band[0]) &
        (elec_tfr.freqs <= theta_band[1])
    )

    time_mask = (
        (elec_tfr.times >= time_window[0]) &
        (elec_tfr.times <= time_window[1])
    )

    # AverageTFR: channels × freqs × times
    if data.ndim == 3:
        return data[:, freq_mask, :][:, :, time_mask].mean()

    # EpochsTFR: epochs × channels × freqs × times
    elif data.ndim == 4:
        return data[:, :, freq_mask, :][:, :, :, time_mask].mean()

    else:
        raise ValueError(f"Unexpected data shape: {data.shape}")


# =========================================================
# EXPORT FUNCTION
# =========================================================

def export_theta_by_electrode(lock):
    rows = []

    files = sorted(tfr_dir.glob(f"PP*_{lock}_theta-tfr.h5"))

    print(f"Found {len(files)} {lock}-locked TFR files")

    for file in files:
        participant = extract_participant(file.name)

        print(f"Processing {participant} | {lock}")

        # IMPORTANT: do NOT use [0] here
        tfr = mne.time_frequency.read_tfrs(file)

        for condition in tfr.event_id.keys():

            cond_tfr = tfr[condition]

            for electrode in electrodes:

                if electrode not in cond_tfr.ch_names:
                    print(f"WARNING: {electrode} missing in {file.name}")
                    continue

                elec_tfr = cond_tfr.copy().pick([electrode])

                theta_mean = extract_theta_mean(elec_tfr)

                block, item, cue_type, target_colour, target_shape = parse_condition(condition)

                rows.append({
                    "participant": participant,
                    "lock": lock,
                    "condition": condition,
                    "electrode": electrode,
                    "theta_mean_100_300ms": theta_mean,
                    "block": block,
                    "item": item,
                    "cue_type": cue_type,
                    "target_colour": target_colour,
                    "target_shape": target_shape,
                    "n_epochs": len(cond_tfr),
                    "tfr_file": str(file)
                })

    df = pd.DataFrame(rows)

    out_file = out_dir / f"theta_summary_100_300ms_PO7_PO8_by_electrode_{lock}.csv"
    df.to_csv(out_file, index=False)

    print(f"Saved: {out_file}")
    print(df.shape)

    return df


# =========================================================
# RUN
# =========================================================

cue_df = export_theta_by_electrode("cue")
target_df = export_theta_by_electrode("target")

combined = pd.concat([cue_df, target_df], ignore_index=True)

combined_file = out_dir / "theta_summary_100_300ms_PO7_PO8_by_electrode_combined.csv"
combined.to_csv(combined_file, index=False)

print(f"Saved combined file: {combined_file}")
print(combined.shape)
print(combined.head())
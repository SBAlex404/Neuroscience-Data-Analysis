# 01_batch_preprocessing.py

from pathlib import Path
import mne
from mne.preprocessing import ICA
import pandas as pd

# =========================================================
# PATHS
# =========================================================

DATA_DIR = Path(r"C:\Users\serba\OneDrive\Desktop\THESIS DATA")

OUT_DIR = DATA_DIR / "preprocessed"
ICA_DIR = OUT_DIR / "ica"
REPORT_DIR = OUT_DIR / "reports"

OUT_DIR.mkdir(exist_ok=True)
ICA_DIR.mkdir(exist_ok=True)
REPORT_DIR.mkdir(exist_ok=True)

vhdr_files = sorted([
    f for f in DATA_DIR.rglob("*.vhdr")
    if "-stim" not in f.name.lower()
])

# =========================================================
# SETTINGS
# =========================================================

LOW_FREQ = 0.1
HIGH_FREQ = 30
NOTCH_FREQ = 50

EOG_CHANNELS = ["hEOG", "vEOG"]

N_COMPONENTS = 0.99
RANDOM_STATE = 97
ICA_METHOD = "fastica"

# =========================================================
# FUNCTIONS
# =========================================================

def extract_participant_id(vhdr_path):
    stem = vhdr_path.stem
    for part in stem.split("_"):
        if part.upper().startswith("PP"):
            return part.upper()
    return stem


def set_channel_types(raw):
    existing_channels = raw.ch_names

    eog_mapping = {
        ch: "eog"
        for ch in EOG_CHANNELS
        if ch in existing_channels
    }

    if eog_mapping:
        raw.set_channel_types(eog_mapping)

    return raw


# =========================================================
# MAIN LOOP
# =========================================================

log_rows = []

print(f"Found {len(vhdr_files)} EEG files.")

for vhdr in vhdr_files:
    participant = extract_participant_id(vhdr)

    print("\n" + "=" * 80)
    print(f"Preprocessing {participant}: {vhdr.name}")

    try:
        # -------------------------------------------------
        # Load raw data
        # -------------------------------------------------

        raw = mne.io.read_raw_brainvision(
            vhdr,
            preload=True,
            verbose="ERROR"
        )

        original_sfreq = raw.info["sfreq"]
        original_channels = raw.ch_names.copy()

        # -------------------------------------------------
        # Channel types and montage
        # -------------------------------------------------

        raw = set_channel_types(raw)

        montage = mne.channels.make_standard_montage("standard_1020")
        raw.set_montage(montage, on_missing="ignore")

        # -------------------------------------------------
        # Filtering
        # -------------------------------------------------

        raw.filter(
            l_freq=LOW_FREQ,
            h_freq=HIGH_FREQ,
            fir_design="firwin",
            verbose="ERROR"
        )

        raw.notch_filter(
            freqs=[NOTCH_FREQ],
            verbose="ERROR"
        )

        # -------------------------------------------------
        # Average reference
        # -------------------------------------------------

        raw.set_eeg_reference(
            ref_channels="average",
            projection=False,
            verbose="ERROR"
        )

        # -------------------------------------------------
        # ICA fitting
        # -------------------------------------------------

        eeg_picks = mne.pick_types(
            raw.info,
            eeg=True,
            eog=False,
            exclude="bads"
        )

        ica = ICA(
            n_components=N_COMPONENTS,
            method=ICA_METHOD,
            random_state=RANDOM_STATE,
            max_iter="auto"
        )

        ica.fit(
            raw,
            picks=eeg_picks,
            verbose="ERROR"
        )

        # -------------------------------------------------
        # Save raw filtered file before ICA exclusion
        # -------------------------------------------------

        raw_out = OUT_DIR / f"{participant}_preprocessed_no_ica_raw.fif"
        raw.save(raw_out, overwrite=True, verbose="ERROR")

        # -------------------------------------------------
        # Save ICA object
        # -------------------------------------------------

        ica_out = ICA_DIR / f"{participant}_ica.fif"
        ica.save(ica_out, overwrite=True)

        # -------------------------------------------------
        # Save ICA component overview plot
        # -------------------------------------------------

        fig = ica.plot_components(show=False)
        fig_path = REPORT_DIR / f"{participant}_ica_components.png"
        fig.savefig(fig_path, dpi=150)
        fig.clf()

        # -------------------------------------------------
        # Optional: try EOG detection, but do not apply
        # -------------------------------------------------

        detected_eog_components = []

        for eog_ch in EOG_CHANNELS:
            if eog_ch in raw.ch_names:
                inds, scores = ica.find_bads_eog(
                    raw,
                    ch_name=eog_ch,
                    verbose="ERROR"
                )
                detected_eog_components.extend(inds)

        detected_eog_components = sorted(set(detected_eog_components))

        log_rows.append({
            "participant": participant,
            "file": vhdr.name,
            "status": "OK",
            "sfreq": original_sfreq,
            "n_channels_original": len(original_channels),
            "n_channels_after": len(raw.ch_names),
            "eog_channels_found": ", ".join([ch for ch in EOG_CHANNELS if ch in raw.ch_names]),
            "ica_n_components": ica.n_components_,
            "suggested_eog_components": ", ".join(map(str, detected_eog_components)),
            "raw_output": str(raw_out),
            "ica_output": str(ica_out),
            "ica_plot": str(fig_path),
        })

        print(f"Saved: {raw_out.name}")
        print(f"Saved ICA: {ica_out.name}")
        print(f"Suggested EOG components: {detected_eog_components}")

    except Exception as e:
        print(f"ERROR for {participant}: {e}")

        log_rows.append({
            "participant": participant,
            "file": vhdr.name,
            "status": "ERROR",
            "error_message": str(e),
        })

# =========================================================
# SAVE LOG
# =========================================================

log_df = pd.DataFrame(log_rows)
log_out = OUT_DIR / "preprocessing_log.csv"
log_df.to_csv(log_out, index=False)

print("\n" + "=" * 80)
print("Batch preprocessing complete.")
print(f"Saved preprocessing log to: {log_out}")
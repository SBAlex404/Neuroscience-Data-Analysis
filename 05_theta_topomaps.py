# 05_theta_topomaps.py

from pathlib import Path
import mne
import numpy as np
import matplotlib.pyplot as plt

# =========================================================
# PATHS
# =========================================================

DATA_DIR = Path(r"C:\Users\serba\OneDrive\Desktop\THESIS DATA")

EPOCHS_DIR = DATA_DIR / "EPOCHS"
TOPO_DIR = DATA_DIR / "THETA_TOPOGRAPHIES"

TOPO_DIR.mkdir(exist_ok=True)

# =========================================================
# SETTINGS
# =========================================================

FREQS = np.arange(4, 9)       # 4–8 Hz
N_CYCLES = FREQS / 2

BASELINE = (-0.6, -0.2)
BASELINE_MODE = "percent"

TIME_WINDOW = (0.1, 0.3)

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

print(f"Found {len(epoch_files)} epoch files.")

# =========================================================
# FUNCTIONS
# =========================================================

def get_participant_and_lock(path):
    name = path.name
    participant = name.split("_")[0]

    if name.endswith("_cue-epo.fif"):
        lock = "cue"
    elif name.endswith("_target-epo.fif"):
        lock = "target"
    else:
        lock = "unknown"

    return participant, lock


def compute_condition_tfr(epochs_condition):
    epochs_eeg = epochs_condition.copy().pick_types(eeg=True, eog=False)

    power = mne.time_frequency.tfr_morlet(
        epochs_eeg,
        freqs=FREQS,
        n_cycles=N_CYCLES,
        use_fft=True,
        return_itc=False,
        average=True,
        decim=2,
        n_jobs=-1
    )

    power.apply_baseline(
        baseline=BASELINE,
        mode=BASELINE_MODE
    )

    return power


def plot_topomap(power, title, out_path):
    fig = power.plot_topomap(
        tmin=TIME_WINDOW[0],
        tmax=TIME_WINDOW[1],
        fmin=4,
        fmax=8,
        mode=None,
        baseline=None,
        cmap="RdBu_r",
        contours=6,
        sensors=True,
        show=False,
        colorbar=True
    )

    fig.suptitle(title, fontsize=14)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)

    print(f"Saved: {out_path}")


# =========================================================
# MAIN LOOP: PARTICIPANT-LEVEL TOPO MAPS
# =========================================================

all_condition_powers = {}

for epoch_file in epoch_files:

    participant, lock = get_participant_and_lock(epoch_file)

    print("\n" + "=" * 80)
    print(f"Processing {participant} | {lock}")

    epochs = mne.read_epochs(epoch_file, preload=True)

    for condition in epochs.event_id.keys():

        print(f"Computing topomap TFR: {condition}")

        power = compute_condition_tfr(epochs[condition])

        key = (lock, condition)

        if key not in all_condition_powers:
            all_condition_powers[key] = []

        all_condition_powers[key].append(power)

        safe_condition = condition.replace("/", "_")

        out_path = TOPO_DIR / f"{participant}_{lock}_{safe_condition}_theta_topomap_100_300ms.png"

        plot_topomap(
            power,
            title=f"{participant} | {lock} | {condition} | theta 100–300 ms",
            out_path=out_path
        )

# =========================================================
# GROUP-LEVEL TOPO MAPS
# =========================================================

print("\n" + "=" * 80)
print("Creating group-level topographies...")

for (lock, condition), power_list in all_condition_powers.items():

    print(f"Group average: {lock} | {condition}")

    group_power = mne.grand_average(power_list)

    safe_condition = condition.replace("/", "_")

    out_path = TOPO_DIR / f"GROUP_{lock}_{safe_condition}_theta_topomap_100_300ms.png"

    plot_topomap(
        group_power,
        title=f"GROUP | {lock} | {condition} | theta 100–300 ms",
        out_path=out_path
    )

print("\nDone.")
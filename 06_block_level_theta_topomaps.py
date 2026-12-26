# 06_block_level_theta_topomaps.py

from pathlib import Path
import mne
import numpy as np
import matplotlib.pyplot as plt

# =========================================================
# PATHS
# =========================================================

DATA_DIR = Path(r"C:\Users\serba\OneDrive\Desktop\THESIS DATA")
EPOCHS_DIR = DATA_DIR / "EPOCHS"
TOPO_DIR = DATA_DIR / "THETA_TOPOGRAPHIES_BLOCK_LEVEL"

TOPO_DIR.mkdir(exist_ok=True)

# =========================================================
# SETTINGS
# =========================================================

FREQS = np.arange(4, 9)
N_CYCLES = FREQS / 2

BASELINE = (-0.6, -0.2)
BASELINE_MODE = "percent"

TIME_WINDOW = (0.1, 0.3)

BLOCKS = ["mixed", "pure_shape", "pure_colour"]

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


def compute_block_tfr(epochs_block):
    epochs_eeg = epochs_block.copy().pick_types(eeg=True, eog=False)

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


def plot_topomap_percent(power, title, out_path):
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

    # Convert colorbar labels conceptually to percent-change wording
    # Values are still proportional change: 0.30 = 30%
    for ax in fig.axes:
        if ax.get_ylabel() == "AU":
            ax.set_ylabel("Proportional theta change\n0.30 = 30%")

    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)

    print(f"Saved: {out_path}")


# =========================================================
# MAIN LOOP
# =========================================================

group_powers = {}

for epoch_file in epoch_files:

    participant, lock = get_participant_and_lock(epoch_file)

    print("\n" + "=" * 80)
    print(f"Processing {participant} | {lock}")

    epochs = mne.read_epochs(epoch_file, preload=True)

    for block in BLOCKS:

        matching_conditions = [
            condition for condition in epochs.event_id.keys()
            if condition.startswith(block + "/")
        ]

        if len(matching_conditions) == 0:
            print(f"No conditions found for {participant} | {lock} | {block}")
            continue

        print(f"{block}: combining {len(matching_conditions)} conditions")
        print(matching_conditions)

        epochs_block = mne.concatenate_epochs(
            [epochs[condition] for condition in matching_conditions]
        )

        power = compute_block_tfr(epochs_block)

        key = (lock, block)

        if key not in group_powers:
            group_powers[key] = []

        group_powers[key].append(power)

        participant_out = TOPO_DIR / f"{participant}_{lock}_{block}_theta_topomap_100_300ms.png"

        plot_topomap_percent(
            power,
            title=f"{participant} | {lock} | {block} | theta 100–300 ms",
            out_path=participant_out
        )

# =========================================================
# GROUP-LEVEL MAPS
# =========================================================

print("\n" + "=" * 80)
print("Creating group-level block maps...")

for (lock, block), powers in group_powers.items():

    group_power = mne.grand_average(powers)

    group_out = TOPO_DIR / f"GROUP_{lock}_{block}_theta_topomap_100_300ms.png"

    plot_topomap_percent(
        group_power,
        title=f"GROUP | {lock} | {block} | theta 100–300 ms",
        out_path=group_out
    )

print("\nDone.")
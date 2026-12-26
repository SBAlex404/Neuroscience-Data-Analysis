from pathlib import Path
import numpy as np
import mne
import matplotlib.pyplot as plt

# =========================================================
# PATHS
# =========================================================

DATA_DIR = Path(r"C:\Users\serba\OneDrive\Desktop\THESIS DATA")

EPOCHS_DIR = DATA_DIR / "EPOCHS"
OUT_DIR = DATA_DIR / "THETA_TOPOMAPS_FULL_SCALP"

OUT_DIR.mkdir(exist_ok=True)

# =========================================================
# SETTINGS
# =========================================================

FREQS = np.arange(4, 9)  # 4–8 Hz
N_CYCLES = FREQS / 2

BASELINE = (-0.6, -0.2)
BASELINE_MODE = "percent"

TIME_WINDOWS = {
    "100_150ms": (0.100, 0.150),
    "150_200ms": (0.150, 0.200),
    "200_250ms": (0.200, 0.250),
    "250_300ms": (0.250, 0.300)
}

# =========================================================
# FILES
# =========================================================

epoch_files = sorted(EPOCHS_DIR.glob("PP*_target-epo.fif"))

print(f"Found {len(epoch_files)} target epoch files.")

# =========================================================
# COMPUTE FULL-SCALP THETA PER PARTICIPANT
# =========================================================

participant_maps = {label: [] for label in TIME_WINDOWS.keys()}
info = None

for epoch_file in epoch_files:

    participant = epoch_file.name.split("_")[0]

    print("\n" + "=" * 80)
    print(f"Processing {participant}: {epoch_file.name}")

    epochs = mne.read_epochs(epoch_file, preload=True)

    # Keep EEG channels only; remove EOG/misc if present
    epochs = epochs.copy().pick_types(eeg=True, eog=False, misc=False)

    if info is None:
        info = epochs.info

    power = mne.time_frequency.tfr_morlet(
        epochs,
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

    data = power.data
    times = power.times

    # data shape: epochs x channels x freqs x times
    for label, (tmin, tmax) in TIME_WINDOWS.items():

        time_mask = (times >= tmin) & (times <= tmax)

        if not time_mask.any():
            raise RuntimeError(f"No time points found for {label}")

        topo_values = data[:, :, :, time_mask].mean(axis=(0, 2, 3))

        # result shape: channels
        participant_maps[label].append(topo_values)

# =========================================================
# GRAND AVERAGE
# =========================================================

grand_maps = {}

for label, maps in participant_maps.items():
    grand_maps[label] = np.mean(np.stack(maps, axis=0), axis=0)

# Use same colour scale across all maps
all_values = np.concatenate(list(grand_maps.values()))
vlim = np.max(np.abs(all_values))

print(f"Shared colour scale: ±{vlim:.3f}")

# =========================================================
# SAVE INDIVIDUAL TOPOGRAPHIES
# =========================================================

for label, topo_data in grand_maps.items():

    fig, ax = plt.subplots(figsize=(5, 5))

    im, _ = mne.viz.plot_topomap(
        topo_data,
        info,
        axes=ax,
        show=False,
        contours=6,
        vlim=(-vlim, vlim),
        cmap="RdBu_r"
    )

    ax.set_title(f"Theta 4–8 Hz\n{label.replace('_', '-')}")

    cbar = plt.colorbar(im, ax=ax)
    cbar.set_label("Theta percent change from baseline")

    out_file = OUT_DIR / f"theta_topomap_full_scalp_{label}.png"
    plt.savefig(out_file, dpi=300, bbox_inches="tight")
    plt.close()

    print(f"Saved: {out_file}")

# =========================================================
# SAVE 4-PANEL FIGURE
# =========================================================

fig, axes = plt.subplots(1, 4, figsize=(16, 4))

for ax, (label, topo_data) in zip(axes, grand_maps.items()):

    im, _ = mne.viz.plot_topomap(
        topo_data,
        info,
        axes=ax,
        show=False,
        contours=6,
        vlim=(-vlim, vlim),
        cmap="RdBu_r"
    )

    ax.set_title(label.replace("_", "-"))

cbar = plt.colorbar(im, ax=axes, shrink=0.75)
cbar.set_label("Theta percent change from baseline")

plt.suptitle("Grand-average target-locked theta topographies, 4–8 Hz")

out_file = OUT_DIR / "theta_topomaps_full_scalp_4panel.png"
plt.savefig(out_file, dpi=300, bbox_inches="tight")
plt.close()

print("\nDone.")
print(f"Saved full-scalp topomaps to: {OUT_DIR}")
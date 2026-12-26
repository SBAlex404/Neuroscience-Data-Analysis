# 04_theta_QC_and_plots.py

from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

# =========================================================
# PATHS
# =========================================================

DATA_DIR = Path(r"C:\Users\serba\OneDrive\Desktop\THESIS DATA")

SUMMARY_DIR = DATA_DIR / "THETA_SUMMARIES"
FIGURES_DIR = DATA_DIR / "THETA_FIGURES"
QC_DIR = DATA_DIR / "THETA_QC"

FIGURES_DIR.mkdir(exist_ok=True)
QC_DIR.mkdir(exist_ok=True)

timecourse_path = SUMMARY_DIR / "theta_timecourses_PO7_PO8.csv"
summary_path = SUMMARY_DIR / "theta_summary_100_300ms_PO7_PO8.csv"

timecourse_df = pd.read_csv(timecourse_path)
summary_df = pd.read_csv(summary_path)

# =========================================================
# BASIC QC
# =========================================================

print("\nTimecourse data:")
print(timecourse_df.head())
print(timecourse_df.shape)

print("\nSummary data:")
print(summary_df.head())
print(summary_df.shape)

print("\nParticipants:")
print(sorted(summary_df["participant"].unique()))

print("\nLocks:")
print(summary_df["lock"].value_counts())

print("\nConditions:")
print(summary_df["condition"].value_counts())

# Remove possible error rows, just in case
summary_df = summary_df[summary_df["condition"] != "ERROR"].copy()
timecourse_df = timecourse_df[timecourse_df["condition"] != "ERROR"].copy()

# =========================================================
# CONDITION PARSING
# =========================================================

def parse_condition(condition):
    parts = condition.split("/")

    block = parts[0]
    item = parts[1]

    if "cue" in item:
        cue_type = item.replace("_cue", "")
        target_feature = None
        target_colour = None
        target_shape = None
    else:
        cue_type = None
        target_colour, target_shape = item.split("_")

    return pd.Series({
        "block": block,
        "item": item,
        "cue_type": cue_type,
        "target_colour": target_colour,
        "target_shape": target_shape
    })


summary_parsed = summary_df.join(summary_df["condition"].apply(parse_condition))
timecourse_parsed = timecourse_df.join(timecourse_df["condition"].apply(parse_condition))

# Save parsed summary for later statistics
parsed_out = SUMMARY_DIR / "theta_summary_100_300ms_PO7_PO8_parsed.csv"
summary_parsed.to_csv(parsed_out, index=False)

print(f"\nSaved parsed summary to:\n{parsed_out}")

# =========================================================
# PARTICIPANT-LEVEL QC
# =========================================================

participant_qc = (
    summary_parsed
    .groupby(["participant", "lock"], as_index=False)
    .agg(
        mean_theta=("theta_mean_100_300ms", "mean"),
        sd_theta=("theta_mean_100_300ms", "std"),
        min_theta=("theta_mean_100_300ms", "min"),
        max_theta=("theta_mean_100_300ms", "max"),
        mean_epochs=("n_epochs", "mean")
    )
)

participant_qc_out = QC_DIR / "participant_theta_QC.csv"
participant_qc.to_csv(participant_qc_out, index=False)

print(f"\nSaved participant QC to:\n{participant_qc_out}")

# =========================================================
# HELPER PLOTTING FUNCTIONS
# =========================================================

def save_lineplot(df, title, filename, ylabel="Theta percent change"):
    plt.figure(figsize=(10, 6))

    for condition, cond_df in df.groupby("condition"):
        group_df = (
            cond_df
            .groupby("time", as_index=False)["theta_percent_change"]
            .mean()
        )

        plt.plot(
            group_df["time"],
            group_df["theta_percent_change"],
            label=condition
        )

    plt.axvline(0, linestyle="--", linewidth=1)
    plt.axvspan(0.1, 0.3, alpha=0.15)
    plt.xlabel("Time (s)")
    plt.ylabel(ylabel)
    plt.title(title)
    plt.legend(fontsize=8)
    plt.tight_layout()

    out = FIGURES_DIR / filename
    plt.savefig(out, dpi=300)
    plt.close()

    print(f"Saved: {out}")


def save_barplot(df, title, filename, ylabel="Mean theta percent change, 100–300 ms"):
    group_df = (
        df
        .groupby("condition", as_index=False)
        .agg(
            mean_theta=("theta_mean_100_300ms", "mean"),
            sem_theta=("theta_mean_100_300ms", lambda x: x.std() / (len(x) ** 0.5))
        )
    )

    plt.figure(figsize=(10, 6))

    plt.bar(
        group_df["condition"],
        group_df["mean_theta"],
        yerr=group_df["sem_theta"],
        capsize=4
    )

    plt.axhline(0, linewidth=1)
    plt.ylabel(ylabel)
    plt.title(title)
    plt.xticks(rotation=45, ha="right")
    plt.tight_layout()

    out = FIGURES_DIR / filename
    plt.savefig(out, dpi=300)
    plt.close()

    print(f"Saved: {out}")


def save_participant_scatter(df, title, filename):
    plt.figure(figsize=(12, 6))

    for condition, cond_df in df.groupby("condition"):
        plt.scatter(
            cond_df["participant"],
            cond_df["theta_mean_100_300ms"],
            label=condition,
            alpha=0.7
        )

    plt.axhline(0, linewidth=1)
    plt.ylabel("Theta percent change, 100–300 ms")
    plt.title(title)
    plt.xticks(rotation=45)
    plt.legend(fontsize=7, bbox_to_anchor=(1.05, 1), loc="upper left")
    plt.tight_layout()

    out = FIGURES_DIR / filename
    plt.savefig(out, dpi=300)
    plt.close()

    print(f"Saved: {out}")


# =========================================================
# CUE-LOCKED PLOTS
# =========================================================

cue_time = timecourse_parsed[timecourse_parsed["lock"] == "cue"].copy()
cue_summary = summary_parsed[summary_parsed["lock"] == "cue"].copy()

save_lineplot(
    cue_time,
    title="Cue-locked posterior theta timecourses, PO7/PO8",
    filename="cue_locked_theta_timecourses_PO7_PO8.png"
)

save_barplot(
    cue_summary,
    title="Cue-locked posterior theta, 100–300 ms, PO7/PO8",
    filename="cue_locked_theta_100_300ms_PO7_PO8.png"
)

save_participant_scatter(
    cue_summary,
    title="Cue-locked participant-level theta values, 100–300 ms",
    filename="cue_locked_participant_theta_QC.png"
)

# =========================================================
# TARGET-LOCKED PLOTS
# =========================================================

target_time = timecourse_parsed[timecourse_parsed["lock"] == "target"].copy()
target_summary = summary_parsed[summary_parsed["lock"] == "target"].copy()

save_lineplot(
    target_time,
    title="Target-locked posterior theta timecourses, PO7/PO8",
    filename="target_locked_theta_timecourses_PO7_PO8.png"
)

save_barplot(
    target_summary,
    title="Target-locked posterior theta, 100–300 ms, PO7/PO8",
    filename="target_locked_theta_100_300ms_PO7_PO8.png"
)

save_participant_scatter(
    target_summary,
    title="Target-locked participant-level theta values, 100–300 ms",
    filename="target_locked_participant_theta_QC.png"
)

# =========================================================
# BLOCK-SPECIFIC CUE PLOTS
# =========================================================

for block in ["pure_shape", "pure_colour", "mixed"]:
    block_df = cue_time[cue_time["block"] == block].copy()

    save_lineplot(
        block_df,
        title=f"Cue-locked theta timecourses: {block}",
        filename=f"cue_locked_theta_timecourses_{block}.png"
    )

# =========================================================
# BLOCK-SPECIFIC TARGET PLOTS
# =========================================================

for block in ["pure_shape", "pure_colour", "mixed"]:
    block_df = target_time[target_time["block"] == block].copy()

    save_lineplot(
        block_df,
        title=f"Target-locked theta timecourses: {block}",
        filename=f"target_locked_theta_timecourses_{block}.png"
    )

print("\nDone.")
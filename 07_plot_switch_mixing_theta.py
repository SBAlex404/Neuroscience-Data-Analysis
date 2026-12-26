# 07_plot_switch_mixing_theta.py

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# =========================================================
# PATHS
# =========================================================

DATA_DIR = Path(r"C:\Users\serba\OneDrive\Desktop\THESIS DATA")

SUMMARY_DIR = DATA_DIR / "THETA_SUMMARIES_SWITCH_MIXING"
FIGURE_DIR = DATA_DIR / "THETA_FIGURES_SWITCH_MIXING"

FIGURE_DIR.mkdir(exist_ok=True)

SUMMARY_FILE = SUMMARY_DIR / "theta_summary_switch_mixing_time_windows_PO7_PO8.csv"

# =========================================================
# SETTINGS
# =========================================================

TIME_WINDOWS = [
    "theta_mean_100_150ms",
    "theta_mean_150_200ms",
    "theta_mean_200_250ms",
    "theta_mean_250_300ms"
]

TIME_LABELS = ["100-150", "150-200", "200-250", "250-300"]

# =========================================================
# HELPER FUNCTIONS
# =========================================================

def sem(values):
    values = np.asarray(values, dtype=float)
    values = values[~np.isnan(values)]

    if len(values) <= 1:
        return np.nan

    return values.std(ddof=1) / np.sqrt(len(values))


def make_long_df(df):
    long_df = df.melt(
        id_vars=["participant", "condition", "n_epochs"],
        value_vars=TIME_WINDOWS,
        var_name="time_window",
        value_name="theta_percent_change"
    )

    long_df["time_window"] = long_df["time_window"].replace({
        "theta_mean_100_150ms": "100-150",
        "theta_mean_150_200ms": "150-200",
        "theta_mean_200_250ms": "200-250",
        "theta_mean_250_300ms": "250-300"
    })

    long_df["time_window"] = pd.Categorical(
        long_df["time_window"],
        categories=TIME_LABELS,
        ordered=True
    )

    return long_df


def plot_two_condition_timecourse(df, condition_a, condition_b,
                                  label_a, label_b, title, out_file):

    plot_df = df[df["condition"].isin([condition_a, condition_b])].copy()

    grouped = (
        plot_df
        .groupby(["condition", "time_window"], as_index=False, observed=True)
        .agg(
            mean_theta=("theta_percent_change", "mean"),
            se_theta=("theta_percent_change", sem)
        )
    )

    plt.figure(figsize=(8, 6))

    for condition, label in [
        (condition_a, label_a),
        (condition_b, label_b)
    ]:
        condition_df = grouped[grouped["condition"] == condition].sort_values("time_window")

        x = np.arange(len(TIME_LABELS))
        y = condition_df["mean_theta"].to_numpy()
        se = condition_df["se_theta"].to_numpy()

        plt.errorbar(
            x,
            y,
            yerr=se,
            marker="o",
            capsize=4,
            label=label
        )

    plt.xticks(np.arange(len(TIME_LABELS)), TIME_LABELS)
    plt.axhline(0, linestyle="--", linewidth=1)

    plt.title(title)
    plt.xlabel("Time window after target onset (ms)")
    plt.ylabel("Posterior theta percent change from baseline")
    plt.legend()
    plt.tight_layout()

    plt.savefig(out_file, dpi=300)
    plt.close()

    print(f"Saved: {out_file}")


def compute_difference_scores(df, task, cost_type):
    """
    Returns participant-level difference scores.

    Switch cost:
        mixed_switch - mixed_repeat

    Mixing cost:
        mixed_repeat - pure
    """

    if cost_type == "switch":
        if task == "shape":
            condition_a = "mixed_repeat_shape"
            condition_b = "mixed_switch_shape"
        elif task == "colour":
            condition_a = "mixed_repeat_colour"
            condition_b = "mixed_switch_colour"
        else:
            raise ValueError("task must be 'shape' or 'colour'")

        difference_label = "switch_minus_repeat"

    elif cost_type == "mixing":
        if task == "shape":
            condition_a = "pure_shape"
            condition_b = "mixed_repeat_shape"
        elif task == "colour":
            condition_a = "pure_colour"
            condition_b = "mixed_repeat_colour"
        else:
            raise ValueError("task must be 'shape' or 'colour'")

        difference_label = "mixed_repeat_minus_pure"

    else:
        raise ValueError("cost_type must be 'switch' or 'mixing'")

    rows = []

    participants = sorted(df["participant"].unique())

    for participant in participants:
        participant_df = df[df["participant"] == participant]

        row_a = participant_df[participant_df["condition"] == condition_a]
        row_b = participant_df[participant_df["condition"] == condition_b]

        if row_a.empty or row_b.empty:
            continue

        row_a = row_a.iloc[0]
        row_b = row_b.iloc[0]

        for col, label in zip(TIME_WINDOWS, TIME_LABELS):
            rows.append({
                "participant": participant,
                "task": task,
                "cost_type": cost_type,
                "difference_type": difference_label,
                "time_window": label,
                "theta_difference": row_b[col] - row_a[col]
            })

    diff_df = pd.DataFrame(rows)

    diff_df["time_window"] = pd.Categorical(
        diff_df["time_window"],
        categories=TIME_LABELS,
        ordered=True
    )

    return diff_df


def plot_difference_scores(diff_df, cost_type, title, out_file):

    grouped = (
        diff_df
        .groupby(["task", "time_window"], as_index=False, observed=True)
        .agg(
            mean_difference=("theta_difference", "mean"),
            se_difference=("theta_difference", sem)
        )
    )

    plt.figure(figsize=(8, 6))

    for task in ["shape", "colour"]:
        task_df = grouped[grouped["task"] == task].sort_values("time_window")

        x = np.arange(len(TIME_LABELS))
        y = task_df["mean_difference"].to_numpy()
        se = task_df["se_difference"].to_numpy()

        plt.errorbar(
            x,
            y,
            yerr=se,
            marker="o",
            capsize=4,
            label=task.capitalize()
        )

    plt.xticks(np.arange(len(TIME_LABELS)), TIME_LABELS)
    plt.axhline(0, linestyle="--", linewidth=1)

    plt.title(title)
    plt.xlabel("Time window after target onset (ms)")

    if cost_type == "switch":
        plt.ylabel("Theta difference: switch - repeat")
    else:
        plt.ylabel("Theta difference: mixed repeat - pure")

    plt.legend()
    plt.tight_layout()

    plt.savefig(out_file, dpi=300)
    plt.close()

    print(f"Saved: {out_file}")


# =========================================================
# LOAD DATA
# =========================================================

df = pd.read_csv(SUMMARY_FILE)

df = df[df["condition"] != "ERROR"].copy()

long_df = make_long_df(df)

# =========================================================
# FIGURE 1: SWITCH COST RAW THETA
# =========================================================

plot_two_condition_timecourse(
    long_df,
    condition_a="mixed_repeat_shape",
    condition_b="mixed_switch_shape",
    label_a="Repeat",
    label_b="Switch",
    title="Posterior theta switch cost: Shape task",
    out_file=FIGURE_DIR / "figure1_switch_cost_shape_raw_theta.png"
)

plot_two_condition_timecourse(
    long_df,
    condition_a="mixed_repeat_colour",
    condition_b="mixed_switch_colour",
    label_a="Repeat",
    label_b="Switch",
    title="Posterior theta switch cost: Colour task",
    out_file=FIGURE_DIR / "figure1_switch_cost_colour_raw_theta.png"
)

# =========================================================
# FIGURE 2: MIXING COST RAW THETA
# =========================================================

plot_two_condition_timecourse(
    long_df,
    condition_a="pure_shape",
    condition_b="mixed_repeat_shape",
    label_a="Pure",
    label_b="Mixed repeat",
    title="Posterior theta mixing cost: Shape task",
    out_file=FIGURE_DIR / "figure2_mixing_cost_shape_raw_theta.png"
)

plot_two_condition_timecourse(
    long_df,
    condition_a="pure_colour",
    condition_b="mixed_repeat_colour",
    label_a="Pure",
    label_b="Mixed repeat",
    title="Posterior theta mixing cost: Colour task",
    out_file=FIGURE_DIR / "figure2_mixing_cost_colour_raw_theta.png"
)

# =========================================================
# FIGURE 3: DIFFERENCE SCORE PLOTS
# =========================================================

switch_shape_diff = compute_difference_scores(df, task="shape", cost_type="switch")
switch_colour_diff = compute_difference_scores(df, task="colour", cost_type="switch")
switch_diff = pd.concat([switch_shape_diff, switch_colour_diff], ignore_index=True)

mixing_shape_diff = compute_difference_scores(df, task="shape", cost_type="mixing")
mixing_colour_diff = compute_difference_scores(df, task="colour", cost_type="mixing")
mixing_diff = pd.concat([mixing_shape_diff, mixing_colour_diff], ignore_index=True)

plot_difference_scores(
    switch_diff,
    cost_type="switch",
    title="Posterior theta switch-cost difference scores",
    out_file=FIGURE_DIR / "figure3_switch_cost_difference_scores.png"
)

plot_difference_scores(
    mixing_diff,
    cost_type="mixing",
    title="Posterior theta mixing-cost difference scores",
    out_file=FIGURE_DIR / "figure3_mixing_cost_difference_scores.png"
)

# =========================================================
# SAVE DIFFERENCE SCORE CSVs
# =========================================================

switch_diff.to_csv(
    FIGURE_DIR / "switch_cost_theta_difference_scores.csv",
    index=False
)

mixing_diff.to_csv(
    FIGURE_DIR / "mixing_cost_theta_difference_scores.csv",
    index=False
)

print("\nDone.")
print(f"Figures and difference-score CSVs saved to: {FIGURE_DIR}")
# 00_batch_marker_verification.py

from pathlib import Path
import mne
import pandas as pd

# =========================================================
# PATHS
# =========================================================

DATA_DIR = Path(r"C:\Users\serba\OneDrive\Desktop\THESIS DATA")
OUT_DIR = DATA_DIR / "marker_verification"
OUT_DIR.mkdir(exist_ok=True)

vhdr_files = sorted([
    f for f in DATA_DIR.rglob("*.vhdr")
    if "-stim" not in f.name.lower()
])

print(f"Found {len(vhdr_files)} EEG files:")
for f in vhdr_files:
    print(f.name)

# =========================================================
# EXPECTED MARKERS
# =========================================================

cue_codes = {
    111: "pure_shape/shape_cue",
    112: "pure_shape/colour_cue",
    121: "pure_colour/shape_cue",
    122: "pure_colour/colour_cue",
    131: "mixed/shape_cue",
    132: "mixed/colour_cue",
}

target_codes = {
    211: "pure_shape/blue_circle",
    212: "pure_shape/blue_diamond",
    213: "pure_shape/yellow_circle",
    214: "pure_shape/yellow_diamond",

    221: "pure_colour/blue_circle",
    222: "pure_colour/blue_diamond",
    223: "pure_colour/yellow_circle",
    224: "pure_colour/yellow_diamond",

    231: "mixed/blue_circle",
    232: "mixed/blue_diamond",
    233: "mixed/yellow_circle",
    234: "mixed/yellow_diamond",
}

all_expected_codes = {**cue_codes, **target_codes}

# Includes practice trials:
# pure blocks: 120 experimental + 16 practice = 136
# mixed blocks: 288 experimental + 32 practice = 320
expected_totals = {
    "pure_shape_targets": 136,
    "pure_colour_targets": 136,
    "mixed_targets": 320,
    "all_targets": 592,

    "pure_shape_cues": 136,
    "pure_colour_cues": 136,
    "mixed_cues": 320,
    "all_cues": 592,
}

# =========================================================
# FUNCTIONS
# =========================================================

def extract_participant_id(vhdr_path):
    stem = vhdr_path.stem
    for part in stem.split("_"):
        if part.upper().startswith("PP"):
            return part.upper()
    return stem


def get_event_counts(vhdr_path):
    raw = mne.io.read_raw_brainvision(
        vhdr_path,
        preload=False,
        verbose="ERROR"
    )

    events, event_id = mne.events_from_annotations(
        raw,
        verbose="ERROR"
    )

    id_to_label = {v: k for k, v in event_id.items()}
    markers = []

    for event_code in events[:, 2]:
        label = id_to_label.get(event_code, str(event_code))

        numeric_parts = [
            s for s in label.replace("/", " ").split()
            if s.isdigit()
        ]

        if numeric_parts:
            marker = int(numeric_parts[-1])
        else:
            marker = int(event_code)

        markers.append(marker)

    return pd.Series(markers).value_counts().sort_index()


def status(observed, expected):
    observed = int(observed)

    if observed == expected:
        return "OK"
    elif observed == 0:
        return "MISSING"
    else:
        return "CHECK"


# =========================================================
# MAIN LOOP
# =========================================================

marker_rows = []
summary_rows = []

for vhdr in vhdr_files:
    participant = extract_participant_id(vhdr)

    print("\n" + "=" * 70)
    print(f"Checking {participant}: {vhdr.name}")

    counts = get_event_counts(vhdr)

    print("Marker counts:")
    for code in sorted(all_expected_codes.keys()):
        print(f"{code}: {int(counts.get(code, 0))}")

    for code, label in all_expected_codes.items():
        observed = int(counts.get(code, 0))

        marker_rows.append({
            "participant": participant,
            "file": vhdr.name,
            "marker": code,
            "label": label,
            "observed_count": observed,
        })

    pure_shape_targets = sum(int(counts.get(c, 0)) for c in [211, 212, 213, 214])
    pure_colour_targets = sum(int(counts.get(c, 0)) for c in [221, 222, 223, 224])
    mixed_targets = sum(int(counts.get(c, 0)) for c in [231, 232, 233, 234])

    pure_shape_cues = sum(int(counts.get(c, 0)) for c in [111, 112])
    pure_colour_cues = sum(int(counts.get(c, 0)) for c in [121, 122])
    mixed_cues = sum(int(counts.get(c, 0)) for c in [131, 132])

    all_targets = pure_shape_targets + pure_colour_targets + mixed_targets
    all_cues = pure_shape_cues + pure_colour_cues + mixed_cues

    summary = {
        "participant": participant,
        "file": vhdr.name,

        "pure_shape_targets": pure_shape_targets,
        "pure_shape_targets_expected": expected_totals["pure_shape_targets"],
        "pure_shape_targets_status": status(
            pure_shape_targets,
            expected_totals["pure_shape_targets"]
        ),

        "pure_colour_targets": pure_colour_targets,
        "pure_colour_targets_expected": expected_totals["pure_colour_targets"],
        "pure_colour_targets_status": status(
            pure_colour_targets,
            expected_totals["pure_colour_targets"]
        ),

        "mixed_targets": mixed_targets,
        "mixed_targets_expected": expected_totals["mixed_targets"],
        "mixed_targets_status": status(
            mixed_targets,
            expected_totals["mixed_targets"]
        ),

        "all_targets": all_targets,
        "all_targets_expected": expected_totals["all_targets"],
        "all_targets_status": status(
            all_targets,
            expected_totals["all_targets"]
        ),

        "pure_shape_cues": pure_shape_cues,
        "pure_shape_cues_expected": expected_totals["pure_shape_cues"],
        "pure_shape_cues_status": status(
            pure_shape_cues,
            expected_totals["pure_shape_cues"]
        ),

        "pure_colour_cues": pure_colour_cues,
        "pure_colour_cues_expected": expected_totals["pure_colour_cues"],
        "pure_colour_cues_status": status(
            pure_colour_cues,
            expected_totals["pure_colour_cues"]
        ),

        "mixed_cues": mixed_cues,
        "mixed_cues_expected": expected_totals["mixed_cues"],
        "mixed_cues_status": status(
            mixed_cues,
            expected_totals["mixed_cues"]
        ),

        "all_cues": all_cues,
        "all_cues_expected": expected_totals["all_cues"],
        "all_cues_status": status(
            all_cues,
            expected_totals["all_cues"]
        ),
    }

    summary_rows.append(summary)

# =========================================================
# SAVE OUTPUTS
# =========================================================

marker_df = pd.DataFrame(marker_rows)
summary_df = pd.DataFrame(summary_rows)

marker_out = OUT_DIR / "marker_counts_by_participant.csv"
summary_out = OUT_DIR / "marker_verification_summary.csv"

marker_df.to_csv(marker_out, index=False)
summary_df.to_csv(summary_out, index=False)

print("\n" + "=" * 70)
print("Done.")
print(f"Saved detailed marker counts to: {marker_out}")
print(f"Saved summary verification to: {summary_out}")

# =========================================================
# PRINT PROBLEMS
# =========================================================

problem_cols = [c for c in summary_df.columns if c.endswith("_status")]

problems = summary_df[
    summary_df[problem_cols].apply(
        lambda row: any(x != "OK" for x in row),
        axis=1
    )
]

print("\nParticipants with possible issues:")

if problems.empty:
    print("No marker count issues detected.")
else:
    print(problems[["participant", "file"] + problem_cols])
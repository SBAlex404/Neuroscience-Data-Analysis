# Neuroscience-Data-Analysis
# EEG Time-Frequency Analysis and Visualisation

## Overview

This repository contains Python scripts developed as part of my MSc research in Human Factors & Engineering Psychology at the University of Twente. The research investigates neural oscillatory activity associated with cognitive control during task switching.

The primary purpose of the repository is to demonstrate practical experience in analysing human EEG data, implementing signal-processing workflows, and generating reproducible research visualisations.

The analysis was conducted using **Python and MNE-Python**, alongside NumPy, Pandas and Matplotlib.

## Research Context

The underlying research examines cognitive control during task-switching experiments, focusing on theta-band activity (4–8 Hz) and its temporal and spatial characteristics.

EEG data were collected during an experimental task involving shape and colour judgements under pure-task and mixed-task conditions.

The scripts included here focus on target-locked EEG activity and the extraction and visualisation of time-frequency information.

## Repository Contents

| Script | Description |
|---|---|
| `08_FCz_theta_TFR_and_plots.py` | Performs theta-band time-frequency analysis, extracts activity across predefined time windows, and generates visualisations and summary outputs. |
| `theta_topographies_full_scalp.py` | Computes participant-level theta activity across the scalp, calculates grand-average topographies, and generates individual and combined topographical figures. |

### Main Analytical Procedures

The analysis workflow includes:

- EEG epoch loading and handling using MNE-Python.
- Selection of EEG channels and regions of interest.
- Time-frequency decomposition using Morlet wavelets.
- Analysis of theta activity in the 4–8 Hz frequency range.
- Baseline correction and extraction of predefined post-stimulus time windows.
- Participant-level averaging and grand-average analysis.
- Generation of time-frequency plots and scalp topographies.
- Export of analytical summaries and visual outputs.

## Technologies and Libraries

- **Python** – primary programming language.
- **MNE-Python** – EEG data handling and time-frequency analysis.
- **NumPy** – numerical operations and array manipulation.
- **Pandas** – data organisation and tabular output.
- **Matplotlib** – data visualisation.
- **SciPy** – scientific computing and signal-processing support.

## Example Outputs

The scripts generate visual representations of EEG theta activity, including:

- Time-frequency representations.
- Theta activity across predefined post-stimulus time windows.
- Full-scalp theta topographies.
- Combined grand-average visualisations.

Example figures can be found in the `figures/` directory.

## Running the Analysis

### Requirements

Python 3.12 or a compatible version, together with the libraries listed in `requirements.txt`.

Install the dependencies using:

```bash
pip install -r requirements.txt
```

### Data

The scripts operate on preprocessed EEG epoch files in MNE's FIF format (`.fif`).

**Note:** The original participant-level EEG datasets are not included in this repository. Access to the corresponding data files is required to reproduce the complete analysis.

Before running the scripts, update the input and output directory paths to match your local environment.

## Reproducibility and Data Handling

The repository contains analysis code rather than raw participant data. All processing and visualisation procedures are implemented in Python, allowing the analytical steps to be inspected and adapted.

The scripts were developed in the context of academic research involving human participants. Participant data and potentially identifying information are not distributed through this repository.

## Author

**Alexandru Șerban**

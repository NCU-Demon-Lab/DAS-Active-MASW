# DAS-Active-MASW
Active-source DAS data processing, surface wave analysis, phase-shift dispersion imaging, and shear-wave velocity inversion.


# DAS-Active-MASW

## 1. Overview

This repository provides a Python-based data processing framework for active-source Multichannel Analysis of Surface Waves (MASW) using Distributed Acoustic Sensing (DAS).

The framework integrates raw DAS data visualization, waveform format conversion, seismic event detection, waveform extraction, multi-shot alignment, linear stacking, frequency–velocity (FV) transformation, dispersion curve extraction, and shear-wave velocity (Vs) profile analysis.

The primary objective is to investigate the feasibility of applying DAS technology to near-surface characterization and geotechnical site investigation, with comparisons against conventional geophone measurements and borehole reference data.

## 2. Research Objectives

- Develop a systematic processing workflow for active-source DAS measurements.
- Improve seismic waveform quality through signal preprocessing, waveform alignment, and linear stacking.
- Analyze surface wave propagation characteristics using frequency–velocity transformation.
- Extract dispersion curves through automatic and interactive picking methods.
- Evaluate dispersion curve quality using signal-to-noise ratio (SNR) analysis.
- Construct 1D and pseudo-2D shear-wave velocity profiles from inversion results.
- Compare DAS-derived Vs profiles with conventional geophone measurements.
- Evaluate DAS-derived Vs estimates using borehole reference data.
- Investigate the applicability of DAS-based MASW to geotechnical site investigation.

## 3. Processing Workflow

```mermaid
flowchart TD
    A[Active-source DAS Acquisition] --> B[Raw HDF5 Data]
    B --> C[Space-Time Visualization]
    C --> D[HDF5 to SAC / SEG-Y Conversion]
    D --> E[Waveform Visualization and QC]
    E --> F[Hammer Impact Detection]
    F --> G[Seismic Event Extraction]
    G --> H[Waveform Quality Assessment]
    H --> I[Time Lag Estimation]
    I --> J[Multi-channel Waveform Alignment]
    J --> K[Linear Stacking]
    K --> L[Signal Preprocessing]
    L --> M[Wavefield Selection]
    M --> N[FV Transformation]
    N --> O[Dispersion Curve Picking]
    O --> P[SNR Quality Assessment]
    P --> Q[Dispersion Curve Export]
    Q --> R[External Vs Inversion]
    R --> S[1D Vs Profiling]
    R --> T[Pseudo-2D Vs Profiling]
    S --> U[Geophone and Borehole Comparison]
    T --> U
    U --> V[Site Investigation Evaluation]
```

## 4. Repository Structure

```text
DAS-Active-MASW/
├── 01.spacetime.py
├── 02.hdf52SAC_all_folder.py
├── 03.sacplotter.py
├── 04.Auto_cut_sac.py
├── 04.CC_linear_stack_multiline.py
├── 05.FV.py
├── 06_Vs.py
└── README.md
```

## 5. Script Descriptions

### 5.1 Space-Time Visualization

**Script:** `01.spacetime.py`

Visualizes raw DAS measurements and provides interactive tools for identifying seismic events in the time–space domain.

Main features:

- Automatic HDF5 dataset detection.
- Support for ONYX DAS data formats.
- Automatic acquisition metadata extraction.
- Customizable channel and time ranges.
- UTC to Taiwan local time (UTC+8) conversion.
- Data downsampling and amplitude normalization.
- Space-time waterfall visualization.
- Sequential and individual file inspection.
- Multi-file data merging.
- Interactive seismic event time selection.

### 5.2 HDF5 to SAC and SEG-Y Conversion

**Script:** `02.hdf52SAC_all_folder.py`

Converts raw ONYX DAS HDF5 measurements into seismic waveform formats for subsequent processing.

Main features:

- Batch processing of HDF5 files.
- Automatic acquisition metadata extraction.
- Customizable channel and time window extraction.
- Optical phase-to-strain conversion.
- Strain-to-strain-rate conversion.
- Automatic identification of input measurement units.
- Mean removal and non-finite value handling.
- Individual channel SAC export.
- Optional multi-channel SEG-Y export.
- Automatic output directory organization.

### 5.3 Interactive SAC Waveform Visualization

**Script:** `03.sacplotter.py`

Provides interactive seismic waveform visualization and preliminary quality control for active-source DAS measurements.

Main features:

- Automatic SAC file and directory detection.
- Parallel waveform loading.
- Channel sorting and waveform matrix construction.
- Mean removal and linear detrending.
- Configurable bandpass filtering.
- Variable-area seismic wiggle plots.
- Interactive amplitude adjustment.
- Measurement-point and shot-event navigation.
- Mouse-based channel, distance, and time identification.

Supported amplitude normalization methods:

| Method | Description |
|---|---|
| Robust | Percentile-based normalization |
| PerTrace | Individual trace normalization |
| GlobalMax | Global maximum amplitude normalization |
| AGC | Automatic gain control |
| PerTrace+Clip | Individual trace normalization with clipping |
| SpaTaper | Spatial amplitude tapering |

### 5.4 Automated Seismic Event Detection and Extraction

**Script:** `04.Auto_cut_sac.py`

Automatically detects hammer-impact events and extracts individual seismic waveform records from continuous DAS data.

Main features:

- Classic STA/LTA event detection.
- Configurable detection channels.
- Multi-channel event confirmation.
- Temporal clustering of candidate triggers.
- Configurable trigger thresholds.
- Automatic event window generation.
- Manual time window selection.
- Interactive event preview and selection.
- Parallel multi-channel waveform extraction.
- SAC and optional SEG-Y export.

### 5.5 Waveform Alignment and Linear Stacking

**Script:** `04.CC_linear_stack_multiline.py`

Aligns repeated active-source hammer impacts and performs linear stacking to enhance coherent seismic signals and suppress random noise.

Main features:

- Reference shot and channel selection.
- Mean removal and linear detrending.
- Butterworth bandpass filtering.
- Second-order sections (SOS) filtering.
- Forward-backward zero-phase filtering.
- Amplitude-ratio-based waveform quality assessment.
- Automatic rejection of unsuitable shot records.
- Amplitude-threshold-based signal onset detection.
- Cross-correlation-based fallback lag estimation.
- Multi-channel waveform alignment.
- Non-circular waveform shifting.
- Zero or NaN padding.
- Channel-by-channel linear stacking.
- Filtered and non-bandpass-filtered SAC export.
- Waveform alignment and stacking visualization.

A common time shift is applied to all channels within each accepted shot to preserve relative inter-channel arrival times.

### 5.6 Frequency–Velocity Transformation and Dispersion Analysis

**Script:** `05.FV.py`

Implements frequency–velocity transformation and dispersion curve analysis for surface wave characterization.

Main features:

- SAC waveform and COMSOL probe data loading.
- Configurable temporal and spatial analysis windows.
- Channel exclusion.
- Butterworth bandpass filtering.
- Spectral whitening.
- Hann tapering.
- One-bit normalization.
- Time-domain zero-padding.
- Interactive two-slope wavefield selection.
- Time–space wavefield masking.
- Fourier/slant-stack FV transformation.
- Phase-Shift transformation.
- Configurable wave propagation directions.
- Frequency–velocity dispersion imaging.
- Automatic dispersion curve extraction.
- Interactive manual dispersion curve picking.
- Dispersion curve interpolation.
- Frequency-dependent SNR estimation.
- Adaptive SNR quality assessment.
- Low-SNR dispersion point filtering.
- Wavelength-to-array-length reference boundaries.
- High-resolution figure export.
- Dispersion curve and spectral data export in DC and NPZ formats.

The Phase-Shift method is implemented following the surface wave analysis approach described by Park et al. (1998).

### 5.7 Shear-Wave Velocity Profiling and Validation

**Script:** `06_Vs.py`

Visualizes externally inverted shear-wave velocity models and evaluates DAS-derived Vs profiles through comparisons with conventional geophone measurements and borehole reference data.

Main features:

- Import of three-column Vs profile data.
- Depth coordinate standardization.
- 1D layered Vs profile visualization.
- DAS and Geophone profile comparison.
- Pseudo-2D Vs contour mapping.
- Cubic spatial interpolation.
- Linear spatial interpolation.
- Nearest-neighbor interpolation for missing grid values.
- Consistent velocity color scales.
- Borehole reference data parsing.
- Horizontally averaged Vs profile calculation.
- Depth matching between DAS and borehole profiles.
- Pearson correlation analysis.
- Depth-dependent velocity difference analysis.
- Statistical error assessment.
- High-resolution figure export.

Evaluation metrics include:

| Metric | Description |
|---|---|
| Pearson R | Pearson correlation coefficient |
| MAE | Mean absolute error |
| RMSE | Root mean square error |
| Bias | Mean velocity difference |
| Pass Rate | Percentage of estimates within the specified error tolerance |

## 6. Installation

### 6.1 Python Environment

Python 3.10 or later is recommended.

Create a virtual environment:

```bash
python -m venv .venv
```

Activate the environment on Windows:

```bash
.venv\Scripts\activate
```

For Linux or macOS:

```bash
source .venv/bin/activate
```

### 6.2 Required Packages

Install the required Python packages:

```bash
pip install numpy scipy matplotlib h5py obspy tqdm
```

| Package | Application |
|---|---|
| NumPy | Numerical computation and waveform processing |
| SciPy | Signal processing, interpolation, and statistical analysis |
| Matplotlib | Waveform and scientific visualization |
| h5py | HDF5 data loading |
| ObsPy | Seismic waveform processing and SAC/SEG-Y handling |
| tqdm | Processing progress indicators |

An interactive graphical environment is recommended for waveform visualization and manual dispersion curve picking.

## 7. Usage

Before running the scripts, configure the input directories, output directories, acquisition parameters, channel ranges, and processing settings within each Python file.

### Step 1. Visualize Raw DAS Data

```bash
python 01.spacetime.py
```

Inspect raw DAS measurements and identify the time ranges containing active-source seismic events.

### Step 2. Convert HDF5 Data

```bash
python 02.hdf52SAC_all_folder.py
```

Convert raw DAS measurements into individual SAC waveforms and optional SEG-Y files.

### Step 3. Inspect Seismic Waveforms

```bash
python 03.sacplotter.py
```

Inspect waveform quality, surface wave propagation, amplitude distribution, and abnormal channels.

### Step 4. Extract Hammer-Impact Events

```bash
python 04.Auto_cut_sac.py
```

Detect and extract individual hammer-impact events using STA/LTA detection or manually defined time windows.

### Step 5. Align and Stack Waveforms

```bash
python 04.CC_linear_stack_multiline.py
```

Estimate time delays, align repeated hammer-impact records, and perform linear stacking.

### Step 6. Perform Dispersion Analysis

```bash
python 05.FV.py
```

Generate FV dispersion images, extract dispersion curves, evaluate spectral SNR, and export dispersion curve files.

### Step 7. Perform External Vs Inversion

Import the extracted dispersion curves into external surface wave inversion software, such as SurfSeis, using the appropriate input format.

Export the inverted Vs models for subsequent visualization and comparison.

### Step 8. Visualize and Evaluate Vs Models

```bash
python 06_Vs.py
```

Generate 1D and pseudo-2D Vs profiles and compare DAS-derived results with geophone measurements and borehole reference data.

## 8. Processing Parameters

The following parameters can be adjusted according to acquisition geometry, instrument specifications, site conditions, and research objectives.

| Parameter | Description |
|---|---|
| Sampling Rate | Temporal sampling frequency |
| Channel Pitch | Spatial interval between DAS channels |
| Gauge Length | DAS spatial measurement length |
| Channel Range | Selected receiver channels |
| Time Window | Selected waveform duration |
| Frequency Band | Bandpass filtering frequency range |
| STA Window | Short-term averaging window |
| LTA Window | Long-term averaging window |
| Trigger Threshold | Seismic event detection threshold |
| Reference Channel | Channel used for waveform alignment |
| Reference Shot | Reference hammer-impact record |
| Amplitude Ratio | Waveform quality assessment criterion |
| Velocity Range | Phase velocity search range |
| Spatial Range | Receiver aperture used for FV analysis |
| SNR Threshold | Dispersion curve quality criterion |
| Vs Error Threshold | Borehole comparison tolerance |

## 9. Input and Output Formats

### Input Formats

| Format | Description |
|---|---|
| HDF5 (.h5) | Raw ONYX DAS measurements |
| SAC (.sac) | Individual seismic channel waveforms |
| TXT (.txt) | Vs profiles and COMSOL probe data |

### Output Formats

| Format | Description |
|---|---|
| SAC (.sac) | Converted, extracted, and stacked waveforms |
| SEG-Y (.sgy/.segy) | Multi-channel seismic waveform records |
| DC (.DC) | Extracted dispersion curves |
| NPZ (.npz) | FV spectral matrices and processing metadata |
| PNG (.png) | Scientific figures and visualization results |

## 10. Applications

This framework is intended for research applications including:

- Active-source DAS-based MASW.
- Near-surface seismic characterization.
- Surface wave propagation analysis.
- Geotechnical site investigation.
- Shear-wave velocity profiling.
- DAS and conventional geophone comparison.
- Borehole-based validation.
- Spatial characterization of subsurface velocity variations.

## 11. Limitations

- The scripts require manual configuration of input paths, output paths, and processing parameters.
- Processing parameters should be adjusted for different DAS acquisition systems and field conditions.
- Waveform alignment quality depends on reference shot and channel selection.
- Dispersion curve quality depends on acquisition geometry, receiver aperture, frequency content, and signal-to-noise ratio.
- Vs inversion is performed using external inversion software and is not directly implemented in this repository.
- Pseudo-2D Vs sections are constructed through spatial interpolation of existing velocity models rather than full 2D inversion.
- Interpolated velocity sections should be interpreted with consideration of measurement coverage and spatial resolution.
- Example parameters and embedded datasets are site-specific and may require modification before application to other sites.

## 12. References

Park, C. B., Miller, R. D., & Xia, J. (1998). Imaging dispersion curves of surface waves on multi-channel record. *SEG Technical Program Expanded Abstracts 1998*, 1377–1380.

Park, C. B., Miller, R. D., & Xia, J. (1999). Multichannel analysis of surface waves. *Geophysics, 64*(3), 800–808.

## 13. Author and Affiliation

**Author:** L.K.

**Affiliation:** Department of Civil Engineering, National Central University, Taiwan.

**Research Areas:**

- Distributed Acoustic Sensing (DAS)
- Multichannel Analysis of Surface Waves (MASW)
- Near-Surface Geophysics
- Geotechnical Site Investigation
- Seismic Signal Processing

## 14. Copyright and Usage

Copyright © 2026 L.K. All rights reserved.

This repository is developed for academic and research purposes.

Unauthorized copying, modification, redistribution, or commercial use of the source code is prohibited without prior written permission from the author.

## 15. Development Status

This repository is under active research and development. Processing algorithms, visualization tools, and evaluation methods may be updated as the research progresses.

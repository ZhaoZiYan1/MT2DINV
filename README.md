# User Guide for a New 2D Magnetotelluric Inversion Code

## Introduction

This project implements a 2D magnetotelluric (MT) resistivity inversion network based on a selective state-space model (SSM) and provides Transformer and U-Net networks for comparison. The repository also provides 2D MT forward modeling and synthetic dataset generation scripts to facilitate model training and experimental reproducibility.

## 1. Code and data availability

| Resource | Location and status |
| --- | --- |
| Source code | [GitHub repository](https://github.com/ZhaoZiYan1/MT2DINV) · [Version v1.0.0](https://github.com/ZhaoZiYan1/MT2DINV/tree/v1.0.0) |
| Validation and test datasets, field MT data, and 1D forward-validation results | [GitHub Releases — Dataset](https://github.com/ZhaoZiYan1/MT2DINV/releases/tag/Dataset) |
| Synthetic training datasets | Deposited in Science Data Bank (ScienceDB), [DOI: 10.57760/sciencedb.01g9g](https://doi.org/10.57760/sciencedb.01g9g). The DOI has not yet resolved publicly as of 23 December 2026; training-data access is pending. |
| Pretrained model checkpoints | [GitHub Releases — Pretrained Models (v1.0.0)](https://github.com/ZhaoZiYan1/MT2DINV/releases/tag/v1.0.0). Fifteen `.pth` files covering the three networks, standard TE + TM inversion, TE-only and TM-only inversion, noise robustness, and field-data inversion. |

> **Reproducibility:** Version `v1.0.0` corresponds to commit `a3ee75f`. The released test datasets and pretrained checkpoints allow inference without retraining, subject to a compatible software environment and checkpoint/data configuration. Retraining also requires the synthetic training datasets. The standard clean synthetic dataset generator, `Training_dataset/MT2D_Model.py`, was added to the `main` branch after the v1.0.0 release. See Section 8.1 for dataset generation instructions. 

**For reviewers:** To evaluate the trained models, follow Sections 3–5, then run the experiment commands in Section 6. No training dataset is needed for checkpoint-based inference.

## 2. Repository structure

```text
MT2DINV/
├── Train/
│   ├── Mamba.py                          # Selective state-space blocks
│   ├── Mamba_MT2D_Inversion.py            # MambaMT2DINV architecture
│   ├── Trans_MT2D_Inversion.py            # Transformer comparison network
│   ├── UNet_MT2D_Inversion.py             # U-Net comparison network
│   ├── Utilities.py                      # MAT loading and normalization
│   ├── Feild_TM_Data.py                   # Shared TM field-data preprocessing
│   ├── {Mamba,Trans,UNet}_MT2D_Train.py
│   ├── {Mamba,Trans,UNet}_MT2D_Predicted.py
│   ├── {Mamba,Trans,UNet}_MT2D_ModeTrain.py
│   ├── {Mamba,Trans,UNet}_MT2D_ModePredicted.py
│   ├── {Mamba,Trans,UNet}_MT2D_NoisyTrain.py
│   ├── {Mamba,Trans,UNet}_MT2D_NoisyPredicted.py
│   ├── {Mamba,Trans,UNet}_MT2D_FeildTrain.py
│   ├── {Mamba,Trans,UNet}_MT2D_FeildPredicted.py
│   ├── SSIM_Distribution_Plot.py
│   └── Export_SSIM_Advantage_Excel.py
├── Training_dataset/
│   ├── Gaussian_Random_Fields.py
│   ├── MT2D_FDM.py
│   ├── MT2D_Model.py
│   ├── MT2D_Model_Feild.py
│   ├── Generate_Noisy_Dataset.py
│   ├── Validate_Classic_1D_Models.py
│   ├── Model_Plot.py
│   ├── MT_Validation_1DForward.m
│   └── Draw_2D_ResistivityModel.m
├── Model/                               # Downloaded/generated checkpoints
├── Log/                                 # Generated training logs
├── Result/                              # Generated predictions and statistics
└── README.md
```

The brace notation represents three separate files, one for each network. `Model/`, `Log/`, and `Result/` are working directories, not bundled source folders. 

## 3. Software requirements and installation

### 3.1 Requirements

- Python 3.12 (the Python version stated in the original repository documentation).
- A CUDA-enabled NVIDIA GPU, a compatible PyTorch build, and a working `mamba_ssm` installation. MambaMT2DINV requires the official CUDA `selective_scan_fn` kernel; there is no CPU-only selective-scan fallback.
- NumPy, SciPy, Matplotlib, h5py, Ray, pandas, and openpyxl.
- MATLAB is required only for the two supplied MATLAB visualization/validation scripts. The previous documentation lists MATLAB R2023a; Python SSIM comments refer to a comparison against R2024b.
- Tecplot or Surfer may be used for additional visualization, but are not required for the Python inversion scripts.

The previous manuscript documentation lists Windows 11, and the original repository README reports an NVIDIA GeForce RTX 4080 SUPER GPU. The exact PyTorch, CUDA, Mamba, and other package versions must be recorded from the environment that produced the manuscript results; they are not pinned in the current repository. A version-locked environment file and the matching CUDA installation instructions should accompany the final reproducibility release.

### 3.2 Clone the repository

Choose one of the following options according to your workflow.

To reproduce the experiments using the version associated with the released pretrained checkpoints:

```bash
git clone --branch v1.0.0 https://github.com/ZhaoZiYan1/MT2DINV.git
cd MT2DINV
```

Alternatively, to access the latest source code, including the standard synthetic dataset generator `MT2D_Model.py`, clone the main branch:

```bash
git clone --branch main https://github.com/ZhaoZiYan1/MT2DINV.git
cd MT2DINV
```

The newly added standard synthetic dataset generator is not included in the v1.0.0 source snapshot.

Use a dedicated Python environment. Install the compatible CUDA-enabled PyTorch and `mamba-ssm` builds from the authors' tested configuration, then install the remaining dependencies:

```bash
python -m pip install numpy scipy matplotlib h5py ray pandas openpyxl
```

Check the Python/PyTorch environment and the required selective-scan import:

```bash
python --version
python -c "import torch; print('PyTorch:', torch.__version__); print('CUDA build:', torch.version.cuda); print('CUDA available:', torch.cuda.is_available())"
python -c "from mamba_ssm.ops.selective_scan_interface import selective_scan_fn; print('Selective scan import OK')"
```

A successful import is a prerequisite, not a substitute for a GPU forward-pass test.

All commands below use the repository root as the working directory unless stated otherwise.

## 4. Dataset preparation

### 4.1 Observation configurations

| Configuration | Frequencies | Observed stations | Network inputs | Output grid (depth × horizontal) |
| --- | --- | --- | --- | --- |
| Synthetic MT inversion | 31, 1000–0.01 Hz, descending | 25 | 4 channels (TE + TM), or 2 for an individual mode | 32 × 64 |
| Field-geometry synthetic training | 21, approximately 320–0.0092 Hz, descending | 21 | 2 TM channels | 32 × 32 |
| Field MT observations | 21 measured frequency values | 21 | 2 TM channels | 32 × 32 |

The standard synthetic model covers 50 km horizontally and 10 km in depth. The current field-geometry synthetic generator uses a 20 km × 5 km core with 1 km station spacing. The released field file records a 19.2 km station span (960 m spacing) and the same 21 frequency values as the inspected field-geometry noisy test dataset. The station-coordinate discrepancy should be resolved or explicitly justified before using these results as an exact survey-geometry reproduction.

The synthetic training/validation/test splits expected by the training scripts contain 10,000/1,000/1,000 samples, respectively.

The standard clean synthetic datasets can be generated using `Training_dataset/MT2D_Model.py`, available on the `main` branch. This script constructs multi-scale Gaussian random conductivity models, embeds rectangular and elliptical anomalies with a configurable probability, and calculates TE- and TM-mode MT responses.

### 4.2 Required files and download locations

Download the required MAT files into `Training_dataset/`. Extract any training-data archives so that the MAT files themselves, not the RAR archives, reside directly in this folder.

The following filename patterns describe the datasets expected by the scripts. Replace `{split}` with `Train`, `Validate`, or `Test`, and `{N}` with 10000 for training or 1000 for validation/testing.

| Dataset | Required local filename pattern | Training source | Validation / test source |
| --- | --- | --- | --- |
| Standard synthetic, clean | `{split}_MT2D_64x32_Distance(50km)_Depth(10km)_Fre31_Obs25_{N}.mat` | ScienceDB | [Validation](https://github.com/ZhaoZiYan1/MT2DINV/releases/download/Dataset/Validate_MT2D_64x32_Distance.50km._Depth.10km._Fre31_Obs25_1000.mat) / [Test](https://github.com/ZhaoZiYan1/MT2DINV/releases/download/Dataset/Test_MT2D_64x32_Distance.50km._Depth.10km._Fre31_Obs25_1000.mat) |
| Standard synthetic, 0–10% noise | `{split}_MT2D_64x32_Distance(50km)_Depth(10km)_Fre31_Obs25_{N}_Noise0-10%.mat` | ScienceDB | [Validation](https://github.com/ZhaoZiYan1/MT2DINV/releases/download/Dataset/Validate_MT2D_64x32_Distance.50km._Depth.10km._Fre31_Obs25_1000_Noise0-10.mat) / [Test](https://github.com/ZhaoZiYan1/MT2DINV/releases/download/Dataset/Test_MT2D_64x32_Distance.50km._Depth.10km._Fre31_Obs25_1000_Noise0-10.mat) |
| Field-geometry synthetic, clean | `{split}_MT2D_32x32_Fre21_Obs21_{N}.mat` | ScienceDB | [Validation](https://github.com/ZhaoZiYan1/MT2DINV/releases/download/Dataset/Validate_MT2D_32x32_Fre21_Obs21_1000.mat) / [Test](https://github.com/ZhaoZiYan1/MT2DINV/releases/download/Dataset/Test_MT2D_32x32_Fre21_Obs21_1000.mat) |
| Field-geometry synthetic, 0–5% noise | `{split}_MT2D_32x32_Fre21_Obs21_{N}_Noise0-5%.mat` | ScienceDB | [Validation](https://github.com/ZhaoZiYan1/MT2DINV/releases/download/Dataset/Validate_MT2D_32x32_Fre21_Obs21_1000_Noise0-5.mat) / [Test](https://github.com/ZhaoZiYan1/MT2DINV/releases/download/Dataset/Test_MT2D_32x32_Fre21_Obs21_1000_Noise0-5.mat) |
| Measured MT observations | `MT2D_32x32_Fre21_Obs21_FieldData.mat` | — | [Field data](https://github.com/ZhaoZiYan1/MT2DINV/releases/download/Dataset/MT2D_32x32_Fre21_Obs21_FieldData.mat) |
| 1D forward-validation results | `MT_Validation_1DForward.mat` | — | [Validation results](https://github.com/ZhaoZiYan1/MT2DINV/releases/download/Dataset/MT_Validation_1DForward.mat) |

**Important:** GitHub has changed parentheses to periods and removed percentage signs from some release asset filenames. The local training scripts use the original filenames shown in the table. Rename the downloaded MAT files accordingly. For example:

```text
Downloaded:
Test_MT2D_64x32_Distance.50km._Depth.10km._Fre31_Obs25_1000_Noise0-10.mat

Required local name:
Test_MT2D_64x32_Distance(50km)_Depth(10km)_Fre31_Obs25_1000_Noise0-10%.mat
```

Apply the same normalization to the corresponding validation file and to the field-geometry noisy files (restore the `%` before `.mat`). On Windows PowerShell, the following command renames only the affected MAT files:

```powershell
Get-ChildItem .\Training_dataset -Filter *.mat | ForEach-Object {
    $name = $_.Name.Replace('Distance.50km._Depth.10km.', 'Distance(50km)_Depth(10km)')
    $name = $name -replace '_Noise0-(5|10)\.mat$', '_Noise0-$1%.mat'
    if ($name -ne $_.Name) { Rename-Item -LiteralPath $_.FullName -NewName $name }
}
```

The original names are used to avoid changing the source scripts. Do not mix clean and noisy files, or synthetic and field observation geometries.

### 4.3 MAT data format and preprocessing

- `Rhoxy`, `Phsxy`: TE-mode apparent resistivity (Ω·m) and phase (degrees).
- `Rhoyx`, `Phsyx`: TM-mode apparent resistivity (Ω·m) and phase (degrees).
- The four-channel input sequence is `[Rhoxy, Phsxy, Rhoyx, Phsyx]`; TM-only input uses `[Rhoyx, Phsyx]`.
- Each response array has shape `(N, n_freq, n_obs)`; `sig_k` has shape `(N, nz, ny)` and stores core-region conductivity in S/m.
- `freq` contains frequencies in Hz; `obs` contains station coordinates in metres. Clean data may also include the full conductivity model, mesh nodes, and complex impedance.
- Apparent resistivity is transformed to log10; phase is retained in degrees. Conductivity targets are converted to log10 resistivity. Normalization statistics are fitted on training data only and stored in the checkpoint.
- In the field workflow, the exact frequencies are used for positional encoding in Mamba and Transformer. The field MAT file's `sig_k` is a reference model, not measured ground truth: its `replacement_info` identifies a prior U-Net checkpoint. A similarity score calculated against it is not an independent field inversion accuracy metric.

The MAT loader in `Train/Utilities.py` supports MATLAB v7-style and v7.3/HDF5 files. The noisy-data generator directly uses SciPy MAT loading.

## 5. Pretrained checkpoints and quick inference

### 5.1 Download the pretrained models

All 15 pretrained model checkpoint files are listed in [Pretrained Models (v1.0.0)](https://github.com/ZhaoZiYan1/MT2DINV/releases/tag/v1.0.0). The release also contains two automatically generated source archives, which are not model checkpoints. Download the corresponding files into `Model/` at the repository root, retaining their original names.

| Experiment | MambaMT2DINV | Transformer | U-Net |
| --- | --- | --- | --- |
| Standard synthetic (TE + TM) | [`Mamba_MT2D_Best_nz32_ny64.pth`](https://github.com/ZhaoZiYan1/MT2DINV/releases/download/v1.0.0/Mamba_MT2D_Best_nz32_ny64.pth) | [`Trans_MT2D_Best_nz32_ny64.pth`](https://github.com/ZhaoZiYan1/MT2DINV/releases/download/v1.0.0/Trans_MT2D_Best_nz32_ny64.pth) | [`UNet_MT2D_Best_nz32_ny64.pth`](https://github.com/ZhaoZiYan1/MT2DINV/releases/download/v1.0.0/UNet_MT2D_Best_nz32_ny64.pth) |
| TE-only | [`Mamba_MT2D_Best_nz32_ny64_TE.pth`](https://github.com/ZhaoZiYan1/MT2DINV/releases/download/v1.0.0/Mamba_MT2D_Best_nz32_ny64_TE.pth) | [`Trans_MT2D_Best_nz32_ny64_TE.pth`](https://github.com/ZhaoZiYan1/MT2DINV/releases/download/v1.0.0/Trans_MT2D_Best_nz32_ny64_TE.pth) | [`UNet_MT2D_Best_nz32_ny64_TE.pth`](https://github.com/ZhaoZiYan1/MT2DINV/releases/download/v1.0.0/UNet_MT2D_Best_nz32_ny64_TE.pth) |
| TM-only | [`Mamba_MT2D_Best_nz32_ny64_TM.pth`](https://github.com/ZhaoZiYan1/MT2DINV/releases/download/v1.0.0/Mamba_MT2D_Best_nz32_ny64_TM.pth) | [`Trans_MT2D_Best_nz32_ny64_TM.pth`](https://github.com/ZhaoZiYan1/MT2DINV/releases/download/v1.0.0/Trans_MT2D_Best_nz32_ny64_TM.pth) | [`UNet_MT2D_Best_nz32_ny64_TM.pth`](https://github.com/ZhaoZiYan1/MT2DINV/releases/download/v1.0.0/UNet_MT2D_Best_nz32_ny64_TM.pth) |
| Noise-trained (0–10%) | [`Mamba_MT2D_Best_nz32_ny64_Noisy.pth`](https://github.com/ZhaoZiYan1/MT2DINV/releases/download/v1.0.0/Mamba_MT2D_Best_nz32_ny64_Noisy.pth) | [`Trans_MT2D_Best_nz32_ny64_Noisy.pth`](https://github.com/ZhaoZiYan1/MT2DINV/releases/download/v1.0.0/Trans_MT2D_Best_nz32_ny64_Noisy.pth) | [`UNet_MT2D_Best_nz32_ny64_Noisy.pth`](https://github.com/ZhaoZiYan1/MT2DINV/releases/download/v1.0.0/UNet_MT2D_Best_nz32_ny64_Noisy.pth) |
| Field TM | [`MambaFeild_MT2D_Best_nz32_ny32.pth`](https://github.com/ZhaoZiYan1/MT2DINV/releases/download/v1.0.0/MambaFeild_MT2D_Best_nz32_ny32.pth) | [`TransFeild_MT2D_Best_nz32_ny32.pth`](https://github.com/ZhaoZiYan1/MT2DINV/releases/download/v1.0.0/TransFeild_MT2D_Best_nz32_ny32.pth) | [`UNetFeild_MT2D_Best_nz32_ny32.pth`](https://github.com/ZhaoZiYan1/MT2DINV/releases/download/v1.0.0/UNetFeild_MT2D_Best_nz32_ny32.pth) |

The standard synthetic checkpoints use four input channels (TE + TM, called `TEM` in the input-mode scripts). The release does not contain separately named `*_TEM.pth` checkpoints. Use the standard prediction scripts for the released combined-mode checkpoints; if a separately trained TEM checkpoint was used for a reported result, that exact checkpoint must also be supplied.

The model-loading scripts expect the checkpoint dictionary containing the network configuration, model state dictionary, and fitted input/output normalization statistics. Only load checkpoints obtained from a trusted source. Do not replace them with a raw state dictionary or recompute normalizers on the test data.

To download all 15 checkpoints using the optional GitHub CLI (from the repository root):

```bash
gh release download v1.0.0 --repo ZhaoZiYan1/MT2DINV --pattern "*.pth" --dir Model --skip-existing
```

Alternatively, click individual filenames in the table. No GitHub account is required for downloading the public assets through the web interface. GitHub also lists SHA-256 digests for the released checkpoint files.

### 5.2 Quick-start example: MambaMT2DINV synthetic inversion

After installing the software in Section 3, the following Windows PowerShell commands download the clean synthetic test dataset and Mamba checkpoint directly into the expected folders. Run them from the repository root:

```powershell
New-Item -ItemType Directory -Force -Path Model, Training_dataset | Out-Null
Invoke-WebRequest -Uri "https://github.com/ZhaoZiYan1/MT2DINV/releases/download/v1.0.0/Mamba_MT2D_Best_nz32_ny64.pth" -OutFile "Model/Mamba_MT2D_Best_nz32_ny64.pth"
Invoke-WebRequest -Uri "https://github.com/ZhaoZiYan1/MT2DINV/releases/download/Dataset/Test_MT2D_64x32_Distance.50km._Depth.10km._Fre31_Obs25_1000.mat" -OutFile "Training_dataset/Test_MT2D_64x32_Distance(50km)_Depth(10km)_Fre31_Obs25_1000.mat"
python Train/Mamba_MT2D_Predicted.py --samples 0 1 2
```

The dataset is saved with the filename expected by the Python script, so no manual renaming is needed in this example. This workflow evaluates the released test data and exports the selected sample results to the Mamba result directory; it does not retrain the model. The example sample IDs are illustrative, not a claim that these correspond to the manuscript figures.

### 5.3 Model configuration check (no dataset required for the standard dry run)

```bash
python Train/Mamba_MT2D_Train.py --dry-run
python Train/Trans_MT2D_Train.py --dry-run
python Train/UNet_MT2D_Train.py --dry-run
```

These checks construct the model and print configuration/parameter counts. They do not train or prove end-to-end inference.

### 5.4 Standard test-set inference

After placing the clean 64 × 32 test dataset and the standard checkpoints in the required directories, run:

```bash
python Train/Mamba_MT2D_Predicted.py --samples 0 1 2
python Train/Trans_MT2D_Predicted.py --samples 0 1 2
python Train/UNet_MT2D_Predicted.py --samples 0 1 2
```

All test samples are evaluated in batches; `--samples` controls the zero-based indices for exported figures and per-sample MAT files. The example indices 0, 1, and 2 are a common quick-check selection, not asserted to be the manuscript's plotted samples. Use the actual manuscript sample IDs when reproducing a particular figure.

Use `--data` and `--model` to select compatible files (a filename relative to `Training_dataset/` or `Model/`, respectively, or an absolute path). Use `--batch-size 1` for a single-sample batch timing experiment, or a fixed batch size across networks for throughput comparisons.

## 6. Training and experiment workflows

### 6.1 Standard synthetic training (optional for pretrained inference)

With the clean 64 × 32 training, validation, and test files installed:

```bash
python Train/Mamba_MT2D_Train.py
python Train/Trans_MT2D_Train.py
python Train/UNet_MT2D_Train.py
```

The common default training protocol uses AdamW, learning rate 1e-4, weight decay 1e-4, batch size 20, a maximum of 200 epochs, 5 warm-up epochs, cosine annealing, early-stopping patience 15 and minimum improvement 5e-4, and L1 plus a 0.2-weighted Sobel edge loss. NumPy and PyTorch seeds are set to 123. GPU kernels and benchmarking settings may prevent bitwise identical retraining.

The default model capacities are Mamba expansion factor 2, Transformer expansion factor 4, and U-Net base channels 32. Use the manuscript-specific configuration for each comparison.

Checkpoints are saved to `Model/`; loss logs and learning curves are saved to `Log/`.

### 6.2 Noise robustness tests

**Pretrained inference:** If the noise-trained checkpoints have been downloaded from v1.0.0, skip the following training commands and proceed directly to the noise sweep. To retrain, use the corresponding 0–10% noisy four-channel synthetic datasets:

```bash
python Train/Mamba_MT2D_NoisyTrain.py
python Train/Trans_MT2D_NoisyTrain.py
python Train/UNet_MT2D_NoisyTrain.py
```

Evaluate all three noise-trained checkpoints against the **clean** synthetic test dataset, injecting noise at prediction time:

```bash
python Train/Mamba_MT2D_NoisyPredicted.py --model Mamba_MT2D_Best_nz32_ny64_Noisy.pth --eps 0 0.01 0.03 0.05 0.10 --noise-seed 123 --samples 0 1 2
python Train/Trans_MT2D_NoisyPredicted.py --model Trans_MT2D_Best_nz32_ny64_Noisy.pth --eps 0 0.01 0.03 0.05 0.10 --noise-seed 123 --samples 0 1 2
python Train/UNet_MT2D_NoisyPredicted.py --model UNet_MT2D_Best_nz32_ny64_Noisy.pth --eps 0 0.01 0.03 0.05 0.10 --noise-seed 123 --samples 0 1 2
```

The noise standard deviation is relative to apparent resistivity in the linear domain; phase noise has standard deviation `eps/2` radians converted to degrees. Identical levels and seeds enable paired noise comparisons. Do not pass already noisy test data when testing online noise; doing so applies noise twice.

Explicit checkpoint names are intentional: the current Transformer's noisy prediction script defaults to the clean checkpoint. Use the dedicated noisy prediction scripts, not the ordinary prediction scripts, for noise-injection experiments.

Per-noise-level PNG/MAT files and multi-level `*_NoiseSweep_S123.csv` summaries are saved under the network-specific `Result/.../Noisy/` directories. Verify that every requested noise level completes and contributes a CSV row.

### 6.3 Input-mode tests (TE, TM, TE + TM)

The scripts use `TE` for TE-only, `TM` for TM-only, and `TEM` for TE + TM. The published TE and TM checkpoints can be evaluated directly using the mode-specific prediction scripts. The standard released four-channel checkpoints provide the combined-mode baseline.

Evaluate the published checkpoints on the same clean synthetic test dataset:

```bash
python Train/Mamba_MT2D_ModePredicted.py --model Mamba_MT2D_Best_nz32_ny64_TE.pth --samples 0 1 2
python Train/Mamba_MT2D_ModePredicted.py --model Mamba_MT2D_Best_nz32_ny64_TM.pth --samples 0 1 2
python Train/Trans_MT2D_ModePredicted.py --model Trans_MT2D_Best_nz32_ny64_TE.pth --samples 0 1 2
python Train/Trans_MT2D_ModePredicted.py --model Trans_MT2D_Best_nz32_ny64_TM.pth --samples 0 1 2
python Train/UNet_MT2D_ModePredicted.py --model UNet_MT2D_Best_nz32_ny64_TE.pth --samples 0 1 2
python Train/UNet_MT2D_ModePredicted.py --model UNet_MT2D_Best_nz32_ny64_TM.pth --samples 0 1 2
# Combined TE + TM (released standard four-channel checkpoints)
python Train/Mamba_MT2D_Predicted.py --samples 0 1 2
python Train/Trans_MT2D_Predicted.py --samples 0 1 2
python Train/UNet_MT2D_Predicted.py --samples 0 1 2
```

Use identical sample indices and test data across networks. The mode-specific prediction scripts recover the mode and channel selection from the checkpoint. For Mamba, a standard four-channel checkpoint without a `mode` field also defaults to `TEM` in the mode prediction loader. A separate TEM training run is not required to use the released standard four-channel model.

To retrain specific input-mode models after the clean training data are available, use the `--mode` argument. For example:

```bash
python Train/Mamba_MT2D_ModeTrain.py --mode TE
python Train/Mamba_MT2D_ModeTrain.py --mode TM
python Train/Mamba_MT2D_ModeTrain.py --mode TEM
```

Use the corresponding `Trans` or `UNet` training script for the comparison networks. A new TEM training run produces its own checkpoint; do not assume that a newly trained checkpoint and the released standard checkpoint are numerically identical.

### 6.4 Field-data inversion

The field geometry uses TM responses. In the current code, Mamba and Transformer field training scripts read the 0–5% noisy field-geometry synthetic datasets, whereas the U-Net field training script reads the clean field-geometry synthetic datasets. This difference must be reconciled with the experimental protocol before a controlled three-network comparison.

For pretrained field inference, skip the training commands below and download the three field checkpoints and the field MAT file. To retrain after the training datasets become available, the entry points are:

```bash
python Train/Mamba_MT2D_FeildTrain.py
python Train/Trans_MT2D_FeildTrain.py
python Train/UNet_MT2D_FeildTrain.py
```

Before field inference, verify the station-coordinate configuration against the released field file and use the appropriate field checkpoints. To run the workflow on the measured MT responses:

```bash
python Train/Mamba_MT2D_FeildPredicted.py --samples 0
python Train/Trans_MT2D_FeildPredicted.py --samples 0
python Train/UNet_MT2D_FeildPredicted.py --samples 0
```

These scripts use `MT2D_32x32_Fre21_Obs21_FieldData.mat` by default. The checkpoint restores the input normalizer, target normalizer, and model configuration. For evaluation against a known model, use a matching synthetic test dataset instead, e.g.:

```bash
python Train/Mamba_MT2D_FeildPredicted.py --data Test_MT2D_32x32_Fre21_Obs21_1000.mat --samples 0
```

Field outputs are saved under `Result/.../Feild/`. Field comparison plots currently evaluate against the embedded reference conductivity model; they must not be interpreted as ground-truth SSIM. An independent comparison against the conventional inversion and geological evidence requires the corresponding reference results and plot-processing steps.

## 7. SSIM evaluation and result analysis

After installing the three standard synthetic checkpoints and the clean synthetic test dataset, run:

```bash
python Train/SSIM_Distribution_Plot.py
python Train/Export_SSIM_Advantage_Excel.py
```

The first script evaluates per-sample SSIM and produces distribution/raincloud plots, summary statistics, and MAT/CSV files under `Result/`. The second exports `SSIM_Mamba_Advantage_Ranked_1000.xlsx`, including per-network SSIM values and the minimum Mamba advantage over the two comparison networks.

SSIM is computed on log10 resistivity maps using an 11 × 11 Gaussian window (sigma = 1.5), replicate padding, dynamic range L = 1, K1 = 0.01, and K2 = 0.03. The advantage criterion uses a minimum paired SSIM margin of 0.02 over both comparison networks.

## 8. Forward modeling and synthetic dataset generation

| Script | Purpose and current prerequisites |
| --- | --- |
| `Gaussian_Random_Fields.py` | Random-field model generation utility and visualization. |
| `MT2D_FDM.py` | TE/TM finite-difference forward solver; Ray-based parallel computation. This is an imported solver module, not a standalone full-dataset generator. |
| `MT2D_Model.py` | Generates standard synthetic datasets using multi-scale Gaussian random fields, rectangular and elliptical anomalies, and parallel TE/TM finite-difference forward modeling. Set the sample count, CPU count, and output path before running. |
| `MT2D_Model_Feild.py` | Generates synthetic data for the 21-frequency/21-station field geometry. Currently depends on a local frequency file and a hard-coded output path; these must be made portable before running. |
| `Generate_Noisy_Dataset.py` | Generates noisy **TM-only, field-geometry** MAT datasets from matching clean data. Does not regenerate the four-channel 31-frequency/25-station synthetic datasets. |
| `Validate_Classic_1D_Models.py` | Compares numerical responses with analytical layered-model responses. Current solver invocation requires correction to match the Ray actor interface. |
| `Model_Plot.py` | Visualizes the standard clean synthetic test models and responses; run in `Training_dataset/`. |
| `MT_Validation_1DForward.m` | Plots the released 1D forward-validation MAT results in MATLAB. |
| `Draw_2D_ResistivityModel.m` | Reads clean synthetic MAT data and exports model visualization data; set its `data_file` to the local dataset path first. |

### 8.1 Standard synthetic dataset generation

The `MT2D_Model.py` script, available on the `main` branch, generates clean synthetic MT datasets for the standard observation configuration:

- Core model domain: 50 km × 10 km.
- Core model grid: 32 × 64 (depth × horizontal).
- Observed stations: 25.
- Frequencies: 31 logarithmically spaced frequencies from 1000 to 0.01 Hz.
- Gaussian random field spectral exponents: 3, 4, 5, 6, and 7.
- Default anomaly probability: 30% per sample.
- MT responses: TE- and TM-mode apparent resistivity and phase.

Before running the script, configure `n_sample`, `num_cpus`, `anomaly_prob`, and `model_name` in the program entry point. Set the output path to a valid local directory and ensure that the sample count is divisible by the number of CPU workers.

Run the generator from the repository root:

```bash
python Training_dataset/MT2D_Model.py
```

Set the sample count to 10,000, 1,000, and 1,000 for the training, validation, and test datasets, respectively, and use the corresponding output filenames listed in Section 4.2. The generated MAT files contain conductivity models, mesh coordinates, observation configurations, complex impedances, apparent resistivities, and phases.

The default anomaly probability is applied independently to each sample; the actual proportion of anomaly-containing models may therefore vary. The NumPy random seed is commented out in the current script, so newly generated data are not guaranteed to reproduce the released datasets sample by sample.

The matching four-channel 0–10% noisy-data generator has not yet been released.

### 8.2 Field-geometry noisy dataset generation

The field-geometry noisy datasets can be regenerated from all three corresponding clean MAT files:

```bash
python Training_dataset/Generate_Noisy_Dataset.py --eps-mode uniform --eps-min 0 --eps-max 0.05 --seed 123
```

To regenerate only the test split and plot a clean/noisy comparison:

```bash
python Training_dataset/Generate_Noisy_Dataset.py --splits test --plot-sample 7
```

### 8.3 Forward modeling validation

For access to the supplied forward-validation output without rerunning the solver, open MATLAB in the `Training_dataset/` folder and run `MT_Validation_1DForward.m` with the downloaded MAT file in that folder.

## 9. Output files and result reproduction

| Experiment | Main outputs |
| --- | --- |
| Training | `Model/*.pth`, `Log/*_Loss_log.csv`, loss-curve PNG files |
| Standard inversion | Network-specific `Result/.../Methods/` PNG and MAT files |
| Noise sweep | `Result/.../Noisy/` per-level outputs and noise-sweep CSV |
| Input-mode inversion | `Result/.../Mode/{TE,TM,TEM}/` PNG and MAT files; standard combined-mode prediction uses `Result/.../Methods/` |
| Field inversion | `Result/.../Feild/` PNG and MAT files |
| SSIM comparison | `Result/SSIM_Comparison_3Networks.mat`, summary statistics and distribution plots |
| Advantage ranking | `Result/SSIM_Mamba_Advantage_Ranked_1000.xlsx` |

The figure and table numbers, corresponding zero-based test sample IDs, exact checkpoints, plotting settings, and expected numerical outputs from the manuscript should be supplied in a separate reproducibility manifest. Example commands in this README do not identify those figure-specific sample IDs. Verify the generated files and their dimensions/metrics rather than relying solely on the process exit code.

## Contact and citation

For questions about the source code or datasets, contact 18403309506@163.com or huich@ecut.edu.cn.

If you use this work, please cite the associated manuscript and the ScienceDB dataset once its final citation metadata are available. The repository is publicly accessible; a formal source-code license has not yet been included in the current snapshot.

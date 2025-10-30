# Mask-Guided Brownian Bridge

> Adapted from [https://github.com/xuekt98/BBDM](https://github.com/xuekt98/BBDM)

## Overview
This repository provides code for training and evaluating Brownian Bridge Diffusion Models, including a mask-guided variant. It has been prepared for anonymous paper submission: no machine-specific paths or identities are included.

## Environment
- Python 3.9+
- Recommended: create a virtual environment

Using conda (example):
```bash
conda env create -f environment.yml
conda activate BBDM
```

Using venv (example):
```bash
python -m venv .venv/bbdm_env
source .venv/bbdm_env/bin/activate
pip install -r requirements.txt
```

## Configuration
Config files are under `configs/`. An anonymized example is provided:
- `configs/MGBBDM-anon.yaml` — replace `./path/to/dataset` with your dataset location.

To run experiments, copy or edit one of the provided templates and set dataset/model/checkpoint paths as needed. YAML files not already tracked are ignored by default.

## Reproducibility (examples)
Training or test runs are invoked via Python entry points in this repo. Example commands:
```bash
python test_determinism.py --config configs/bbdm_determinism_test.yaml --model-type bbdm
python run_inference.py --config configs/MGBBDM-anon.yaml --data_path ./path/to/dataset --output_dir ./outputs/example
```

## Notes
- Shell scripts and notebooks are not required for submission and may be excluded locally.
- Large data, outputs, and local artifacts are ignored from version control.
- If any absolute path remains in your local copies, replace it with a relative path or a placeholder before sharing.

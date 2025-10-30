# Mask-Guided Brownian Bridge

> Adapted from [https://github.com/xuekt98/BBDM](https://github.com/xuekt98/BBDM)

## Overview
This repository provides code for training Mask-Guided Brownian Bridge Diffusion Model based on the original BBDM codebase. The objective is to simulate progression in medical images over time using mask guidance to capture pathological features. The model uses the strong deterministic and reproducable capabilities of the BBDM and extends it to faithfully produce lesion features.
Key modifications include:
- Anchoring ends of the brownian bridge formulation to the Baseline and Follow-up image.
- Auxiliary Segmentation Task using a pre-trained UNet model from the glasses repository (`pip install glasses`)
- Adaptive weighted losses to combine the Reconstruction Loss and the Segmentation Loss calculated using an F_2 loss.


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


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

## Anonymized SSH Run Commands
Example invocation for training (anonymized). Set `RESULT_PATH` and `gpu_ids` as required.
```bash
python3 main.py \
    --config configs/MGBBDM-anon.yaml \
    --train \
    --sample_at_start \
    --save_top \
    --gpu_ids 0,1,2,3 \
    --port 12355 \
    --result_path "$RESULT_PATH"
```

## Determinism Comparison
See the determinism comparison figure: [comparative_fig.png](./comparative_fig.png)

---
The figure showcases the variation in diffusion models when generation is constrained with the same input and mask guidance. The BBDM produces consistent samples (as shown in second last column of the figure) but does not capture lesion features compared to true progression (as shown in last column of the figure). The ControlNet matches anatomy but has high variation in capturing specific lesion features and the Long-MS-Diff has high fidelity to the lesion area but the anatomy variations are diffuse and random. MG-BBDM captures the specific lesion features while maintaining the fidelity and consistency of BBDM.


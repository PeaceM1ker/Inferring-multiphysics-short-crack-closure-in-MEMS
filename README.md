# Inferring multiphysics short-crack closure in MEMS

## Overview

This repository contains the code and experimental data for *Inferring multiphysics short-crack closure in MEMS*. AIM-PINN couples an attention-based neural network to the MSCG-EC crack-growth law to estimate the number of loading cycles needed to reach a given crack length in a silicon micromirror at a specified temperature and peak shear stress.

## Results

![Crack length versus loading cycles for silicon micromirrors at four temperatures and two peak shear stresses](results/eight_conditions.svg)

The points show equivalent crack lengths inferred from resonance measurements. Solid blue curves show neural network predictions, and dashed orange curves show MSCG-EC predictions. The rows correspond to peak shear stresses of 85.91 MPa (top) and 64.43 MPa (bottom). Temperature increases from 80 to 180 °C from left to right.

## Requirements

Use Python 3.11.13 in a fresh environment. [requirements.txt](requirements.txt) pins the versions of NumPy, Matplotlib and PyTorch. Training uses CUDA when available and otherwise runs on the CPU.

## Installation

Run the commands from the repository root. For the reference GPU setup, install the CUDA 12.8 build of PyTorch first. Skip this step for CPU training.

```bash
python -m pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128
```

Install the dependencies on either platform.

```bash
python -m pip install -r requirements.txt
```

## Usage

```bash
python main.py
```

Each run trains the model from scratch with seed 1234 and replaces [results/eight_conditions.svg](results/eight_conditions.svg). The reference figure was generated on an NVIDIA RTX 4060 Ti. CPU and GPU runs can sample different collocation points even with the same seed.

## Experimental data

[data/Alldata.csv](data/Alldata.csv) contains 791 observations from 16 micromirrors, two per temperature–stress condition. The supervised fit uses 578 observations at 120, 150 and 180 °C. The 213 observations at 80 °C are held out of the supervised fit for evaluation.

| Column | Quantity | Unit |
| --- | --- | --- |
| `a` | Equivalent crack length | m |
| `T` | Absolute temperature | K |
| `tau` | Peak shear stress | Pa |
| `N` | Accumulated loading cycles | cycles |

## Model and training

The [neural network](model.py) and the [physical model](physics.py) each predict the number of cycles as a function of crack length, temperature and peak shear stress. Local differential consistency compares the reciprocal slope of the neural prediction with the physical crack-growth rate. Global integral consistency compares the cycle counts obtained by integrating the physical law and the corresponding inverse crack-length estimates with the observations.

The [training schedule](train.py) comprises four stages of 200, 600, 400 and 1,200 updates, for a total of 2,400 AdamW updates with AMSGrad.

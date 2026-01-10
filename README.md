# DiffPF

Official implementation of **DiffPF: Differentiable Particle Filtering with Generative Sampling via Conditional Diffusion Models**.

## Status

This repository currently contains the **raw implementation** used for the **global localization experiment** reported in the paper.

The codebase has not yet been fully cleaned up across all experiments. Additional components, including code for other experimental settings, will be released soon.

# Overview
This folder contains the training and validation code for global localization task. 

Below is an outline of the key scripts and directories:

- `./train/train.py`: Training script for DiffPF.
- `./train/test_*.py`: Validation scripts for DiffPF.
- `./train/config/`: Configuration files for training DiffPF.
- `./train/processed_data/`: Datasets used for both training and validation.
- `./train/logs/`: Directory containing trained model checkpoints for DiffPF.
- `./train/DiffPF_train/`: Model implementation files for DiffPF.

# Getting Started
Run the commands below inside the topmost directory:
1. Set up the conda environment:
    ```bash
    conda env create -f train_environment.yml
    ```
2. Source the conda environment:
    ```
    conda activate DiffPF
    ```
3. Install the `diffusion_policy` package from this [repo](https://github.com/real-stanford/diffusion_policy) into the `Code` folders:
    ```bash
    git clone git@github.com:real-stanford/diffusion_policy.git
    pip install -e diffusion_policy/
    ```
# Training and Validating
For training, modify the configuration file in `./train/train.py` to match the 
desired training objective or model, then simply run `train.py` to start the training process.

For validating, run the test scripts found in the `./train/test_*.py` files.

To train from a existing checkpoints, Add 
```bash
    load_run: <project_name>/<log_run_name>
```
to `.yaml` config file in `./train/config/`. The `*.pth` of the file you are 
loading to be saved in this file structure and renamed to “latest”: 
```bash
   code/train/logs/<project_name>/<log_run_name>/latest.pth. 
```

# Dataset
The dataset can be download from [repo](https://github.com/tu-rbo/differentiable-particle-filters). 

The dataset should be processed into following structure using `code/ex2-global-localization/train/data_process.py`:
```
├── <dataset_name>
│   ├── <name_of_traj1>
│   │   ├── 0
│   │   ├── 1
│   │   ├── ...
│   │   ├── T-1
│   │   ├── traj_data.pkl
│   │   └── traj_data.txt
│   ├── <name_of_traj2>
│   │   ├── 0
│   │   ├── 1
│   │   ├── ...
│   │   ├── T-1
│   │   ├── traj_data.pkl
│   │   └── traj_data.txt
│   ...
└── └── <name_of_trajN>
    	├── 0
    	├── 1
    	├── ...
        ├── T-1
        ├── traj_data.pkl
        └── traj_data.txt
```  
Files `0` to `T-1` contain the high-dimensional observations (e.g.,images), while `traj_data.pkl`
and `traj_data.txt` store metadata and additional information related to the sequence.


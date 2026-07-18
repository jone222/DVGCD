# DVGCD: A Dual-View Gated Contrastive Differential Hypergraph Network for Drug-Microbe-Disease Association Prediction

This repository contains the implementation of DVGCD for drug-microbe-disease association prediction.

![DVGCD framework](assets/framework.png)

## Project layout

- `train_classification.py`: five-fold binary classification experiment, refactored from `traingrate.py`.
- `train_ranking.py`: five-fold Top-N ranking experiment for four negative-sampling scenarios, refactored from `hit3.py`.
- `dvgcd/config.py`: experiment hyperparameters and project-relative data path.
- `dvgcd/data.py`: data validation and loading.
- `dvgcd/model.py`: encoder, dual-view hypergraph network, gated fusion, and decoder.
- `dvgcd/training.py`: reproducibility, hypergraph construction, contrastive loss, and PyTorch dataset.
- `dvgcd/evaluation.py`: binary metrics, ranking metrics, and negative sampling.
- `Data/`: required input files.

## Installation

```powershell
cd DVGCD
pip install -r requirements.txt
```

Install a PyTorch build appropriate for the local CUDA version before installing `torch-geometric` when GPU execution is required. Refer to the official PyTorch and PyG installation instructions for compatible wheels.

## Run experiments

```powershell
python train_classification.py
python train_ranking.py
```

Both entry points locate `Data/` relative to this repository, so they can be run from another working directory as well.

## Data files

`Data/` must contain:

- `adj_del_4mic_myid.txt`
- `drug_embeddings_chemberta77M_384.npy`
- `dis_sim.txt`
- `mic_sim_NinimHMDA.txt`

`drug_smiles_270.csv` is included as source metadata for the drug representations. The training scripts consume the provided ChemBERTa embedding file directly.

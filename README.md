# Prototype-Guided Attention for Graph Neural Networks

This repository contains the implementation of **Prototype-Guided Attention (PGA)** for Graph Neural Networks, a method that constructs class prototypes from labelled data and leverages them through an attention mechanism to guide representation learning in GNNs.

## Overview

Existing GNN models typically use labels only as ground truth for supervision through loss functions, without fully exploiting the rich information embedded in labelled data. PGA addresses this by extracting class prototypes from labelled data and injecting them into the model input through an attention mechanism to guide representation learning. The resulting initial node embeddings capture both node-specific information and task-relevant information derived from class prototypes, which are then processed by subsequent GNN layers.

The PGA module is model-agnostic and can be integrated with various GNN backbones. This repository provides implementations with the following backbones:

| Model | Training script | Model file |
|-------|-----------------|------------|
| **PGA-GCN** | `train_gcn.py` | `model_gcn.py` |
| **PGA-GAT** | `train_gat.py` | `model_gat.py` |
| **PGA-GCNII** | `train_gcnii.py` | `model_gcnii.py` |
| **PGA-GCNII*** | `train_gcnii.py` | `model_gcnii.py` |

PGA-GCNII and PGA-GCNII* share the same code, controlled by the `--gcnii_variant` flag.

## Requirements

```
pip install -r requirements.txt
```

Dependencies: PyTorch, NumPy, SciPy, NetworkX, scikit-learn.

## Datasets

Experiments are conducted on six benchmark datasets: three citation network benchmarks (**Cora**, **Citeseer**, **PubMed**) and three WebKB datasets (**Cornell**, **Texas**, **Wisconsin**). The dataset files are included in the `data/` directory and `new_data/` directory, and the train/val/test split files are included in the `splits/` directory. No additional download is required.

## Usage

### Reproducing results

`run.sh` contains the commands for all four models on all six datasets with the hyperparameters reported in the paper:

```bash
bash run.sh
```


### Key hyperparameters

| Parameter | Description |
|-----------|-------------|
| `--qk_dim` | Dimension of query and key projections |
| `--v_dim` | Dimension of value projections |
| `--gnn_hidden` | Hidden dimension for GNN layers |
| `--alpha_weight` | Weight for the attention loss term |
| `--layer` | Number of GNN layers |
| `--nheads` | Number of GAT attention heads (GAT only) |
| `--gcnii_alpha` | GCNII alpha parameter (GCNII only) |
| `--gcnii_lambda` | GCNII lambda parameter (GCNII only) |
| `--gcnii_variant` | Use GCNII* variant (GCNII only) |

Each model is evaluated over 10 independent runs, and we report the average classification accuracy and the corresponding standard deviation for evaluation and comparison.

## Reference

Our implementation builds upon the open-source code from the following work:

M. Chen, Z. Wei, Z. Huang, B. Ding, and Y. Li, "Simple and deep graph convolutional networks," in *Proc. Int. Conf. Mach. Learn.*, 2020, pp. 1725–1735.
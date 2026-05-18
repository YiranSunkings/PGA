#!/bin/bash

# ============================================================
# PGA-GCN
# ============================================================

# Cora
python -u train_gcn.py --data cora --weight_decay 1e-4 --lr 1e-3 --dropout 0.4 --layer 2 --patience 60 --alpha_weight 0.8 --qk_dim 32 --v_dim 32 --gnn_hidden 64

# Citeseer
python -u train_gcn.py --data citeseer --weight_decay 1e-6 --lr 1e-3 --dropout 0.4 --layer 2 --patience 60 --alpha_weight 0.5 --qk_dim 16 --v_dim 64 --gnn_hidden 128

# PubMed
python -u train_gcn.py --data pubmed --weight_decay 1e-5 --lr 1e-2 --dropout 0.1 --layer 2 --patience 60 --alpha_weight 0.5 --qk_dim 128 --v_dim 128 --gnn_hidden 128

# Cornell
python -u train_gcn.py --data cornell --weight_decay 1e-4 --lr 1e-3 --dropout 0.5 --layer 2 --patience 60 --alpha_weight 0.5 --qk_dim 32 --v_dim 16 --gnn_hidden 64

# Texas
python -u train_gcn.py --data texas --weight_decay 1e-3 --lr 1e-2 --dropout 0.5 --layer 2 --patience 60 --alpha_weight 0.5 --qk_dim 32 --v_dim 32 --gnn_hidden 64

# Wisconsin
python -u train_gcn.py --data wisconsin --weight_decay 1e-6 --lr 1e-2 --dropout 0.7 --layer 2 --patience 60 --alpha_weight 0.5 --qk_dim 32 --v_dim 32 --gnn_hidden 64

# ============================================================
# PGA-GAT
# ============================================================

# Cora
python -u train_gat.py --data cora --weight_decay 1e-3 --lr 1e-3 --dropout 0.5 --layer 2 --patience 60 --alpha_weight 0.5 --qk_dim 32 --v_dim 32 --gnn_hidden 64 --nheads 8

# Citeseer
python -u train_gat.py --data citeseer --weight_decay 1e-5 --lr 1e-3 --dropout 0.6 --layer 2 --patience 60 --alpha_weight 0.5 --qk_dim 32 --v_dim 64 --gnn_hidden 64 --nheads 8

# PubMed
python -u train_gat.py --data pubmed --weight_decay 1e-5 --lr 1e-2 --dropout 0.3 --layer 2 --patience 60 --alpha_weight 0.5 --qk_dim 32 --v_dim 32 --gnn_hidden 32 --nheads 8

# Cornell
python -u train_gat.py --data cornell --weight_decay 1e-6 --lr 1e-3 --dropout 0.4 --layer 2 --patience 60 --alpha_weight 0.5 --qk_dim 64 --v_dim 128 --gnn_hidden 64 --nheads 8

# Texas
python -u train_gat.py --data texas --weight_decay 1e-6 --lr 1e-2 --dropout 0.6 --layer 2 --patience 60 --alpha_weight 0.8 --qk_dim 64 --v_dim 128 --gnn_hidden 64 --nheads 8

# Wisconsin
python -u train_gat.py --data wisconsin --weight_decay 1e-6 --lr 1e-2 --dropout 0.5 --layer 2 --patience 60 --alpha_weight 0.8 --qk_dim 64 --v_dim 128 --gnn_hidden 64 --nheads 8

# ============================================================
# PGA-GCNII
# ============================================================

# Cora
python -u train_gcnii.py --data cora --weight_decay 1e-4 --lr 1e-2 --dropout 0.6 --layer 64 --patience 100 --alpha_weight 0.5 --qk_dim 32 --v_dim 64 --gnn_hidden 64 --gcnii_lambda 0.5 --gcnii_alpha 0.2

# Citeseer
python -u train_gcnii.py --data citeseer --weight_decay 1e-4 --lr 1e-3 --dropout 0.7 --layer 64 --patience 100 --alpha_weight 0.5 --qk_dim 32 --v_dim 32 --gnn_hidden 64 --gcnii_lambda 0.5 --gcnii_alpha 0.5

# PubMed
python -u train_gcnii.py --data pubmed --weight_decay 1e-5 --lr 1e-2 --dropout 0.2 --layer 64 --patience 100 --alpha_weight 0.5 --qk_dim 64 --v_dim 64 --gnn_hidden 128 --gcnii_lambda 0.5 --gcnii_alpha 0.1

# Cornell
python -u train_gcnii.py --data cornell --weight_decay 1e-4 --lr 1e-2 --dropout 0.7 --layer 16 --patience 100 --alpha_weight 0.5 --qk_dim 64 --v_dim 128 --gnn_hidden 64 --gcnii_lambda 1 --gcnii_alpha 0.5

# Texas
python -u train_gcnii.py --data texas --weight_decay 1e-4 --lr 1e-2 --dropout 0.6 --layer 32 --patience 100 --alpha_weight 0.5 --qk_dim 64 --v_dim 64 --gnn_hidden 64 --gcnii_lambda 1.5 --gcnii_alpha 0.5

# Wisconsin
python -u train_gcnii.py --data wisconsin --weight_decay 5e-4 --lr 1e-2 --dropout 0.6 --layer 16 --patience 100 --alpha_weight 0.5 --qk_dim 64 --v_dim 128 --gnn_hidden 64 --gcnii_lambda 1 --gcnii_alpha 0.5

# ============================================================
# PGA-GCNII*
# ============================================================

# Cora
python -u train_gcnii.py --data cora --weight_decay 1e-4 --lr 1e-2 --dropout 0.6 --layer 64 --patience 100 --alpha_weight 0.5 --qk_dim 32 --v_dim 32 --gnn_hidden 64 --gcnii_lambda 0.5 --gcnii_alpha 0.2 --gcnii_variant

# Citeseer
python -u train_gcnii.py --data citeseer --weight_decay 1e-4 --lr 1e-3 --dropout 0.7 --layer 64 --patience 100 --alpha_weight 0.5 --qk_dim 16 --v_dim 64 --gnn_hidden 64 --gcnii_lambda 0.5 --gcnii_alpha 0.5 --gcnii_variant

# PubMed
python -u train_gcnii.py --data pubmed --weight_decay 1e-5 --lr 1e-2 --dropout 0.1 --layer 64 --patience 100 --alpha_weight 0.5 --qk_dim 64 --v_dim 128 --gnn_hidden 128 --gcnii_lambda 0.5 --gcnii_alpha 0.1 --gcnii_variant

# Cornell
python -u train_gcnii.py --data cornell --weight_decay 1e-4 --lr 1e-2 --dropout 0.6 --layer 16 --patience 100 --alpha_weight 0.2 --qk_dim 64 --v_dim 128 --gnn_hidden 64 --gcnii_lambda 1 --gcnii_alpha 0.5 --gcnii_variant

# Texas
python -u train_gcnii.py --data texas --weight_decay 1e-4 --lr 1e-2 --dropout 0.7 --layer 32 --patience 100 --alpha_weight 0.2 --qk_dim 32 --v_dim 128 --gnn_hidden 64 --gcnii_lambda 1.5 --gcnii_alpha 0.5 --gcnii_variant

# Wisconsin
python -u train_gcnii.py --data wisconsin --weight_decay 1e-4 --lr 1e-2 --dropout 0.3 --layer 16 --patience 100 --alpha_weight 0.5 --qk_dim 64 --v_dim 32 --gnn_hidden 64 --gcnii_lambda 1 --gcnii_alpha 0.5 --gcnii_variant
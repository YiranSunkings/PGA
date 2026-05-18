from __future__ import division
from __future__ import print_function

import os
import time
import random
import argparse
import uuid
from datetime import datetime

import numpy as np
import torch
import torch.nn.functional as F
import torch.optim as optim

from process import *
from utils import *
from model_gcnii import PrototypeGuidedAttentionGNN, compute_loss


# ==================== Argument Parsing ====================
parser = argparse.ArgumentParser()
parser.add_argument('--seed', type=int, default=22, help='Random seed.')
parser.add_argument('--epochs', type=int, default=1500, help='Number of epochs to train.')
parser.add_argument('--lr', type=float, default=0.01, help='Learning rate.')
parser.add_argument('--weight_decay', type=float, default=0.01, help='Weight decay (L2 regularisation).')
parser.add_argument('--layer', type=int, default=3, help='Number of GNN layers.')
parser.add_argument('--qk_dim', type=int, default=64, help='Query and key dimensions.')
parser.add_argument('--v_dim', type=int, default=64, help='Value dimensions.')
parser.add_argument('--gnn_hidden', type=int, default=64, help='GNN hidden dimensions.')
parser.add_argument('--hidden', type=int, default=None,
                    help='Set all dimensions (qk_dim, v_dim, gnn_hidden) to the same value.')
parser.add_argument('--dropout', type=float, default=0.5, help='Dropout rate.')
parser.add_argument('--patience', type=int, default=20, help='Early stopping patience.')
parser.add_argument('--data', default='cora', help='Dataset name.')
parser.add_argument('--dev', type=int, default=0, help='CUDA device ID.')
parser.add_argument('--alpha_weight', type=float, default=0.5, help='Weight for attention loss.')
parser.add_argument('--job_id', type=str, default='local', help='Job ID for naming output files.')

# GCNII-specific parameters
parser.add_argument('--gcnii_alpha', type=float, default=0.1, help='GCNII alpha parameter.')
parser.add_argument('--gcnii_lambda', type=float, default=0.5, help='GCNII lambda parameter.')
parser.add_argument('--gcnii_variant', action='store_true', default=False,
                    help='Use GCNII* variant mode.')

args = parser.parse_args()

if args.hidden is not None:
    args.qk_dim = args.hidden
    args.v_dim = args.hidden
    args.gnn_hidden = args.hidden
    print(f"Using unified hidden dimension: {args.hidden}")
else:
    print(f"Using separate dimensions: qk_dim={args.qk_dim}, v_dim={args.v_dim}, gnn_hidden={args.gnn_hidden}")

random.seed(args.seed)
np.random.seed(args.seed)
torch.manual_seed(args.seed)
torch.cuda.manual_seed(args.seed)

device = torch.device(f"cuda:{args.dev}" if torch.cuda.is_available() else "cpu")
timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
checkpt_file = f'/tmp/{timestamp}_{uuid.uuid4().hex}.pt'
print(device, checkpt_file)


def get_main_job_id():
    """Extract the main job ID (strip array task index if present)."""
    if '_' in args.job_id:
        return args.job_id.rsplit('_', 1)[0]
    return args.job_id


main_job_id = get_main_job_id()
results_job_dir = f'results/{main_job_id}'
os.makedirs(results_job_dir, exist_ok=True)


# ==================== Training / Evaluation Steps ====================

def train_step(model, optimizer, features, labels, adj, idx_train):
    """Perform a single training step."""
    model.train()
    optimizer.zero_grad()

    output, alpha, alpha_gt = model(features, adj, labels, idx_train)
    total_loss, loss_cls, loss_alpha = compute_loss(
        output, labels, alpha, alpha_gt, idx_train, alpha_weight=args.alpha_weight
    )
    acc_train = accuracy(output[idx_train], labels[idx_train].to(device))

    total_loss.backward()
    optimizer.step()

    return total_loss.item(), loss_cls.item(), loss_alpha.item(), acc_train.item()


def validate_step(model, features, labels, adj, idx_val):
    """Perform a validation step using saved prototypes."""
    model.eval()
    with torch.no_grad():
        output, alpha, _ = model(features, adj)
        loss_val = F.nll_loss(F.log_softmax(output[idx_val], dim=1), labels[idx_val].to(device))
        acc_val = accuracy(output[idx_val], labels[idx_val].to(device))
    return loss_val.item(), acc_val.item()


def test_step(model, features, labels, adj, idx_train, idx_test):
    """Load best checkpoint, save prototypes, and evaluate on test set."""
    model.load_state_dict(torch.load(checkpt_file, weights_only=True))
    model.eval()
    model.save_prototypes(features, labels, idx_train)

    with torch.no_grad():
        output, alpha, _ = model(features, adj)
        loss_test = F.nll_loss(F.log_softmax(output[idx_test], dim=1), labels[idx_test].to(device))
        acc_test = accuracy(output[idx_test], labels[idx_test].to(device))
    return loss_test.item(), acc_test.item()


# ==================== Main Training Loop ====================

train_losses = []
val_losses = []
alpha_losses = []


def train(datastr, splitstr, seed):
    """Train the model for a single run with the given data split."""
    adj, features, labels, idx_train, idx_val, idx_test, num_features, num_labels = \
        full_load_data(datastr, seed, splitstr)
    features = features.to(device)
    adj = adj.to(device)

    model = PrototypeGuidedAttentionGNN(
        in_features=num_features,
        out_features=num_labels,
        qk_dim=args.qk_dim,
        v_dim=args.v_dim,
        gnn_hidden=args.gnn_hidden,
        num_layers=args.layer,
        dropout=args.dropout,
        alpha_weight=args.alpha_weight,
        gcnii_lambda=args.gcnii_lambda,
        gcnii_alpha=args.gcnii_alpha,
        gcnii_variant=args.gcnii_variant
    ).to(device)

    global total_params
    total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    optimizer = optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    best_loss = float('inf')
    best_acc_train = 0
    best_acc_val = 0
    patience_counter = 0

    run_train_losses = []
    run_val_losses = []
    run_alpha_losses = []

    train_start_time = time.time()
    epoch_times = []

    for epoch in range(args.epochs):
        epoch_start = time.time()

        loss_train, loss_cls, loss_alpha, acc_train = train_step(
            model, optimizer, features, labels, adj, idx_train
        )

        model.eval()
        model.save_prototypes(features, labels, idx_train)
        loss_val, acc_val = validate_step(model, features, labels, adj, idx_val)

        acc_train = acc_train * 100
        acc_val = acc_val * 100

        run_train_losses.append(loss_train)
        run_val_losses.append(loss_val)
        run_alpha_losses.append(loss_alpha)

        epoch_times.append(time.time() - epoch_start)

        if epoch % 10 == 0:
            print(f'Epoch: {epoch:04d}'
                  f' | Train Loss: {loss_train:.4f} (Cls: {loss_cls:.4f}, Alpha: {loss_alpha:.4f})'
                  f'  Acc: {acc_train:.4f}'
                  f' | Val Loss: {loss_val:.4f} Acc: {acc_val:.4f}')

        if loss_val < best_loss:
            best_loss = loss_val
            best_acc_train = acc_train
            best_acc_val = acc_val
            torch.save(model.state_dict(), checkpt_file)
            patience_counter = 0
        else:
            patience_counter += 1

        if patience_counter >= args.patience:
            print(f'Early stopping at epoch {epoch}')
            break

    train_time = time.time() - train_start_time
    avg_epoch_time = sum(epoch_times) / len(epoch_times)

    print(f'Final Train Acc: {best_acc_train:.4f} | Final Val Acc: {best_acc_val:.4f}')

    test_start_time = time.time()
    loss_test, acc_test = test_step(model, features, labels, adj, idx_train, idx_test)
    test_time = time.time() - test_start_time
    acc_test = acc_test * 100
    print(f'Test Loss: {loss_test:.4f} Acc: {acc_test:.4f}')

    train_losses.append(run_train_losses)
    val_losses.append(run_val_losses)
    alpha_losses.append(run_alpha_losses)

    return acc_test, best_acc_train, best_acc_val, train_time, test_time, avg_epoch_time


# ==================== Run Experiments ====================
total_time = time.time()
acc_results = []
best_train_results = []
best_val_results = []
train_times = []
test_times = []
avg_epoch_times = []

print(f"\n{'='*80}")
print(f"Training on {args.data}")
print(f"Parameters: layers={args.layer}, qk_dim={args.qk_dim}, v_dim={args.v_dim}, "
      f"gnn_hidden={args.gnn_hidden}, alpha_weight={args.alpha_weight}")
print(f"GCNII params: lambda={args.gcnii_lambda}, alpha={args.gcnii_alpha}, variant={args.gcnii_variant}")
print(f"{'='*80}\n")

for i in range(10):
    print(f"\n{'='*80}")
    print(f"Run {i}")
    print(f"{'='*80}")

    datastr = args.data
    splitstr = f'splits/{args.data}_split_0.6_0.2_{i}.npz'
    seed = args.seed + i

    acc_test, best_train_acc, best_val_acc, train_time, test_time, avg_epoch_time = train(
        datastr, splitstr, seed
    )

    acc_results.append(acc_test)
    best_train_results.append(best_train_acc)
    best_val_results.append(best_val_acc)
    train_times.append(train_time)
    test_times.append(test_time)
    avg_epoch_times.append(avg_epoch_time)

    print(f'\nRun {i} completed: Test Acc: {acc_results[-1]:.4f} | '
          f'Train Time: {train_time:.4f}s | Test Time: {test_time:.4f}s\n')

# ==================== Summary ====================
print("\n" + "=" * 100)
print("FINAL SUMMARY")
print("=" * 100)
print(f"Model Parameters: {total_params:,}")
print(f"Dataset: {args.data}")
print(f"weight_decay: {args.weight_decay}, lr: {args.lr}, dropout: {args.dropout}, "
      f"layer: {args.layer}, patience: {args.patience}")
print(f"qk_dim: {args.qk_dim}, v_dim: {args.v_dim}, gnn_hidden: {args.gnn_hidden}, "
      f"alpha_weight: {args.alpha_weight}")
print(f"GCNII: lambda={args.gcnii_lambda}, alpha={args.gcnii_alpha}, variant={args.gcnii_variant}")
print("-" * 100)
print(f"{'Run':<5}{'Train Time (s)':<15}{'Test Time (s)':<15}{'Avg Epoch (s)':<15}"
      f"{'Train Acc (%)':<15}{'Val Acc (%)':<15}{'Test Acc (%)':<15}")
print("=" * 100)

for i in range(10):
    print(f"{i:<5}{train_times[i]:<15.4f}{test_times[i]:<15.4f}{avg_epoch_times[i]:<15.4f}"
          f"{best_train_results[i]:<15.4f}{best_val_results[i]:<15.4f}{acc_results[i]:<15.4f}")

print("=" * 100)
print(f"{'Avg':<5}{np.mean(train_times):<15.4f}{np.mean(test_times):<15.4f}"
      f"{np.mean(avg_epoch_times):<15.4f}{np.mean(best_train_results):<15.4f}"
      f"{np.mean(best_val_results):<15.4f}{np.mean(acc_results):<15.4f}")
print("=" * 100)

print(f"\nTrain Accuracy: {np.mean(best_train_results):.2f}% ± {np.std(best_train_results, ddof=1):.2f}%")
print(f"\nTest Accuracy: {np.mean(acc_results):.2f}% ± {np.std(acc_results, ddof=1):.2f}%")
print(f"Total Time: {time.time() - total_time:.2f}s")
print("=" * 100 + "\n")

results_file = f'{results_job_dir}/jobid_{args.job_id}.txt'
with open(results_file, 'w') as f:
    f.write(f"Job ID: {args.job_id}\n")
    f.write(f"Dataset: {args.data}\n")
    f.write(f"Parameters: weight_decay={args.weight_decay}, lr={args.lr}, "
            f"dropout={args.dropout}, layer={args.layer}, patience={args.patience}\n")
    f.write(f"Dimensions: qk_dim={args.qk_dim}, v_dim={args.v_dim}, gnn_hidden={args.gnn_hidden}\n")
    f.write(f"GCNII: lambda={args.gcnii_lambda}, alpha={args.gcnii_alpha}, variant={args.gcnii_variant}\n")
    f.write(f"alpha_weight: {args.alpha_weight}\n")
    f.write(f"Train Accuracy: {np.mean(best_train_results):.2f}% ± "
            f"{np.std(best_train_results, ddof=1):.2f}%\n")
    f.write(f"Test Accuracy: {np.mean(acc_results):.2f}% ± "
            f"{np.std(acc_results, ddof=1):.2f}%\n")
    f.write(f"Total Time: {time.time() - total_time:.2f}s\n")
print(f"Results saved to {results_file}")
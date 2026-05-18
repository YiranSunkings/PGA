import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.parameter import Parameter


class GATLayer(nn.Module):
    """Single-head graph attention layer."""

    def __init__(self, in_features, out_features, dropout, alpha_leaky=0.2, concat=True):
        super(GATLayer, self).__init__()
        self.dropout = dropout
        self.in_features = in_features
        self.out_features = out_features
        self.alpha_leaky = alpha_leaky
        self.concat = concat

        self.W = nn.Parameter(torch.empty(size=(in_features, out_features)))
        nn.init.xavier_uniform_(self.W.data, gain=1.414)

        self.a = nn.Parameter(torch.empty(size=(2 * out_features, 1)))
        nn.init.xavier_uniform_(self.a.data, gain=1.414)

        self.leakyrelu = nn.LeakyReLU(self.alpha_leaky)

    def forward(self, features, adj):
        Wh = torch.mm(features, self.W)
        N = Wh.size(0)

        if adj.is_sparse:
            edge_indices = adj._indices()

            Wh_src = Wh[edge_indices[0]]
            Wh_dst = Wh[edge_indices[1]]
            e_src = torch.matmul(Wh_src, self.a[:self.out_features, :]).squeeze()
            e_dst = torch.matmul(Wh_dst, self.a[self.out_features:, :]).squeeze()
            e = self.leakyrelu(e_src + e_dst)

            attention_sparse = torch.sparse_coo_tensor(
                edge_indices, e, (N, N), device=features.device
            )
            attention_sparse = torch.sparse.softmax(attention_sparse, dim=1)

            if self.training and self.dropout > 0:
                indices = attention_sparse._indices()
                values = attention_sparse._values()
                values = F.dropout(values, self.dropout, training=self.training)
                attention_sparse = torch.sparse_coo_tensor(
                    indices, values, attention_sparse.size(), device=features.device
                )

            h_prime = torch.sparse.mm(attention_sparse, Wh)
        else:
            adj_sparse = adj.to_sparse()
            return self.forward(features, adj_sparse)

        if self.concat:
            return F.elu(h_prime)
        else:
            return h_prime


class PrototypeGuidedAttentionGNN(nn.Module):
    """
    GNN with Prototype-Guided Attention (PGA) for node classification.
    Uses GAT as the backbone GNN layers.

    Args:
        in_features: Dimension of input node features.
        out_features: Number of output classes.
        qk_dim: Dimension of query and key projections.
        v_dim: Dimension of value projections.
        gnn_hidden: Hidden dimension for GNN layers.
        num_layers: Number of GNN (GAT) layers.
        dropout: Dropout rate.
        alpha_weight: Weighting coefficient for the attention loss.
        nheads: Number of attention heads in GAT layers.
    """

    def __init__(self, in_features, out_features,
                 qk_dim=64, v_dim=64, gnn_hidden=64,
                 num_layers=3, dropout=0.5, alpha_weight=0.5, nheads=8):
        super(PrototypeGuidedAttentionGNN, self).__init__()

        self.in_features = in_features
        self.qk_dim = qk_dim
        self.v_dim = v_dim
        self.gnn_hidden = gnn_hidden
        self.out_features = out_features
        self.num_layers = num_layers
        self.dropout = dropout
        self.alpha_weight = alpha_weight
        self.nheads = nheads

        # Projection matrices for prototype-guided attention
        self.W_K = nn.Linear(in_features, qk_dim)
        self.W_V = nn.Linear(in_features, v_dim)
        self.W_Q = nn.Linear(in_features, qk_dim)

        # Multi-head GAT layers
        self.gat_layers = nn.ModuleList()


        first_layer_input_dim = v_dim + out_features + in_features
        self.gat_layers.append(
            nn.ModuleList([
                GATLayer(first_layer_input_dim, gnn_hidden // nheads,
                         dropout, alpha_leaky=0.2, concat=True)
                for _ in range(nheads)
            ])
        )

        for l in range(1, num_layers):
            self.gat_layers.append(
                nn.ModuleList([
                    GATLayer(gnn_hidden, gnn_hidden // nheads,
                             dropout, alpha_leaky=0.2, concat=True)
                    for _ in range(nheads)
                ])
            )

        # Classification layer
        self.classifier = nn.Linear(gnn_hidden, out_features)

        self.reset_parameters()

    def reset_parameters(self):
        nn.init.xavier_uniform_(self.W_K.weight)
        nn.init.xavier_uniform_(self.W_V.weight)
        nn.init.xavier_uniform_(self.W_Q.weight)
        nn.init.xavier_uniform_(self.classifier.weight)

    def compute_class_prototypes(self, features, labels, idx_train):
        """
        Compute class prototype key and value vectors from labelled nodes.

        Args:
            features: [N, in_features] node feature matrix.
            labels: [N] node labels.
            idx_train: Training node indices.

        Returns:
            keys: [C, qk_dim] prototype key for each class.
            values: [C, v_dim + C] prototype value for each class.
        """
        num_classes = self.out_features
        device = features.device

        keys = torch.zeros(num_classes, self.qk_dim, device=device)
        values = torch.zeros(num_classes, self.v_dim + num_classes, device=device)

        if idx_train.dtype == torch.bool:
            idx_train_indices = torch.where(idx_train)[0]
        else:
            idx_train_indices = idx_train

        for c in range(num_classes):
            train_labels = labels[idx_train_indices]
            mask = (train_labels == c)
            idx_class_c = idx_train_indices[mask]

            if len(idx_class_c) == 0:
                continue

            features_c = features[idx_class_c]

            keys[c] = self.W_K(features_c).mean(dim=0)

            x_c = self.W_V(features_c).mean(dim=0)
            l_c = torch.zeros(num_classes, device=device)
            l_c[c] = 1.0
            values[c] = torch.cat([x_c, l_c], dim=0)

        return keys, values

    def compute_attention_weights(self, features, keys):
        """
        Compute attention weights between nodes and class prototypes.

        Args:
            features: [N, in_features] node feature matrix.
            keys: [C, qk_dim] prototype keys.

        Returns:
            alpha: [N, C] attention weights.
        """
        queries = self.W_Q(features)
        scores = torch.mm(queries, keys.t())
        alpha = F.softmax(scores, dim=1)
        return alpha

    def compute_ground_truth_attention(self, labels, idx_train, num_nodes):
        """
        Construct ground-truth attention weights for training nodes.

        Args:
            labels: [N] node labels.
            idx_train: Training node indices.
            num_nodes: Total number of nodes.

        Returns:
            alpha_gt: [N, C] ground-truth attention weights.
        """
        device = next(self.parameters()).device
        num_classes = self.out_features
        alpha_gt = torch.zeros(num_nodes, num_classes, device=device)

        if idx_train.dtype == torch.bool:
            idx_train_indices = torch.where(idx_train)[0]
        else:
            idx_train_indices = idx_train

        for idx in idx_train_indices:
            alpha_gt[idx, labels[idx].item()] = 1.0

        return alpha_gt

    def compute_initial_embeddings(self, alpha, values, features):
        """
        Compute initial node embeddings: h_i^{(0)} = [sum_c alpha_{i,c} v_c || x_i].

        Args:
            alpha: [N, C] attention weights.
            values: [C, v_dim + C] prototype values.
            features: [N, in_features] node features.

        Returns:
            h_0: [N, v_dim + C + in_features] initial embeddings.
        """
        h_prototype = torch.mm(alpha, values)
        h_0 = torch.cat([h_prototype, features], dim=1)
        return h_0

    def forward(self, features, adj, labels=None, idx_train=None):
        """
        Forward pass.

        Args:
            features: [N, in_features] node features.
            adj: [N, N] adjacency matrix.
            labels: [N] node labels.
            idx_train: Training node indices.

        Returns:
            output: [N, C] classification logits.
            alpha: [N, C] attention weights.
            alpha_gt: [N, C] ground-truth attention.
        """
        num_nodes = features.shape[0]

        if labels is not None and idx_train is not None:
            keys, values = self.compute_class_prototypes(features, labels, idx_train)
        else:
            if not hasattr(self, 'keys') or not hasattr(self, 'values'):
                raise RuntimeError(
                    "Prototypes not found. Call save_prototypes() before inference."
                )
            keys = self.keys
            values = self.values

        alpha = self.compute_attention_weights(features, keys)
        h = self.compute_initial_embeddings(alpha, values, features)

        # Multi-head GAT propagation
        h = F.dropout(h, self.dropout, training=self.training)
        for att_heads in self.gat_layers:
            h = torch.cat([att_head(h, adj) for att_head in att_heads], dim=1)
            h = F.dropout(h, self.dropout, training=self.training)

        output = self.classifier(h)

        if labels is not None and idx_train is not None:
            alpha_gt = self.compute_ground_truth_attention(labels, idx_train, num_nodes)
            return output, alpha, alpha_gt
        else:
            return output, alpha, None

    def save_prototypes(self, features, labels, idx_train):
        """Save class prototypes for inference."""
        keys, values = self.compute_class_prototypes(features, labels, idx_train)
        self.keys = keys
        self.values = values


def compute_loss(output, labels, alpha, alpha_gt, idx_train, alpha_weight=0.5):
    """
    Compute the combined loss: L = L_c + a * L_alpha.

    Args:
        output: [N, C] model logits.
        labels: [N] ground-truth labels.
        alpha: [N, C] predicted attention weights.
        alpha_gt: [N, C] ground-truth attention weights.
        idx_train: Training node indices.
        alpha_weight: Weighting coefficient for the attention loss.

    Returns:
        total_loss: Combined loss.
        loss_cls: Classification loss (cross-entropy).
        loss_alpha: Attention loss (MSE over training nodes).
    """
    num_train = idx_train.sum().item() if idx_train.dtype == torch.bool else len(idx_train)
    device = output.device

    loss_cls = F.nll_loss(
        F.log_softmax(output[idx_train], dim=1),
        labels[idx_train].to(device)
    )

    alpha_diff = alpha[idx_train] - alpha_gt[idx_train]
    loss_alpha = torch.sum(alpha_diff ** 2) / num_train

    total_loss = loss_cls + alpha_weight * loss_alpha

    return total_loss, loss_cls, loss_alpha
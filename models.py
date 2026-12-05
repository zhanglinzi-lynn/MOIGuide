"""Trainable edge–node interchange and equal-discussion consensus readout (sections 3.2–3.3)."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor, nn

from features import Snapshot


@dataclass
class Views:
    """Entity embeddings in snapshot order, and complete text and member views."""

    users: Tensor
    texts: Tensor
    groups: Tensor
    text_view: Tensor
    member_view: Tensor


def _sum_axis(matrix, axis):
    # COO tensors may have rectangular or zero-size dimensions.
    return torch.zeros(matrix.shape[axis], dtype=matrix.dtype, device=matrix.device).index_add_(
        0, matrix.indices()[axis], matrix.values()
    )


def _inverse_positive(degree, power):
    inv = torch.zeros_like(degree)
    valid = degree > 0
    inv[valid] = degree[valid].pow(-power)
    return inv


def _adjacency_operator(matrix):
    """D^-1/2 (A+I) D^-1/2, where D includes the self loop."""
    n = matrix.shape[0]
    nodes = torch.arange(n, device=matrix.device)
    indices = torch.cat((matrix.indices(), torch.stack((nodes, nodes))), dim=1)
    values = torch.cat((matrix.values(), matrix.values().new_ones(n)))
    inverse = (_sum_axis(matrix, 0) + 1).rsqrt()
    values = values * inverse[indices[0]] * inverse[indices[1]]
    return torch.sparse_coo_tensor(indices, values, matrix.shape, check_invariants=True).coalesce()


def _member_operator(user_groups, text_groups):
    """Factor S_m = QQᵀ, Q = D_v^-1/2 B D_e^-1/2; do not construct the clique projection."""
    n = user_groups.shape[0]
    indices = text_groups.indices().clone()
    indices[0] += n
    indices = torch.cat((user_groups.indices(), indices), dim=1)
    values = torch.cat((user_groups.values(), text_groups.values()))
    incidence = torch.sparse_coo_tensor(
        indices, values, (n + text_groups.shape[0], user_groups.shape[1]), check_invariants=True
    ).coalesce()
    d_v = _inverse_positive(_sum_axis(incidence, 0), 0.5)
    d_e = _inverse_positive(_sum_axis(incidence, 1), 0.5)
    row, col = incidence.indices()
    q = torch.sparse_coo_tensor(
        incidence.indices(), incidence.values() * d_v[row] * d_e[col], incidence.shape,
        check_invariants=True
    ).coalesce()
    return q, q.t().coalesce()


def _group_sums(incidence, values):
    # Rows are entities, columns are discussion groups.
    if incidence.layout == torch.strided:
        return incidence.T @ values, incidence.sum(0)
    incidence = incidence.to_sparse_coo().coalesce()
    return torch.sparse.mm(incidence.t(), values), _sum_axis(incidence, 1)


class MOIGuide(nn.Module):
    """The manuscript's three convolution views and scalar community consensus.

    The user-only ablation retains the author–thread incidence necessary for
    comparison. It conveys only profile features through the member view; no
    text/group descriptors or cross-view messages enter it. Both variants use
    the same readout and give equal weight to discussions with observed text.
    """

    def __init__(self, embedding_dim: int = 32, hidden_dim: int = 32, layers: int = 2,
                 user_only: bool = False):
        super().__init__()
        if min(embedding_dim, hidden_dim, layers) < 1:
            raise ValueError("embedding_dim, hidden_dim and layers must be positive.")
        self.embedding_dim = embedding_dim
        self.hidden_dim = hidden_dim
        self.layers = layers
        self.user_only = user_only
        self.align_users = nn.Linear(3, hidden_dim, bias=False)
        self.member_layers = nn.ModuleList(nn.Linear(hidden_dim, hidden_dim, bias=False)
                                           for _ in range(layers))
        if not user_only:
            self.align_texts = nn.Linear(2 + embedding_dim, hidden_dim, bias=False)
            self.align_groups = nn.Linear(5, hidden_dim, bias=False)
            self.text_layers = nn.ModuleList(nn.Linear(hidden_dim, hidden_dim, bias=False)
                                             for _ in range(layers))
            self.group_layers = nn.ModuleList(nn.Linear(hidden_dim, hidden_dim, bias=False)
                                              for _ in range(layers))
        # The final tanh matches the -1 to +1 human-coded stance scale.
        self.mlp = nn.Sequential(nn.Linear(hidden_dim, hidden_dim), nn.Tanh(),
                                 nn.Linear(hidden_dim, 1), nn.Tanh())

    def _to_model(self, value):
        return value.to(device=self.align_users.weight.device, dtype=self.align_users.weight.dtype)

    def encode(self, snapshot: Snapshot) -> Views:
        if snapshot.embedding_dim != self.embedding_dim:
            raise ValueError(f"Snapshot embedding width {snapshot.embedding_dim} != model width {self.embedding_dim}.")
        n, k, m = len(snapshot.user_ids), len(snapshot.thread_ids), len(snapshot.text_ids)
        u = self.align_users(self._to_model(snapshot.user_features))
        if not snapshot.has_readout:
            groups = u.new_zeros(k, self.hidden_dim)
            texts = u.new_zeros(0, self.hidden_dim)
            return Views(u, texts, groups, torch.cat((groups, texts)), torch.cat((u, texts)))

        b_u = self._to_model(snapshot.user_memberships)
        b_p = self._to_model(snapshot.text_memberships)
        q, q_transpose = _member_operator(b_u, b_p)
        if self.user_only:
            member = torch.cat((u, u.new_zeros(m, self.hidden_dim)))
            for weight in self.member_layers:
                member = torch.relu(weight(torch.sparse.mm(q, torch.sparse.mm(q_transpose, member))))
            users, texts = member[:n], member[n:]
            sums, sizes = _group_sums(b_u, users)
            groups = sums / sizes.clamp_min(1)[:, None]
            return Views(users, texts, groups, torch.cat((groups, texts)), member)

        p = self.align_texts(self._to_model(snapshot.text_features))
        g = self.align_groups(self._to_model(snapshot.group_features))
        f = self._to_model(snapshot.author_text)
        s_t = _adjacency_operator(self._to_model(snapshot.text_adjacency))
        s_g = _adjacency_operator(self._to_model(snapshot.group_adjacency))
        bu_t, bp_t = b_u.t().coalesce(), b_p.t().coalesce()
        text, member = torch.cat((g, p)), torch.cat((u, p))
        for w_t, w_m, w_g in zip(self.text_layers, self.member_layers, self.group_layers):
            group_prev, text_prev = text[:k], text[k:]
            # T_mt maps each text to its author and to itself in the member view.
            j_m = torch.cat((torch.sparse.mm(f, text_prev), text_prev))
            j_g = (torch.sparse.mm(bu_t, member[:n]) + torch.sparse.mm(bp_t, member[n:])
                   + group_prev + torch.sparse.mm(bp_t, text_prev))
            # All three products use the preceding layer, as specified in algorithm 2.
            text = torch.relu(w_t(torch.sparse.mm(s_t, text)))
            member = torch.relu(w_m(torch.sparse.mm(q, torch.sparse.mm(q_transpose, j_m))))
            g = torch.relu(w_g(torch.sparse.mm(s_g, j_g)))
        return Views(member[:n], text[k:], g, text, member)

    def readout(self, group_embeddings: Tensor, text_embeddings: Tensor,
                text_memberships: Tensor) -> Tensor:
        """Eq. (3): within-discussion text mean × group vector, then equal-weight mean/MLP."""
        if (group_embeddings.ndim != 2 or text_embeddings.ndim != 2
                or group_embeddings.shape[1] != self.hidden_dim
                or text_embeddings.shape[1] != self.hidden_dim
                or text_memberships.shape != (len(text_embeddings), len(group_embeddings))):
            raise ValueError("Incompatible groups, texts, or incidence matrix for consensus readout.")
        sums, sizes = _group_sums(text_memberships, text_embeddings)
        visible = sizes > 0
        if not visible.any():
            return group_embeddings.new_full((), float("nan"))
        means = sums[visible] / sizes[visible, None]
        pooled = (group_embeddings[visible] * means).mean(0)
        return self.mlp(pooled).squeeze(-1)

    def forward(self, snapshot: Snapshot) -> Tensor:
        if not snapshot.has_readout:
            return self.align_users.weight.new_full((), float("nan"))
        views = self.encode(snapshot)
        return self.readout(views.groups, views.texts, self._to_model(snapshot.text_memberships))

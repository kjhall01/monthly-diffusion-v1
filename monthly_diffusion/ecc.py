"""Spherical transfers and edge-conditioned convolutions.

Fixed graph indices are nonpersistent buffers. Each map has one padded table
shared by all blocks using it. Only the irregular grid-to-mesh map needs
multiple tables, grouped by incoming degree to avoid padding every node to
the size of the largest polar neighborhood.
"""

import torch
from torch import nn


class _Neighbors(nn.Module):
    """One group of targets with similar numbers of neighbors."""

    def __init__(self, edges, selected, rows, columns, degree):
        super().__init__()
        shape = (len(degree), int(degree.max()))
        sender = torch.zeros(shape, dtype=torch.long)
        attr = edges.edge_attr.new_zeros(*shape, edges.edge_attr_dim)
        valid = edges.edge_attr.new_zeros(*shape, 1)
        sender[rows, columns] = edges.sender[selected]
        attr[rows, columns] = edges.edge_attr[selected]
        valid[rows, columns] = 1
        self.register_buffer("sender", sender, persistent=False)
        self.register_buffer("attr", attr, persistent=False)
        self.register_buffer("valid", valid, persistent=False)
        inv = degree.float().reciprocal().view(1, -1, 1)
        self.register_buffer("inverse_degree", inv, persistent=False)

    def forward(self, projected, kernel, source_mask):
        values = projected[:, self.sender]
        weights = self.valid[None]
        if source_mask is not None:
            weights = weights * source_mask[:, self.sender, None]
        messages = (values * kernel(self.attr)[None] * weights).sum(dim=2)
        if source_mask is None:
            return messages * self.inverse_degree
        # Fractional ocean support changes the denominator as well as the sum.
        total = weights.sum(dim=2)
        return messages / total.masked_fill(total == 0, 1)


class Neighborhood(nn.Module):
    """Prepare the incoming edges once, preserving campaign reduction order."""

    def __init__(self, mapping, *, bucketed=False):
        super().__init__()
        edges = mapping.edge_set
        receiver = edges.receiver
        degree = torch.bincount(receiver, minlength=mapping.n_target)
        if (degree == 0).any():
            raise ValueError(f"Uncovered target in {mapping.name}")
        order = torch.argsort(receiver, stable=bucketed)
        starts = degree.cumsum(0) - degree
        slot = torch.arange(len(order)) - starts[receiver[order]]
        if bucketed:
            groups = torch.tensor([(k - 1).bit_length() for k in degree.tolist()])
        else:
            groups = torch.zeros_like(degree)

        self.tables = nn.ModuleList()
        target_order = []
        for group in groups.unique():
            ids = (groups == group).nonzero().flatten()
            rows = torch.full_like(degree, -1)
            rows[ids] = torch.arange(len(ids))
            row = rows[receiver[order]]
            keep = row >= 0
            self.tables.append(
                _Neighbors(edges, order[keep], row[keep], slot[keep], degree[ids])
            )
            target_order.append(ids)
        restore = torch.argsort(torch.cat(target_order))
        self.register_buffer("restore", restore, persistent=False)
        self.edge_channels = edges.edge_attr_dim

    def forward(self, projected, kernel, source_mask):
        parts = [table(projected, kernel, source_mask) for table in self.tables]
        if len(parts) == 1:
            return parts[0]
        return torch.cat(parts, dim=1).index_select(1, self.restore)


class ECC(nn.Module):
    """Per-channel kernels from edge geometry, followed by a neighbor mean."""

    def __init__(self, width, edge_channels, hidden, activation):
        super().__init__()
        self.source = nn.Linear(width, width)
        self.kernel = nn.Sequential(
            nn.Linear(edge_channels, hidden), activation(), nn.Linear(hidden, width)
        )
        self.output = nn.Linear(width, width)

    def forward(self, x, neighbors, source_mask, target_mask, *, skip=None):
        out = self.output(neighbors(self.source(x), self.kernel, source_mask))
        if skip is not None:
            out = skip + out
        if target_mask is not None:
            out = out.masked_fill((target_mask <= 0)[..., None], 0)
        return out


class FixedTransfer(nn.Module):
    """Local means down and barycentric interpolation up, without learned weights."""

    def __init__(self, mapping):
        super().__init__()
        self.n_target = mapping.n_target
        edges = mapping.edge_set
        sender, receiver = edges.sender, edges.receiver
        if mapping.metadata.get("kind") == "barycentric":
            weight = edges.edge_attr[:, mapping.metadata["weight_column"]].clone()
        else:
            weight = torch.ones_like(sender, dtype=torch.float32)
        total = torch.zeros(self.n_target).scatter_add_(0, receiver, weight)
        weight = weight / total[receiver].masked_fill(total[receiver] == 0, 1)
        self.register_buffer("sender", sender, persistent=False)
        self.register_buffer("receiver", receiver, persistent=False)
        self.register_buffer("weight", weight, persistent=False)
        self.register_buffer("count", total, persistent=False)

    def pool(self, values):
        """Unweighted pooling of static fields or support on a down map."""
        out = values.new_zeros(len(values), self.n_target, values.size(-1))
        index = self.receiver[None, :, None].expand(len(values), -1, values.size(-1))
        out.scatter_add_(1, index, values[:, self.sender])
        return out / self.count.to(values)[None, :, None]

    def forward(self, values, source_mask, target_mask):
        weights = self.weight.to(values)[None, :, None]
        if source_mask is not None:
            weights = weights * source_mask[:, self.sender, None].to(values)
        messages = torch.where(weights > 0, values[:, self.sender], 0) * weights
        out = values.new_zeros(len(values), self.n_target, values.size(-1))
        index = self.receiver[None, :, None].expand_as(messages)
        out.scatter_add_(1, index, messages)
        if source_mask is not None:
            total = values.new_zeros(len(values), self.n_target, 1)
            total.scatter_add_(1, index[:, :, :1], weights)
            out = out / total.masked_fill(total == 0, 1)
        if target_mask is not None:
            out = out.masked_fill((target_mask <= 0)[..., None], 0)
        return out

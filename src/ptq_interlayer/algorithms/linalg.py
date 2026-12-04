"""Small linear-algebra helpers needed by the vendored PTQ algorithms."""

import torch


def power_iteration(matrix, steps, eps=1e-12):
    """Estimate the largest eigenvalue of a symmetric matrix."""
    vector = torch.rand(matrix.shape[1], device=matrix.device)
    for _ in range(steps):
        product = torch.mv(matrix, vector)
        vector = product / (torch.norm(product) + eps)
    return torch.dot(vector, torch.mv(matrix, vector))

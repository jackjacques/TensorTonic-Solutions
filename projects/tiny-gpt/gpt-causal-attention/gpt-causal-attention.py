import math
import torch


def causal_attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> tuple:
    """
    Returns (output, weights) where each position attends only to itself and earlier positions.
    """
    q = q.to(torch.float32)
    k = k.to(torch.float32)
    v = v.to(torch.float32)
    d = q.size(-1)
    # (B, H, T, n, n)
    scores = q @ k.transpose(-2, -1) /math.sqrt(d)
    T = scores.size(-2)
    mask = torch.triu(torch.ones(T, T, device = scores.device, dtype = torch.bool), diagonal = 1)
    scores = scores.masked_fill(mask, float("-inf"))
    weights = torch.softmax(scores, dim=-1)

    output = weights @ v 
    return (output, weights)
    
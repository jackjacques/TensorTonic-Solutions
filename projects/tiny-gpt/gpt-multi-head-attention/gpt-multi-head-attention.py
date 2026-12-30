import math
import torch


def multi_head_causal_attention(x: torch.Tensor, w_qkv: torch.Tensor, b_qkv: torch.Tensor, w_proj: torch.Tensor, b_proj: torch.Tensor, heads: int) -> torch.Tensor:
    """
    Returns a (B, T, D) tensor: causal self-attention with several heads, merged and projected.
    """
    qvk = x @ w_qkv + b_qkv #shape (B, T, 3D). The queries are its first D columns, the keys the next D, the values the last D
    q, k, v = qvk.chunk(3, dim=-1)
    B, T, D = q.size(0), q.size(1), q.size(-1)
    H = heads
    h = D // H
    q = q.view(B,T,H,h).transpose(-2, -3)
    k = k.view(B,T,H,h).transpose(-2, -3)
    v = v.view(B,T,H,h).transpose(-2, -3)
    # i shape : (B, H, T, h)
    scores = q @ k.transpose(-2,-1)/ math.sqrt(h)
    T = scores.size(-2)
    mask = torch.triu(torch.ones(T, T, device=scores.device, dtype= torch.bool), diagonal=1)
    scores= scores.masked_fill(mask, float("-inf"))
    weights = torch.softmax(scores, dim=-1)
    out = weights @ v
    merged = out.transpose(-3, -2).contiguous().view(B, T, D)

    return merged @ w_proj + b_proj
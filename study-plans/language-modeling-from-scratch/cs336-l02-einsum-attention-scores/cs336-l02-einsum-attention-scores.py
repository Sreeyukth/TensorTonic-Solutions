import torch
import math

def attention_scores(q, k, num_heads):
    B, S_q, D = q.shape
    S_k = k.shape[1]
    d_h = D // num_heads
    q = q.reshape(B, S_q, num_heads, d_h)
    k = k.reshape(B, S_k, num_heads, d_h)
    scores = torch.einsum("bihd,bjhd->bhij", q, k)
    scores = scores / math.sqrt(d_h)
    return scores
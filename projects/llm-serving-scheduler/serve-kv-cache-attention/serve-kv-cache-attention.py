import math
import torch


def attend_with_cache(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor,
                      cache_k: torch.Tensor, cache_v: torch.Tensor) -> dict:
    cache_k = torch.cat([cache_k, k.unsqueeze(0)], dim=0)
    cache_v = torch.cat([cache_v, v.unsqueeze(0)], dim=0)
    scores = torch.mv(cache_k, q)
    scores = scores / math.sqrt(q.shape[0])
    weights = torch.softmax(scores, dim=0)
    output = weights @ cache_v
    return {
    "output": output,
    "cache_k": cache_k,
    "cache_v": cache_v
}

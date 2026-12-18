import torch

def scaled_dot_product_attention(Q: torch.Tensor, K: torch.Tensor, V: torch.Tensor) -> torch.Tensor:
    """
    Returns the scaled dot-product attention output.
    """
    pass
def scaled_dot_product_attention(Q: torch.Tensor, K: torch.Tensor, V:torch.Tensor) -> torch.Tensor:
    scores = Q @ K.transpose(-2, -1)
    scale = torch.sqrt(torch.tensor(K.shape[-1], dtype=Q.dtype))
    scores = scores / scale
    attention_weights = torch.softmax(scores, dim=-1)
    output = attention_weights @ V
    return output.to(torch.float32)    
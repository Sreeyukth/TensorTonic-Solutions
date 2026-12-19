import torch

def patch_embed(image: torch.Tensor, patch_size: int,
                W_proj: torch.Tensor, bias: torch.Tensor) -> torch.Tensor:
    """
    Returns patch embeddings with shape (B, N, D) and the dtype of image.
    """
    B, H, W, C = image.shape
    P = patch_size

    num_h = H // P
    num_w = W // P

    image = image[:, :num_h * P, :num_w * P, :]

    patches = image.reshape(B, num_h, P, num_w, P, C)
    patches = patches.permute(0, 1, 3, 2, 4, 5)

    patches = patches.reshape(B, num_h * num_w, P * P * C)
    embeddings = patches @ W_proj + bias

    return embeddings

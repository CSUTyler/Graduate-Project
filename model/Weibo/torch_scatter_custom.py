import torch

def scatter_mean(src: torch.Tensor,
                 index: torch.Tensor,
                 dim: int = 0,
                 dim_size: int | None = None,
                 *,
                 align_index_device: bool = True) -> torch.Tensor:
    """
    Pure-PyTorch replacement for torch_scatter.scatter_mean with optional
    automatic device alignment for index.

    Args:
        src: Tensor to reduce.
        index: Long tensor of indices (any shape broadcastable to src along `dim`).
        dim: Dimension to scatter along.
        dim_size: Output size along dim. If None, inferred as max(index)+1.
        align_index_device: If True, moves index to src.device.

    Returns:
        Tensor with reduced mean.
    """
    if align_index_device and index.device != src.device:
        index = index.to(src.device)

    if index.dtype != torch.long:
        index = index.long()

    dim = dim % src.dim()

    # Make index broadcastable to src
    # Common case: src [N, F], index [N] with dim=0 -> expand to [N, F]
    if index.dim() == 1 and src.dim() > 1:
        # Insert singleton dims after dim, then expand
        # For dim=0: index [N] -> [N, 1, 1, ...] -> expand to src shape
        view_shape = [1] * src.dim()
        view_shape[dim] = index.numel()
        index = index.view(*view_shape).expand_as(src)
    else:
        # General fallback: try to expand if already broadcastable
        if index.shape != src.shape:
            index = index.expand_as(src)

    if dim_size is None:
        dim_size = int(index.max().item()) + 1 if index.numel() > 0 else 0

    out_shape = list(src.shape)
    out_shape[dim] = dim_size

    # Sum
    out_sum = torch.zeros(out_shape, device=src.device, dtype=src.dtype)
    out_sum.scatter_add_(dim, index, src)

    # Count (float32 for stable division)
    ones = torch.ones_like(src, dtype=torch.float32, device=src.device)
    out_cnt = torch.zeros(out_shape, device=src.device, dtype=torch.float32)
    out_cnt.scatter_add_(dim, index, ones)

    # Mean (avoid div-by-zero)
    return out_sum / out_cnt.clamp_min(1.0).to(out_sum.dtype)

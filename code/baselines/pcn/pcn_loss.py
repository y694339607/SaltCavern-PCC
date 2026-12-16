# Compute bidirectional Chamfer-L1 with extension or PyTorch fallback.
import torch

try:
    from extensions.chamfer_distance.chamfer_distance import ChamferDistance
    _EXT = ChamferDistance()
    _HAS_EXT = True
except Exception:
    _HAS_EXT = False


def cd_l1(a, b):
    """Return scalar bidirectional Chamfer-L1 for batched clouds."""
    if _HAS_EXT:
        d1, d2 = _EXT(a.contiguous(), b.contiguous())
        return torch.sqrt(d1).mean() + torch.sqrt(d2).mean()
    loss = a.new_zeros(())
    for i in range(a.shape[0]):
        d = torch.cdist(a[i], b[i])
        loss = loss + d.min(dim=1)[0].mean() + d.min(dim=0)[0].mean()
    return loss / a.shape[0]


HAS_EXT = _HAS_EXT

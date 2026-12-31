"""Main training objective losses."""

from helion.losses.objectives.chunked_kl_distill_loss import ChunkedKlDistillLoss
from helion.losses.objectives.cross_entropy import CrossEntropyLoss
from helion.losses.objectives.depth_distill_loss import DepthDistillLoss
from helion.losses.objectives.fused_linear_cross_entropy import FusedLinearCrossEntropy
from helion.losses.objectives.mtp_loss import MtpLoss

__all__ = [
    "ChunkedKlDistillLoss",
    "CrossEntropyLoss",
    "DepthDistillLoss",
    "FusedLinearCrossEntropy",
    "MtpLoss",
]

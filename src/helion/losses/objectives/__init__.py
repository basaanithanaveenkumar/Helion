"""Main training objective losses."""

from helion.losses.objectives.cross_entropy import CrossEntropyLoss
from helion.losses.objectives.depth_distill_loss import DepthDistillLoss
from helion.losses.objectives.fused_linear_cross_entropy import FusedLinearCrossEntropy
from helion.losses.objectives.fused_linear_mile_loss import FusedLinearMiLeLoss
from helion.losses.objectives.fused_mtp_loss import FusedMtpLoss
from helion.losses.objectives.mile_loss import MiLeLoss
from helion.losses.objectives.mtp_loss import MtpLoss
from helion.losses.objectives.smoothed_exit_loss import SmoothedExitLoss

__all__ = [
    "CrossEntropyLoss",
    "DepthDistillLoss",
    "FusedLinearCrossEntropy",
    "FusedLinearMiLeLoss",
    "FusedMtpLoss",
    "MiLeLoss",
    "MtpLoss",
    "SmoothedExitLoss",
]

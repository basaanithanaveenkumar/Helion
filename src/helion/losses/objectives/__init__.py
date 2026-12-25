"""Main training objective losses."""

from helion.losses.objectives.cross_entropy import CrossEntropyLoss
from helion.losses.objectives.depth_distill_loss import DepthDistillLoss
from helion.losses.objectives.mtp_loss import MtpLoss

__all__ = ["CrossEntropyLoss", "DepthDistillLoss", "MtpLoss"]

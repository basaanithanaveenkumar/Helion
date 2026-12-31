"""Composite loss combinators."""

from helion.losses.composite.loop_depth_weighted_loss import LoopDepthWeightedLoss
from helion.losses.composite.mean_loss import MeanLoss
from helion.losses.composite.weighted_sum import WeightedSum

__all__ = ["LoopDepthWeightedLoss", "MeanLoss", "WeightedSum"]

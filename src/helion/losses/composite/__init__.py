"""Composite loss combinators."""

from helion.losses.composite.mean_loss import MeanLoss
from helion.losses.composite.weighted_sum import WeightedSum

__all__ = ["MeanLoss", "WeightedSum"]

"""Recurrent-depth / looped Transformer blocks."""

from helion.nn.blocks.looping.loop_conditioned_layer import LoopConditionedLayer
from helion.nn.blocks.looping.looped_core import LoopedCore

__all__ = ["LoopConditionedLayer", "LoopedCore"]

"""Layer primitives for looped / recurrent-depth Transformers."""

from helion.nn.layers.looping.concat_projection import ConcatProjection
from helion.nn.layers.looping.gated_interpolation import GatedInterpolation
from helion.nn.layers.looping.halting_gate import HaltingGate
from helion.nn.layers.looping.input_injection import InputInjection
from helion.nn.layers.looping.loop_exit_gate import LoopExitGate
from helion.nn.layers.looping.loop_modulation import LoopModulation
from helion.nn.layers.looping.loop_step_embedding import LoopStepEmbedding
from helion.nn.layers.looping.normalized_add import NormalizedAdd

__all__ = [
    "ConcatProjection",
    "GatedInterpolation",
    "HaltingGate",
    "InputInjection",
    "LoopExitGate",
    "LoopModulation",
    "LoopStepEmbedding",
    "NormalizedAdd",
]

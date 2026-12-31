"""Layer primitives for looped / recurrent-depth Transformers."""

from helion.nn.layers.looping.adaptive_delta_update import AdaptiveDeltaUpdate
from helion.nn.layers.looping.concat_projection import ConcatProjection
from helion.nn.layers.looping.entry_modulation import EntryModulation
from helion.nn.layers.looping.gated_interpolation import GatedInterpolation
from helion.nn.layers.looping.halting_gate import HaltingGate
from helion.nn.layers.looping.input_injection import InputInjection
from helion.nn.layers.looping.loop_conditioned_sublayer import LoopConditionedSublayer
from helion.nn.layers.looping.loop_conditioner import LoopConditioner
from helion.nn.layers.looping.loop_exit_gate import LoopExitGate
from helion.nn.layers.looping.loop_modulation import LoopModulation
from helion.nn.layers.looping.loop_step_embedding import LoopStepEmbedding
from helion.nn.layers.looping.normalized_add import NormalizedAdd
from helion.nn.layers.looping.scalar_input_reinjection import ScalarInputReinjection

__all__ = [
    "AdaptiveDeltaUpdate",
    "ConcatProjection",
    "EntryModulation",
    "GatedInterpolation",
    "HaltingGate",
    "InputInjection",
    "LoopConditionedSublayer",
    "LoopConditioner",
    "LoopExitGate",
    "LoopModulation",
    "LoopStepEmbedding",
    "NormalizedAdd",
    "ScalarInputReinjection",
]

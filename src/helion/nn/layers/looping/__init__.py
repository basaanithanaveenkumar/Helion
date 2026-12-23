"""Layer primitives for looped / recurrent-depth Transformers."""

from helion.nn.layers.looping.halting_gate import HaltingGate
from helion.nn.layers.looping.input_injection import InputInjection
from helion.nn.layers.looping.loop_step_embedding import LoopStepEmbedding

__all__ = ["HaltingGate", "InputInjection", "LoopStepEmbedding"]

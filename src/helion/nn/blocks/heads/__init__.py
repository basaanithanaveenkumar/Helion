"""Language model output heads."""

from helion.nn.blocks.heads.causal_lm_head import CausalLmHead
from helion.nn.blocks.heads.deepseek_mtp_head import DeepSeekMtpHead
from helion.nn.blocks.heads.deepseek_mtp_layer import DeepSeekMtpLayer
from helion.nn.blocks.heads.deepseek_mtp_stage import DeepSeekMtpStage
from helion.nn.blocks.heads.mtp_head import MtpHead
from helion.nn.blocks.heads.value_head import ValueHead

__all__ = [
    "CausalLmHead",
    "DeepSeekMtpHead",
    "DeepSeekMtpLayer",
    "DeepSeekMtpStage",
    "MtpHead",
    "ValueHead",
]

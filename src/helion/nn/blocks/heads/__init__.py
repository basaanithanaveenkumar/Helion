"""Language model output heads."""

from helion.nn.blocks.heads.causal_lm_head import CausalLmHead
from helion.nn.blocks.heads.mtp_head import MtpHead

__all__ = ["CausalLmHead", "MtpHead"]

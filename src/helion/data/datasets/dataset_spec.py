"""Validated configuration model for registered text and RL datasets."""

from typing import Any, Literal

from helion.core.strict_model import StrictModel

ComplianceTier = Literal["clean", "filter_rows", "gated", "teacher_tos"]
MessageFormat = Literal["text", "messages", "conversations", "prompt_response", "auto"]
RlCategory = Literal[
    "math_rlvr",
    "code_swe_rlvr",
    "agentic_tool_rlvr",
    "if_logic_rlvr",
    "preference_dpo",
    "reward_modeling",
    "safety_guardrail",
]
RlStreamType = Literal["rlvr", "preference", "reward_model", "safety"]


class DatasetSpec(StrictModel):
    """Schema for dataset YAML files under ``configs/data/datasets/``."""

    type: str = "hf_text"
    name: str
    hf_repo: str | None = None
    subset: str | None = None
    data_dir: str | None = None
    split: str = "train"
    text_field: str | list[str] = "text"
    builder: str | None = None
    data_files: str | list[str] | None = None
    requires_hf_token: bool = False
    domain: str = "english"
    license: str
    license_field: str | None = None
    requires_attribution: bool = False
    enabled: bool = True
    compliance_tier: ComplianceTier = "clean"
    sft_category: str | None = None
    has_thinking: bool = False
    message_format: MessageFormat = "text"
    prompt_template: str | None = None
    chat_template: str = "helion_chatml"
    enable_thinking: bool | None = None
    filters: dict[str, Any] = {}
    path: str | None = None
    rl_category: RlCategory | None = None
    rl_stream_type: RlStreamType | None = None
    prompt_field: str | None = None
    target_field: str | None = None
    chosen_field: str | None = None
    rejected_field: str | None = None
    solve_rate_field: str | None = None

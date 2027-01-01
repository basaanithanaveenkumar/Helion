"""Validated configuration model for registered text datasets."""

from typing import Any, Literal

from helion.core.strict_model import StrictModel

ComplianceTier = Literal["clean", "filter_rows", "gated", "teacher_tos"]
MessageFormat = Literal["text", "messages", "conversations", "prompt_response", "auto"]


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
    filters: dict[str, Any] = {}
    path: str | None = None

"""Unit tests for Helion's config builder and standalone YAML layer loader."""

from pathlib import Path

import pytest
import torch

from helion.core.builder import build_from_config, load_layer_from_yaml
from helion.core.errors import ConfigSchemaError, UnknownTypeError
from helion.core.registry import LAYERS, Registry
from helion.nn.layers.attention import (
    GroupedQueryAttention,
    MultiHeadLatentAttention,
    SlidingWindowAttention,
)
from helion.nn.layers.positional import RotaryEmbedding

CONFIGS_DIR = Path(__file__).resolve().parents[2] / "configs" / "layers"


class _ToyLayer:
    """Simple class for testing build_from_config with an isolated Registry."""

    def __init__(self, hidden_dim: int) -> None:
        self.hidden_dim = hidden_dim


def test_build_from_config_with_custom_registry() -> None:
    """Spec §5 (Builder): build_from_config instantiates from a custom Registry cleanly."""
    reg = Registry("custom_layers")
    reg.register("toy")(_ToyLayer)

    cfg = {"type": "toy", "hidden_dim": 64}
    built = build_from_config(cfg, registry=reg)
    assert isinstance(built, _ToyLayer)
    assert built.hidden_dim == 64
    assert cfg == {"type": "toy", "hidden_dim": 64}


def test_build_from_config_defaults_to_layers_registry() -> None:
    """Spec §5 (Builder): build_from_config uses global LAYERS registry by default."""
    rope = build_from_config({"type": "rotary_embedding", "head_dim": 16})
    gqa = build_from_config(
        {
            "type": "grouped_query_attention",
            "model_dim": 32,
            "num_heads": 4,
            "num_kv_heads": 2,
        }
    )
    assert isinstance(rope, RotaryEmbedding)
    assert isinstance(gqa, GroupedQueryAttention)
    assert "rotary_embedding" in LAYERS


@pytest.mark.parametrize(
    "bad_cfg",
    [
        {},
        {"head_dim": 16},
        {"type": 99, "head_dim": 16},
        {"type": None, "head_dim": 16},
        {"type": "rotary_embedding", "head_dim": 16, "unexpected_key": 1},
    ],
)
def test_build_from_config_malformed_or_extra_keys_raise_config_schema_error(
    bad_cfg: dict[str, object],
) -> None:
    """Spec §5 (Builder): missing/non-string type or unknown field raises ConfigSchemaError."""
    with pytest.raises(ConfigSchemaError):
        build_from_config(bad_cfg)


def test_build_from_config_unknown_type_raises_unknown_type_error() -> None:
    """Spec §5 (Builder): unregistered type name raises UnknownTypeError."""
    with pytest.raises(UnknownTypeError):
        build_from_config({"type": "missing_attention_variant"})


def test_load_all_four_layer_yamls_and_execute_forward() -> None:
    """Spec §4 & §5 (Builder): all 4 configs/layers/*.yaml load, build, and run on CPU."""
    torch.manual_seed(0)

    rope = load_layer_from_yaml(CONFIGS_DIR / "rotary_embedding.yaml")
    assert isinstance(rope, RotaryEmbedding)
    assert rope.head_dim == 32
    rope_in = torch.randn(2, 4, 6, 32)
    assert rope(rope_in).shape == (2, 4, 6, 32)

    gqa = load_layer_from_yaml(str(CONFIGS_DIR / "grouped_query_attention.yaml"))
    assert isinstance(gqa, GroupedQueryAttention)
    assert gqa.model_dim == 128
    assert gqa.num_heads == 8
    assert gqa.num_kv_heads == 2
    tokens = torch.randn(2, 6, 128)
    assert gqa(tokens)["output"].shape == (2, 6, 128)

    mla = load_layer_from_yaml(CONFIGS_DIR / "multi_head_latent_attention.yaml")
    assert isinstance(mla, MultiHeadLatentAttention)
    assert mla.model_dim == 128
    assert mla.kv_lora_rank == 32
    assert mla.q_lora_rank == 48
    mla_out = mla(tokens)
    assert mla_out["output"].shape == (2, 6, 128)
    assert mla_out["kv_latent"].shape == (2, 6, 32)

    swa = load_layer_from_yaml(CONFIGS_DIR / "sliding_window_attention.yaml")
    assert isinstance(swa, SlidingWindowAttention)
    assert swa.window_size == 4
    assert swa(tokens)["output"].shape == (2, 6, 128)


def test_load_layer_from_yaml_rejects_duplicate_keys(tmp_path: Path) -> None:
    """Spec §5 (Builder): duplicate YAML keys raise ConfigSchemaError instead of overwriting."""
    dup_yaml = tmp_path / "dup.yaml"
    dup_yaml.write_text(
        "type: rotary_embedding\nhead_dim: 16\nmax_seq_len: 128\nhead_dim: 32\n",
        encoding="utf-8",
    )
    with pytest.raises(ConfigSchemaError):
        load_layer_from_yaml(dup_yaml)


def test_load_layer_from_yaml_rejects_duplicate_type_key(tmp_path: Path) -> None:
    """Spec §5 (Builder): duplicate 'type' key in YAML raises ConfigSchemaError."""
    dup_type_yaml = tmp_path / "dup_type.yaml"
    dup_type_yaml.write_text(
        "type: rotary_embedding\ntype: rotary_embedding\nhead_dim: 16\n",
        encoding="utf-8",
    )
    with pytest.raises(ConfigSchemaError):
        load_layer_from_yaml(dup_type_yaml)


@pytest.mark.parametrize(
    "yaml_body",
    [
        "- rotary_embedding\n- 32\n",
        "just_a_scalar_string\n",
        "12345\n",
        "",
        "null\n",
    ],
)
def test_load_layer_from_yaml_rejects_non_mapping_documents(
    tmp_path: Path,
    yaml_body: str,
) -> None:
    """Spec §5 (Builder): non-mapping YAML documents raise ConfigSchemaError."""
    bad_yaml = tmp_path / "non_mapping.yaml"
    bad_yaml.write_text(yaml_body, encoding="utf-8")
    with pytest.raises(ConfigSchemaError):
        load_layer_from_yaml(bad_yaml)


def test_load_layer_from_yaml_rejects_syntax_errors_and_unknown_fields(tmp_path: Path) -> None:
    """Spec §5 (Builder): malformed YAML or extra fields raise ConfigSchemaError."""
    malformed = tmp_path / "malformed.yaml"
    malformed.write_text("type: rotary_embedding\nhead_dim: [16, 32\n", encoding="utf-8")
    with pytest.raises(ConfigSchemaError):
        load_layer_from_yaml(malformed)

    extra_field = tmp_path / "extra.yaml"
    extra_field.write_text(
        "type: rotary_embedding\nhead_dim: 16\nbogus_param: 99\n",
        encoding="utf-8",
    )
    with pytest.raises(ConfigSchemaError):
        load_layer_from_yaml(extra_field)

    unknown_type = tmp_path / "unknown_type.yaml"
    unknown_type.write_text("type: unknown_attention\nhead_dim: 16\n", encoding="utf-8")
    with pytest.raises(UnknownTypeError):
        load_layer_from_yaml(unknown_type)

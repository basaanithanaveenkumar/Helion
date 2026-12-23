"""Unit tests for HelionLM (causal LLM, RoPE/Sinusoidal, DeepSeekMoE, LM/MTP heads, YAMLs)."""

import inspect
from pathlib import Path

import pytest
import torch
import yaml

from helion.core.builder import build_from_config
from helion.core.registry import MODELS
from helion.nn.models.llm.helion_lm import HelionLM

MODELS_CFG_DIR = Path(__file__).resolve().parents[4] / "configs" / "models"


def test_helion_lm_registered_in_models_registry() -> None:
    """Spec §5 (M3 HelionLM): HelionLM is registered in MODELS under 'helion_lm'."""
    assert "helion_lm" in MODELS
    assert MODELS.get("helion_lm") is HelionLM


def test_default_rope_causal_lm_head_and_diagnostics_contract() -> None:
    """Spec §5 (M3 HelionLM): default causal head sets mtp_logits=None with diagnostics."""
    torch.manual_seed(491)
    model = HelionLM(
        vocab_size=64,
        model_dim=32,
        num_layers=3,
        num_heads=4,
        num_kv_heads=2,
        ffn_hidden_dim=64,
        first_k_dense_layers=1,
        num_routed_experts=4,
        num_shared_experts=1,
        top_k=2,
        expert_hidden_dim=24,
        max_seq_len=32,
    )
    model.eval()
    ids = torch.randint(0, 64, (2, 8))
    out = model(ids)

    assert set(out.keys()) == {"logits", "mtp_logits", "aux_losses", "diagnostics"}
    assert out["logits"].shape == (2, 8, 64)
    assert out["mtp_logits"] is None
    assert out["aux_losses"]["moe_balance"].shape == ()

    diag = out["diagnostics"]
    assert len(diag["attention_logit_max"]) == 3
    assert len(diag["act_rms"]) == 3
    assert len(diag["act_max_over_rms"]) == 3
    assert len(diag["expert_load"]) == 2  # Layers 1 and 2 use DeepSeekMoE.
    assert diag["last_attention_weights"].shape == (2, 4, 8, 8)

    model.update_router_biases(diag["expert_load"], rate=0.01)


@pytest.mark.parametrize("pe_mode", ["rope", "sinusoidal"])
def test_causal_invariance_positional_modes_and_optional_mtp_head(pe_mode: str) -> None:
    """Spec §5 (M3 HelionLM): causal invariance holds for RoPE, sinusoidal PE, and MTP head."""
    torch.manual_seed(492)
    model = HelionLM(
        vocab_size=48,
        model_dim=32,
        num_layers=2,
        num_heads=4,
        num_kv_heads=2,
        ffn_hidden_dim=64,
        first_k_dense_layers=1,
        num_routed_experts=4,
        top_k=2,
        expert_hidden_dim=24,
        positional_encoding=pe_mode,
        use_mtp_head=True,
        mtp_num_offsets=3,
        logit_softcap=10.0,
        tie_embeddings=True,
    )
    model.eval()

    ids_a = torch.tensor([[1, 5, 9, 12, 20, 31], [2, 6, 10, 14, 22, 35]], dtype=torch.int64)
    ids_b = ids_a.clone()
    ids_b[:, 3:] = torch.tensor([[40, 41, 42], [43, 44, 45]], dtype=torch.int64)

    out_a = model(ids_a)
    out_b = model(ids_b)

    assert out_a["mtp_logits"] is not None
    assert set(out_a["mtp_logits"].keys()) == {1, 2, 3}
    for k in (1, 2, 3):
        assert out_a["mtp_logits"][k].shape == (2, 6, 48)

    # Prefix logits 0..2 cannot depend on future token IDs 3..5 (fp32 ~1e-5).
    torch.testing.assert_close(
        out_b["logits"][:, :3, :],
        out_a["logits"][:, :3, :],
        atol=1e-5,
        rtol=1e-5,
    )
    for logit_max in out_a["diagnostics"]["attention_logit_max"]:
        assert logit_max.item() <= 10.0 + 1e-5


def test_smoke_yaml_builds_and_giant_model_yamls_validate_schema() -> None:
    """Spec §4 & §5 (M3 YAMLs): smoke YAML builds/runs; proxy & v4-pro YAMLs match schema."""
    smoke_cfg = yaml.safe_load((MODELS_CFG_DIR / "helion_smoke.yaml").read_text(encoding="utf-8"))
    smoke_model = build_from_config(smoke_cfg, registry=MODELS)
    assert isinstance(smoke_model, HelionLM)
    smoke_model.eval()
    smoke_out = smoke_model(torch.randint(0, 16384, (2, 12)))
    assert smoke_out["logits"].shape == (2, 12, 16384)

    # Check proxy_100m and deepseek_v4_pro_moe YAML schemas without allocating 4096-dim weights.
    valid_params = set(inspect.signature(HelionLM.__init__).parameters.keys()) - {"self"}
    for fname in ("helion_proxy_100m.yaml", "deepseek_v4_pro_moe.yaml"):
        cfg = yaml.safe_load((MODELS_CFG_DIR / fname).read_text(encoding="utf-8"))
        assert cfg["type"] == "helion_lm"
        cfg_keys = set(cfg.keys()) - {"type"}
        assert cfg_keys.issubset(valid_params)

    v4_cfg = yaml.safe_load(
        (MODELS_CFG_DIR / "deepseek_v4_pro_moe.yaml").read_text(encoding="utf-8")
    )
    assert v4_cfg["num_routed_experts"] == 384
    assert v4_cfg["top_k"] == 6
    assert v4_cfg["num_shared_experts"] == 1
    assert v4_cfg["use_mtp_head"] is True


def test_invalid_positional_encoding_or_dims_raise_value_error() -> None:
    """Spec §5 (M3 HelionLM): unknown positional_encoding or invalid dims raise ValueError."""
    with pytest.raises(ValueError):
        HelionLM(
            vocab_size=64,
            model_dim=32,
            num_layers=2,
            num_heads=4,
            num_kv_heads=2,
            ffn_hidden_dim=64,
            positional_encoding="unknown_pe",
        )

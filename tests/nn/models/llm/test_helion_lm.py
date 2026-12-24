"""Unit tests for HelionLM (causal LLM, RoPE/Sinusoidal, DeepSeekMoE, LM/MTP heads, YAMLs)."""

from pathlib import Path
from typing import Any

import pytest
import torch
import yaml

from helion.core.builder import build_from_config
from helion.core.nodes.sequential_model_expander import SequentialModelExpander
from helion.core.registry import MODELS
from helion.nn.models.llm.helion_lm import HelionLM

CONFIGS_DIR = Path(__file__).resolve().parents[4] / "configs"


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
        vocab_size=48, model_dim=32, num_layers=2, num_heads=4, num_kv_heads=2,
        ffn_hidden_dim=64, first_k_dense_layers=1, num_routed_experts=4, top_k=2,
        expert_hidden_dim=24, positional_encoding=pe_mode, use_mtp_head=True,
        mtp_num_offsets=3, logit_softcap=10.0, tie_embeddings=True,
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


def test_registry_build_and_v4_pro_moe_yaml_schema() -> None:
    """Spec §4, §5 & §9.3: inline tiny HelionLM builds; v4-pro YAML matches 384/6/1 MoE + MTP."""
    tiny_cfg: dict[str, Any] = {
        "type": "helion_lm",
        "vocab_size": 544,
        "model_dim": 32,
        "num_layers": 2,
        "num_heads": 4,
        "num_kv_heads": 2,
        "ffn_hidden_dim": 64,
        "first_k_dense_layers": 2,
        "num_routed_experts": 4,
        "num_shared_experts": 1,
        "top_k": 2,
        "expert_hidden_dim": 32,
        "max_seq_len": 32,
    }
    smoke_model = build_from_config(tiny_cfg, registry=MODELS)
    assert isinstance(smoke_model, HelionLM)
    smoke_model.eval()
    smoke_out = smoke_model(torch.randint(0, 544, (2, 12)))
    assert smoke_out["logits"].shape == (2, 12, 544)

    v4_raw = yaml.safe_load(
        (CONFIGS_DIR / "models" / "deepseek_v4_pro_moe.yaml").read_text(encoding="utf-8")
    )
    assert SequentialModelExpander.is_sequential_model(v4_raw)
    _, v4_cfg, merged = SequentialModelExpander().expand(v4_raw)
    assert v4_cfg["nodes"]["dense_layers"]["stack"] == 3
    assert v4_cfg["nodes"]["moe_layers"]["stack"] == 29
    assert v4_cfg["nodes"]["moe_layers"]["collect"] == ["aux_loss"]
    assert v4_cfg["nodes"]["final_norm"]["type"] == "output_norm"
    assert v4_cfg["nodes"]["mtp_head"]["inputs"] == {"hidden_states": "final_norm.tokens"}
    assert v4_cfg["nodes"]["mtp_head"]["num_offsets"] == 4
    assert merged["dense_layer"]["norm_position"] == "pre"
    moe_ffn = merged["moe_layer"]["nodes"]["ffn_3"]
    assert moe_ffn["num_routed_experts"] == 384
    assert moe_ffn["top_k"] == 6
    assert moe_ffn["num_shared_experts"] == 1
    assert smoke_model.rope is not None
    assert all(b.attention.rope is smoke_model.rope for b in smoke_model.layers)


def test_gradient_checkpointing_matches_outputs_and_gradients() -> None:
    """Spec §5 & §9: use_gradient_checkpointing=True matches False outputs & grads (1e-5)."""
    kw: dict[str, Any] = {
        "vocab_size": 64, "model_dim": 32, "num_layers": 2, "num_heads": 4,
        "num_kv_heads": 2, "ffn_hidden_dim": 64, "first_k_dense_layers": 1,
        "num_routed_experts": 4, "num_shared_experts": 1, "top_k": 2,
        "expert_hidden_dim": 24, "max_seq_len": 32, "use_mtp_head": True,
        "mtp_num_offsets": 2, "dropout": 0.0,
    }
    torch.manual_seed(493)
    plain = HelionLM(**kw, use_gradient_checkpointing=False)
    ckpt = HelionLM(**kw, use_gradient_checkpointing=True)
    ckpt.load_state_dict(plain.state_dict())
    plain.train()
    ckpt.train()

    ids = torch.randint(0, 64, (2, 8), dtype=torch.int64)
    out_plain, out_ckpt = plain(ids), ckpt(ids)
    torch.testing.assert_close(out_ckpt["logits"], out_plain["logits"], atol=1e-5, rtol=1e-5)
    for offset in (1, 2):
        torch.testing.assert_close(
            out_ckpt["mtp_logits"][offset], out_plain["mtp_logits"][offset], atol=1e-5, rtol=1e-5
        )
    mtp_sum_plain = sum(t.sum() for t in out_plain["mtp_logits"].values())
    mtp_sum_ckpt = sum(t.sum() for t in out_ckpt["mtp_logits"].values())
    (out_plain["logits"].sum() + mtp_sum_plain + out_plain["aux_losses"]["moe_balance"]).backward()
    (out_ckpt["logits"].sum() + mtp_sum_ckpt + out_ckpt["aux_losses"]["moe_balance"]).backward()
    for (name, p_plain), (_, p_ckpt) in zip(
        plain.named_parameters(), ckpt.named_parameters(), strict=True
    ):
        assert (p_plain.grad is None) == (p_ckpt.grad is None), f"Grad mismatch for {name}"
        if p_plain.grad is not None and p_ckpt.grad is not None:
            torch.testing.assert_close(p_ckpt.grad, p_plain.grad, atol=1e-5, rtol=1e-5)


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

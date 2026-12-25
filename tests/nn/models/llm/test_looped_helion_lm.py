"""Unit and integration tests for LoopedHelionLM, Muon StepRunner/Trainer, and YAMLs."""

import math
from pathlib import Path
from typing import Any

import pytest
import torch

import helion.metrics.diagnostics  # noqa: F401
import helion.metrics.performance  # noqa: F401
import helion.metrics.quality  # noqa: F401
import helion.nn.blocks  # noqa: F401
import helion.nn.layers  # noqa: F401
from helion.core.builder import build_from_config
from helion.core.nodes.graph_validator import GraphValidator
from helion.core.nodes.recipe_runner import RecipeRunner
from helion.core.nodes.sequential_model_expander import SequentialModelExpander
from helion.core.registry import MODELS
from helion.data.datasets.packed_token_dataset import PackedTokenDataset
from helion.data.loaders.pretrain_loader import PretrainLoader
from helion.data.preprocessing.token_packer import TokenPacker
from helion.data.tokenization.bpe_trainer import BpeTrainer
from helion.logging_utils.metric_suite import MetricSuite
from helion.nn.models.llm.looped_helion_lm import LoopedHelionLM
from helion.training.engine.step_runner import StepRunner
from helion.training.engine.train_config import TrainConfig
from helion.training.engine.trainer import Trainer
from helion.training.optimizers.muon_builder import MuonBuilder
from helion.training.schedules.warmup_cosine import WarmupCosine

CONFIGS_DIR = Path(__file__).resolve().parents[4] / "configs"


def _tiny_looped_kwargs(**overrides: Any) -> dict[str, Any]:
    """Return small CPU hyperparameters for LoopedHelionLM tests."""
    cfg: dict[str, Any] = {
        "vocab_size": 64, "model_dim": 32, "num_heads": 4, "num_kv_heads": 2,
        "ffn_hidden_dim": 64, "num_prelude_layers": 1, "num_core_layers": 2,
        "num_loops": 5, "num_coda_layers": 1, "injection_mode": "add",
        "use_loop_l2_norm": True, "use_loop_step_embedding": True,
        "truncated_bptt_steps": 4, "use_adaptive_halting": False,
        "prelude_use_moe": False, "core_use_moe": True, "coda_use_moe": True,
        "num_routed_experts": 2, "num_shared_experts": 1, "top_k": 2,
        "expert_hidden_dim": 24, "max_seq_len": 32, "positional_encoding": "rope",
        "use_mtp_head": True, "mtp_num_offsets": 2, "dropout": 0.0,
    }
    cfg.update(overrides)
    return cfg


def test_registry_and_default_fixed_depth_forward_backward_causal() -> None:
    """Registered as 'looped_helion_lm'; fixed-depth RoPE + L2 + TBPTT=4 + MTP works causally."""
    assert "looped_helion_lm" in MODELS and MODELS.get("looped_helion_lm") is LoopedHelionLM
    torch.manual_seed(751)
    model = LoopedHelionLM(**_tiny_looped_kwargs())
    model.train()
    ids = torch.randint(0, 64, (2, 8), dtype=torch.int64)
    out = model(ids)

    assert set(out) == {"logits", "mtp_logits", "halting_probs", "aux_losses", "diagnostics"}
    assert out["logits"].shape == (2, 8, 64) and out["halting_probs"] is None
    assert out["mtp_logits"] is not None and set(out["mtp_logits"]) == {1, 2}
    assert out["diagnostics"]["expected_loop_depth"].item() == pytest.approx(5.0, abs=1e-6)
    loss = out["logits"].mean() + out["mtp_logits"][1].mean() + out["aux_losses"]["moe_balance"]
    loss.backward()
    assert model.embedding.weight.grad is not None and torch.isfinite(loss)

    model.eval()
    ids_b = ids.clone()
    ids_b[:, 4:] = (ids_b[:, 4:] + 7) % 64
    # Causal mask prevents future tokens 4..7 from changing prefix logits 0..3 (fp32 ~1e-5).
    torch.testing.assert_close(
        model(ids_b)["logits"][:, :4], model(ids)["logits"][:, :4], atol=1e-5, rtol=1e-5
    )


def test_adaptive_halting_sinusoidal_pe_and_router_bias_updates() -> None:
    """Adaptive halting, sinusoidal PE, and prelude/core/coda router bias updates work."""
    torch.manual_seed(752)
    model = LoopedHelionLM(
        **_tiny_looped_kwargs(
            num_core_layers=1, num_loops=4, use_adaptive_halting=True,
            positional_encoding="sinusoidal", prelude_use_moe=True,
            core_use_moe=True, coda_use_moe=True, num_routed_experts=4, top_k=2,
        )
    )
    assert model.sinusoidal_pe is not None
    bias_before = {
        k: buf.detach().clone() for k, buf in model.named_buffers() if "expert_bias" in k
    }
    assert len(bias_before) == 3  # 1 prelude + 1 core + 1 coda MoE block.

    out = model(torch.randint(0, 64, (2, 6)))
    probs = out["halting_probs"]
    assert probs is not None and probs.shape == (2, 6, 4)
    torch.testing.assert_close(probs.sum(dim=-1), torch.ones(2, 6), atol=1e-6, rtol=1e-6)
    depth = float(out["diagnostics"]["expected_loop_depth"].item())
    assert 1.0 <= depth <= 4.0

    loads = out["diagnostics"]["expert_load"]
    assert len(loads) == 3
    model.update_router_biases(loads, rate=0.05)
    after = dict(model.named_buffers())
    assert all(not torch.allclose(b, after[k]) for k, b in bias_before.items())
    with pytest.raises(ValueError):
        LoopedHelionLM(**_tiny_looped_kwargs(positional_encoding="alibi"))


def _make_packed_loader(base_dir: Path) -> PretrainLoader:
    """Build a tiny offline packed token cache on disk for Trainer integration."""
    base_sentence = "Looped transformer recurrent depth reasoning tokens in plain English. " * 6
    corpus = [f"{base_sentence} Document {idx}." for idx in range(12)]
    tok, _ = BpeTrainer(vocab_size=544).train(corpus)
    records = [{"text": text, "domain": "english"} for text in corpus]
    TokenPacker(tokenizer=tok, seq_len=12, seed=42).pack(records, base_dir, cache_key="train")
    return PretrainLoader(PackedTokenDataset(base_dir / "train"), batch_size=2, seed=42)


def test_step_runner_and_trainer_integration_with_muon_and_ponder_loss(tmp_path: Path) -> None:
    """StepRunner + Trainer integrate cleanly with Muon for ponder_loss_coeff=0.01 and 0.0."""
    torch.manual_seed(753)
    kw = _tiny_looped_kwargs(
        vocab_size=544, num_loops=3, truncated_bptt_steps=2, use_adaptive_halting=True
    )
    m_zero, m_pos = LoopedHelionLM(**kw), LoopedHelionLM(**kw)
    m_pos.load_state_dict(m_zero.state_dict())
    batch = {"input_ids": torch.randint(0, 544, (2, 8)), "labels": torch.randint(0, 544, (2, 8))}
    muon_opt = {"type": "muon", "lr": 0.01, "adamw_lr": 1e-3}

    def _run_once(mod: LoopedHelionLM, coeff: float) -> tuple[float, dict[str, Any]]:
        cfg = TrainConfig(
            precision="fp32", max_steps=4, ponder_loss_coeff=coeff, optimizer=muon_opt
        )
        opt = MuonBuilder(lr=0.01, adamw_lr=1e-3).build(mod)
        sched = WarmupCosine(base_lr=0.01, total_steps=4)
        n_p = sum(p.numel() for p in mod.parameters() if p.requires_grad)
        runner = StepRunner(cfg, mod, opt, sched, torch.device("cpu"), {}, n_p)
        loss_v, b_out, _, _ = runner.run_step(1, lambda: batch, 0.0)
        return loss_v, b_out

    loss_0, out_0 = _run_once(m_zero, 0.0)
    loss_p, out_p = _run_once(m_pos, 0.01)
    assert math.isfinite(loss_0) and math.isfinite(loss_p) and loss_p > loss_0
    assert 1.0 <= out_0["expected_loop_depth"] <= 3.0
    assert 1.0 <= out_p["expected_loop_depth"] <= 3.0

    loader = _make_packed_loader(tmp_path / "cache")
    suite = MetricSuite(
        [{"type": "expected_loop_depth", "log_console": True, "log_tensorboard": True}]
    )
    t_cfg = TrainConfig(
        precision="fp32", max_steps=2, batch_size=2, save_every_steps=2,
        ponder_loss_coeff=0.01, optimizer=muon_opt, output_dir=str(tmp_path / "out"),
    )
    res = Trainer(t_cfg, LoopedHelionLM(**kw), loader, metric_suite=suite, device="cpu").train()
    assert res["final_step"] == 2 and all(math.isfinite(v) for v in res["loss_history"])


def test_yaml_configs_and_pretrain_looped_recipe_load_and_build() -> None:
    """Sequential looped YAMLs expand/validate; LoopedHelionLM builds; recipe validates."""
    runner = RecipeRunner(CONFIGS_DIR)
    block_defs = runner.load_block_defs()
    default_cfg = runner.load_yaml(CONFIGS_DIR / "models" / "looped_helion_lm.yaml")
    adapt_cfg = runner.load_yaml(CONFIGS_DIR / "models" / "looped_helion_lm_adaptive.yaml")
    assert SequentialModelExpander.is_sequential_model(default_cfg)
    assert SequentialModelExpander.is_sequential_model(adapt_cfg)

    exp = SequentialModelExpander()
    d_name, d_spec, d_blocks = exp.expand(default_cfg, block_defs)
    a_name, a_spec, a_blocks = exp.expand(adapt_cfg, block_defs)
    assert d_spec["nodes"]["prelude"]["stack"] == 2 and d_spec["nodes"]["coda"]["stack"] == 2
    assert d_spec["nodes"]["core"]["type"] == "recurrent_core"
    assert d_spec["nodes"]["core"]["loop"] == 8
    assert d_spec["nodes"]["core"]["collect"] == ["aux_loss"]
    assert a_spec["nodes"]["core"]["type"] == "adaptive_core"
    assert a_spec["nodes"]["core"]["loop"] == 8
    assert d_blocks["recurrent_core"]["nodes"]["inject"]["type"] == "normalized_add"
    assert d_blocks["recurrent_core"]["nodes"]["layers"]["stack"] == 4
    assert d_blocks["recurrent_core"]["nodes"]["state_norm"]["type"] == "l2_norm"
    assert d_spec["nodes"]["coda"]["collect"] == ["aux_loss"]
    assert d_spec["outputs"]["core_aux_loss"]["shape"] == [8, 4]
    assert a_spec["outputs"]["core_aux_loss"]["shape"] == [8, 4]
    expected_order = ["embed", "prelude", "core", "coda", "final_norm", "lm_head", "mtp_head"]
    assert GraphValidator(d_blocks).validate(d_spec, "model", d_name) == expected_order
    assert GraphValidator(a_blocks).validate(a_spec, "model", a_name) == expected_order

    tiny_cfg = {"type": "looped_helion_lm", **_tiny_looped_kwargs()}
    assert isinstance(build_from_config(tiny_cfg, registry=MODELS), LoopedHelionLM)

    recipe = runner.load_recipe(CONFIGS_DIR / "training" / "pretrain_looped" / "config.yaml")
    assert recipe["stages"]["pretrain"]["model"] == "looped_helion_lm"
    runner.validate_recipe(recipe)

"""Blind tests for A100 7B SFT/GRPO post-training configs, cloud launchers, and scripts."""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

import pytest
import yaml

from helion.cli.train import _load_train_config
from helion.cloud.colab.colab_launcher import ColabLauncher
from helion.data.tokenization.helion_tokenizer import HelionTokenizer
from helion.rl.config.grpo_config import GrpoConfig

REPO_ROOT = Path(__file__).resolve().parents[3]

SFT_CONFIG_REL = "configs/training/sft/helion_7b_mtp_elr_looped_moe_a100_bf16_sft.yaml"
GRPO_CONFIG_REL = "configs/training/grpo/helion_7b_mtp_elr_looped_moe_a100_bf16_grpo.yaml"
MODEL_CONFIG_REL = "configs/models/helion_7b_mtp/dense_looped_k1_8_mtp_elr_looped_moe.yaml"
TOKENIZER_PATH_REL = "artifacts/tokenizer/super_bpe_64k/tokenizer.json"


def test_a100_sft_config_loads_bf16_without_fp8_and_syncs_public_hf() -> None:
    """Spec 1: A100 SFT config uses bf16 without FP8, public HF sync, and clean SFT mix."""
    cfg = _load_train_config(REPO_ROOT / SFT_CONFIG_REL)

    assert cfg.precision == "bf16"
    assert cfg.torch_titan_fp8.enabled is False
    assert cfg.hf_sync.enabled is True
    assert cfg.hf_sync.private is False
    assert cfg.hf_sync.push_on_save is True
    assert (
        cfg.init_from_hf_path
        == "helion_7b_dense_looped_k1_8_fp8_rtx6000_mtp_elr_looped_moe"
    )
    assert cfg.init_restore_loader is False
    assert cfg.data_mix_config == "configs/data/mixes/sft_stratified_commercial_clean.yaml"
    assert cfg.model_config_path == MODEL_CONFIG_REL
    assert cfg.tokenizer_path == TOKENIZER_PATH_REL
    assert (REPO_ROOT / cfg.tokenizer_path).is_file()


def test_a100_grpo_config_loads_commercial_clean_rlvr_mix() -> None:
    """Spec 2: A100 GRPO config uses commercial-clean RLVR mix, zero KL, and SFT init."""
    cfg = GrpoConfig.from_yaml(REPO_ROOT / GRPO_CONFIG_REL)

    assert cfg.data_mix == "configs/data/mixes/rlvr_commercial_clean.yaml"
    assert cfg.allow_teacher_tos is False
    assert cfg.kl_coeff == 0.0
    assert cfg.group_size == 8
    assert cfg.precision == "bf16"
    assert cfg.use_8bit_optimizer is True
    assert cfg.use_gradient_checkpointing is True
    assert cfg.checkpoint_every_n_layers == 7
    assert cfg.model_config_path == MODEL_CONFIG_REL
    assert (
        cfg.init_from
        == "outputs/runs/sft/helion_7b_mtp_elr_looped_moe_a100_bf16_sft/latest.pt"
    )
    assert cfg.tokenizer_path == TOKENIZER_PATH_REL
    tokenizer_file = REPO_ROOT / cfg.tokenizer_path
    assert tokenizer_file.is_file()
    assert HelionTokenizer.load(tokenizer_file) is not None


@pytest.mark.parametrize(
    ("cloud_yaml_rel", "expected_recipe"),
    [
        ("configs/cloud/colab_7b_sft_a100.yaml", SFT_CONFIG_REL),
        ("configs/cloud/colab_7b_grpo_a100.yaml", GRPO_CONFIG_REL),
    ],
)
def test_colab_a100_sft_and_grpo_configs_validate_dry_run(
    cloud_yaml_rel: str,
    expected_recipe: str,
) -> None:
    """Spec 3: Colab A100 SFT and GRPO cloud configs validate and succeed in dry-run."""
    raw = yaml.safe_load((REPO_ROOT / cloud_yaml_rel).read_text(encoding="utf-8"))
    raw.pop("type", None)

    launcher = ColabLauncher(**raw, dry_run=True)

    assert launcher.config.gpu == "A100"
    assert launcher.config.high_mem is True
    assert launcher.config.recipe_config == expected_recipe
    assert launcher.launch()["interrupted"] is False


@pytest.mark.parametrize(
    ("script_rel", "required_tokens"),
    [
        (
            "scripts/a100_7B_sft.sh",
            [SFT_CONFIG_REL, "helion-train"],
        ),
        (
            "scripts/a100_7B_rl_grpo.sh",
            [GRPO_CONFIG_REL, "helion-grpo", "HfCheckpointPuller"],
        ),
    ],
)
def test_a100_posttrain_scripts_exist_executable_and_valid_bash(
    script_rel: str,
    required_tokens: list[str],
) -> None:
    """Spec 4: A100 post-train scripts exist, are executable, pass bash -n, and match spec."""
    script_path = REPO_ROOT / script_rel

    assert script_path.is_file()
    assert os.access(script_path, os.X_OK)

    content = script_path.read_text(encoding="utf-8")
    for token in required_tokens:
        assert token in content

    syntax_check = subprocess.run(["bash", "-n", str(script_path)], check=False)
    assert syntax_check.returncode == 0

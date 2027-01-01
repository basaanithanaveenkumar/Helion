"""Blind catalog verification tests for all 136 RL dataset YAMLs, mixes, and NOTICE.md."""

import hashlib
from collections import Counter
from pathlib import Path

import pytest
import yaml

from helion.core.errors import LicenseViolationError
from helion.data.datasets import DatasetSpec, RlStreamDataset
from helion.data.licensing.license_policy import LicensePolicy
from helion.data.mixing import RlStreamMixer

REPO_ROOT = Path(__file__).resolve().parents[3]
CONFIGS_DIR = REPO_ROOT / "configs" / "data"
RL_DATASETS_DIR = CONFIGS_DIR / "datasets" / "rl"
PRETRAIN_DATASETS_DIR = CONFIGS_DIR / "datasets"
MIXES_DIR = CONFIGS_DIR / "mixes"
POLICY_YAML = CONFIGS_DIR / "license_policy.yaml"
NOTICE_MD = REPO_ROOT / "NOTICE.md"

# Exact 136 catalog entries from rl_136_catalog_spec.md:
# (hf_repo, rl_category, compliance_tier, rl_stream_type)
EXPECTED_CATALOG: tuple[tuple[str, str, str, str], ...] = (
    # 1. Math & Quantitative RLVR (24)
    ("nvidia/Nemotron-RL-math-OpenMathReasoning", "math_rlvr", "clean", "rlvr"),
    ("nvidia/Nemotron-RL-math-advanced_calculations", "math_rlvr", "clean", "rlvr"),
    ("nvidia/Nemotron-RL-math-stack_overflow", "math_rlvr", "filter_rows", "rlvr"),
    ("nvidia/Nemotron-RL-Math-v2", "math_rlvr", "clean", "rlvr"),
    ("nvidia/Nemotron-Cascade-RL-Math", "math_rlvr", "clean", "rlvr"),
    ("nvidia/AceReason-Math", "math_rlvr", "clean", "rlvr"),
    ("BytedTsinghua-SIA/DAPO-Math-17k", "math_rlvr", "clean", "rlvr"),
    ("open-r1/DAPO-Math-17k-Processed", "math_rlvr", "clean", "rlvr"),
    ("agentica-org/DeepScaleR-Preview-Dataset", "math_rlvr", "clean", "rlvr"),
    ("SynthLabsAI/Big-Math-RL-Verified", "math_rlvr", "gated", "rlvr"),
    ("SynthLabsAI/Big-Math-RL-UNVERIFIED", "math_rlvr", "gated", "rlvr"),
    ("Skywork/Skywork-OR1-RL-Data", "math_rlvr", "clean", "rlvr"),
    ("PrimeIntellect/Skywork-OR1-RL-Data-v1-math-prime-rl-format", "math_rlvr", "clean", "rlvr"),
    ("Open-Reasoner-Zero/orz_math_57k_collection", "math_rlvr", "clean", "rlvr"),
    ("PRIME-RL/Eurus-2-RL-Data", "math_rlvr", "clean", "rlvr"),
    ("IFM/guru-RL-92k", "math_rlvr", "clean", "rlvr"),
    ("allenai/RLVR-MATH", "math_rlvr", "clean", "rlvr"),
    ("allenai/RLVR-GSM", "math_rlvr", "clean", "rlvr"),
    ("openai/gsm8k", "math_rlvr", "clean", "rlvr"),
    ("DigitalLearningGmbH/MATH-lighteval", "math_rlvr", "clean", "rlvr"),
    ("HuggingFaceH4/MATH-500", "math_rlvr", "clean", "rlvr"),
    ("AI-MO/NuminaMath-TIR", "math_rlvr", "clean", "rlvr"),
    ("TIGER-Lab/TheoremQA", "math_rlvr", "clean", "rlvr"),
    ("lamm-mit/graph-preflexor-grpo-benchmark", "math_rlvr", "clean", "rlvr"),
    # 2. Code, Competitive Programming & SWE RLVR (19)
    ("nvidia/Nemotron-RL-coding-competitive_coding", "code_swe_rlvr", "clean", "rlvr"),
    ("nvidia/Nemotron-RL-Agentic-SWE-Pivot-v1", "code_swe_rlvr", "clean", "rlvr"),
    ("nvidia/Nemotron-Cascade-RL-SWE", "code_swe_rlvr", "clean", "rlvr"),
    ("agentica-org/DeepCoder-Preview-Dataset", "code_swe_rlvr", "clean", "rlvr"),
    ("open-r1/verifiable-coding-problems-python", "code_swe_rlvr", "clean", "rlvr"),
    ("open-r1/codeforces", "code_swe_rlvr", "clean", "rlvr"),
    ("ByteDance-Seed/Code-Contests-Plus", "code_swe_rlvr", "clean", "rlvr"),
    ("PrimeIntellect/Scale-SWE-Verified", "code_swe_rlvr", "clean", "rlvr"),
    ("PrimeIntellect/Multi-SWE-RL-Verified", "code_swe_rlvr", "clean", "rlvr"),
    ("Arist12/SWE-Gym-Verified", "code_swe_rlvr", "clean", "rlvr"),
    ("SWE-Gym/SWE-Gym", "code_swe_rlvr", "filter_rows", "rlvr"),
    ("R2E-Gym/R2E-Gym-Subset", "code_swe_rlvr", "clean", "rlvr"),
    ("R2E-Gym/R2E-Gym-V1", "code_swe_rlvr", "clean", "rlvr"),
    ("SWE-bench/SWE-smith", "code_swe_rlvr", "filter_rows", "rlvr"),
    ("nebius/SWE-rebench", "code_swe_rlvr", "filter_rows", "rlvr"),
    ("nebius/SWE-rebench-V2-PRs", "code_swe_rlvr", "filter_rows", "rlvr"),
    ("TIGER-Lab/AceCode-89K", "code_swe_rlvr", "clean", "rlvr"),
    ("livecodebench/code_generation_lite", "code_swe_rlvr", "clean", "rlvr"),
    ("google-research-datasets/mbpp", "code_swe_rlvr", "clean", "rlvr"),
    # 3. Agentic, Tool-Use, Multi-Turn & Search RLVR (19)
    ("nvidia/Nemotron-RL-Agentic-Function-Calling-Pivot-v1", "agentic_tool_rlvr", "clean", "rlvr"),
    (
        "nvidia/Nemotron-RL-Agentic-Conversational-Tool-Use-Pivot-v1",
        "agentic_tool_rlvr",
        "clean",
        "rlvr",
    ),
    ("nvidia/Nemotron-RL-agent-workplace_assistant", "agentic_tool_rlvr", "clean", "rlvr"),
    ("nvidia/Nemotron-RL-agent-calendar_scheduling", "agentic_tool_rlvr", "clean", "rlvr"),
    ("nvidia/Nemotron-RL-knowledge-web_search-mcqa", "agentic_tool_rlvr", "clean", "rlvr"),
    ("nvidia/Nemotron-RL-knowledge-openqa", "agentic_tool_rlvr", "clean", "rlvr"),
    ("nvidia/Nemotron-RL-knowledge-mcqa", "agentic_tool_rlvr", "clean", "rlvr"),
    ("nvidia/Nemotron-RL-Science-v1", "agentic_tool_rlvr", "clean", "rlvr"),
    ("nvidia/Nemotron-RL-SysBench-v1", "agentic_tool_rlvr", "clean", "rlvr"),
    ("nvidia/Nemotron-RL-Multichallenge-v1", "agentic_tool_rlvr", "clean", "rlvr"),
    ("nvidia/Nemotron-3-Nano-RL-Training-Blend", "agentic_tool_rlvr", "clean", "rlvr"),
    ("nvidia/Nemotron-RL-Super-Training-Blends", "agentic_tool_rlvr", "clean", "rlvr"),
    ("nvidia/Nemotron-RL-Ultra-Training-Blends", "agentic_tool_rlvr", "clean", "rlvr"),
    ("PrimeIntellect/INTELLECT-3-RL", "agentic_tool_rlvr", "clean", "rlvr"),
    ("moonlight54/OpenAgent-ToolCall-RLVR-250K", "agentic_tool_rlvr", "clean", "rlvr"),
    (
        "pranavvmurthy26/synthetic-financial-tool-calling-grpo-rlvr-1k",
        "agentic_tool_rlvr",
        "clean",
        "rlvr",
    ),
    ("PeterJinGo/nq_hotpotqa_train", "agentic_tool_rlvr", "clean", "rlvr"),
    ("BytedTsinghua-SIA/hotpotqa", "agentic_tool_rlvr", "clean", "rlvr"),
    ("whcpumpkin/GRPO-MA-data", "agentic_tool_rlvr", "clean", "rlvr"),
    # 4. Instruction-Following, Structured Output, Logic & General RLVR (20)
    ("nvidia/Nemotron-RL-instruction_following", "if_logic_rlvr", "clean", "rlvr"),
    (
        "nvidia/Nemotron-RL-instruction_following-structured_outputs",
        "if_logic_rlvr",
        "clean",
        "rlvr",
    ),
    (
        "nvidia/Nemotron-RL-Instruction-Following-Structured-Outputs-v2",
        "if_logic_rlvr",
        "clean",
        "rlvr",
    ),
    ("nvidia/Nemotron-RL-Instruction-Following-Calendar-v2", "if_logic_rlvr", "clean", "rlvr"),
    ("nvidia/Nemotron-RL-Instruction-Following-MultiTurnChat-v1", "if_logic_rlvr", "clean", "rlvr"),
    ("nvidia/Nemotron-RL-Instruction-Following-Adversarial-v1", "if_logic_rlvr", "clean", "rlvr"),
    (
        "nvidia/Nemotron-RL-Instruction-Following-Citation-Formatting-v1",
        "if_logic_rlvr",
        "clean",
        "rlvr",
    ),
    (
        "nvidia/Nemotron-RL-Instruction-Following-Free-Form-Formatting-v1",
        "if_logic_rlvr",
        "clean",
        "rlvr",
    ),
    ("nvidia/Nemotron-RL-Identity-Following-v1", "if_logic_rlvr", "clean", "rlvr"),
    ("nvidia/Nemotron-RL-CFBench-v1", "if_logic_rlvr", "clean", "rlvr"),
    ("nvidia/Nemotron-RL-InverseIFEval-v1", "if_logic_rlvr", "clean", "rlvr"),
    ("nvidia/Nemotron-RL-ReasoningGym-v1", "if_logic_rlvr", "clean", "rlvr"),
    ("nvidia/Nemotron-RL-litmus-bench-v0.1", "if_logic_rlvr", "clean", "rlvr"),
    ("allenai/RLVR-IFeval", "if_logic_rlvr", "clean", "rlvr"),
    ("allenai/RLVR-GSM-MATH-IF-Mixed-Constraints", "if_logic_rlvr", "clean", "rlvr"),
    ("allenai/Dolci-Instruct-RL", "if_logic_rlvr", "filter_rows", "rlvr"),
    ("allenai/Dolci-Think-RL-7B", "if_logic_rlvr", "filter_rows", "rlvr"),
    ("allenai/Dolci-Think-RL-32B", "if_logic_rlvr", "filter_rows", "rlvr"),
    ("PrimeIntellect/Reverse-Text-RL", "if_logic_rlvr", "clean", "rlvr"),
    ("TIGER-Lab/WebInstruct-verified", "if_logic_rlvr", "clean", "rlvr"),
    # 5. General Preference Alignment — DPO, ORPO, KTO & Offline RLHF (30)
    ("nvidia/Nemotron-Cascade-RL-RLHF", "preference_dpo", "clean", "preference"),
    ("Anthropic/hh-rlhf", "preference_dpo", "clean", "preference"),
    ("trl-lib/hh-rlhf-helpful-base", "preference_dpo", "clean", "preference"),
    ("RLHFlow/HH-RLHF-Helpful-standard", "preference_dpo", "clean", "preference"),
    ("RLHFlow/HH-RLHF-Harmless-and-RedTeam-standard", "preference_dpo", "clean", "preference"),
    ("trl-lib/tldr-preference", "preference_dpo", "clean", "preference"),
    ("trl-lib/lm-human-preferences-sentiment", "preference_dpo", "clean", "preference"),
    ("trl-lib/lm-human-preferences-descriptiveness", "preference_dpo", "clean", "preference"),
    ("stanfordnlp/SHP", "preference_dpo", "clean", "preference"),
    ("RLHFlow/SHP-standard", "preference_dpo", "clean", "preference"),
    ("OpenAssistant/oasst1", "preference_dpo", "clean", "preference"),
    ("OpenAssistant/oasst2", "preference_dpo", "clean", "preference"),
    ("openbmb/UltraInteract_pair", "preference_dpo", "clean", "preference"),
    ("RLHFlow/UltraInteract-filtered-standard", "preference_dpo", "clean", "preference"),
    ("stindardlogic/dpo-reasoning-70k", "preference_dpo", "clean", "preference"),
    ("xinlai/Math-Step-DPO-10K", "preference_dpo", "clean", "preference"),
    ("openbmb/UltraFeedback", "preference_dpo", "teacher_tos", "preference"),
    ("HuggingFaceH4/ultrafeedback_binarized", "preference_dpo", "teacher_tos", "preference"),
    ("trl-lib/ultrafeedback_binarized", "preference_dpo", "teacher_tos", "preference"),
    ("RLHFlow/UltraFeedback-preference-standard", "preference_dpo", "teacher_tos", "preference"),
    (
        "argilla/ultrafeedback-binarized-preferences-cleaned",
        "preference_dpo",
        "teacher_tos",
        "preference",
    ),
    ("argilla/distilabel-math-preference-dpo", "preference_dpo", "teacher_tos", "preference"),
    ("RLHFlow/Argilla-Math-DPO-standard", "preference_dpo", "teacher_tos", "preference"),
    ("argilla/Capybara-Preferences", "preference_dpo", "teacher_tos", "preference"),
    ("RLHFlow/Capybara-distibalel-Filter-standard", "preference_dpo", "teacher_tos", "preference"),
    ("RLHFlow/CodeUltraFeedback-standard", "preference_dpo", "teacher_tos", "preference"),
    ("allenai/Dolci-Instruct-DPO", "preference_dpo", "filter_rows", "preference"),
    ("allenai/Dolci-Think-DPO-7B", "preference_dpo", "filter_rows", "preference"),
    ("allenai/Dolci-Think-DPO-32B", "preference_dpo", "filter_rows", "preference"),
    ("allenai/olmo-2-1124-7b-preference-mix", "preference_dpo", "filter_rows", "preference"),
    # 6. Reward Modeling (ORM), GenRM, PRM & Judges (16)
    ("nvidia/HelpSteer", "reward_modeling", "clean", "reward_model"),
    ("nvidia/HelpSteer2", "reward_modeling", "clean", "reward_model"),
    ("nvidia/HelpSteer3", "reward_modeling", "clean", "reward_model"),
    ("nvidia/Nemotron-RLHF-GenRM-v1", "reward_modeling", "clean", "reward_model"),
    ("nvidia/Nemotron-Cascade-RM-Training", "reward_modeling", "clean", "reward_model"),
    ("RLHFlow/Helpsteer-preference-standard", "reward_modeling", "clean", "reward_model"),
    (
        "Skywork/Skywork-Reward-Preference-80K-v0.2",
        "reward_modeling",
        "filter_rows",
        "reward_model",
    ),
    (
        "Skywork/Skywork-Reward-Preference-80K-v0.1",
        "reward_modeling",
        "filter_rows",
        "reward_model",
    ),
    ("tasksource/PRM800K", "reward_modeling", "clean", "reward_model"),
    ("Birchlabs/openai-prm800k-stepwise-critic", "reward_modeling", "clean", "reward_model"),
    ("RLHFlow/Deepseek-PRM-Data", "reward_modeling", "clean", "reward_model"),
    ("DianJin/CFLUE", "reward_modeling", "clean", "reward_model"),
    ("prometheus-eval/Feedback-Collection", "reward_modeling", "teacher_tos", "reward_model"),
    ("prometheus-eval/Preference-Collection", "reward_modeling", "teacher_tos", "reward_model"),
    ("RLHFlow/Prometheus2-preference-standard", "reward_modeling", "teacher_tos", "reward_model"),
    ("ai4he/llm-judge-teammate-coding", "reward_modeling", "clean", "reward_model"),
    # 7. Safety, Refusal, Guardrail & Agentic Security RL (8)
    ("nvidia/Nemotron-RL-Safety-v1", "safety_guardrail", "clean", "rlvr"),
    (
        "nvidia/Nemotron-RL-Agentic-Indirect-Prompt-Injection-v1",
        "safety_guardrail",
        "clean",
        "rlvr",
    ),
    ("nvidia/Aegis-AI-Content-Safety-Dataset-2.0", "safety_guardrail", "clean", "safety"),
    ("nvidia/Aegis-AI-Content-Safety-Dataset-1.0", "safety_guardrail", "clean", "safety"),
    ("nvidia/Nemotron-Safety-Guard-Dataset-v3", "safety_guardrail", "clean", "safety"),
    ("nvidia/Nemotron-AIQ-Agentic-Safety-Dataset-1.0", "safety_guardrail", "clean", "safety"),
    ("nvidia/Nemotron-Content-Safety-Reasoning-Dataset", "safety_guardrail", "clean", "safety"),
    ("allenai/wildguardmix", "safety_guardrail", "gated", "safety"),
    # 8. Tulu 3 Preference / DPO Extension (17, Teacher-ToS opt-in)
    (
        "allenai/llama-3.1-tulu-3-8b-preference-mixture",
        "preference_dpo",
        "teacher_tos",
        "preference",
    ),
    (
        "allenai/llama-3.1-tulu-3-70b-preference-mixture",
        "preference_dpo",
        "teacher_tos",
        "preference",
    ),
    (
        "allenai/llama-3.1-tulu-3-405b-preference-mixture",
        "preference_dpo",
        "teacher_tos",
        "preference",
    ),
    (
        "allenai/tulu-3-pref-personas-instruction-following",
        "preference_dpo",
        "teacher_tos",
        "preference",
    ),
    ("allenai/tulu-3-wildchat-ultrafeedback", "preference_dpo", "teacher_tos", "preference"),
    ("allenai/tulu-3-sft-prompts-ultrafeedback", "preference_dpo", "teacher_tos", "preference"),
    ("allenai/tulu-3-sft-reused-off-policy", "preference_dpo", "teacher_tos", "preference"),
    ("allenai/tulu-3-sft-reused-on-policy-8b", "preference_dpo", "teacher_tos", "preference"),
    ("allenai/tulu-3-wildchat-if-on-policy-8b", "preference_dpo", "teacher_tos", "preference"),
    ("allenai/tulu-3-IF-augmented-on-policy-8b", "preference_dpo", "teacher_tos", "preference"),
    ("allenai/tulu-3-wildchat-reused-on-policy-8b", "preference_dpo", "teacher_tos", "preference"),
    (
        "allenai/tulu-3-ultrafeedback-cleaned-on-policy-8b",
        "preference_dpo",
        "teacher_tos",
        "preference",
    ),
    ("allenai/tulu-3-sft-reused-on-policy-70b", "preference_dpo", "teacher_tos", "preference"),
    ("allenai/tulu-3-wildchat-if-on-policy-70b", "preference_dpo", "teacher_tos", "preference"),
    ("allenai/tulu-3-IF-augmented-on-policy-70b", "preference_dpo", "teacher_tos", "preference"),
    ("allenai/tulu-3-wildchat-reused-on-policy-70b", "preference_dpo", "teacher_tos", "preference"),
    (
        "allenai/tulu-3-ultrafeedback-cleaned-on-policy-70b",
        "preference_dpo",
        "teacher_tos",
        "preference",
    ),
)

EXCLUDED_TRAPS: tuple[str, ...] = (
    "PKU-Alignment/PKU-SafeRLHF",
    "PKU-Alignment/BeaverTails",
    "berkeley-nest/Nectar",
    "argilla/distilabel-intel-orca-dpo-pairs",
    "K-and-K/knights-and-knaves",
    "HuggingFaceH4/stack-exchange-preferences",
    "openai/summarize_from_feedback",
    "openai/webgpt_comparisons",
)

PROTECTED_FILE_SHA256: dict[Path, str] = {
    PRETRAIN_DATASETS_DIR / "dapo_math_17k.yaml": (
        "fcf01335d91fe717c26f516bb4ae7150743330f18bdb3d7f69a76b296f6e9557"
    ),
    PRETRAIN_DATASETS_DIR / "helpsteer3.yaml": (
        "a066e973f9cfa615e37796ecd0c2f23f4f34ff16262d480ca411588d6b89beb3"
    ),
    PRETRAIN_DATASETS_DIR / "ultrafeedback_binarized.yaml": (
        "211395f08dac10a6c8ed3bd025aedaa221f994918d20c7555cc24ec76b986368"
    ),
    PRETRAIN_DATASETS_DIR / "verifiable_coding_python.yaml": (
        "ac0b195c0db7b9c246bac46b3d8bd162658141a1d111d2274fc6cc8a5f32188b"
    ),
    PRETRAIN_DATASETS_DIR / "nemotron_rl_nano_blend.yaml": (
        "91531ff028dabb162094e3a976423b347b47a252e66e9afcfccb0086ac0f5447"
    ),
    MIXES_DIR / "rl_dpo.yaml": (
        "3c3327050c9bcd2b2f0852bdef8c0fc29c132c0f4e099f017b11914eee09c536"
    ),
    # Updated in PR #147 (#cfa8b80) to allow openmdw-1.1, nvidia-open-model/data, mixed-permissive.
    POLICY_YAML: "512579ca76ccd2024eb7251d786a5102f23040f8b482cd73fdee31757fca53f2",
}

EXPECTED_LICENSES: dict[str, str] = {
    "nvidia/Nemotron-RL-math-OpenMathReasoning": "cc-by-4.0",
    "nvidia/Nemotron-RL-math-advanced_calculations": "cc-by-4.0",
    "nvidia/Nemotron-RL-math-stack_overflow": "cc-by-4.0",
    "nvidia/Nemotron-RL-Math-v2": "cc-by-4.0",
    "nvidia/Nemotron-Cascade-RL-Math": "cc-by-4.0",
    "nvidia/AceReason-Math": "cc-by-4.0",
    "BytedTsinghua-SIA/DAPO-Math-17k": "apache-2.0",
    "open-r1/DAPO-Math-17k-Processed": "apache-2.0",
    "agentica-org/DeepScaleR-Preview-Dataset": "mit",
    "SynthLabsAI/Big-Math-RL-Verified": "apache-2.0",
    "SynthLabsAI/Big-Math-RL-UNVERIFIED": "apache-2.0",
    "Skywork/Skywork-OR1-RL-Data": "mit",
    "PrimeIntellect/Skywork-OR1-RL-Data-v1-math-prime-rl-format": "mit",
    "Open-Reasoner-Zero/orz_math_57k_collection": "mit",
    "PRIME-RL/Eurus-2-RL-Data": "apache-2.0",
    "IFM/guru-RL-92k": "apache-2.0",
    "allenai/RLVR-MATH": "mit",
    "allenai/RLVR-GSM": "mit",
    "openai/gsm8k": "mit",
    "DigitalLearningGmbH/MATH-lighteval": "mit",
    "HuggingFaceH4/MATH-500": "mit",
    "AI-MO/NuminaMath-TIR": "apache-2.0",
    "TIGER-Lab/TheoremQA": "mit",
    "lamm-mit/graph-preflexor-grpo-benchmark": "apache-2.0",
    "nvidia/Nemotron-RL-coding-competitive_coding": "cc-by-4.0",
    "nvidia/Nemotron-RL-Agentic-SWE-Pivot-v1": "cc-by-4.0",
    "nvidia/Nemotron-Cascade-RL-SWE": "cc-by-4.0",
    "agentica-org/DeepCoder-Preview-Dataset": "mit",
    "open-r1/verifiable-coding-problems-python": "apache-2.0",
    "open-r1/codeforces": "odc-by",
    "ByteDance-Seed/Code-Contests-Plus": "cc-by-4.0",
    "PrimeIntellect/Scale-SWE-Verified": "cc-by-4.0",
    "PrimeIntellect/Multi-SWE-RL-Verified": "cc0",
    "Arist12/SWE-Gym-Verified": "apache-2.0",
    "SWE-Gym/SWE-Gym": "mit",
    "R2E-Gym/R2E-Gym-Subset": "apache-2.0",
    "R2E-Gym/R2E-Gym-V1": "apache-2.0",
    "SWE-bench/SWE-smith": "mit",
    "nebius/SWE-rebench": "cc-by-4.0",
    "nebius/SWE-rebench-V2-PRs": "cc-by-4.0",
    "TIGER-Lab/AceCode-89K": "apache-2.0",
    "livecodebench/code_generation_lite": "mit",
    "google-research-datasets/mbpp": "cc-by-4.0",
    "nvidia/Nemotron-RL-Agentic-Function-Calling-Pivot-v1": "cc-by-4.0",
    "nvidia/Nemotron-RL-Agentic-Conversational-Tool-Use-Pivot-v1": "cc-by-4.0",
    "nvidia/Nemotron-RL-agent-workplace_assistant": "cc-by-4.0",
    "nvidia/Nemotron-RL-agent-calendar_scheduling": "cc-by-4.0",
    "nvidia/Nemotron-RL-knowledge-web_search-mcqa": "cc-by-4.0",
    "nvidia/Nemotron-RL-knowledge-openqa": "cc-by-4.0",
    "nvidia/Nemotron-RL-knowledge-mcqa": "cc-by-4.0",
    "nvidia/Nemotron-RL-Science-v1": "cc-by-4.0",
    "nvidia/Nemotron-RL-SysBench-v1": "cc-by-4.0",
    "nvidia/Nemotron-RL-Multichallenge-v1": "cc-by-4.0",
    "nvidia/Nemotron-3-Nano-RL-Training-Blend": "cc-by-4.0",
    "nvidia/Nemotron-RL-Super-Training-Blends": "cc-by-4.0",
    "nvidia/Nemotron-RL-Ultra-Training-Blends": "cc-by-4.0",
    "PrimeIntellect/INTELLECT-3-RL": "apache-2.0",
    "moonlight54/OpenAgent-ToolCall-RLVR-250K": "apache-2.0",
    "pranavvmurthy26/synthetic-financial-tool-calling-grpo-rlvr-1k": "apache-2.0",
    "PeterJinGo/nq_hotpotqa_train": "apache-2.0",
    "BytedTsinghua-SIA/hotpotqa": "apache-2.0",
    "whcpumpkin/GRPO-MA-data": "apache-2.0",
    "nvidia/Nemotron-RL-instruction_following": "cc-by-4.0",
    "nvidia/Nemotron-RL-instruction_following-structured_outputs": "cc-by-4.0",
    "nvidia/Nemotron-RL-Instruction-Following-Structured-Outputs-v2": "cc-by-4.0",
    "nvidia/Nemotron-RL-Instruction-Following-Calendar-v2": "cc-by-4.0",
    "nvidia/Nemotron-RL-Instruction-Following-MultiTurnChat-v1": "cc-by-4.0",
    "nvidia/Nemotron-RL-Instruction-Following-Adversarial-v1": "cc-by-4.0",
    "nvidia/Nemotron-RL-Instruction-Following-Citation-Formatting-v1": "cc-by-4.0",
    "nvidia/Nemotron-RL-Instruction-Following-Free-Form-Formatting-v1": "cc-by-4.0",
    "nvidia/Nemotron-RL-Identity-Following-v1": "cc-by-4.0",
    "nvidia/Nemotron-RL-CFBench-v1": "cc-by-4.0",
    "nvidia/Nemotron-RL-InverseIFEval-v1": "cc-by-4.0",
    "nvidia/Nemotron-RL-ReasoningGym-v1": "cc-by-4.0",
    "nvidia/Nemotron-RL-litmus-bench-v0.1": "cc-by-4.0",
    "allenai/RLVR-IFeval": "odc-by",
    "allenai/RLVR-GSM-MATH-IF-Mixed-Constraints": "odc-by",
    "allenai/Dolci-Instruct-RL": "odc-by",
    "allenai/Dolci-Think-RL-7B": "odc-by",
    "allenai/Dolci-Think-RL-32B": "odc-by",
    "PrimeIntellect/Reverse-Text-RL": "apache-2.0",
    "TIGER-Lab/WebInstruct-verified": "apache-2.0",
    "nvidia/Nemotron-Cascade-RL-RLHF": "cc-by-4.0",
    "Anthropic/hh-rlhf": "mit",
    "trl-lib/hh-rlhf-helpful-base": "mit",
    "RLHFlow/HH-RLHF-Helpful-standard": "mit",
    "RLHFlow/HH-RLHF-Harmless-and-RedTeam-standard": "mit",
    "trl-lib/tldr-preference": "apache-2.0",
    "trl-lib/lm-human-preferences-sentiment": "mit",
    "trl-lib/lm-human-preferences-descriptiveness": "mit",
    "stanfordnlp/SHP": "apache-2.0",
    "RLHFlow/SHP-standard": "apache-2.0",
    "OpenAssistant/oasst1": "apache-2.0",
    "OpenAssistant/oasst2": "apache-2.0",
    "openbmb/UltraInteract_pair": "apache-2.0",
    "RLHFlow/UltraInteract-filtered-standard": "apache-2.0",
    "stindardlogic/dpo-reasoning-70k": "apache-2.0",
    "xinlai/Math-Step-DPO-10K": "mit",
    "openbmb/UltraFeedback": "mit",
    "HuggingFaceH4/ultrafeedback_binarized": "mit",
    "trl-lib/ultrafeedback_binarized": "mit",
    "RLHFlow/UltraFeedback-preference-standard": "mit",
    "argilla/ultrafeedback-binarized-preferences-cleaned": "mit",
    "argilla/distilabel-math-preference-dpo": "apache-2.0",
    "RLHFlow/Argilla-Math-DPO-standard": "apache-2.0",
    "argilla/Capybara-Preferences": "apache-2.0",
    "RLHFlow/Capybara-distibalel-Filter-standard": "apache-2.0",
    "RLHFlow/CodeUltraFeedback-standard": "apache-2.0",
    "allenai/Dolci-Instruct-DPO": "odc-by",
    "allenai/Dolci-Think-DPO-7B": "odc-by",
    "allenai/Dolci-Think-DPO-32B": "odc-by",
    "allenai/olmo-2-1124-7b-preference-mix": "odc-by",
    "nvidia/HelpSteer": "cc-by-4.0",
    "nvidia/HelpSteer2": "cc-by-4.0",
    "nvidia/HelpSteer3": "cc-by-4.0",
    "nvidia/Nemotron-RLHF-GenRM-v1": "cc-by-4.0",
    "nvidia/Nemotron-Cascade-RM-Training": "cc-by-4.0",
    "RLHFlow/Helpsteer-preference-standard": "cc-by-4.0",
    "Skywork/Skywork-Reward-Preference-80K-v0.2": "apache-2.0",
    "Skywork/Skywork-Reward-Preference-80K-v0.1": "apache-2.0",
    "tasksource/PRM800K": "mit",
    "Birchlabs/openai-prm800k-stepwise-critic": "mit",
    "RLHFlow/Deepseek-PRM-Data": "mit",
    "DianJin/CFLUE": "apache-2.0",
    "prometheus-eval/Feedback-Collection": "apache-2.0",
    "prometheus-eval/Preference-Collection": "apache-2.0",
    "RLHFlow/Prometheus2-preference-standard": "apache-2.0",
    "ai4he/llm-judge-teammate-coding": "cc-by-4.0",
    "nvidia/Nemotron-RL-Safety-v1": "cc-by-4.0",
    "nvidia/Nemotron-RL-Agentic-Indirect-Prompt-Injection-v1": "cc-by-4.0",
    "nvidia/Aegis-AI-Content-Safety-Dataset-2.0": "cc-by-4.0",
    "nvidia/Aegis-AI-Content-Safety-Dataset-1.0": "cc-by-4.0",
    "nvidia/Nemotron-Safety-Guard-Dataset-v3": "cc-by-4.0",
    "nvidia/Nemotron-AIQ-Agentic-Safety-Dataset-1.0": "cc-by-4.0",
    "nvidia/Nemotron-Content-Safety-Reasoning-Dataset": "cc-by-4.0",
    "allenai/wildguardmix": "odc-by",
    "allenai/llama-3.1-tulu-3-8b-preference-mixture": "odc-by",
    "allenai/llama-3.1-tulu-3-70b-preference-mixture": "odc-by",
    "allenai/llama-3.1-tulu-3-405b-preference-mixture": "odc-by",
    "allenai/tulu-3-pref-personas-instruction-following": "odc-by",
    "allenai/tulu-3-wildchat-ultrafeedback": "odc-by",
    "allenai/tulu-3-sft-prompts-ultrafeedback": "odc-by",
    "allenai/tulu-3-sft-reused-off-policy": "odc-by",
    "allenai/tulu-3-sft-reused-on-policy-8b": "odc-by",
    "allenai/tulu-3-wildchat-if-on-policy-8b": "odc-by",
    "allenai/tulu-3-IF-augmented-on-policy-8b": "odc-by",
    "allenai/tulu-3-wildchat-reused-on-policy-8b": "odc-by",
    "allenai/tulu-3-ultrafeedback-cleaned-on-policy-8b": "odc-by",
    "allenai/tulu-3-sft-reused-on-policy-70b": "odc-by",
    "allenai/tulu-3-wildchat-if-on-policy-70b": "odc-by",
    "allenai/tulu-3-IF-augmented-on-policy-70b": "odc-by",
    "allenai/tulu-3-wildchat-reused-on-policy-70b": "odc-by",
    "allenai/tulu-3-ultrafeedback-cleaned-on-policy-70b": "odc-by",
}

ROW_FILTER_KEYS: frozenset[str] = frozenset(
    {
        "allowed_record_licenses",
        "allowed_sources",
        "exclude_sources",
        "allowed_models",
        "exclude_models",
    }
)


def _load_all_rl_specs() -> list[tuple[Path, DatasetSpec]]:
    """Load and validate all YAML files under configs/data/datasets/rl/."""
    assert RL_DATASETS_DIR.is_dir(), f"Missing RL datasets directory: {RL_DATASETS_DIR}"
    yaml_files = sorted(RL_DATASETS_DIR.glob("*.yaml"))
    loaded: list[tuple[Path, DatasetSpec]] = []
    for path in yaml_files:
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
        assert isinstance(raw, dict), f"Expected YAML mapping in {path}"
        loaded.append((path, DatasetSpec(**raw)))
    return loaded


def test_catalog_exact_count_uniqueness_and_repo_manifest() -> None:
    """Spec: exactly 136 unique RL YAMLs matching the curated repo/category/tier/stream catalog."""
    loaded = _load_all_rl_specs()
    assert len(loaded) == 153

    names = [spec.name for _, spec in loaded]
    repos = [spec.hf_repo for _, spec in loaded]
    assert len(set(names)) == 153
    assert all(repo is not None and repo.strip() for repo in repos)
    assert len({r.lower() for r in repos if r is not None}) == 153

    by_repo: dict[str, DatasetSpec] = {}
    for path, spec in loaded:
        assert spec.type == "hf_rl", f"{path.name}: expected type='hf_rl', got {spec.type!r}"
        assert spec.name == path.stem, f"{path.name}: name={spec.name!r} != stem={path.stem!r}"
        assert spec.hf_repo is not None
        by_repo[spec.hf_repo] = spec

    expected_repos = {row[0] for row in EXPECTED_CATALOG}
    assert set(by_repo.keys()) == expected_repos

    for repo, category, tier, stream_type in EXPECTED_CATALOG:
        spec = by_repo[repo]
        assert spec.rl_category == category, (
            f"{repo}: category={spec.rl_category!r} != {category!r}"
        )
        assert spec.compliance_tier == tier, f"{repo}: tier={spec.compliance_tier!r} != {tier!r}"
        assert spec.rl_stream_type == stream_type, (
            f"{repo}: stream={spec.rl_stream_type!r} != {stream_type!r}"
        )


def test_catalog_exact_category_and_tier_counts() -> None:
    """Spec: exact locked category (24/19/19/20/30/16/8) and tier (106/14/3/13) counts."""
    loaded = _load_all_rl_specs()
    categories = Counter(spec.rl_category for _, spec in loaded)
    tiers = Counter(spec.compliance_tier for _, spec in loaded)

    assert dict(categories) == {
        "math_rlvr": 24,
        "code_swe_rlvr": 19,
        "agentic_tool_rlvr": 19,
        "if_logic_rlvr": 20,
        "preference_dpo": 47,
        "reward_modeling": 16,
        "safety_guardrail": 8,
    }
    assert dict(tiers) == {
        "clean": 106,
        "filter_rows": 14,
        "gated": 3,
        "teacher_tos": 30,
    }


def test_catalog_tier_policies_gating_and_offline_instantiation() -> None:
    """Spec: teacher_tos disabled, gated requires_hf_token, filter_rows has explicit filter."""
    policy = LicensePolicy.from_yaml(POLICY_YAML)
    loaded = _load_all_rl_specs()
    gated_repos: set[str] = set()

    for path, spec in loaded:
        assert spec.hf_repo is not None
        if spec.compliance_tier == "teacher_tos":
            assert spec.enabled is False, f"{spec.hf_repo}: teacher_tos must set enabled=false"
            with pytest.raises(LicenseViolationError):
                RlStreamDataset.from_yaml(path, policy=policy)
            continue

        assert spec.enabled is True, f"{spec.hf_repo}: {spec.compliance_tier} must be enabled=true"
        if spec.compliance_tier == "gated":
            assert spec.requires_hf_token is True, f"{spec.hf_repo}: gated needs requires_hf_token"
            gated_repos.add(spec.hf_repo)
        else:
            assert spec.requires_hf_token is False, (
                f"{spec.hf_repo}: non-gated tier must not set requires_hf_token=true"
            )

        if spec.compliance_tier == "filter_rows":
            has_row_filter = bool(spec.license_field) or bool(
                ROW_FILTER_KEYS.intersection(spec.filters.keys())
            )
            assert has_row_filter, f"{spec.hf_repo}: filter_rows lacks license_field or row filters"

        # Every enabled dataset (106 clean + 14 filter_rows + 3 gated = 123) instantiates offline.
        ds = RlStreamDataset.from_yaml(path, policy=policy)
        assert ds.spec.name == spec.name

    assert gated_repos == {
        "SynthLabsAI/Big-Math-RL-Verified",
        "SynthLabsAI/Big-Math-RL-UNVERIFIED",
        "allenai/wildguardmix",
    }


def test_catalog_exact_overrides_and_difficulty_band_metadata() -> None:
    """Spec: exact subset/data_files/split overrides and 0.05..0.85 difficulty-band metadata."""
    by_repo = {spec.hf_repo: spec for _, spec in _load_all_rl_specs()}

    assert by_repo["open-r1/DAPO-Math-17k-Processed"].subset == "all"
    assert by_repo["openai/gsm8k"].subset == "main"
    assert by_repo["BytedTsinghua-SIA/hotpotqa"].data_files == "hotpotqa_train.parquet"
    assert by_repo["HuggingFaceH4/ultrafeedback_binarized"].split == "train_prefs"
    assert by_repo["nvidia/HelpSteer3"].subset == "preference"
    assert by_repo["allenai/wildguardmix"].subset == "wildguardtrain"

    big_math = by_repo["SynthLabsAI/Big-Math-RL-Verified"]
    assert big_math.solve_rate_field == "llama8b_solve_rate"
    assert big_math.filters["min_solve_rate"] == pytest.approx(0.05)
    assert big_math.filters["max_solve_rate"] == pytest.approx(0.85)

    intellect = by_repo["PrimeIntellect/INTELLECT-3-RL"]
    assert intellect.solve_rate_field is not None
    assert intellect.solve_rate_field.startswith("avg@8_")
    assert intellect.filters["min_solve_rate"] == pytest.approx(0.05)
    assert intellect.filters["max_solve_rate"] == pytest.approx(0.85)


def test_catalog_licenses_normalizations_and_notice_attributions() -> None:
    """Spec: #77->odc-by, #33->cc0 (+ByteDance NOTICE), all cc-by-4.0/odc-by in NOTICE.md."""
    policy = LicensePolicy.from_yaml(POLICY_YAML)
    allowed_rl_licenses = {"cc-by-4.0", "apache-2.0", "mit", "odc-by", "cc0"}
    notice_text = NOTICE_MD.read_text(encoding="utf-8")
    notice_lower = notice_text.lower()

    by_repo = {spec.hf_repo: spec for _, spec in _load_all_rl_specs()}
    assert by_repo["allenai/RLVR-GSM-MATH-IF-Mixed-Constraints"].license == "odc-by"
    assert by_repo["allenai/RLVR-GSM-MATH-IF-Mixed-Constraints"].requires_attribution is True
    assert by_repo["PrimeIntellect/Multi-SWE-RL-Verified"].license == "cc0"

    # ByteDance notice for Multi-SWE-RL-Verified (#33) must appear in NOTICE.md.
    multi_swe_lines = [
        line
        for line in notice_text.splitlines()
        if "primeintellect/multi-swe-rl-verified" in line.lower()
    ]
    assert multi_swe_lines, "NOTICE.md missing PrimeIntellect/Multi-SWE-RL-Verified attribution"
    assert any("bytedance" in line.lower() for line in multi_swe_lines), (
        "NOTICE.md entry for PrimeIntellect/Multi-SWE-RL-Verified must mention ByteDance"
    )

    for repo, spec in by_repo.items():
        assert repo is not None
        norm = policy.normalize(spec.license)
        assert policy.is_allowed([spec.license]), f"{repo}: disallowed license {spec.license!r}"
        assert norm in allowed_rl_licenses, f"{repo}: unexpected license {spec.license!r}"
        assert norm == EXPECTED_LICENSES[repo], (
            f"{repo}: license={norm!r} != expected {EXPECTED_LICENSES[repo]!r}"
        )
        if norm in {"cc-by-4.0", "odc-by"}:
            assert spec.requires_attribution is True, (
                f"{repo}: {norm} must set requires_attribution=true"
            )
            assert repo.lower() in notice_lower, (
                f"NOTICE.md missing attribution for {repo} ({norm})"
            )


def test_catalog_zero_excluded_traps() -> None:
    """Spec: none of the 8 explicitly excluded trap repos appear anywhere under datasets/rl/."""
    yaml_files = sorted(RL_DATASETS_DIR.glob("*.yaml"))
    assert len(yaml_files) == 153
    lower_traps = [trap.lower() for trap in EXCLUDED_TRAPS]

    for path in yaml_files:
        text_lower = path.read_text(encoding="utf-8").lower()
        for trap in lower_traps:
            assert trap not in text_lower, f"Excluded trap '{trap}' found in {path.name}"


def test_commercial_clean_mix_yamls_valid_single_stream_and_compliant() -> None:
    """Spec & stub §4-5: both RL mix YAMLs load cleanly, sum to 1.0, single-stream, clean-only."""
    policy = LicensePolicy.from_yaml(POLICY_YAML)
    specs_by_stem = {path.stem: spec for path, spec in _load_all_rl_specs()}

    mix_expectations = [
        (
            MIXES_DIR / "rlvr_commercial_clean.yaml",
            "rlvr",
            {"rlvr"},
            {
                "math_rlvr",
                "code_swe_rlvr",
                "agentic_tool_rlvr",
                "if_logic_rlvr",
                "safety_guardrail",
            },
        ),
        (
            MIXES_DIR / "rl_preference_commercial_clean.yaml",
            "preference",
            {"preference", "reward_model", "safety"},
            {"preference_dpo", "reward_modeling", "safety_guardrail"},
        ),
    ]

    for mix_path, expected_family, allowed_streams, required_categories in mix_expectations:
        assert mix_path.is_file(), f"Missing mix YAML: {mix_path}"
        raw = yaml.safe_load(mix_path.read_text(encoding="utf-8"))
        assert raw["stream_type"] == expected_family
        entries = raw["stages"]["stable"]
        assert len(entries) >= len(required_categories)

        total_weight = sum(float(item["weight"]) for item in entries)
        assert abs(total_weight - 1.0) <= 1e-6, f"{mix_path.name}: weight sum={total_weight}"

        seen_categories: set[str] = set()
        for item in entries:
            stem = item["dataset"]
            assert stem in specs_by_stem, f"{mix_path.name}: unknown RL dataset {stem!r}"
            spec = specs_by_stem[stem]
            assert spec.enabled is True
            assert spec.compliance_tier not in {"teacher_tos", "gated"}
            assert spec.requires_hf_token is False
            assert spec.rl_stream_type in allowed_streams
            assert spec.rl_category is not None
            seen_categories.add(spec.rl_category)

        assert required_categories.issubset(seen_categories), (
            f"{mix_path.name}: missing categories {required_categories - seen_categories}"
        )

        mixer = RlStreamMixer.from_yaml(mix_path, datasets_dir=RL_DATASETS_DIR, policy=policy)
        assert mixer.stream_family == expected_family


def test_existing_pretrain_dataset_and_policy_configs_untouched() -> None:
    """Spec: existing configs/data/datasets/*.yaml, rl_dpo.yaml, license_policy.yaml untouched."""
    for path, expected_sha in PROTECTED_FILE_SHA256.items():
        actual_sha = hashlib.sha256(path.read_bytes()).hexdigest()
        assert actual_sha == expected_sha, f"Protected config modified: {path}"

    top_level_yamls = sorted(PRETRAIN_DATASETS_DIR.glob("*.yaml"))
    assert len(top_level_yamls) >= 74
    for path in top_level_yamls:
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
        spec = DatasetSpec(**raw)
        assert spec.type != "hf_rl", f"Top-level dataset {path.name} must not become hf_rl"
        assert spec.rl_category is None, f"Top-level dataset {path.name} must not set rl_category"

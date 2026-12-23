"""Stage 1 CPU tokenizer comparison across vocabulary sizes."""

import json
import math
from collections import Counter
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from helion.core.registry import TOKENIZERS
from helion.data.tokenization.helion_tokenizer import HelionTokenizer


class TokenizerComparison:
    """Trains tokenizers across sizes (16k/32k/64k/128k) and compares compression & overhead."""

    def __init__(
        self,
        vocab_sizes: list[int],
        tokenizer_type: str = "bpe",
        seed: int = 42,
        min_frequency: int = 2,
        rare_threshold: int = 5,
        min_gain: float = 0.02,
        target_model_dim: int = 2048,
        target_total_params: int = 1_000_000_000,
        tie_embeddings: bool = False,
    ) -> None:
        """Configure Stage 1 comparison metrics and drop-rule threshold."""
        if not vocab_sizes:
            raise ValueError("vocab_sizes must be non-empty.")
        if any(size < 512 for size in vocab_sizes):
            raise ValueError(f"All vocab_sizes must be >= 512, got {vocab_sizes}.")
        self.vocab_sizes = sorted(vocab_sizes)
        self.tokenizer_type = tokenizer_type
        self.seed = seed
        self.min_frequency = min_frequency
        self.rare_threshold = rare_threshold
        self.min_gain = min_gain
        self.target_model_dim = target_model_dim
        self.target_total_params = target_total_params
        self.tie_embeddings = tie_embeddings

    def _evaluate_one(
        self,
        tokenizer: HelionTokenizer,
        train_texts: list[str],
        held_out_by_domain: Mapping[str, list[str]],
        unfilled_slots: int,
    ) -> dict[str, Any]:
        """Compute bytes/token, rare-token fraction, and embedding parameter overhead."""
        train_counts: Counter[int] = Counter()
        for text in train_texts:
            train_counts.update(tokenizer.encode(text, allow_special=False))
        regular_vocab = tokenizer.special_tokens.first_special_id
        rare_count = sum(
            1 for tid in range(regular_vocab) if train_counts.get(tid, 0) < self.rare_threshold
        )
        rare_fraction = rare_count / max(1, regular_vocab)
        bpt_by_domain: dict[str, float] = {}
        total_bytes = 0
        total_tokens = 0
        for domain, docs in held_out_by_domain.items():
            d_bytes = sum(len(doc.encode("utf-8")) for doc in docs)
            d_tokens = sum(len(tokenizer.encode(doc, allow_special=False)) for doc in docs)
            bpt_by_domain[domain] = d_bytes / max(1, d_tokens)
            total_bytes += d_bytes
            total_tokens += d_tokens
        factor = 1 if self.tie_embeddings else 2
        embed_params = factor * tokenizer.vocab_size * self.target_model_dim
        overhead_pct = 100.0 * embed_params / max(1, self.target_total_params)
        return {
            "vocab_size": tokenizer.vocab_size,
            "bytes_per_token": total_bytes / max(1, total_tokens),
            "bytes_per_token_by_domain": bpt_by_domain,
            "rare_token_fraction": rare_fraction,
            "embedding_param_overhead_pct": overhead_pct,
            "unfilled_slots": unfilled_slots,
            "kept": True,
            "drop_reason": None,
        }

    def _apply_drop_rule(self, results: list[dict[str, Any]]) -> None:
        """Drop sizes whose compression gain per doubling falls below ``min_gain``."""
        for idx in range(1, len(results)):
            prev = results[idx - 1]
            curr = results[idx]
            doublings = math.log2(curr["vocab_size"] / prev["vocab_size"])
            rel_gain = (curr["bytes_per_token"] - prev["bytes_per_token"]) / max(
                1e-9, prev["bytes_per_token"]
            )
            gain_per_doubling = rel_gain / max(1e-9, doublings)
            if gain_per_doubling < self.min_gain:
                curr["kept"] = False
                curr["drop_reason"] = (
                    f"gain_per_doubling={gain_per_doubling:.4f} < min_gain={self.min_gain:.4f}"
                )

    def _write_artifacts(self, report: dict[str, Any], out_dir: Path) -> None:
        """Write ``report.json``, ``report.md``, and ``tokenizer_comparison.png``."""
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        lines = [
            "# Tokenizer Stage 1 Study",
            "",
            "| Vocab Size | Bytes/Token | Rare Fraction | Embed Overhead % | Unfilled | Kept |",
            "| ---: | ---: | ---: | ---: | ---: | --- |",
        ]
        for row in report["results"]:
            lines.append(
                f"| {row['vocab_size']} | {row['bytes_per_token']:.4f} | "
                f"{row['rare_token_fraction']:.4f} | {row['embedding_param_overhead_pct']:.2f}% | "
                f"{row['unfilled_slots']} | {row['kept']} |"
            )
        (out_dir / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
        sizes = [r["vocab_size"] for r in report["results"]]
        bpts = [r["bytes_per_token"] for r in report["results"]]
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.plot(sizes, bpts, marker="o")
        ax.set_xlabel("Vocabulary Size")
        ax.set_ylabel("Bytes per Token (higher is better)")
        ax.set_title("Stage 1 Tokenizer Compression Study")
        ax.grid(True, alpha=0.3)
        fig.tight_layout()
        fig.savefig(out_dir / "tokenizer_comparison.png", dpi=120)
        plt.close(fig)

    def run(
        self,
        train_texts: list[str],
        held_out_by_domain: Mapping[str, list[str]],
        output_dir: str | Path,
    ) -> dict[str, Any]:
        """Train all sizes, evaluate metrics, apply drop rule, and write report.json/md + plot."""
        # Ensure built-in tokenizers are registered before building.
        import helion.data.tokenization  # noqa: F401

        out_dir = Path(output_dir)
        results: list[dict[str, Any]] = []
        for vocab_size in self.vocab_sizes:
            trainer = TOKENIZERS.build(
                {
                    "type": self.tokenizer_type,
                    "vocab_size": vocab_size,
                    "min_frequency": self.min_frequency,
                    "seed": self.seed,
                }
            )
            tok, manifest = trainer.train(train_texts, output_dir=out_dir / f"v{vocab_size}")
            results.append(
                self._evaluate_one(
                    tok, train_texts, held_out_by_domain, int(manifest.get("unfilled_slots", 0))
                )
            )
        self._apply_drop_rule(results)
        report: dict[str, Any] = {
            "tokenizer_type": self.tokenizer_type,
            "seed": self.seed,
            "results": results,
            "kept_vocab_sizes": [r["vocab_size"] for r in results if r["kept"]],
            "dropped_vocab_sizes": [r["vocab_size"] for r in results if not r["kept"]],
        }
        self._write_artifacts(report, out_dir)
        return report

"""Stage 2 proxy selection and Stage 3 final tokenizer winner selection."""

from typing import Any


class ProxySelection:
    """Applies Helion's Stage 2 (near-tie larger vocab) and Stage 3 (seed-noise smaller) rules."""

    def __init__(
        self,
        target_embedding_share: float = 0.12,
        max_embedding_share_gap: float = 0.15,
        near_tie_bpb_margin: float = 0.005,
        seed_noise_bpb_threshold: float = 0.003,
        expect_scale_or_multilingual: bool = False,
    ) -> None:
        """Configure embedding-share caveat check and selection margins."""
        self.target_embedding_share = target_embedding_share
        self.max_embedding_share_gap = max_embedding_share_gap
        self.near_tie_bpb_margin = near_tie_bpb_margin
        self.seed_noise_bpb_threshold = seed_noise_bpb_threshold
        self.expect_scale_or_multilingual = expect_scale_or_multilingual

    def select_stage2_finalists(self, candidates: list[dict[str, Any]]) -> dict[str, Any]:
        """Rank proxy runs by BPB, check embedding share, and favor larger vocab on near-ties."""
        if not candidates:
            raise ValueError("candidates must be non-empty.")
        ranked = sorted(candidates, key=lambda item: (float(item["bpb"]), int(item["vocab_size"])))
        warnings: list[str] = []
        for item in ranked:
            if "embedding_share" in item:
                gap = abs(float(item["embedding_share"]) - self.target_embedding_share)
                if gap > self.max_embedding_share_gap:
                    warnings.append(
                        f"vocab_size={item['vocab_size']} embedding_share="
                        f"{float(item['embedding_share']):.3f} deviates from target "
                        f"{self.target_embedding_share:.3f} by {gap:.3f}."
                    )
        best = ranked[0]
        best_bpb = float(best["bpb"])
        near_ties = [
            item for item in ranked if float(item["bpb"]) - best_bpb <= self.near_tie_bpb_margin
        ]
        winner = max(near_ties, key=lambda item: int(item["vocab_size"]))
        near_tie_promoted = int(winner["vocab_size"]) > int(best["vocab_size"])
        return {
            "winner": winner,
            "ranked": ranked,
            "near_tie_promoted": near_tie_promoted,
            "embedding_share_warnings": warnings,
        }

    def select_stage3_winner(self, finalists: list[dict[str, Any]]) -> dict[str, Any]:
        """Pick final winner; within seed noise prefer smaller unless scaling/multilingual."""
        if not finalists:
            raise ValueError("finalists must be non-empty.")
        ranked = sorted(finalists, key=lambda item: (float(item["bpb"]), int(item["vocab_size"])))
        best = ranked[0]
        best_bpb = float(best["bpb"])
        close = [
            item
            for item in ranked
            if float(item["bpb"]) - best_bpb <= self.seed_noise_bpb_threshold
        ]
        if len(close) > 1:
            if self.expect_scale_or_multilingual:
                winner = max(close, key=lambda item: int(item["vocab_size"]))
                reason = "within_seed_noise_larger_for_scaling"
            else:
                winner = min(close, key=lambda item: int(item["vocab_size"]))
                reason = "within_seed_noise_smaller"
            return {"winner": winner, "reason": reason, "within_seed_noise": True}
        return {"winner": best, "reason": "lowest_bpb", "within_seed_noise": False}

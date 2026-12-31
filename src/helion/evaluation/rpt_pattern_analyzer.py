"""Reasoning-pattern analyzer implementing RPT Section 4.5 Table 9 categories."""

import re
from typing import Any, ClassVar

_THINK_SPAN_RE = re.compile(r"<think>(.*?)</think>", flags=re.IGNORECASE | re.DOTALL)


def _extract_think_text(trace: str) -> str:
    """Return concatenated ``<think>...</think>`` spans, or the full trace if absent."""
    spans = _THINK_SPAN_RE.findall(trace)
    return "\n".join(spans) if spans else trace


class RptPatternAnalyzer:
    """Counts and summarizes the six Table 9 reasoning patterns in ``<think>`` traces."""

    CATEGORIES: ClassVar[dict[str, tuple[str, ...]]] = {
        "transition": ("however", "wait", "but", "instead", "on the other hand", "alternatively"),
        "reflection": ("check", "double-check", "re-check", "verify", "mistake", "wrong"),
        "breakdown": ("first", "second", "third", "step by step", "break down", "next"),
        "hypothesis": ("maybe", "perhaps", "might", "could be", "suppose", "assume", "let's try"),
        "divergent_thinking": (
            "another option",
            "another possibility",
            "or maybe",
            "alternately",
            "either",
        ),
        "deduction": ("therefore", "thus", "hence", "so the", "it follows", "must be", "conclude"),
    }

    def analyze_trace(self, trace: str) -> dict[str, int]:
        """Count keyword matches per Table 9 category inside a single reasoning trace."""
        lowered = _extract_think_text(trace).lower()
        return {
            category: sum(len(re.findall(rf"\b{re.escape(kw)}\b", lowered)) for kw in keywords)
            for category, keywords in self.CATEGORIES.items()
        }

    def analyze_traces(self, traces: list[str]) -> dict[str, Any]:
        """Aggregate category counts, coverage rates, and average patterns per trace."""
        total_traces = len(traces)
        counts = {category: 0 for category in self.CATEGORIES}
        matched_traces = {category: 0 for category in self.CATEGORIES}
        if total_traces == 0:
            return {
                "counts": counts,
                "coverage_rates": {category: 0.0 for category in self.CATEGORIES},
                "avg_patterns_per_trace": 0.0,
                "num_traces": 0,
            }
        total_active_categories = 0
        for trace in traces:
            result = self.analyze_trace(trace)
            for category, hit_count in result.items():
                counts[category] += hit_count
                if hit_count > 0:
                    matched_traces[category] += 1
                    total_active_categories += 1
        return {
            "counts": counts,
            "coverage_rates": {
                category: matched_traces[category] / float(total_traces)
                for category in self.CATEGORIES
            },
            "avg_patterns_per_trace": total_active_categories / float(total_traces),
            "num_traces": total_traces,
        }

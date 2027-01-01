"""Directionality classification and tag annotation for TensorBoard metrics."""

# Specific overrides checked before generic keyword matching (e.g., tags containing "loss").
_NA_OVERRIDES: tuple[str, ...] = (
    "loop_depth_loss_weight",
)
_HIGHER_BETTER_OVERRIDES: tuple[str, ...] = (
    "k1_minus_kmax_loss",
)
_LOWER_BETTER_KEYWORDS: tuple[str, ...] = (
    "loss",
    "error",
    "perplexity",
    "kmax_over_k1_ppl",
    "ppl_by_loop",
    "bits_per_byte",
    "bpb",
    "dead_grad",
    "non_finite",
    "blowing_up",
    "spike",
    "wait",
    "time_per",
    "stall",
)
_HIGHER_BETTER_KEYWORDS: tuple[str, ...] = (
    "throughput",
    "tokens_per",
    "gpu_util",
    "flops",
    "accuracy",
    "acc",
    "entropy_norm",
)


def metric_direction(tag: str) -> str:
    """Return ``'lower_better'``, ``'higher_better'``, or ``'NA'`` for ``tag``."""
    lowered = tag.lower()
    if any(keyword in lowered for keyword in _NA_OVERRIDES):
        return "NA"
    if any(keyword in lowered for keyword in _HIGHER_BETTER_OVERRIDES):
        return "higher_better"
    if any(keyword in lowered for keyword in _LOWER_BETTER_KEYWORDS):
        return "lower_better"
    if any(keyword in lowered for keyword in _HIGHER_BETTER_KEYWORDS):
        return "higher_better"
    return "NA"


_DIRECTION_SUFFIXES: tuple[str, ...] = (" [lower_better]", " [higher_better]", " [NA]")


def annotate_tb_tag(tag: str) -> str:
    """Append `` [<direction>]`` to a TensorBoard tag unless already annotated."""
    if tag.endswith(_DIRECTION_SUFFIXES):
        return tag
    return f"{tag} [{metric_direction(tag)}]"

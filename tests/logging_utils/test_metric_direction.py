"""Unit tests for metric_direction and annotate_tb_tag."""

import pytest

from helion.logging_utils.metric_direction import annotate_tb_tag, metric_direction


@pytest.mark.parametrize(
    ("tag", "expected"),
    [
        ("train/loss", "lower_better"),
        ("eval/perplexity", "lower_better"),
        ("eval/bits_per_byte", "lower_better"),
        ("loop/dead_grad_count", "lower_better"),
        ("loop/is_blowing_up", "lower_better"),
        ("perf/tokens_per_sec", "higher_better"),
        ("perf/throughput", "higher_better"),
        ("eval/accuracy", "higher_better"),
        ("train/learning_rate", "NA"),
        ("loop/expected_loop_depth", "NA"),
    ],
)
def test_metric_direction_classification(tag: str, expected: str) -> None:
    """metric_direction classifies lower-better, higher-better, and NA tags."""
    assert metric_direction(tag) == expected


def test_annotate_tb_tag_appends_direction_idempotently() -> None:
    """annotate_tb_tag appends [<dir>] once and is idempotent on repeated calls."""
    annotated_loss = annotate_tb_tag("train/loss")
    assert annotated_loss == "train/loss [lower_better]"
    assert annotate_tb_tag(annotated_loss) == annotated_loss

    annotated_acc = annotate_tb_tag("eval/accuracy")
    assert annotated_acc == "eval/accuracy [higher_better]"
    assert annotate_tb_tag(annotated_acc) == annotated_acc

    annotated_na = annotate_tb_tag("train/learning_rate")
    assert annotated_na == "train/learning_rate [NA]"
    assert annotate_tb_tag(annotated_na) == annotated_na


@pytest.mark.parametrize(
    ("tag", "expected_dir", "expected_suffix"),
    [
        ("train/loop_depth_loss_weight/mean", "NA", " [NA]"),
        ("loop_depth_loss_weight/max", "NA", " [NA]"),
        ("train/loop/k1_minus_kmax_loss", "higher_better", " [higher_better]"),
        ("val/loop_gain/k1_minus_kmax_loss", "higher_better", " [higher_better]"),
        ("train/loop/kmax_over_k1_ppl", "lower_better", " [lower_better]"),
        ("val/loop_gain/kmax_over_k1_ppl", "lower_better", " [lower_better]"),
        ("train/expert_load/entropy_norm", "higher_better", " [higher_better]"),
        ("train/mtp/ppl_by_loop/k8", "lower_better", " [lower_better]"),
    ],
)
def test_metric_direction_round3_overrides_and_keywords(
    tag: str,
    expected_dir: str,
    expected_suffix: str,
) -> None:
    """Round-3: overrides tag loop_depth_loss_weight as NA and loop-gain/entropy correctly."""
    assert metric_direction(tag) == expected_dir
    assert annotate_tb_tag(tag) == f"{tag}{expected_suffix}"

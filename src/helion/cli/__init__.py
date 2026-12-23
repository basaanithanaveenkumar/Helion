"""Thin CLI entry points for Helion."""

from helion.cli.cloud import main as cloud_main
from helion.cli.colab import main as colab_main
from helion.cli.run import main as run_main
from helion.cli.tokenizer import main as tokenizer_main
from helion.cli.train import main as train_main

__all__ = [
    "cloud_main",
    "colab_main",
    "run_main",
    "tokenizer_main",
    "train_main",
]

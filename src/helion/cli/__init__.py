"""Thin CLI entry points for Helion."""

from helion.cli.run import main as run_main
from helion.cli.tokenizer import main as tokenizer_main
from helion.cli.train import main as train_main

__all__ = [
    "run_main",
    "tokenizer_main",
    "train_main",
]

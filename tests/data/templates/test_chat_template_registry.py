"""Unit tests for ``ChatTemplateRegistry`` YAML loading and inheritance."""

from pathlib import Path

import pytest

from helion.core.errors.config_schema_error import ConfigSchemaError
from helion.data.templates.chat_template_registry import ChatTemplateRegistry


def test_default_yaml_loads_all_builtin_templates() -> None:
    reg = ChatTemplateRegistry.from_yaml()
    names = reg.names()
    for required in (
        "helion_chatml",
        "helion_thinking",
        "helion_no_think",
        "qwen3",
        "deepseek_r1",
        "llama3",
        "empty",
    ):
        assert required in names
    assert reg.get().name == "helion_chatml"
    assert reg.get("helion_no_think").enable_thinking is False
    assert reg.get("helion_thinking").default_system is not None
    assert reg.get("qwen3").no_think_prefix == "<think>\n\n</think>\n\n"
    assert "<|eot_id|>" in reg.get("llama3").stop_words


def test_unknown_template_raises_clear_error() -> None:
    reg = ChatTemplateRegistry.get_default()
    with pytest.raises(ConfigSchemaError, match="Unknown chat_template"):
        reg.get("does_not_exist")


def test_circular_inheritance_raises(tmp_path: Path) -> None:
    yaml_file = tmp_path / "bad_templates.yaml"
    yaml_file.write_text(
        """
default_template: a
templates:
  a: {base: b}
  b: {base: a}
""",
        encoding="utf-8",
    )
    with pytest.raises(ConfigSchemaError, match="Circular base inheritance"):
        ChatTemplateRegistry.from_yaml(yaml_file)


def test_register_duplicate_raises_unless_overwrite() -> None:
    reg = ChatTemplateRegistry.from_yaml()
    chatml = reg.get("helion_chatml")
    with pytest.raises(ConfigSchemaError, match="already registered"):
        reg.register(chatml)
    reg.register(chatml, overwrite=True)

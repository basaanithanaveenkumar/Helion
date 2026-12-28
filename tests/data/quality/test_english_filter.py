"""Unit tests for ``EnglishFilter``."""

from helion.data.quality.english_filter import EnglishFilter


def test_accepts_english_text_with_no_metadata() -> None:
    flt = EnglishFilter()
    assert flt({}, "The quick brown fox jumps over the lazy dog in bright sunlight.")


def test_rejects_french_metadata_even_with_latin_script() -> None:
    flt = EnglishFilter()
    assert not flt({"language": "French"}, "Cour d'appel de Paris, decision du 8 fevrier 2024.")


def test_accepts_mixturevitae_json_metadata_english() -> None:
    flt = EnglishFilter()
    record = {"metadata": '[{"idx": "1", "lang": "en", "source": "biz"}]'}
    assert flt(record, "Quarterly revenue increased by twelve percent year over year.")


def test_rejects_mixturevitae_json_metadata_non_english() -> None:
    flt = EnglishFilter()
    record = {"metadata": '[{"idx": "1", "lang": "de", "source": "biz"}]'}
    assert not flt(record, "Das ist ein kurzer deutscher Text ohne Sonderzeichen.")


def test_rejects_non_latin_script_text() -> None:
    flt = EnglishFilter()
    assert not flt({}, "这是一个用于测试非拉丁字符过滤器的中文句子。")

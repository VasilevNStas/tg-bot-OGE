from __future__ import annotations

from oge_bot.domain.checker import check_deterministic, find_match
from oge_bot.domain.normalization import answer_hash, compact_key, normalize_text, trim_input


def test_normalize_text_basic() -> None:
    assert normalize_text("  В 1812 году! ") == "в 1812 году"
    assert normalize_text("Социалисты-революционеры") == "социалисты-революционеры"
    assert normalize_text("Ёлка, ЁЖ") == "елка еж"


def test_compact_key_years() -> None:
    assert compact_key("1812") == "1812"
    assert compact_key("1812 год") == "1812"
    assert compact_key("в 1812 году") == "1812"
    assert compact_key("1812 г.") == "1812"
    assert compact_key("1812-й год") == "1812"
    assert compact_key("в 1812 году!") == "1812"


def test_compact_key_terms() -> None:
    assert compact_key("социалисты-революционеры") == "социалистыреволюционеры"
    assert compact_key("социалисты революционеры") == "социалистыреволюционеры"
    assert compact_key("  ПСР ") == "пср"
    assert compact_key("") == ""
    assert compact_key("   ??? ") == ""


def test_answer_hash_stable() -> None:
    assert answer_hash("1812 год") == answer_hash("в 1812 году")
    assert answer_hash("Кадеты") == answer_hash("кадеты")


def test_trim_input() -> None:
    assert trim_input("  a   b\n c  ") == "a b c"
    assert len(trim_input("x" * 500, 300)) == 300


def test_deterministic_match() -> None:
    accepted = ["социалисты-революционеры", "ПСР"]
    assert find_match("социалисты революционеры", accepted) == "социалисты-революционеры"
    assert find_match("пср", accepted) == "ПСР"
    assert find_match("кадеты", accepted) is None


def test_check_deterministic_correct() -> None:
    result = check_deterministic("в 1812 году", ["1812"])
    assert result is not None
    assert result.verdict == "correct"
    assert result.method == "deterministic"
    assert result.confidence == 1.0


def test_check_deterministic_empty_is_incorrect() -> None:
    result = check_deterministic("   ", ["1812"])
    assert result is not None
    assert result.verdict == "incorrect"


def test_check_deterministic_no_match_returns_none() -> None:
    assert check_deterministic("Наполеон", ["1812"]) is None

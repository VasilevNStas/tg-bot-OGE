"""Нормализация коротких ответов для детерминированной проверки."""

from __future__ import annotations

import re

_YEAR_RE = re.compile(r"^(?:в\s+)?(\d{3,4})(?:[\s-]*(?:й|го|году|год|года|г|ого))*$")
_SPACE_RE = re.compile(r"\s+")


def normalize_text(value: str) -> str:
    """Нижний регистр, ё→е, пунктуация → пробел, схлопывание пробелов."""
    text = value.strip().lower().replace("ё", "е")
    text = text.replace("–", "-").replace("—", "-").replace("−", "-")
    text = re.sub(r"[^\w\s-]", " ", text, flags=re.UNICODE)
    text = text.replace("_", " ")
    text = _SPACE_RE.sub(" ", text).strip()
    return text


def compact_key(value: str) -> str:
    """Ключ сравнения: год в каноническом виде, иначе без пробелов и дефисов."""
    normalized = normalize_text(value)
    if not normalized:
        return ""
    match = _YEAR_RE.match(normalized)
    if match:
        return match.group(1)
    return re.sub(r"[\s-]+", "", normalized)


def answer_hash(value: str) -> str:
    """Стабильный ключ для кэша вердиктов."""
    import hashlib

    return hashlib.sha256(compact_key(value).encode("utf-8")).hexdigest()


def trim_input(value: str, max_length: int = 300) -> str:
    """Ограничение длины пользовательского ввода."""
    cleaned = " ".join(value.split())
    return cleaned[:max_length]

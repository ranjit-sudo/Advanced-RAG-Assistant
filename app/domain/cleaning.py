import re


def normalize_whitespace(text: str) -> str:
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def remove_page_numbers(text: str) -> str:
    return re.sub(r"(?m)^\s*(page\s+)?\d+\s*$", "", text, flags=re.IGNORECASE)


def strip_common_artifacts(text: str) -> str:
    cleaned = re.sub(r"[^\x20-\x7E\n]", " ", text)
    cleaned = re.sub(r"(?im)^\s*(confidential|internal use only)\s*$", "", cleaned)
    return normalize_whitespace(remove_page_numbers(cleaned))

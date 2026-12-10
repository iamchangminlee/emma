"""Qualified canonical MVC view-selection parsing and classification."""

from __future__ import annotations


def parse_index_set(text):
    if text is None:
        return None
    text = str(text).strip()
    if not text:
        return None

    out = set()
    for chunk in text.replace(";", ",").split(","):
        chunk = chunk.strip()
        if not chunk:
            continue
        if "-" in chunk:
            a, b = chunk.split("-", 1)
            a, b = int(a), int(b)
            lo, hi = min(a, b), max(a, b)
            out.update(range(lo, hi + 1))
        else:
            out.add(int(chunk))
    return out


def canonical_mvc_token_list(text):
    tokens = []
    for chunk in str(text or "").replace(";", ",").split(","):
        chunk = chunk.strip()
        if chunk:
            tokens.append(chunk.lower())
    return tokens


def canonical_mvc_is_front(view_index, item_name, args):
    index_set = parse_index_set(getattr(args, "canonical_mvc_front_indices", ""))
    if index_set is not None and int(view_index) in index_set:
        return True
    name = str(item_name or "").lower()
    for token in canonical_mvc_token_list(getattr(args, "canonical_mvc_front_name_tokens", "front")):
        if token in name:
            return True
    return False


__all__ = [
    "canonical_mvc_is_front",
    "canonical_mvc_token_list",
    "parse_index_set",
]
